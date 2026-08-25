"""LangGraph QA 工作流的三个节点函数。

- rewrite_node: 用历史+当前问题 → 改写后的独立问题（指代消解+模糊指令补全）
- retrieve_node: 用改写后的问题执行检索（local/global/auto）
- generate_node: 用历史+检索结果+问题 → 最终答案，并把本轮 QA 追加到 messages
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from neo4j import GraphDatabase

from src.config.logger import logger
from src.generation.answer import generate_answer
from src.retrieval.dispatcher import pick_retrieval
from src.workflow.state import QAState
from prompts.rewrite import build_rewrite_messages


def _get_llm():
    """懒加载 LLM 单例。"""
    from src.extraction.llm import get_llm
    return get_llm()


def rewrite_node(state: QAState) -> dict:
    """节点1：查询改写（口语化标准化 + 指代消解 + 模糊指令补全）。

    即使无历史也调 LLM 改写——把口语化问题转成标准医学查询
    （如"我血压比较高"→"高血压"，"我肚子疼"→"腹痛"）。
    若问题已独立完整，LLM 会原样返回。
    """
    query = state["query"]
    history = state.get("messages", [])[-10:]  # 最近 10 条防溢出
    rewrite_changed = False

    llm = _get_llm()
    messages = build_rewrite_messages(history, query)
    try:
        resp = llm.invoke(messages)
        rewritten = getattr(resp, "content", str(resp)).strip()
        # 去掉可能的引号包裹
        rewritten = rewritten.strip("\"'""''")
        if rewritten and rewritten != query:
            rewrite_changed = True
            logger.info(f"[rewrite] {query!r} -> {rewritten!r}")
        else:
            rewritten = query  # 改写失败或未变时用原问题
            logger.info(f"[rewrite] 未改写: {query!r}")
    except Exception as e:
        logger.warning(f"[rewrite] 改写失败，用原问题: {e}")
        rewritten = query

    return {"rewritten_query": rewritten, "rewrite_changed": rewrite_changed}


def retrieve_node(state: QAState) -> dict:
    """节点2：用改写后的问题执行检索。"""
    rewritten = state["rewritten_query"]
    dept = state.get("department")
    mode = state.get("mode", "auto")
    driver = state.get("_driver")  # 不可序列化字段，由调用方注入

    if driver is None:
        # 通过 graph.builder 注入的全局单例 driver
        from src.workflow.graph import _get_driver
        driver = _get_driver()

    logger.info(f"[retrieve] 用改写问题检索: {rewritten!r} (mode={mode}, dept={dept})")
    result = pick_retrieval(driver, rewritten, dept, mode)
    n_chunks = len(result.get("text_chunks", []))
    logger.info(f"[retrieve] 命中 {n_chunks} 条上下文")
    return {"retrieval_result": result}


def generate_node(state: QAState) -> dict:
    """节点3：用历史+检索结果+问题生成答案，并把本轮 QA 追加到 messages。"""
    history = state.get("messages", [])[-10:]  # 最近 10 条防溢出
    result = state.get("retrieval_result", {})
    rewritten = state["rewritten_query"]
    query = state["query"]

    logger.info(f"[generate] 生成答案（历史 {len(history)} 条, 检索 {len(result.get('text_chunks', []))} chunks）")
    gen = generate_answer(result, history=history, rewritten_query=rewritten)
    answer = gen["answer"]

    # 把本轮 QA 追加到 messages（LangGraph add_messages 自动累积）
    new_messages = [HumanMessage(content=query), AIMessage(content=answer)]
    return {
        "answer": answer,
        "messages": new_messages,
        "retrieval_result": result,  # 透传便于 UI 取用
    }
