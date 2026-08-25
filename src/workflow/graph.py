"""LangGraph QA 工作流的图构建 + checkpointer 编译。

StateGraph(QAState) with MemorySaver checkpointer
入口 → rewrite → retrieve → generate → END

thread_id 隔离每个对话线程的短期记忆。
"""
from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from neo4j import GraphDatabase

from src.config import config
from src.config.logger import logger
from src.workflow.nodes import generate_node, retrieve_node, rewrite_node
from src.workflow.state import QAState

# 全局单例 driver（节点函数从这取，避免塞进 state 不可序列化）
_driver_singleton: GraphDatabase.driver | None = None
_app_singleton: Any = None


def _get_driver() -> GraphDatabase.driver:
    """获取/初始化全局 driver 单例。"""
    global _driver_singleton
    if _driver_singleton is None:
        _driver_singleton = GraphDatabase.driver(
            config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
        )
        _driver_singleton.verify_connectivity()
        logger.info("Neo4j driver 单例已初始化")
    return _driver_singleton


def build_qa_app(checkpointer: Any = None):
    """构建并编译 QA 工作流图。

    Args:
        checkpointer: MemorySaver 实例；None 时新建一个（用于多对话隔离）

    Returns:
        编译后的 LangGraph app（支持 invoke 时传 config.thread_id）
    """
    graph = StateGraph(QAState)

    # 注册节点
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)

    # 边：rewrite → retrieve → generate → END
    graph.set_entry_point("rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    # 用 MemorySaver 编译，开启跨轮短期记忆
    mem = checkpointer or MemorySaver()
    app = graph.compile(checkpointer=mem)
    logger.info("LangGraph QA 工作流已编译（含 MemorySaver）")
    return app


def get_qa_app() -> Any:
    """获取/初始化全局 app 单例。"""
    global _app_singleton
    if _app_singleton is None:
        # 先确保 driver 就绪
        _get_driver()
        _app_singleton = build_qa_app()
    return _app_singleton


def invoke_qa(
    query: str,
    department: str | None = None,
    mode: str = "auto",
    thread_id: str = "default",
    app: Any = None,
) -> dict:
    """便捷调用：执行一轮 QA 工作流。

    Args:
        query: 用户当前问题
        department: 科室过滤（None=不限）
        mode: 检索模式 auto/local/global
        thread_id: 对话线程 ID（隔离多用户多对话记忆）
        app: 编译后的 app，None 时用全局单例

    Returns:
        {
            "answer": str,
            "rewritten_query": str,
            "rewrite_changed": bool,
            "retrieval_result": dict,
            "mode": str,
            "department": str | None,
        }
    """
    if app is None:
        app = get_qa_app()

    config_invoke = {"configurable": {"thread_id": thread_id}}
    initial_state: QAState = {  # type: ignore[assignment]
        "query": query,
        "rewritten_query": "",
        "retrieval_result": {},
        "answer": "",
        "department": department,
        "mode": mode,
        "rewrite_changed": False,
        "messages": [],  # 实际历史由 checkpointer 从 thread_id 取
    }

    result = app.invoke(initial_state, config=config_invoke)
    return {
        "answer": result.get("answer", ""),
        "rewritten_query": result.get("rewritten_query", query),
        "rewrite_changed": result.get("rewrite_changed", False),
        "retrieval_result": result.get("retrieval_result", {}),
        "mode": result.get("mode", mode),
        "department": result.get("department", department),
    }
