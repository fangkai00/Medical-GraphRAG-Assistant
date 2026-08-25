"""答案生成层（Phase 6）。

将检索结果（RetrievalResult）送 LLM 生成最终答案。

规则（task.md Phase 6 / sepc F11）：
- 仅基于检索到的知识回答
- 强制引用原始对话 ID 与科室（prompt 层要求 [对话ID] 标注）
- 末尾拼接医疗免责声明（DISCLAIMER，代码层保证出现）
- 检索上下文为空 → 直接兜底"知识库中暂无相关信息"，不调 LLM
- 上下文非空但与问题无关 → 由 LLM 依据 prompt 规则诚实回答
"""

from __future__ import annotations

from typing import Any

from prompts.generation import DISCLAIMER, build_generation_messages
from src.retrieval.types import RetrievalResult

NO_INFO_ANSWER = "知识库中暂无相关信息。"


def _has_context(result: RetrievalResult) -> bool:
    """是否有可回答的检索上下文。"""
    return bool(result.get("text_chunks"))


def generate_answer(
    result: RetrievalResult,
    llm: Any = None,
    history: list | None = None,
    rewritten_query: str | None = None,
) -> dict[str, Any]:
    """根据检索结果生成最终答案。

    Args:
        result: RetrievalResult（来自 local_search / global_search）
        llm: ChatTongyi 实例，None 时懒加载
        history: 历史消息列表（HumanMessage/AIMessage 或 dict），多轮上下文用
        rewritten_query: 改写后的问题（用于 prompt 展示），None 时用 result.query

    Returns:
        {
            "answer": str,             # 含免责声明的最终答案
            "mode": str,              # local / global
            "department": str | None,
            "source_dialogue_ids": [...],
            "has_info": bool,         # 是否有可用上下文
        }
    """
    has_info = _has_context(result)
    source_ids = list(result.get("source_dialogue_ids", []))
    mode = result.get("mode", "")
    department = result.get("department")

    if not has_info:
        # 超出知识库：诚实兜底，不调 LLM（省成本）
        answer = NO_INFO_ANSWER
    else:
        if llm is None:
            from src.extraction.llm import get_llm

            llm = get_llm()
        messages = build_generation_messages(
            result, history=history, rewritten_query=rewritten_query
        )
        try:
            resp = llm.invoke(messages)
            answer = getattr(resp, "content", str(resp)).strip()
        except Exception as e:  # noqa: BLE001
            answer = f"答案生成失败：{e}"

    # 拼接免责声明（去重，避免 LLM 已输出）
    if DISCLAIMER not in answer:
        answer = f"{answer}\n\n{DISCLAIMER}"

    return {
        "answer": answer,
        "mode": mode,
        "department": department,
        "source_dialogue_ids": source_ids,
        "has_info": has_info,
    }
