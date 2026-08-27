"""LLM rerank——对召回的 top-K 候选用 LLM 语义判断重排。

作用层：召回之后、生成之前。不改召回，只纠正排名。
- 输入：query + 候选列表（含 ask/answer 文本）
- LLM 输出：按与 query 相关性降序排列的候选序号
- 输出：重排后的候选列表（保留原 score 作 fallback）

复用 get_llm() + extract_json()，prompt 参考 evaluate.py 的 _LLM_EVAL_PROMPT 模式。
"""

from __future__ import annotations

from typing import Any

from src.extraction.json_utils import extract_json


# rerank prompt：让 LLM 输出按相关性降序的候选序号列表
_RERANK_PROMPT = """你是医疗问答相关性判官。根据用户问题，对下列候选对话按相关性从高到低重新排序。

【用户问题】
{question}

【候选对话】
{candidates}

排序依据：
- 直接回答用户问题的 > 部分相关 > 边缘相关
- 症状/疾病/用药对口的 > 泛泛而谈
- 只输出序号，不解释

输出严格 JSON，格式：
{{"order": [序号列表]}}

其中序号是候选编号（从1开始），按相关性降序排列，必须包含所有候选序号且不重复。"""


def llm_rerank(
    query: str,
    candidates: list[dict[str, Any]],
    llm=None,
) -> list[dict[str, Any]]:
    """对候选列表用 LLM 重排。

    Args:
        query: 用户问题
        candidates: 候选对话列表（含 ask/answer/full_text 字段）
        llm: LLM 实例（None 时懒加载 get_llm()）

    Returns:
        重排后的候选列表（保持原字段，顺序按 LLM 判定的相关性降序）。
        LLM 失败时返回原顺序（降级，不阻断）。
    """
    if not candidates:
        return candidates

    if llm is None:
        from src.extraction.llm import get_llm
        llm = get_llm()

    # 构造候选描述（截断避免 prompt 过长）
    parts = []
    for i, c in enumerate(candidates, 1):
        ask = (c.get("ask") or "")[:60]
        ans = (c.get("answer") or c.get("full_text") or "")[:100]
        title = c.get("title") or ""
        parts.append(f"[{i}] 标题:{title} 问:{ask} 答:{ans}")
    candidates_text = "\n".join(parts)

    prompt = _RERANK_PROMPT.format(question=query, candidates=candidates_text)

    try:
        resp = llm.invoke(prompt)
        text = resp.content if hasattr(resp, "content") else str(resp)
        parsed = extract_json(text)
        if not isinstance(parsed, dict):
            return candidates  # 解析失败，降级返回原序
        order = parsed.get("order")
        if not isinstance(order, list) or len(order) != len(candidates):
            return candidates  # 序号不全或重复，降级
        # 校验序号合法（1..N 的排列）
        valid = sorted(order) == list(range(1, len(candidates) + 1))
        if not valid:
            return candidates
        # 按序号重排（order 是 1-based）
        reranked = [candidates[idx - 1] for idx in order]
        return reranked
    except Exception:
        # LLM 调用失败，降级返回原序（不阻断主流程）
        return candidates
