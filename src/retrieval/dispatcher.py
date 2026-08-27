"""检索模式分派：local / global / auto。

供 workflow/nodes.py、scripts/evaluate.py、scripts/web_demo.py 共用，
消除各处重复的 _pick_retrieval 定义。

- local：实体链接 + 1-hop 子图 + MENTIONS 反查（具体实体问答）
- global：社区摘要向量召回 + 聚合社区实体（宏观/主题类问答）
- auto：同时跑 local 和 global，按归一化 top-K 分数均值择优（质量启发式）

auto 择优策略演变：
- v1 用 len(text_chunks) 数量择优：消融实验2 证明 global chunks 多但召回差，auto 误选
  global，召回 0.3950 反不如 local 0.6800。
- v2 用 sum(score) 原始分择优：失败——local 的 RRF 分（~0.016 量级）与 global 的 cosine
  分（~0.5 量级）不在同一尺度，global 高分尺度欺骗择优，auto 召回降至 0.3400。
- v3（当前）用归一化 top-K 分数均值：各路 score 先 min-max 归一化到 [0,1] 再取 top-K 均值，
  消除尺度差异。local 真实高分 chunks 归一化后占优，避免 global 虚高。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.retrieval import global_search, local_search

if TYPE_CHECKING:
    from neo4j import Driver

# auto 择优时取 top-K 分数均值（K=5，与 Recall@5 对齐）
_PICK_TOP_K = 5


def _topk_norm_mean(result: dict[str, Any], k: int = _PICK_TOP_K) -> float:
    """归一化 top-K 分数均值（质量代理，消除 local/global 尺度差异）。

    各路 score 尺度不同（local RRF 分 ~0.016，global cosine 分 ~0.5），
    先 min-max 归一化到 [0,1] 再取 top-K 均值，使两路可比。
    无 chunks 时返回 0。
    """
    chunks = result.get("text_chunks", [])
    if not chunks:
        return 0.0
    scores = [float(c.get("score") or 0.0) for c in chunks]
    lo, hi = min(scores), max(scores)
    # 归一化（全部相同分时统一记 1.0，避免除零）
    if hi == lo:
        norm = [1.0] * len(scores)
    else:
        norm = [(s - lo) / (hi - lo) for s in scores]
    # 取 top-K 均值（已按召回顺序，前 K 个是各路自认最相关的）
    topk = sorted(norm, reverse=True)[:k]
    return sum(topk) / len(topk) if topk else 0.0


def pick_retrieval(
    driver: "Driver",
    query: str,
    department: str | None,
    mode: str,
) -> dict[str, Any]:
    """检索模式分派。

    Args:
        driver: Neo4j 驱动
        query: 查询文本
        department: 科室过滤（None = 不限）
        mode: "local" / "global" / "auto"
              auto = 同时跑 local 和 global，按归一化 top-K 分数均值择优

    Returns:
        RetrievalResult（dict）
    """
    if mode == "local":
        return local_search(driver, query, department=department)
    if mode == "global":
        return global_search(driver, query, department=department)
    loc = local_search(driver, query, department=department)
    glo = global_search(driver, query, department=department)
    return glo if _topk_norm_mean(glo) > _topk_norm_mean(loc) else loc
