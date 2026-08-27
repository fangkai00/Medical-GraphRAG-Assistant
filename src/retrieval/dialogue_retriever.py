"""Dialogue 召回统一入口（Phase 5 可选 BM25 钩子）。

按 config.LOCAL_DIALOGUE_MODE 分派：
- "vector"：ChromaDB 向量检索（默认，保持原行为，零破坏）
- "bm25"：BM25 稀疏检索（精确术语锚定）
- "hybrid"：向量 + BM25 + RRF 融合（兼顾语义与术语）

由 local_search 调用，外部也可独立使用做召回对比。
"""

from __future__ import annotations

from typing import Any

from src.config import config
from src.indexing.chroma_store import vector_search


def _vector_retrieve(query: str, top_k: int) -> list[dict[str, Any]]:
    """向量召回（ChromaDB dialogue collection）。"""
    items = vector_search(query, top_k=top_k, node_label="Dialogue")
    for it in items:
        # 统一带 dialogue_id，下游合并去重用
        it.setdefault("dialogue_id", it.get("id"))
        it.setdefault("source", "vector")
    return items


def _bm25_retrieve(query: str, top_k: int) -> list[dict[str, Any]]:
    """BM25 召回（rank_bm25 + jieba）。"""
    from src.retrieval.sparse_retriever import get_bm25_retriever

    return get_bm25_retriever().search(query, top_k=top_k)


def _rrf_fuse(
    *rank_lists: list[dict[str, Any]], k: int, top_k: int
) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion：score(d) = Σ 1/(k + rank_i(d))。

    将多路召回结果按排名融合到统一分数，k 由 config.RRF_K 控制（默认 60）。
    """
    scores: dict[str, float] = {}
    meta: dict[str, dict[str, Any]] = {}
    for ranks in rank_lists:
        for rank, item in enumerate(ranks):
            did = item.get("dialogue_id") or item.get("id")
            if did is None:
                continue
            scores[did] = scores.get(did, 0.0) + 1.0 / (k + rank)
            if did not in meta:
                m = dict(item)
                m["dialogue_id"] = did
                meta[did] = m
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    out: list[dict[str, Any]] = []
    for did, score in ordered[:top_k]:
        item = dict(meta[did])
        item["score"] = score
        item["source"] = "hybrid"
        out.append(item)
    return out


def retrieve_dialogues(
    query: str,
    top_k: int | None = None,
    mode: str | None = None,
    rrf_k: int | None = None,
) -> list[dict[str, Any]]:
    """Dialogue 召回统一入口。

    Args:
        query: 用户查询
        top_k: 召回数，默认 config.TOP_K_VECTOR
        mode: "vector" / "bm25" / "hybrid"，默认 config.LOCAL_DIALOGUE_MODE
        rrf_k: RRF 平滑常数（仅 hybrid 生效）。默认 None 走 config.RRF_K；
            传整数则覆盖，用于参数扫描找最优 k

    Returns:
        list of dict，每项含 id / dialogue_id / full_text / department / score / source
    """
    if top_k is None:
        top_k = config.TOP_K_VECTOR
    if mode is None:
        mode = config.LOCAL_DIALOGUE_MODE
    if rrf_k is None:
        rrf_k = config.RRF_K

    if mode == "vector":
        return _vector_retrieve(query, top_k)
    if mode == "bm25":
        return _bm25_retrieve(query, top_k)
    if mode == "hybrid":
        vec = _vector_retrieve(query, top_k)
        bm = _bm25_retrieve(query, top_k)
        return _rrf_fuse(vec, bm, k=rrf_k, top_k=top_k)
    raise ValueError(f"未知 LOCAL_DIALOGUE_MODE: {mode}（应为 vector/bm25/hybrid）")
