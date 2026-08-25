"""Dialogue 召回统一入口测试（Phase 5 可选 BM25 钩子）。

验证 RRF 融合 + mode 分派（vector/bm25/hybrid）。
"""

from __future__ import annotations

from unittest.mock import patch


def test_rrf_fuse_merges_ranks() -> None:
    from src.retrieval.dialogue_retriever import _rrf_fuse

    # d1 在两路都靠前 → 融合后分数最高
    list_a = [
        {"id": "d1", "dialogue_id": "d1", "score": 0.9},
        {"id": "d2", "dialogue_id": "d2", "score": 0.8},
    ]
    list_b = [
        {"id": "d3", "dialogue_id": "d3", "score": 5.0},
        {"id": "d1", "dialogue_id": "d1", "score": 4.0},
    ]
    fused = _rrf_fuse(list_a, list_b, k=60, top_k=3)
    ids = [f["dialogue_id"] for f in fused]

    assert ids[0] == "d1"  # 两路都有，排第一
    # d3 在 b 路排第1，d2 在 a 路排第2 → d3 分数高于 d2
    assert ids.index("d3") < ids.index("d2")
    assert all(o["source"] == "hybrid" for o in fused)


def test_retrieve_dialogues_vector_mode() -> None:
    from src.retrieval import dialogue_retriever

    vec_hits = [{"id": "d1", "department": "内科", "score": 0.9}]
    with patch.object(dialogue_retriever, "vector_search", return_value=vec_hits):
        out = dialogue_retriever.retrieve_dialogues("q", top_k=5, mode="vector")

    assert len(out) == 1
    assert out[0]["dialogue_id"] == "d1"
    assert out[0]["source"] == "vector"


def test_retrieve_dialogues_hybrid_mode() -> None:
    from src.retrieval import dialogue_retriever

    vec_hits = [{"id": "d1", "score": 0.9}, {"id": "d2", "score": 0.8}]
    bm_hits = [{"id": "d2", "score": 3.0}, {"id": "d3", "score": 2.0}]
    with patch.object(dialogue_retriever, "vector_search", return_value=vec_hits), \
         patch.object(dialogue_retriever, "_bm25_retrieve", return_value=bm_hits):
        out = dialogue_retriever.retrieve_dialogues("q", top_k=5, mode="hybrid")

    ids = {o["dialogue_id"] for o in out}
    assert ids == {"d1", "d2", "d3"}
    assert out[0]["dialogue_id"] == "d2"  # 两路都有，排第一
    assert all(o["source"] == "hybrid" for o in out)


def test_retrieve_dialogues_invalid_mode() -> None:
    from src.retrieval import dialogue_retriever

    try:
        dialogue_retriever.retrieve_dialogues("q", mode="unknown")
        assert False, "应抛 ValueError"
    except ValueError:
        pass
