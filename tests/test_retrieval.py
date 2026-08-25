"""Phase 5 检索编排测试（Local / Global Search）。

用 mock 验证编排逻辑与统一返回结构，不依赖真实 Neo4j / Chroma / LLM。
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


class FakeResult:
    """模拟 Neo4j execute_query 返回，records 为 list[dict]。"""

    def __init__(self, records: list[dict]) -> None:
        self.records = records


def _make_driver(responses: list[list[dict]]) -> MagicMock:
    """按调用顺序返回 FakeResult 的 mock driver。"""
    driver = MagicMock()
    driver.execute_query.side_effect = [FakeResult(r) for r in responses]
    return driver


# ============ Local Search ============

def test_local_search_structure() -> None:
    from src.retrieval import local_search

    entity_hits = [
        {"name": "糖尿病", "type": "Disease", "description": "血糖高", "score": 0.9}
    ]
    dialogue_hits = [
        {
            "id": "d1", "department": "内科", "sub_department": "", "title": "t1",
            "ask": "q1", "answer": "a1", "full_text": "q1 a1", "score": 0.8,
        }
    ]
    # 1) 子图扩展返回 1 条关系；2) 关联 dialogue 返回 d1
    subgraph_rels = [
        {
            "head": "糖尿病", "head_type": "Disease", "relation": "TREATED_BY",
            "tail": "胰岛素", "tail_type": "Drug",
        }
    ]
    linked_dialogues = [
        {
            "id": "d1", "department": "内科", "sub_department": "", "title": "t1",
            "ask": "q1", "answer": "a1", "full_text": "q1 a1",
        }
    ]
    driver = _make_driver([subgraph_rels, linked_dialogues])

    with patch(
        "src.retrieval.local_search.vector_search", return_value=entity_hits
    ), patch(
        "src.retrieval.local_search.retrieve_dialogues", return_value=dialogue_hits,
    ):
        result = local_search(driver, "糖尿病怎么治")

    assert result["mode"] == "local"
    assert result["query"] == "糖尿病怎么治"
    assert result["department"] is None
    # seed + 邻居（胰岛素）共 2 实体
    assert any(e["name"] == "糖尿病" for e in result["entities"])
    assert any(e["name"] == "胰岛素" for e in result["entities"])
    assert len(result["relationships"]) == 1
    assert result["relationships"][0]["relation"] == "TREATED_BY"
    # d1 同时被 graph + vector 召回 → source=both
    assert any(
        c["dialogue_id"] == "d1" and c["source"] == "both"
        for c in result["text_chunks"]
    )
    assert "d1" in result["source_dialogue_ids"]
    assert result["communities"] == []


def test_local_search_department_filter() -> None:
    from src.retrieval import local_search

    # 无 seed 实体 → 不调用 driver（_expand / fetch 都短路）
    driver = MagicMock()
    driver.execute_query.side_effect = [FakeResult([]), FakeResult([])]
    dialogue_hits = [
        {"id": "d1", "department": "内科", "sub_department": "", "title": "t",
         "ask": "q", "answer": "a", "full_text": "qa", "score": 0.7},
        {"id": "d2", "department": "外科", "sub_department": "", "title": "t",
         "ask": "q", "answer": "a", "full_text": "qa", "score": 0.6},
    ]
    with patch(
        "src.retrieval.local_search.vector_search", return_value=[]
    ), patch(
        "src.retrieval.local_search.retrieve_dialogues", return_value=dialogue_hits,
    ):
        result = local_search(driver, "x", department="外科")

    assert len(result["text_chunks"]) == 1
    assert result["text_chunks"][0]["department"] == "外科"


# ============ Global Search ============

def test_global_search_empty_communities() -> None:
    from src.retrieval import global_search

    driver = MagicMock()
    with patch("src.retrieval.global_search.community_search", return_value=[]):
        result = global_search(driver, "宏观问题")

    assert result["mode"] == "global"
    assert result["communities"] == []
    assert result["text_chunks"] == []
    assert result["source_dialogue_ids"] == []


def test_global_search_structure() -> None:
    from src.retrieval import global_search

    communities = [
        {
            "community_id": "0", "summary": "糖尿病相关", "entities": ["糖尿病"],
            "size": 3, "score": 0.9,
        }
    ]
    # 每社区两次 execute_query：实体 + 关联 dialogue
    ent_rows = [{"name": "糖尿病", "type": "Disease", "description": "血糖高"}]
    dial_rows = [
        {
            "id": "d1", "department": "内科", "sub_department": "", "title": "t",
            "ask": "q", "answer": "a", "full_text": "qa",
        }
    ]
    driver = _make_driver([ent_rows, dial_rows])

    with patch(
        "src.retrieval.global_search.community_search", return_value=communities
    ):
        result = global_search(driver, "糖尿病主题")

    assert result["mode"] == "global"
    assert len(result["communities"]) == 1
    assert result["communities"][0]["community_id"] == 0
    assert result["communities"][0]["summary"] == "糖尿病相关"
    assert any(e["name"] == "糖尿病" for e in result["entities"])
    assert any(c["dialogue_id"] == "d1" for c in result["text_chunks"])
    assert "d1" in result["source_dialogue_ids"]
    assert result["relationships"] == []
