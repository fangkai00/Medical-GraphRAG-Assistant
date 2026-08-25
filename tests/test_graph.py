"""Phase 3 图谱构建测试。

测试白名单校验、read_jsonl，以及用 mock driver 测试入图逻辑。
不连接真实 Neo4j。
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.graph.schema import (
    VALID_ENTITY_TYPES,
    VALID_RELATION_TYPES,
    sanitize_entity_type,
    sanitize_relation_type,
)
from src.graph.loader import (
    build_graph,
    load_entities,
    load_relations,
    read_jsonl,
)


class TestSanitize:
    """白名单校验测试。"""

    def test_valid_entity_types(self) -> None:
        assert sanitize_entity_type("Disease") == "Disease"
        assert sanitize_entity_type("Symptom") == "Symptom"
        assert sanitize_entity_type("Other") == "Other"

    def test_invalid_entity_type(self) -> None:
        with pytest.raises(ValueError, match="非法实体类型"):
            sanitize_entity_type("PatientFeature")  # 已合并为 Population
        with pytest.raises(ValueError, match="非法实体类型"):
            sanitize_entity_type("DROP TABLE")  # 注入测试

    def test_valid_relation_types(self) -> None:
        assert sanitize_relation_type("CAUSES") == "CAUSES"
        assert sanitize_relation_type("HAS_SYMPTOM") == "HAS_SYMPTOM"

    def test_invalid_relation_type(self) -> None:
        with pytest.raises(ValueError, match="非法关系类型"):
            sanitize_relation_type("INJECT")  # 不在白名单
        with pytest.raises(ValueError, match="非法关系类型"):
            sanitize_relation_type("DROP TABLE")  # 注入测试

    def test_whitelist_completeness(self) -> None:
        """白名单覆盖 spec 定义的类型。"""
        assert "Disease" in VALID_ENTITY_TYPES
        assert "Treatment" in VALID_ENTITY_TYPES
        assert "Population" in VALID_ENTITY_TYPES
        assert "TREATED_BY" in VALID_RELATION_TYPES
        assert "BELONGS_TO" in VALID_RELATION_TYPES


class TestReadJsonl:
    """read_jsonl 测试。"""

    def test_read_jsonl(self, tmp_path: Path) -> None:
        p = tmp_path / "test.jsonl"
        p.write_text(
            json.dumps({"a": 1}, ensure_ascii=False)
            + "\n"
            + json.dumps({"a": 2}, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        items = read_jsonl(p)
        assert len(items) == 2
        assert items[0] == {"a": 1}

    def test_read_jsonl_skip_empty(self, tmp_path: Path) -> None:
        p = tmp_path / "test.jsonl"
        p.write_text('{"a":1}\n\n  \n{"a":2}\n', encoding="utf-8")
        items = read_jsonl(p)
        assert len(items) == 2


class TestLoadWithMock:
    """用 mock driver 测试入图逻辑（不连真实数据库）。"""

    def test_load_entities_calls_query(self) -> None:
        driver = MagicMock()
        entities = [
            {"name": "感冒", "type": "Disease", "description": ""},
            {"name": "发热", "type": "Symptom", "description": ""},
        ]
        count = load_entities(driver, entities)
        assert count == 2
        assert driver.execute_query.call_count == 1
        # 验证传参含 rows
        _, kwargs = driver.execute_query.call_args
        assert "rows" in kwargs
        assert len(kwargs["rows"]) == 2

    def test_load_entities_rejects_invalid_type(self) -> None:
        driver = MagicMock()
        entities = [{"name": "x", "type": "BAD_TYPE", "description": ""}]
        with pytest.raises(ValueError):
            load_entities(driver, entities)

    def test_load_relations_groups_by_type(self) -> None:
        driver = MagicMock()
        relations = [
            {"head": "感冒", "head_type": "Disease", "relation": "HAS_SYMPTOM", "tail": "发热", "tail_type": "Symptom", "dialogue_id": "D1"},
            {"head": "感冒", "head_type": "Disease", "relation": "TREATED_BY", "tail": "布洛芬", "tail_type": "Drug", "dialogue_id": "D1"},
            {"head": "发热", "head_type": "Symptom", "relation": "HAS_SYMPTOM", "tail": "头痛", "tail_type": "Symptom", "dialogue_id": "D2"},
        ]
        count = load_relations(driver, relations)
        assert count == 3
        # 两种关系类型 → 两次 execute_query
        assert driver.execute_query.call_count == 2

    def test_load_relations_rejects_invalid(self) -> None:
        driver = MagicMock()
        relations = [
            {"head": "a", "head_type": "Disease", "relation": "INJECT", "tail": "b", "tail_type": "Drug", "dialogue_id": "D1"}
        ]
        with pytest.raises(ValueError):
            load_relations(driver, relations)

    def test_build_graph_order(self) -> None:
        """验证 build_graph 按正确顺序调用（先节点后关系）。"""
        driver = MagicMock()
        entities = [{"name": "感冒", "type": "Disease", "description": "", "dialogue_id": "D1"}]
        relations = [{"head": "感冒", "head_type": "Disease", "relation": "HAS_SYMPTOM", "tail": "发热", "tail_type": "Symptom", "dialogue_id": "D1"}]
        dialogues = [{"id": "D1", "department": "儿科", "sub_department": "内科", "title": "t", "ask": "q", "answer": "a", "full_text": "q\na"}]
        stats = build_graph(driver, entities, relations, dialogues)
        # 约束(4) + 对话(1) + 实体(1) + mentions(1) + 关系(1) = 8 次调用
        assert driver.execute_query.call_count == 8
        assert stats["entities"] == 1
        assert stats["dialogues"] == 1
        assert stats["mentions"] == 1
        assert stats["relations"] == 1
