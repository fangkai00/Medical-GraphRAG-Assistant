"""Phase 2 抽取模块单元测试（不依赖 LLM 调用）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.extraction.json_utils import extract_json  # noqa: E402
from src.extraction.normalizer import (  # noqa: E402
    normalize_entities,
    normalize_entity_name,
)
from src.extraction.schema import Entity, EntityType, Relation, RelationType  # noqa: E402


def test_entity_type_enum():
    assert EntityType.DISEASE.value == "Disease"
    assert EntityType.OTHER.value == "Other"


def test_relation_type_enum():
    assert RelationType.TREATED_BY.value == "TREATED_BY"


def test_entity_validation():
    e = Entity(name="高血压", type="Disease", description="血压升高")
    assert e.type == EntityType.DISEASE
    # 非法类型应抛错
    import pytest

    with pytest.raises(Exception):
        Entity(name="x", type="NotAType")


def test_relation_validation():
    r = Relation(
        head="高血压", head_type="Disease", relation="TREATED_BY",
        tail="降压药", tail_type="Drug",
    )
    assert r.relation == RelationType.TREATED_BY


def test_normalize_entity_name_synonym():
    assert normalize_entity_name("高血压病") == "高血压"
    assert normalize_entity_name("头疼") == "头痛"
    # 无映射的原样返回
    assert normalize_entity_name("糖尿病") == "糖尿病"


def test_normalize_entities_updates_relations():
    entities = [
        Entity(name="高血压病", type="Disease"),
        Entity(name="党参", type="Drug"),
    ]
    normalized, applied = normalize_entities(entities)
    assert applied == {"高血压病": "高血压"}
    assert normalized[0].name == "高血压"
    assert normalized[1].name == "党参"


def test_extract_json_code_block():
    text = '```json\n{"entities": [], "relations": []}\n```'
    assert extract_json(text) == {"entities": [], "relations": []}


def test_extract_json_bare():
    text = '一些文字 {"entities": [{"name": "高血压", "type": "Disease"}]} 尾部'
    data = extract_json(text)
    assert data is not None
    assert data["entities"][0]["name"] == "高血压"


def test_extract_json_invalid():
    assert extract_json("不是JSON") is None
    assert extract_json("") is None
