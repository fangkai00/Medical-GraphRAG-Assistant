"""Phase 1 数据清洗单元测试。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

from src.data import loader  # noqa: E402


def test_clean_text_normal():
    assert loader.clean_text("  高血压\r\n怎么 治疗\u3000？  ") == "高血压 怎么 治疗 ？"


def test_clean_text_strips_control():
    assert loader.clean_text("a\x00b\x07c") == "abc"
    assert loader.clean_text(None) == ""


def test_garbage_ratio_clean_text():
    assert loader.garbage_ratio("高血压患者能吃党参吗") == 0.0
    assert loader.garbage_ratio("����") == 1.0


def test_build_records_filters_and_dedup():
    """用伪造 DataFrame 验证过滤与去重逻辑。"""
    import pandas as pd

    fake_map = {
        "内科": pd.DataFrame(
            [
                {"department": "心血管科", "title": "t1", "ask": "高血压怎么办", "answer": "请按时服药并控制饮食"},
                {"department": "心血管科", "title": "t2", "ask": "短", "answer": "过长足够长的回答内容"},  # ask 过短
                {"department": "心血管科", "title": "t3", "ask": "", "answer": "空问题"},  # 空 ask
                {"department": "心血管科", "title": "t4", "ask": "高血压怎么办", "answer": "请按时服药并控制饮食"},  # 重复
                {"department": "心血管科", "title": "t5", "ask": "糖尿病症状", "answer": "多饮多尿"},  # answer 过短(<10)
            ]
        )
    }
    stats = loader.CleanStats()
    recs = loader.build_records(fake_map, stats)
    # 仅第一条应保留
    assert len(recs) == 1
    assert recs[0].id.startswith("IM_")
    assert recs[0].department == "内科"
    assert recs[0].sub_department == "心血管科"
    assert recs[0].full_text == "高血压怎么办\n请按时服药并控制饮食"
    # 统计计数
    assert stats.dropped_short == 2  # t2 ask 过短, t5 answer 过短
    assert stats.dropped_empty == 1  # t3
    assert stats.dropped_duplicate == 1  # t4


def test_save_jsonl_roundtrip(tmp_path):
    rec = loader.DialogueRecord(
        id="IM_000001",
        department="内科",
        sub_department="心血管科",
        title="t",
        ask="a",
        answer="b",
        cleaned_ask="a",
        cleaned_answer="b",
        full_text="a\nb",
        source_file="IM_内科",
    )
    out = loader.save_jsonl([rec], tmp_path / "test.jsonl")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["id"] == "IM_000001"
    assert data["department"] == "内科"
