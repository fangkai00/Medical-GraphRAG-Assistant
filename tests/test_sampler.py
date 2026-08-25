"""采样模块单元测试。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config  # noqa: E402
from src.data import sampler  # noqa: E402
from src.data.loader import DialogueRecord  # noqa: E402


def _make_rec(dept: str, idx: int, ask_len: int = 50, ans_len: int = 100) -> DialogueRecord:
    return DialogueRecord(
        id=f"{dept}_{idx}",
        department=dept,
        ask="a" * ask_len,
        answer="b" * ans_len,
        cleaned_ask="a" * ask_len,
        cleaned_answer="b" * ans_len,
        full_text="a\nb",
    )


def test_compute_quotas_proportional(monkeypatch):
    """按比例分配，总和不超过目标。"""
    monkeypatch.setattr(config, "SAMPLE_TARGET", 1000)
    monkeypatch.setattr(config, "SAMPLE_MIN_PER_DEPT", 50)
    counts = {"内科": 10000, "外科": 5000, "肿瘤科": 1000}
    quotas = sampler._compute_quotas(counts)
    assert sum(quotas.values()) <= config.SAMPLE_TARGET + len(counts)  # 允许取整误差
    # 大科室配额多于小科室
    assert quotas["内科"] > quotas["肿瘤科"]
    # 最低保障
    assert all(q >= config.SAMPLE_MIN_PER_DEPT for q in quotas.values())


def test_compute_quotas_when_total_below_target():
    """全量不足目标时全取。"""
    counts = {"内科": 100}
    quotas = sampler._compute_quotas(counts)
    assert quotas["内科"] == 100


def test_sample_respects_quota_and_seed(monkeypatch):
    """采样数等于配额，且种子可复现。"""
    monkeypatch.setattr(config, "SAMPLE_TARGET", 60)
    monkeypatch.setattr(config, "SAMPLE_MIN_PER_DEPT", 10)
    monkeypatch.setattr(config, "SAMPLE_SEED", 42)

    recs = [_make_rec("内科", i) for i in range(100)] + [_make_rec("外科", i) for i in range(100)]
    s1, stats1 = sampler.sample_records(list(recs))
    s2, stats2 = sampler.sample_records(list(recs))
    # 种子相同 → 结果一致
    assert [r.id for r in s1] == [r.id for r in s2]
    # 总数不超过目标
    assert len(s1) <= config.SAMPLE_TARGET + 5
    # 各科室满足最低保障
    assert stats1.per_department_sampled["内科"] >= config.SAMPLE_MIN_PER_DEPT
    assert stats1.per_department_sampled["外科"] >= config.SAMPLE_MIN_PER_DEPT


def test_quality_preferred(monkeypatch):
    """配额内优先选优质样本。"""
    monkeypatch.setattr(config, "SAMPLE_TARGET", 5)
    monkeypatch.setattr(config, "SAMPLE_MIN_PER_DEPT", 5)
    monkeypatch.setattr(config, "SAMPLE_QUALITY_ASK_RANGE", (40, 60))
    monkeypatch.setattr(config, "SAMPLE_QUALITY_ANSWER_RANGE", (90, 110))

    # 5 条优质 + 5 条非优质（ask 过短）
    recs = (
        [_make_rec("内科", i, 50, 100) for i in range(5)]      # 优质
        + [_make_rec("内科", i, 2, 100) for i in range(5, 10)]  # 非优质
    )
    sampled, stats = sampler.sample_records(recs)
    # 优质池 5 条，配额 5，全部来自优质池
    assert stats.quality_pool_size["内科"] == 5
    sampled_ids = {r.id for r in sampled}
    assert sampled_ids == {f"内科_{i}" for i in range(5)}


def test_sample_per_dept_fixed_count(monkeypatch):
    """每科室固定数量采样。"""
    monkeypatch.setattr(config, "SAMPLE_SEED", 42)
    recs = [_make_rec("内科", i) for i in range(100)] + [_make_rec("外科", i) for i in range(100)]
    sampled, stats = sampler.sample_per_dept(recs, per_dept=50)
    assert stats.per_department_sampled["内科"] == 50
    assert stats.per_department_sampled["外科"] == 50
    assert len(sampled) == 100
    # 种子可复现
    sampled2, _ = sampler.sample_per_dept(list(recs), per_dept=50)
    assert [r.id for r in sampled] == [r.id for r in sampled2]


def test_sample_per_dept_when_insufficient(monkeypatch):
    """某科室条数不足 per_dept 时取全部。"""
    monkeypatch.setattr(config, "SAMPLE_SEED", 42)
    recs = [_make_rec("内科", i) for i in range(100)] + [_make_rec("外科", i) for i in range(10)]
    sampled, stats = sampler.sample_per_dept(recs, per_dept=50)
    assert stats.per_department_sampled["内科"] == 50
    assert stats.per_department_sampled["外科"] == 10  # 只有 10 条，全取
    assert len(sampled) == 60
