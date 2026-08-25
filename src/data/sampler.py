"""
采样抽取模块：从全量清洗数据中分层抽样，供 Phase 2 LLM 抽取使用。

策略：
1. 分层按比例：各科室按有效条数占比分配目标配额
2. 最低保障：每科室至少 SAMPLE_MIN_PER_DEPT 条，保证小科室代表性
3. 质量优先：配额内优先选 ask/answer 长度落在优质区间的样本
4. 可复现：固定随机种子
5. 不足处理：若某科室实际条数 < 配额，取全部，差额按比例补给他科室
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from src.config import config
from src.data.loader import DialogueRecord


@dataclass
class SampleStats:
    """采样统计。"""

    source_total: int = 0
    sampled_total: int = 0
    per_department_source: dict = field(default_factory=dict)
    per_department_sampled: dict = field(default_factory=dict)
    per_department_quota: dict = field(default_factory=dict)
    quality_pool_size: dict = field(default_factory=dict)  # 各科室优质样本池大小


def _load_records(path: Path | None = None) -> list[DialogueRecord]:
    """读取清洗后的 jsonl。"""
    path = path or config.PROCESSED_DIR / "medical_dialogues.jsonl"
    records: list[DialogueRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(DialogueRecord(**json.loads(line)))
    return records


def _is_quality(rec: DialogueRecord) -> bool:
    """判断是否为优质样本（长度落在优质区间）。"""
    a_lo, a_hi = config.SAMPLE_QUALITY_ASK_RANGE
    ans_lo, ans_hi = config.SAMPLE_QUALITY_ANSWER_RANGE
    return a_lo <= len(rec.cleaned_ask) <= a_hi and ans_lo <= len(rec.cleaned_answer) <= ans_hi


def _compute_quotas(dept_counts: dict[str, int]) -> dict[str, int]:
    """按比例 + 最低保障计算各科室配额，总量不超过 SAMPLE_TARGET。"""
    total = sum(dept_counts.values())
    if total <= config.SAMPLE_TARGET:
        # 全量都不够目标，直接全取
        return dict(dept_counts)

    # 第一轮：按比例分配，但不少于最低保障
    raw_quota: dict[str, int] = {}
    for dept, cnt in dept_counts.items():
        prop = cnt / total
        q = max(config.SAMPLE_MIN_PER_DEPT, round(config.SAMPLE_TARGET * prop))
        # 不能超过该科室实际条数
        raw_quota[dept] = min(q, cnt)

    # 若最低保障导致总和超过目标，按比例缩减（但仍保留最低保障）
    over = sum(raw_quota.values()) - config.SAMPLE_TARGET
    if over > 0:
        # 只从"超过最低保障"的科室按比例扣减
        reducible = {d: q - config.SAMPLE_MIN_PER_DEPT for d, q in raw_quota.items() if q > config.SAMPLE_MIN_PER_DEPT}
        reducible_total = sum(reducible.values())
        if reducible_total > 0:
            for d, r in reducible.items():
                cut = min(r, round(over * r / reducible_total))
                raw_quota[d] -= cut

    return raw_quota


def _sample_one_dept(
    records: list[DialogueRecord],
    quota: int,
    rng: random.Random,
) -> tuple[list[DialogueRecord], int]:
    """对单科室样本进行采样：优先优质池，不足从剩余补足。返回 (采样结果, 优质池大小)。"""
    quality = [r for r in records if _is_quality(r)]
    rest = [r for r in records if not _is_quality(r)]

    if len(quality) >= quota:
        sampled = rng.sample(quality, quota)
    else:
        # 优质池全要，差额从 rest 补
        sampled = list(quality)
        need = quota - len(sampled)
        if need > 0 and rest:
            extra = rng.sample(rest, min(need, len(rest)))
            sampled.extend(extra)
    return sampled, len(quality)


def sample_records(
    records: list[DialogueRecord],
    stats: SampleStats | None = None,
) -> tuple[list[DialogueRecord], SampleStats]:
    """执行分层采样，返回 (采样结果, 统计)。"""
    if stats is None:
        stats = SampleStats()
    stats.source_total = len(records)

    # 按科室分组
    by_dept: dict[str, list[DialogueRecord]] = {}
    for r in records:
        by_dept.setdefault(r.department, []).append(r)
        stats.per_department_source[r.department] = stats.per_department_source.get(r.department, 0) + 1

    dept_counts = {d: len(v) for d, v in by_dept.items()}
    quotas = _compute_quotas(dept_counts)
    stats.per_department_quota = quotas

    rng = random.Random(config.SAMPLE_SEED)
    result: list[DialogueRecord] = []
    for dept, recs in by_dept.items():
        q = quotas[dept]
        sampled, qsize = _sample_one_dept(recs, q, rng)
        result.extend(sampled)
        stats.per_department_sampled[dept] = len(sampled)
        stats.quality_pool_size[dept] = qsize

    # 打乱整体顺序（固定种子），避免后续按科室聚集
    rng.shuffle(result)
    stats.sampled_total = len(result)
    return result, stats


def sample_per_dept(
    records: list[DialogueRecord],
    per_dept: int,
    stats: SampleStats | None = None,
) -> tuple[list[DialogueRecord], SampleStats]:
    """每科室固定数量采样（用于小批量验证）。

    策略与 sample_records 一致：优先优质池，不足从剩余补足，固定种子可复现。
    某科室实际条数不足 per_dept 时取全部。
    """
    if stats is None:
        stats = SampleStats()
    stats.source_total = len(records)

    by_dept: dict[str, list[DialogueRecord]] = {}
    for r in records:
        by_dept.setdefault(r.department, []).append(r)
        stats.per_department_source[r.department] = stats.per_department_source.get(r.department, 0) + 1

    rng = random.Random(config.SAMPLE_SEED)
    result: list[DialogueRecord] = []
    for dept, recs in by_dept.items():
        q = min(per_dept, len(recs))
        stats.per_department_quota[dept] = q
        sampled, qsize = _sample_one_dept(recs, q, rng)
        result.extend(sampled)
        stats.per_department_sampled[dept] = len(sampled)
        stats.quality_pool_size[dept] = qsize

    rng.shuffle(result)
    stats.sampled_total = len(result)
    return result, stats


def save_sampled_jsonl(records: Iterable[DialogueRecord], path: Path | None = None) -> Path:
    """写出采样后的 jsonl。"""
    path = path or config.PROCESSED_DIR / config.SAMPLE_OUTPUT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_jsonl_dict(), ensure_ascii=False) + "\n")
    return path


def sample_report(stats: SampleStats) -> str:
    """生成采样统计报告。"""
    lines = ["=" * 60, "采样统计报告", "=" * 60]
    lines.append(f"源数据总条数   : {stats.source_total}")
    lines.append(f"采样总条数     : {stats.sampled_total}")
    lines.append(f"目标采样数     : {config.SAMPLE_TARGET}")
    lines.append(f"随机种子       : {config.SAMPLE_SEED}")
    lines.append("-" * 60)
    lines.append(f"{'科室':<8}{'源数据':>10}{'配额':>10}{'优质池':>10}{'实际采样':>10}{'采样率':>10}")
    for dept in config.DEPARTMENTS:
        src = stats.per_department_source.get(dept, 0)
        quota = stats.per_department_quota.get(dept, 0)
        qpool = stats.quality_pool_size.get(dept, 0)
        samp = stats.per_department_sampled.get(dept, 0)
        rate = f"{samp / src * 100:.1f}%" if src else "0.0%"
        lines.append(f"{dept:<8}{src:>10}{quota:>10}{qpool:>10}{samp:>10}{rate:>10}")
    lines.append("=" * 60)
    return "\n".join(lines)


def run_sample() -> tuple[list[DialogueRecord], SampleStats, Path]:
    """一键执行采样全流程。"""
    config.ensure_dirs()
    records = _load_records()
    sampled, stats = sample_records(records)
    out = save_sampled_jsonl(sampled)
    return sampled, stats, out
