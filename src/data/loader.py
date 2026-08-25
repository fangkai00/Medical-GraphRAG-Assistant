"""
Phase 1 数据加载与清洗。

职责：
1. 读取 6 个科室原始 CSV（GBK，字段 department,title,ask,answer）
2. 字段统一映射、去重、清洗
3. 生成统一记录（含 id / source_file / cleaned_ask / cleaned_answer / full_text）
4. 输出 data/processed/medical_dialogues.jsonl
5. 输出数据统计报告

说明：CSV 的 department 列存的是亚科室（如"心血管科"），大科室归属由所在目录决定，
二者均保留（department=大科室, sub_department=原始亚科室）。
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from pydantic import BaseModel, Field

from src.config import config

# 中文常见标点 + 字母数字 + 常用符号，视为"正常字符"
_NORMAL_RE = re.compile(
    r"[\u4e00-\u9fff"   # CJK 统一汉字
    r"\u3000-\u303f"    # CJK 标点
    r"\uff00-\uffef"    # 全角符号
    r"a-zA-Z0-9"
    r"\s，。！？、；：""''（）%.,!?;:\"'()<>+*/=-]"
)
# 控制字符（保留换行/制表符）
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# 连续空白（含全角空格、换行、制表符）合并为单个空格
_WS_RE = re.compile(r"[\s\u3000]+")


def clean_text(text: str) -> str:
    """基础文本清洗：去控制字符、合并空白、去首尾空白。"""
    if not isinstance(text, str):
        return ""
    text = _CONTROL_RE.sub("", text)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def garbage_ratio(text: str) -> float:
    """估算乱码/异常字符占比：非正常字符的比例 + 替换符占比。"""
    if not text:
        return 1.0
    total = len(text)
    bad = 0
    for ch in text:
        if ch == "\ufffd":
            bad += 1
        elif unicodedata.category(ch).startswith("C"):  # 控制类
            bad += 1
        elif not _NORMAL_RE.match(ch):
            bad += 1
    return bad / total


class DialogueRecord(BaseModel):
    """单条医疗对话记录（清洗后）。"""

    id: str = Field(description="唯一标识，格式：科室代码_6位序号")
    department: str = Field(description="大科室（来自目录映射）")
    sub_department: str = Field(default="", description="原始亚科室（CSV department 列）")
    title: str = ""
    ask: str = ""
    answer: str = ""
    cleaned_ask: str = ""
    cleaned_answer: str = ""
    full_text: str = Field(default="", description="cleaned_ask + cleaned_answer 拼接")
    source_file: str = ""

    def to_jsonl_dict(self) -> dict:
        return self.model_dump()


@dataclass
class CleanStats:
    """清洗统计。"""

    raw_total: int = 0
    valid: int = 0
    dropped_empty: int = 0
    dropped_short: int = 0
    dropped_garbage: int = 0
    dropped_duplicate: int = 0
    per_department: dict = None

    def __post_init__(self):
        if self.per_department is None:
            self.per_department = {}


def _load_one_csv(path: Path) -> pd.DataFrame:
    """读取单个科室 CSV（GBK，解码错误替换为 U+FFFD）。"""
    return pd.read_csv(
        path,
        encoding=config.CSV_ENCODING,
        encoding_errors="replace",
        dtype=str,
        keep_default_na=False,
    )


def load_all_raw() -> dict[str, pd.DataFrame]:
    """读取全部科室原始 CSV，返回 {科室中文名: DataFrame}。"""
    out: dict[str, pd.DataFrame] = {}
    for dept, folder in config.DEPARTMENTS.items():
        d = config.RAW_DATA_DIR / folder
        if not d.exists():
            continue
        csvs = sorted(d.glob("*.csv"))
        if not csvs:
            continue
        # 合并同目录下所有 CSV（当前每科室一个文件，保留通用性）
        frames = [_load_one_csv(c) for c in csvs]
        out[dept] = pd.concat(frames, ignore_index=True)
    return out


def build_records(
    raw_map: dict[str, pd.DataFrame],
    stats: CleanStats | None = None,
) -> list[DialogueRecord]:
    """清洗并构建记录列表。

    流程：字段映射 -> 清洗 -> 乱码/空值/过短过滤 -> 全局去重 -> 生成 id/full_text。
    """
    if stats is None:
        stats = CleanStats()

    seen: set[str] = set()
    records: list[DialogueRecord] = []
    counters: dict[str, int] = {}  # 各科室序号计数

    for dept, df in raw_map.items():
        counters.setdefault(dept, 0)
        stats.raw_total += len(df)
        for _, row in df.iterrows():
            sub_dept = str(row.get("department", "")).strip()
            title = str(row.get("title", "")).strip()
            ask = str(row.get("ask", "")).strip()
            answer = str(row.get("answer", "")).strip()

            # 清洗
            c_ask = clean_text(ask)
            c_answer = clean_text(answer)
            c_title = clean_text(title)
            c_sub = clean_text(sub_dept)

            # 空值过滤
            if not c_ask or not c_answer:
                stats.dropped_empty += 1
                continue
            # 过短过滤
            if len(c_ask) < config.MIN_ASK_LEN or len(c_answer) < config.MIN_ANSWER_LEN:
                stats.dropped_short += 1
                continue
            # 乱码过滤
            if (
                garbage_ratio(c_ask) > config.GARBAGE_RATIO_THRESHOLD
                or garbage_ratio(c_answer) > config.GARBAGE_RATIO_THRESHOLD
            ):
                stats.dropped_garbage += 1
                continue
            # 全局去重（基于 ask+answer 文本）
            dedup_key = c_ask + "||" + c_answer
            if dedup_key in seen:
                stats.dropped_duplicate += 1
                continue
            seen.add(dedup_key)

            counters[dept] += 1
            code = config.DEPT_CODES[dept]
            rid = f"{code}_{counters[dept]:06d}"
            full_text = f"{c_ask}\n{c_answer}"

            records.append(
                DialogueRecord(
                    id=rid,
                    department=dept,
                    sub_department=c_sub,
                    title=c_title,
                    ask=ask,
                    answer=answer,
                    cleaned_ask=c_ask,
                    cleaned_answer=c_answer,
                    full_text=full_text,
                    source_file=config.DEPARTMENTS[dept],
                )
            )
            stats.valid += 1
            stats.per_department[dept] = stats.per_department.get(dept, 0) + 1

    return records


def save_jsonl(records: Iterable[DialogueRecord], path: Path | None = None) -> Path:
    """写出 jsonl（每行一条记录）。"""
    path = path or config.PROCESSED_DIR / "medical_dialogues.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_jsonl_dict(), ensure_ascii=False) + "\n")
    return path


def stats_report(records: list[DialogueRecord], stats: CleanStats) -> str:
    """生成文本统计报告。"""
    import numpy as np

    lines = ["=" * 50, "数据清洗统计报告", "=" * 50]
    lines.append(f"原始总条数       : {stats.raw_total}")
    lines.append(f"有效条数         : {stats.valid}")
    lines.append(f"丢弃-空值        : {stats.dropped_empty}")
    lines.append(f"丢弃-过短        : {stats.dropped_short}")
    lines.append(f"丢弃-乱码        : {stats.dropped_garbage}")
    lines.append(f"丢弃-重复        : {stats.dropped_duplicate}")
    lines.append("-" * 50)
    lines.append("各科室有效分布:")
    for dept in config.DEPARTMENTS:
        cnt = stats.per_department.get(dept, 0)
        lines.append(f"  {dept:<6}: {cnt}")
    lines.append("-" * 50)
    if records:
        ask_lens = [len(r.cleaned_ask) for r in records]
        ans_lens = [len(r.cleaned_answer) for r in records]
        lines.append(
            f"ask 平均长度   : {int(np.mean(ask_lens))} (最短 {min(ask_lens)} / 最长 {max(ask_lens)})"
        )
        lines.append(
            f"answer 平均长度: {int(np.mean(ans_lens))} (最短 {min(ans_lens)} / 最长 {max(ans_lens)})"
        )
    lines.append("=" * 50)
    return "\n".join(lines)


def run_etl() -> tuple[list[DialogueRecord], CleanStats, Path]:
    """一键执行 Phase 1 全流程，返回 (记录, 统计, 输出路径)。"""
    config.ensure_dirs()
    raw_map = load_all_raw()
    stats = CleanStats()
    records = build_records(raw_map, stats)
    out = save_jsonl(records)
    return records, stats, out
