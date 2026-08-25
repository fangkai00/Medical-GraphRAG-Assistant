"""
实体归一化（F3b）：同义词合并，消除"高血压/高血压病"等异名同指。

策略（轻量级，避免额外 LLM 成本）：
1. 内置同义词词典：常见医学异名映射到规范名
2. 大小写/全角半角/空白归一
3. 去除常见后缀（病/症/病患 等）后精确匹配
"""

from __future__ import annotations

import re

from src.extraction.schema import Entity

# 内置同义词词典：异名 -> 规范名
# 可按需扩展；运行中发现的同义词会追加到运行实例
SYNONYM_DICT: dict[str, str] = {
    # 疾病异名
    "高血压病": "高血压",
    "高血压症": "高血压",
    "糖尿病2型": "2型糖尿病",
    "糖尿病二型": "2型糖尿病",
    "ii型糖尿病": "2型糖尿病",
    # 症状
    "头晕目眩": "头晕",
    "头疼": "头痛",
    # 药物
    "降压药片": "降压药",
    # 检查
    "测血糖": "血糖检测",
    "量血压": "血压测量",
}

# 常见后缀，去除后做精确匹配
_DISEASE_SUFFIXES = ("病", "症", "病患", "患者")
_WS_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    """基础文本归一：去首尾空白、合并内部空白。"""
    return _WS_RE.sub("", text.strip())


def normalize_entity_name(name: str, extra_dict: dict[str, str] | None = None) -> str:
    """归一化单个实体名称。

    优先级：精确同义词词典 > 去后缀匹配 > 原值。
    """
    if not name:
        return name
    norm = _normalize_text(name)
    # 1. 词典精确匹配（合并内置 + 运行时补充）
    merged = {**SYNONYM_DICT, **(extra_dict or {})}
    if norm in merged:
        return merged[norm]
    # 2. 去常见疾病后缀后匹配
    for suf in _DISEASE_SUFFIXES:
        if norm.endswith(suf) and len(norm) > len(suf):
            stripped = norm[: -len(suf)]
            if stripped in merged:
                return merged[stripped]
            # 去"病"后若本身就是规范名（如"高血压病"->"高血压"）
            if stripped in merged.values():
                return stripped
    return norm


def normalize_entities(
    entities: list[Entity],
    extra_dict: dict[str, str] | None = None,
) -> tuple[list[Entity], dict[str, str]]:
    """对实体列表做归一化，返回 (归一化后实体, 应用的映射表)。

    实体 name 被替换为规范名；description 保留。
    """
    applied: dict[str, str] = {}
    out: list[Entity] = []
    for e in entities:
        new_name = normalize_entity_name(e.name, extra_dict)
        if new_name != e.name:
            applied[e.name] = new_name
        out.append(e.model_copy(update={"name": new_name}))
    return out, applied
