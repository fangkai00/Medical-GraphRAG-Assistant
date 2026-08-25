"""社区摘要 Prompt（Phase 5 Global Search 基础）。

为每个社区生成自然语言摘要，供 Global Search 向量召回。
"""

from __future__ import annotations

from typing import Any

COMMUNITY_SUMMARY_SYSTEM_PROMPT = """你是一个医疗知识图谱分析师。
给定一个实体社区（同一医学主题相关的实体集合）及其内部关系，
请生成一段简洁的中文摘要，概括该社区涵盖的医学主题、核心实体与关键关系。

要求：
- 100~200 字
- 客观陈述，不要臆造社区中未出现的信息
- 侧重医学事实（疾病、症状、用药、检查、治疗、人群）
- 输出一段连续文字，不要分点、不要 markdown 标记
"""

COMMUNITY_SUMMARY_USER_TEMPLATE = """## 社区实体（共 {n_entities} 个）
{entities_text}

## 社区内部关系（共 {n_relations} 条）
{relations_text}

请生成该社区的摘要。"""


def _format_entities(entities: list[dict[str, Any]]) -> str:
    lines = []
    for e in entities:
        desc = e.get("description") or ""
        suffix = f"（{desc}）" if desc else ""
        lines.append(f"- {e['name']}[{e['type']}]{suffix}")
    return "\n".join(lines) if lines else "（无）"


def _format_relations(relations: list[dict[str, Any]]) -> str:
    if not relations:
        return "（无）"
    return "\n".join(
        f"- {r['hname']} --{r['rel']}--> {r['tname']}" for r in relations
    )


def build_community_summary_messages(
    entities: list[dict[str, Any]],
    relations: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """构建社区摘要请求消息（system + user）。

    超长实体/关系列表截断，避免 prompt 过长导致 LLM 超限或成本过高。
    """
    n_entities = len(entities)
    n_relations = len(relations)
    max_ent = 50
    max_rel = 80
    user = COMMUNITY_SUMMARY_USER_TEMPLATE.format(
        n_entities=n_entities,
        entities_text=_format_entities(entities[:max_ent]),
        n_relations=n_relations,
        relations_text=_format_relations(relations[:max_rel]),
    )
    return [
        {"role": "system", "content": COMMUNITY_SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
