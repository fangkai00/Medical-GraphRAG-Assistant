"""检索统一返回结构（Phase 5）。

Local / Global Search 的统一返回类型，下游生成层（Phase 6）消费。
prompt 模板见项目根 prompts/ 包。
"""

from __future__ import annotations

from typing import TypedDict


class TextChunk(TypedDict):
    dialogue_id: str
    department: str
    sub_department: str
    title: str
    ask: str
    answer: str
    full_text: str
    score: float


class EntityHit(TypedDict):
    name: str
    type: str
    description: str
    score: float


class RelationshipHit(TypedDict):
    head: str
    head_type: str
    relation: str
    tail: str
    tail_type: str


class CommunityHit(TypedDict):
    community_id: int
    summary: str
    entities: list[str]
    size: int
    score: float


class RetrievalResult(TypedDict):
    """Local/Global Search 统一返回结构。

    满足 task.md Phase 5：文本块/子图实体/关系/社区摘要/来源 dialogue_id/科室。
    """

    mode: str  # "local" | "global"
    query: str
    department: str | None
    text_chunks: list[TextChunk]
    entities: list[EntityHit]
    relationships: list[RelationshipHit]
    communities: list[CommunityHit]  # 仅 Global Search 填充
    source_dialogue_ids: list[str]
