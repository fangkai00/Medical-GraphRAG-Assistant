"""Global Search：基于社区摘要的全局检索（Phase 5）。

对应 task.md / sepc.md F8b：
- 向量召回 Top-K 社区摘要（ChromaDB community collection）
- 聚合社区涉及实体（name/type/description）
- 反查社区实体经 MENTIONS 关联的 Dialogue 作为来源
- 适合跨实体、宏观、主题类问题（区别于 Local 的具体实体问答）
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config import config
from src.indexing.chroma_store import community_search
from src.retrieval.types import RetrievalResult

if TYPE_CHECKING:
    from neo4j import Driver


def _fetch_entities_by_community(
    driver: "Driver", community_id: int
) -> list[dict[str, Any]]:
    """查社区内实体的 name/type/description。"""
    cypher = """
    MATCH (e) WHERE NOT e:Dialogue AND e.community_id = $cid
    RETURN e.name AS name, e.type AS type, e.description AS description
    """
    result = driver.execute_query(cypher, cid=community_id)
    return [dict(r) for r in result.records]


def _fetch_dialogues_for_entities(
    driver: "Driver", entities: list[dict[str, Any]], limit: int = 20
) -> list[dict[str, Any]]:
    """涉及实体经 MENTIONS 反向关联的 Dialogue。"""
    if not entities:
        return []
    ent_list = [{"name": e["name"], "type": e["type"]} for e in entities]
    cypher = """
    UNWIND $ents AS e
    MATCH (d:Dialogue)-[:MENTIONS]->(en)
    WHERE NOT en:Dialogue AND en.name = e.name AND en.type = e.type
    RETURN DISTINCT d.id AS id, d.department AS department, d.sub_department AS sub_department,
           d.title AS title, d.ask AS ask, d.answer AS answer, d.full_text AS full_text
    LIMIT $limit
    """
    result = driver.execute_query(cypher, ents=ent_list, limit=limit)
    return [dict(r) for r in result.records]


def global_search(
    driver: "Driver",
    query: str,
    top_k_communities: int | None = None,
    department: str | None = None,
) -> RetrievalResult:
    """Global Search 编排。

    Args:
        driver: Neo4j 驱动
        query: 用户问题
        top_k_communities: 社区召回数，默认 config.COMMUNITY_TOP_K
        department: 科室过滤（可选，合并后过滤）

    Returns:
        RetrievalResult：社区摘要/文本块/实体/来源 dialogue_id/科室
    """
    if top_k_communities is None:
        top_k_communities = config.COMMUNITY_TOP_K

    # 1. 向量召回社区摘要
    communities = community_search(query, top_k=top_k_communities)
    if not communities:
        return {
            "mode": "global",
            "query": query,
            "department": department,
            "text_chunks": [],
            "entities": [],
            "relationships": [],
            "communities": [],
            "source_dialogue_ids": [],
        }

    # 2. 聚合社区实体 + 反查关联 Dialogue
    entity_map: dict[tuple[str, str], dict[str, Any]] = {}
    chunk_map: dict[str, dict[str, Any]] = {}
    community_out: list[dict[str, Any]] = []

    for c in communities:
        cid = int(c["community_id"])
        ents = _fetch_entities_by_community(driver, cid)
        comm_score = float(c.get("score", 0.0))
        for e in ents:
            entity_map.setdefault(
                (e["name"], e["type"]), {**e, "score": comm_score}
            )
        # 社区实体关联的 Dialogue
        dialogues = _fetch_dialogues_for_entities(driver, ents, limit=20)
        for d in dialogues:
            chunk_map.setdefault(
                d["id"],
                {
                    **d,
                    "dialogue_id": d["id"],
                    "score": comm_score,
                    "source": "community",
                },
            )
        community_out.append(
            {
                "community_id": cid,
                "summary": c.get("summary", ""),
                "entities": c.get("entities", []),
                "size": int(c.get("size", 0)),
                "score": comm_score,
            }
        )

    text_chunks = list(chunk_map.values())
    if department:
        text_chunks = [c for c in text_chunks if c.get("department") == department]

    entities_out = [
        {
            "name": e["name"],
            "type": e["type"],
            "description": e.get("description", ""),
            "score": e.get("score", 0.0),
        }
        for e in entity_map.values()
    ]
    source_ids = [c["dialogue_id"] for c in text_chunks]

    return {
        "mode": "global",
        "query": query,
        "department": department,
        "text_chunks": text_chunks,
        "entities": entities_out,
        "relationships": [],
        "communities": community_out,
        "source_dialogue_ids": source_ids,
    }
