"""Local Search：局部子图检索（Phase 5）。

对应 task.md / sepc.md F8a：
- 实体链接：query 向量在 entity collection 召回 Top-K 实体
- 沿关系扩展 1-hop 邻居实体 + 收集关系三元组
- 关联 QAPair（Dialogue，经 MENTIONS 反向）
- 向量补充召回相似 Dialogue 去重合并
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config import config
from src.indexing.chroma_store import vector_search
from src.retrieval.dialogue_retriever import retrieve_dialogues
from src.retrieval.types import RetrievalResult

if TYPE_CHECKING:
    from neo4j import Driver


def _link_entities(query: str, top_k: int) -> list[dict[str, Any]]:
    """实体链接：query 向量在 entity collection 召回 Top-K 实体。"""
    return vector_search(query, top_k=top_k, node_label="Entity")


def _expand_subgraph(
    driver: "Driver", seeds: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """对 seed 实体做 1-hop 邻居扩展。

    Returns:
        (邻居实体列表, 关系三元组列表)
        关系方向用 startNode/endNode 取实际方向。
    """
    if not seeds:
        return [], []
    seed_list = [{"name": s["name"], "type": s["type"]} for s in seeds]

    cypher = """
    UNWIND $seeds AS s
    MATCH (e) WHERE NOT e:Dialogue AND e.name = s.name AND e.type = s.type
    MATCH (e)-[r]-(n)
    WHERE NOT n:Dialogue AND NOT type(r)='MENTIONS'
    RETURN DISTINCT
        startNode(r).name AS head, startNode(r).type AS head_type,
        type(r) AS relation,
        endNode(r).name AS tail, endNode(r).type AS tail_type
    LIMIT 200
    """
    result = driver.execute_query(cypher, seeds=seed_list)
    rels = [dict(r) for r in result.records]

    # 邻居实体从关系中提取去重
    neighbors: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rels:
        for role in ("head", "tail"):
            name = r[role]
            t = r[f"{role}_type"]
            neighbors.setdefault(
                (name, t), {"name": name, "type": t, "description": "", "score": 0.0}
            )
    return list(neighbors.values()), rels


def _fetch_dialogues_for_entities(
    driver: "Driver", entities: list[dict[str, Any]], limit: int = 30
) -> list[dict[str, Any]]:
    """查涉及实体经 MENTIONS 反向关联的 Dialogue。"""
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


def local_search(
    driver: "Driver",
    query: str,
    top_k_entities: int | None = None,
    department: str | None = None,
) -> RetrievalResult:
    """Local Search 编排。

    Args:
        driver: Neo4j 驱动
        query: 用户问题
        top_k_entities: 实体链接召回数，默认 config.LOCAL_ENTITY_TOP_K
        department: 科室过滤（可选，合并后过滤）

    Returns:
        RetrievalResult：文本块/实体/关系三元组/来源 dialogue_id/科室
    """
    if top_k_entities is None:
        top_k_entities = config.LOCAL_ENTITY_TOP_K

    # 1. 实体链接
    seed_entities = _link_entities(query, top_k_entities)

    # 2. 子图扩展
    neighbors, relationships = _expand_subgraph(driver, seed_entities)

    # 3. 涉及实体 = seed + 邻居（去重，seed 优先保留 score）
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for e in seed_entities:
        seen.setdefault((e["name"], e["type"]), e)
    for e in neighbors:
        seen.setdefault((e["name"], e["type"]), e)
    involved = list(seen.values())

    # 4. 关联 Dialogue（图谱通道）
    graph_dialogues = _fetch_dialogues_for_entities(driver, involved)

    # 5. Dialogue 召回（向量 / BM25 / 混合，按 config.LOCAL_DIALOGUE_MODE）
    retrieved_dialogues = retrieve_dialogues(query, top_k=config.TOP_K_VECTOR)

    # 6. 合并去重 text_chunks
    chunks: dict[str, dict[str, Any]] = {}
    for d in graph_dialogues:
        chunks.setdefault(
            d["id"], {**d, "dialogue_id": d["id"], "score": 0.5, "source": "graph"}
        )
    for d in retrieved_dialogues:
        did = d["id"]
        if did in chunks:
            chunks[did]["score"] = max(chunks[did]["score"], d.get("score", 0.0))
            chunks[did]["source"] = "both"
        else:
            chunks[did] = {
                **d,
                "dialogue_id": did,
                "score": d.get("score", 0.0),
                "source": "vector",
            }

    text_chunks = list(chunks.values())

    # 7. 科室过滤
    if department:
        text_chunks = [c for c in text_chunks if c.get("department") == department]

    source_ids = [c["dialogue_id"] for c in text_chunks]

    # 组装 entities 输出（score 用 seed 召回分；邻居 score 0）
    entities_out = [
        {
            "name": e["name"],
            "type": e["type"],
            "description": e.get("description", ""),
            "score": e.get("score", 0.0),
        }
        for e in involved
    ]

    return {
        "mode": "local",
        "query": query,
        "department": department,
        "text_chunks": text_chunks,
        "entities": entities_out,
        "relationships": relationships,
        "communities": [],
        "source_dialogue_ids": source_ids,
    }
