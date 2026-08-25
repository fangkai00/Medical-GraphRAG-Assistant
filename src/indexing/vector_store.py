"""Neo4j 向量索引管理（已废弃，请使用 chroma_store.py）。

⚠️ 废弃说明：
本文件是早期基于 Neo4j Vector Index 的实现，与当前 schema 不兼容：
- 单 label 改造后已无 `Entity` label，向量索引定义（FOR (e:Entity) ON ...）会失败
- sepc.md 第 35 行已确认向量库选型为 ChromaDB，build_vectors.py 走 chroma_store.py
- 任何模块均未 import 本文件

如未来需要切回 Neo4j Vector Index，需要按 8 种 EntityType 各建一个向量索引，
或重新引入 `Entity` 父 label（与 spec 单 label 设计冲突）。

保留此文件仅供历史参考，请勿直接调用。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from neo4j import Driver

from src.config import config

# 索引配置
ENTITY_INDEX_NAME = "entity_vector_index"
DIALOGUE_INDEX_NAME = "dialogue_vector_index"


def create_vector_indexes(driver: "Driver") -> None:
    """创建向量索引（幂等）。

    Neo4j 5.x 用 CREATE VECTOR INDEX ... IF NOT EXISTS。
    """
    dim = config.EMBEDDING_DIMENSION
    cyphers = [
        f"""
        CREATE VECTOR INDEX {ENTITY_INDEX_NAME} IF NOT EXISTS
        FOR (e:Entity) ON (e.embedding)
        OPTIONS {{
            indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}
        }}
        """,
        f"""
        CREATE VECTOR INDEX {DIALOGUE_INDEX_NAME} IF NOT EXISTS
        FOR (d:Dialogue) ON (d.embedding)
        OPTIONS {{
            indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}
        }}
        """,
    ]
    for cypher in cyphers:
        driver.execute_query(cypher)


def wait_for_indexes_ready(driver: "Driver") -> None:
    """等待向量索引构建完成（首次创建后需后台填充）。"""
    cypher = """
    SHOW INDEXES YIELD name, state
    WHERE name IN [$entity_idx, $dialogue_idx]
    RETURN name, state
    """
    result = driver.execute_query(
        cypher,
        entity_idx=ENTITY_INDEX_NAME,
        dialogue_idx=DIALOGUE_INDEX_NAME,
    )
    for rec in result.records:
        name = rec["name"]
        state = rec["state"]
        if state != "ONLINE":
            raise RuntimeError(
                f"向量索引 {name} 状态为 {state}，未就绪。"
                f"请等待 Neo4j 后台索引构建完成后再试。"
            )


def embed_and_store_entities(
    driver: "Driver",
    embedder: Any,
    batch_size: int = 200,
) -> int:
    """为所有无 embedding 的 Entity 节点生成并写入向量。

    向量化文本：name + description（拼接）。

    Args:
        driver: Neo4j 驱动
        embedder: DashScopeEmbedder 实例
        batch_size: 每批处理节点数

    Returns:
        写入向量的实体数
    """
    # 取出无 embedding 的实体
    fetch_cypher = """
    MATCH (e:Entity)
    WHERE e.embedding IS NULL
    RETURN e.name AS name, e.type AS type, e.description AS description
    LIMIT $limit
    """
    update_cypher = """
    UNWIND $rows AS row
    MATCH (e:Entity {name: row.name, type: row.type})
    SET e.embedding = row.embedding
    """

    total = 0
    while True:
        result = driver.execute_query(fetch_cypher, limit=batch_size)
        records = result.records
        if not records:
            break

        # 拼接向量化文本
        texts = []
        for rec in records:
            name = rec["name"]
            desc = rec["description"] or ""
            text = f"{name}。{desc}" if desc else name
            texts.append(text)

        # 批量向量化
        embeddings = embedder.embed_texts(texts)

        # 写回 Neo4j
        rows = [
            {"name": rec["name"], "type": rec["type"], "embedding": emb}
            for rec, emb in zip(records, embeddings)
        ]
        driver.execute_query(update_cypher, rows=rows)
        total += len(rows)

    return total


def embed_and_store_dialogues(
    driver: "Driver",
    embedder: Any,
    batch_size: int = 100,
) -> int:
    """为所有无 embedding 的 Dialogue 节点生成并写入向量。

    向量化文本：full_text。

    Args:
        driver: Neo4j 驱动
        embedder: DashScopeEmbedder 实例
        batch_size: 每批处理节点数

    Returns:
        写入向量的对话数
    """
    fetch_cypher = """
    MATCH (d:Dialogue)
    WHERE d.embedding IS NULL
    RETURN d.id AS id, d.full_text AS full_text
    LIMIT $limit
    """
    update_cypher = """
    UNWIND $rows AS row
    MATCH (d:Dialogue {id: row.id})
    SET d.embedding = row.embedding
    """

    total = 0
    while True:
        result = driver.execute_query(fetch_cypher, limit=batch_size)
        records = result.records
        if not records:
            break

        texts = [rec["full_text"] for rec in records]
        embeddings = embedder.embed_texts(texts)

        rows = [
            {"id": rec["id"], "embedding": emb}
            for rec, emb in zip(records, embeddings)
        ]
        driver.execute_query(update_cypher, rows=rows)
        total += len(rows)

    return total


def vector_search(
    driver: "Driver",
    query_embedding: list[float],
    top_k: int | None = None,
    node_label: str = "Dialogue",
) -> list[dict[str, Any]]:
    """向量近似检索（ANN）。

    Args:
        driver: Neo4j 驱动
        query_embedding: 查询向量
        top_k: 返回数量，默认 config.TOP_K_VECTOR
        node_label: 检索节点类型 "Dialogue" 或 "Entity"

    Returns:
        结果列表，每项含 node 信息和 score
    """
    if top_k is None:
        top_k = config.TOP_K_VECTOR

    index_name = (
        DIALOGUE_INDEX_NAME if node_label == "Dialogue" else ENTITY_INDEX_NAME
    )

    if node_label == "Dialogue":
        cypher = """
        CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
        YIELD node, score
        RETURN node.id AS id,
               node.department AS department,
               node.sub_department AS sub_department,
               node.title AS title,
               node.ask AS ask,
               node.answer AS answer,
               node.full_text AS full_text,
               score
        """
    else:
        cypher = """
        CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
        YIELD node, score
        RETURN node.name AS name,
               node.type AS type,
               node.description AS description,
               score
        """

    result = driver.execute_query(
        cypher,
        index_name=index_name,
        top_k=top_k,
        embedding=query_embedding,
    )
    return [dict(rec) for rec in result.records]


def keyword_search(
    driver: "Driver",
    keywords: list[str],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """关键词检索（全文索引检索 Dialogue）。

    用 CONTAINS 做简单关键词匹配，作为混合检索的关键词通道。

    Args:
        driver: Neo4j 驱动
        keywords: 关键词列表
        top_k: 返回数量

    Returns:
        匹配的对话列表
    """
    if top_k is None:
        top_k = config.TOP_K_VECTOR

    if not keywords:
        return []

    # 构建关键词匹配条件（任一关键词命中即可）
    or_clauses = []
    params: dict[str, Any] = {"top_k": top_k}
    for i, kw in enumerate(keywords):
        key = f"kw{i}"
        or_clauses.append(f"toLower(d.full_text) CONTAINS toLower(${key})")
        params[key] = kw

    where_clause = " OR ".join(or_clauses)
    cypher = f"""
    MATCH (d:Dialogue)
    WHERE {where_clause}
    WITH d, size([kw IN $keywords WHERE toLower(d.full_text) CONTAINS toLower(kw)]) AS hit_count
    ORDER BY hit_count DESC, d.id
    LIMIT $top_k
    RETURN d.id AS id,
           d.department AS department,
           d.sub_department AS sub_department,
           d.title AS title,
           d.ask AS ask,
           d.answer AS answer,
           d.full_text AS full_text,
           hit_count
    """
    params["keywords"] = keywords
    result = driver.execute_query(cypher, **params)
    return [dict(rec) for rec in result.records]


def hybrid_search(
    driver: "Driver",
    query_text: str,
    keywords: list[str] | None = None,
    top_k: int | None = None,
    department: str | None = None,
) -> list[dict[str, Any]]:
    """混合检索：向量召回 + 关键词召回，去重合并。

    Args:
        driver: Neo4j 驱动
        query_text: 查询文本（用于向量化）
        keywords: 关键词列表（为空则只走向量）
        top_k: 每通道召回数
        department: 科室过滤（可选）

    Returns:
        合并去重后的结果列表
    """
    from src.indexing.embedder import get_embedder

    if top_k is None:
        top_k = config.TOP_K_VECTOR

    embedder = get_embedder()
    query_emb = embedder.embed_query(query_text)

    # 向量召回
    vector_results = vector_search(driver, query_emb, top_k=top_k, node_label="Dialogue")

    # 关键词召回
    kw_results: list[dict[str, Any]] = []
    if keywords:
        kw_results = keyword_search(driver, keywords, top_k=top_k)

    # 合并去重（按 id）
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []

    # 向量结果优先（有 score）
    for r in vector_results:
        rid = r["id"]
        if rid in seen:
            continue
        seen.add(rid)
        r["source"] = "vector"
        merged.append(r)

    # 关键词结果补充
    for r in kw_results:
        rid = r["id"]
        if rid in seen:
            # 已在向量结果中，标记双命中
            for m in merged:
                if m["id"] == rid:
                    m["source"] = "both"
                    m["hit_count"] = r.get("hit_count", 0)
                    break
            continue
        seen.add(rid)
        r["source"] = "keyword"
        merged.append(r)

    # 科室过滤
    if department:
        merged = [m for m in merged if m.get("department") == department]

    return merged
