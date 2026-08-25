"""ChromaDB 向量存储管理。

参照 reference/vector_db.py 的 VectorDBManager 模式实现。

设计：
- 两个 collection：dialogue（问答原文）和 entity（实体名称+描述）
- 持久化：SQLite，ChromaDB 自动管理向量和元数据一致性
- 元数据过滤：ChromaDB where 条件，支持科室过滤
- 关键词检索：在元数据 full_text 上做 contains 匹配
- 混合检索：向量 + 关键词去重合并，标记来源

与图谱节点 ID 关联：元数据中保存 dialogue_id / entity name+type，
Local Search 时可凭此回 Neo4j 做图遍历。
"""

from __future__ import annotations

from typing import Any

from src.config import config

# ============ 全局实例（懒加载） ============

_dialogue_db: Any = None  # chromadb 的 Collection
_entity_db: Any = None
_community_db: Any = None


class _ChromaEmbeddingAdapter:
    """适配 ChromaDB 的 EmbeddingFunction 接口。

    ChromaDB 0.5+ 实际调用：
    - add 时：embed_documents(input)
    - query 时：embed_query(input)
    - 校验时：name()
    用适配器包装 DashScopeEmbedder，保持 embedder 本身接口纯净。
    """

    def __init__(self, embedder: Any) -> None:
        self._embedder = embedder

    def name(self) -> str:
        return self._embedder.name()

    def embed_documents(self, input: Any) -> list[list[float]]:
        """ChromaDB add 时调用，input 是 list[str]。"""
        return self._embedder.embed_texts(list(input))

    def embed_query(self, input: Any) -> list[list[float]]:
        """ChromaDB query 时调用，input 是 list[str]。"""
        return self._embedder.embed_texts(list(input))

    def __call__(self, input: Any) -> list[list[float]]:
        """兼容旧版 ChromaDB 的调用方式。"""
        return self._embedder.embed_texts(list(input))


def _get_or_create_collection(name: str, embedder: Any = None) -> Any:
    """获取或创建 ChromaDB collection（懒初始化）。

    Args:
        name: collection 名称
        embedder: DashScopeEmbedder 实例（用于查询时向量化）

    Returns:
        ChromaDB Collection
    """
    import chromadb

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    # 用适配器包装，满足 ChromaDB 的 EmbeddingFunction 接口要求
    adapter = _ChromaEmbeddingAdapter(embedder)
    # get_or_create：存在则加载，不存在则创建
    return client.get_or_create_collection(
        name=name,
        embedding_function=adapter,  # ChromaDB 自动调用做向量化
        metadata={"hnsw:space": "cosine"},
    )


def get_dialogue_db(embedder: Any = None) -> Any:
    """获取 Dialogue collection（懒加载）。

    Args:
        embedder: 用于查询向量化的 embedder；为 None 时用全局单例
    """
    global _dialogue_db
    if _dialogue_db is None:
        if embedder is None:
            from src.indexing.embedder import get_embedder
            embedder = get_embedder()
        _dialogue_db = _get_or_create_collection("dialogue", embedder)
    return _dialogue_db


def get_entity_db(embedder: Any = None) -> Any:
    """获取 Entity collection（懒加载）。"""
    global _entity_db
    if _entity_db is None:
        if embedder is None:
            from src.indexing.embedder import get_embedder
            embedder = get_embedder()
        _entity_db = _get_or_create_collection("entity", embedder)
    return _entity_db


# ============ 索引构建（从 Neo4j 读取节点 → 存入 ChromaDB） ============

def build_dialogue_index(driver: Any, embedder: Any, batch_size: int = 50) -> int:
    """从 Neo4j 读取所有 Dialogue，存入 ChromaDB。

    ChromaDB 自动调用 embedder 做向量化，无需手动调 API。

    Args:
        driver: Neo4j 驱动
        embedder: DashScopeEmbedder 实例（实现 LangChain 接口）

    Returns:
        索引的对话数
    """
    import chromadb

    # 重建：先删除旧 collection
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection("dialogue")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name="dialogue",
        embedding_function=_ChromaEmbeddingAdapter(embedder),
        metadata={"hnsw:space": "cosine"},
    )

    cypher = """
    MATCH (d:Dialogue)
    RETURN d.id AS id, d.department AS department, d.sub_department AS sub_department,
           d.title AS title, d.ask AS ask, d.answer AS answer, d.full_text AS full_text
    """
    result = driver.execute_query(cypher)
    records = result.records

    total = 0
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        ids = [rec["id"] for rec in batch]
        documents = [rec["full_text"] for rec in batch]
        metadatas = [
            {
                "id": rec["id"],
                "department": rec["department"],
                "sub_department": rec["sub_department"],
                "title": rec["title"],
                "ask": rec["ask"],
                "answer": rec["answer"],
                "full_text": rec["full_text"],
            }
            for rec in batch
        ]
        # ChromaDB 自动向量化 documents
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        total += len(batch)

    global _dialogue_db
    _dialogue_db = collection
    return total


def build_entity_index(driver: Any, embedder: Any, batch_size: int = 100) -> int:
    """从 Neo4j 读取所有 Entity，存入 ChromaDB。

    向量化文本：name + description（拼接）。

    Args:
        driver: Neo4j 驱动
        embedder: DashScopeEmbedder 实例

    Returns:
        索引的实体数
    """
    import chromadb

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection("entity")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name="entity",
        embedding_function=_ChromaEmbeddingAdapter(embedder),
        metadata={"hnsw:space": "cosine"},
    )

    cypher = """
    MATCH (e) WHERE NOT e:Dialogue
    RETURN e.name AS name, e.type AS type, e.description AS description
    """
    result = driver.execute_query(cypher)
    records = result.records

    total = 0
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        ids = [f"{rec['name']}_{rec['type']}" for rec in batch]
        documents = []
        metadatas = []
        for rec in batch:
            name = rec["name"]
            desc = rec["description"] or ""
            text = f"{name}。{desc}" if desc else name
            documents.append(text)
            metadatas.append({
                "name": name,
                "type": rec["type"],
                "description": desc,
            })
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        total += len(batch)

    global _entity_db
    _entity_db = collection
    return total


# ============ 检索接口 ============

def vector_search(
    query_text: str,
    top_k: int | None = None,
    node_label: str = "Dialogue",
) -> list[dict[str, Any]]:
    """向量语义检索。

    ChromaDB 自动用 embedder 向量化 query_text。

    Args:
        query_text: 查询文本
        top_k: 返回数量
        node_label: "Dialogue" 或 "Entity"

    Returns:
        结果列表，每项含 metadata + distance（越小越相似）
    """
    if top_k is None:
        top_k = config.TOP_K_VECTOR

    collection = get_dialogue_db() if node_label == "Dialogue" else get_entity_db()
    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query_text],
        n_results=min(top_k, collection.count()),
    )

    # ChromaDB 返回结构：{ids: [[...]], documents: [[...]], metadatas: [[...]], distances: [[...]]}
    items = []
    for i, meta in enumerate(results["metadatas"][0]):
        item = dict(meta)
        item["score"] = 1 - results["distances"][0][i]  # distance 转 similarity
        items.append(item)
    return items


def keyword_search(
    keywords: list[str],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """关键词检索（在 Dialogue 的 full_text 上做 contains 匹配）。

    Args:
        keywords: 关键词列表
        top_k: 返回数量

    Returns:
        匹配的对话列表
    """
    if top_k is None:
        top_k = config.TOP_K_VECTOR

    if not keywords:
        return []

    collection = get_dialogue_db()
    # ChromaDB where 不支持 contains，取全部后在 Python 层过滤
    all_data = collection.get()
    results = []
    for i, meta in enumerate(all_data["metadatas"]):
        full_text = meta.get("full_text", "").lower()
        hit_count = sum(1 for kw in keywords if kw.lower() in full_text)
        if hit_count > 0:
            item = dict(meta)
            item["hit_count"] = hit_count
            results.append(item)

    results.sort(key=lambda x: x["hit_count"], reverse=True)
    return results[:top_k]


def hybrid_search(
    query_text: str,
    keywords: list[str] | None = None,
    top_k: int | None = None,
    department: str | None = None,
) -> list[dict[str, Any]]:
    """混合检索：向量召回 + 关键词召回，去重合并。

    Args:
        query_text: 查询文本
        keywords: 关键词列表
        top_k: 每通道召回数
        department: 科室过滤（可选）

    Returns:
        合并去重后的结果列表
    """
    if top_k is None:
        top_k = config.TOP_K_VECTOR

    # 向量召回
    vector_results = vector_search(query_text, top_k=top_k, node_label="Dialogue")

    # 关键词召回
    kw_results: list[dict[str, Any]] = []
    if keywords:
        kw_results = keyword_search(keywords, top_k=top_k)

    # 合并去重（按 id）
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []

    for r in vector_results:
        rid = r["id"]
        if rid in seen:
            continue
        seen.add(rid)
        r["source"] = "vector"
        merged.append(r)

    for r in kw_results:
        rid = r["id"]
        if rid in seen:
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


def get_stats() -> dict[str, int]:
    """获取 ChromaDB 索引统计信息。"""
    d_db = get_dialogue_db()
    e_db = get_entity_db()
    stats = {
        "dialogue_vectors": d_db.count(),
        "entity_vectors": e_db.count(),
    }
    # community collection 在社区检测后才存在，懒加载时若未构建则 count=0
    if _community_db is not None:
        stats["community_vectors"] = _community_db.count()
    return stats


# ============ 社区摘要向量检索（Phase 5 Global Search） ============

def get_community_db(embedder: Any = None) -> Any:
    """获取 Community collection（懒加载）。

    社区摘要作为文档存入，查询时 ChromaDB 自动向量化 query。
    """
    global _community_db
    if _community_db is None:
        if embedder is None:
            from src.indexing.embedder import get_embedder
            embedder = get_embedder()
        _community_db = _get_or_create_collection("community", embedder)
    return _community_db


def build_community_index(
    communities: list[dict[str, Any]], embedder: Any
) -> int:
    """将社区摘要向量化存入 ChromaDB community collection。

    Args:
        communities: 社区列表，每项含 community_id / summary / entities / size
        embedder: DashScopeEmbedder 实例

    Returns:
        索引的社区数
    """
    import chromadb

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection("community")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name="community",
        embedding_function=_ChromaEmbeddingAdapter(embedder),
        metadata={"hnsw:space": "cosine"},
    )

    ids = [str(c["community_id"]) for c in communities]
    documents = [c["summary"] for c in communities]
    # ChromaDB metadata 不支持 list，entities 用 | 拼接存字符串
    metadatas = [
        {
            "community_id": str(c["community_id"]),
            "summary": c["summary"],
            "entities": "|".join(c["entities"]),
            "size": int(c["size"]),
        }
        for c in communities
    ]

    if ids:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)

    global _community_db
    _community_db = collection
    return len(ids)


def community_search(
    query_text: str,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """社区摘要向量检索（Global Search 第一步：召回相关社区）。

    Args:
        query_text: 查询文本
        top_k: 返回社区数，默认 config.COMMUNITY_TOP_K

    Returns:
        社区列表，每项含 community_id / summary / entities(list) / size / score
    """
    if top_k is None:
        top_k = config.COMMUNITY_TOP_K

    collection = get_community_db()
    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query_text],
        n_results=min(top_k, collection.count()),
    )

    items = []
    for i, meta in enumerate(results["metadatas"][0]):
        item = dict(meta)
        item["score"] = 1 - results["distances"][0][i]  # distance 转 similarity
        # entities 从 | 拼接字符串还原为 list
        ents = item.get("entities", "")
        item["entities"] = [e for e in ents.split("|") if e] if ents else []
        items.append(item)
    return items
