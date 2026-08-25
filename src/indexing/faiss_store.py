"""Faiss 向量存储管理。

替代 Neo4j Vector Index，使用独立的 Faiss 索引存储向量。

设计（参照 reference/vector_db.py 的 VectorDBManager 模式）：
- 两个索引：Dialogue（问答原文）和 Entity（实体名称+描述）
- 索引类型：IndexFlatIP（内积），向量 L2 归一化后内积 = cosine 相似度
- 持久化：faiss 索引文件 (.index) + JSON 元数据文件 (.json)
- 关键词检索：在元数据的 full_text 上做 contains 匹配
- 混合检索：向量 + 关键词去重合并，标记来源

与图谱节点 ID 关联：元数据中保存 dialogue_id / entity name+type，
Local Search 时可凭此回 Neo4j 做图遍历。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import config


class FaissStore:
    """单个 Faiss 索引管理器（对应一类节点：Dialogue 或 Entity）。

    持久化文件：
    - {name}.index — faiss 索引
    - {name}_meta.json — 元数据列表（按添加顺序，索引 = faiss 内部 id）
    """

    def __init__(self, name: str, dimension: int | None = None) -> None:
        import faiss

        self._faiss = faiss
        self.name = name
        self.dimension = dimension or config.EMBEDDING_DIMENSION
        self.index_path = config.FAISS_DIR / f"{name}.index"
        self.meta_path = config.FAISS_DIR / f"{name}_meta.json"
        self.metadatas: list[dict[str, Any]] = []
        # IndexFlatIP：精确内积检索，向量归一化后 = cosine
        self.index = faiss.IndexFlatIP(self.dimension)

    def add_items(self, vectors: list[list[float]], metadatas: list[dict[str, Any]]) -> int:
        """批量添加向量与元数据。

        Args:
            vectors: 向量列表
            metadatas: 元数据列表（顺序与 vectors 一致）

        Returns:
            添加数量
        """
        arr = np.array(vectors, dtype=np.float32)
        # L2 归一化，使内积 = cosine
        self._faiss.normalize_L2(arr)
        self.index.add(arr)
        self.metadatas.extend(metadatas)
        return len(vectors)

    def search(self, query_vector: list[float], top_k: int = 10) -> list[dict[str, Any]]:
        """向量检索。

        Args:
            query_vector: 查询向量
            top_k: 返回数量

        Returns:
            结果列表，每项含 metadata + score
        """
        if self.index.ntotal == 0:
            return []
        q = np.array([query_vector], dtype=np.float32)
        self._faiss.normalize_L2(q)
        scores, indices = self.index.search(q, min(top_k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = dict(self.metadatas[idx])
            item["score"] = float(score)
            results.append(item)
        return results

    def save(self) -> None:
        """持久化索引与元数据到磁盘。"""
        config.FAISS_DIR.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self.index, str(self.index_path))
        with self.meta_path.open("w", encoding="utf-8") as f:
            json.dump(self.metadatas, f, ensure_ascii=False)

    def load(self) -> bool:
        """从磁盘加载索引与元数据。

        Returns:
            是否成功加载（文件不存在返回 False）
        """
        if not self.index_path.exists() or not self.meta_path.exists():
            return False
        self.index = self._faiss.read_index(str(self.index_path))
        with self.meta_path.open("r", encoding="utf-8") as f:
            self.metadatas = json.load(f)
        return True

    @property
    def ntotal(self) -> int:
        """索引中向量总数。"""
        return self.index.ntotal


# ============ 全局实例（懒加载） ============

_dialogue_store: FaissStore | None = None
_entity_store: FaissStore | None = None


def get_dialogue_store() -> FaissStore:
    """获取 Dialogue 向量存储（懒加载，自动从磁盘读取）。"""
    global _dialogue_store
    if _dialogue_store is None:
        _dialogue_store = FaissStore("dialogue")
        _dialogue_store.load()
    return _dialogue_store


def get_entity_store() -> FaissStore:
    """获取 Entity 向量存储（懒加载，自动从磁盘读取）。"""
    global _entity_store
    if _entity_store is None:
        _entity_store = FaissStore("entity")
        _entity_store.load()
    return _entity_store


# ============ 索引构建（从 Neo4j 读取节点 → 向量化 → 存入 Faiss） ============

def build_dialogue_index(driver: Any, embedder: Any, batch_size: int = 100) -> int:
    """从 Neo4j 读取所有 Dialogue，向量化后存入 Faiss。

    Args:
        driver: Neo4j 驱动
        embedder: DashScopeEmbedder 实例

    Returns:
        索引的对话数
    """
    store = FaissStore("dialogue")

    # 从 Neo4j 读取所有 Dialogue
    cypher = """
    MATCH (d:Dialogue)
    RETURN d.id AS id, d.department AS department, d.sub_department AS sub_department,
           d.title AS title, d.ask AS ask, d.answer AS answer, d.full_text AS full_text
    """
    result = driver.execute_query(cypher)
    records = result.records

    metadatas = []
    texts = []
    for rec in records:
        texts.append(rec["full_text"])
        metadatas.append({
            "id": rec["id"],
            "department": rec["department"],
            "sub_department": rec["sub_department"],
            "title": rec["title"],
            "ask": rec["ask"],
            "answer": rec["answer"],
            "full_text": rec["full_text"],
        })

    # 批量向量化
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_metas = metadatas[i : i + batch_size]
        vectors = embedder.embed_texts(batch_texts)
        store.add_items(vectors, batch_metas)

    store.save()

    global _dialogue_store
    _dialogue_store = store
    return store.ntotal


def build_entity_index(driver: Any, embedder: Any, batch_size: int = 200) -> int:
    """从 Neo4j 读取所有 Entity，向量化后存入 Faiss。

    向量化文本：name + description（拼接）。

    Args:
        driver: Neo4j 驱动
        embedder: DashScopeEmbedder 实例

    Returns:
        索引的实体数
    """
    store = FaissStore("entity")

    cypher = """
    MATCH (e) WHERE NOT e:Dialogue
    RETURN e.name AS name, e.type AS type, e.description AS description
    """
    result = driver.execute_query(cypher)
    records = result.records

    metadatas = []
    texts = []
    for rec in records:
        name = rec["name"]
        desc = rec["description"] or ""
        text = f"{name}。{desc}" if desc else name
        texts.append(text)
        metadatas.append({
            "name": name,
            "type": rec["type"],
            "description": desc,
        })

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_metas = metadatas[i : i + batch_size]
        vectors = embedder.embed_texts(batch_texts)
        store.add_items(vectors, batch_metas)

    store.save()

    global _entity_store
    _entity_store = store
    return store.ntotal


# ============ 检索接口 ============

def vector_search(
    query_embedding: list[float],
    top_k: int | None = None,
    node_label: str = "Dialogue",
) -> list[dict[str, Any]]:
    """向量近似检索。

    Args:
        query_embedding: 查询向量
        top_k: 返回数量
        node_label: "Dialogue" 或 "Entity"

    Returns:
        结果列表
    """
    if top_k is None:
        top_k = config.TOP_K_VECTOR

    store = get_dialogue_store() if node_label == "Dialogue" else get_entity_store()
    return store.search(query_embedding, top_k)


def keyword_search(
    keywords: list[str],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """关键词检索（在 Dialogue 元数据的 full_text 上做 contains 匹配）。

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

    store = get_dialogue_store()
    results = []
    for meta in store.metadatas:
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
        query_text: 查询文本（用于向量化）
        keywords: 关键词列表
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
    vector_results = vector_search(query_emb, top_k=top_k, node_label="Dialogue")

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
    """获取 Faiss 索引统计信息。"""
    d_store = get_dialogue_store()
    e_store = get_entity_store()
    return {
        "dialogue_vectors": d_store.ntotal,
        "entity_vectors": e_store.ntotal,
    }
