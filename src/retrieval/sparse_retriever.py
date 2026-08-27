"""稀疏检索（BM25）—— dialogue 全文关键词检索（Phase 5 可选钩子）。

用 rank_bm25 + jieba 对 dialogue 全文建 BM25 索引。
语料从 ChromaDB dialogue collection 加载（与向量索引同源，保证 id 一致）。

默认不启用；通过 config.LOCAL_DIALOGUE_MODE = "bm25" / "hybrid" 开启。
建索引时自动从 Neo4j 拉医学实体词注入 jieba，提升专业词切分
（消融实验1 验证：注入词典后 BM25 Recall@5 0.58→0.68，+0.10）。
"""

from __future__ import annotations

from typing import Any

_bm25_retriever: "BM25Retriever | None" = None
# 医学词典模块级缓存（首次 _build 时加载，避免重复连 Neo4j）
_medical_terms_cache: list[str] | None = None


class BM25Retriever:
    """对 dialogue 全文建 BM25Okapi 索引，支持 jieba 中文分词查询。

    单例懒加载：首次 search 时从 ChromaDB 拉全量语料建索引（300 条量级毫秒级）。
    建索引前自动注入医学词典（Neo4j 实体名 + SYNONYM_DICT）到 jieba。
    """

    def __init__(self) -> None:
        self._bm25: Any = None
        self._docs: list[dict[str, Any]] = []
        self._tokenized: list[list[str]] = []

    def _build(self) -> None:
        from src.indexing.chroma_store import get_dialogue_db
        import jieba
        from rank_bm25 import BM25Okapi

        # 建索引前注入医学词典（仅首次，全局 jieba 生效）
        _ensure_medical_terms()

        collection = get_dialogue_db()
        data = collection.get()
        ids = data.get("ids", []) or []
        metas = data.get("metadatas", []) or []
        docs: list[dict[str, Any]] = []
        for i, did in enumerate(ids):
            meta = metas[i] if i < len(metas) else {}
            docs.append({"id": did, **meta})
        self._tokenized = [list(jieba.cut(d.get("full_text", ""))) for d in docs]
        self._docs = docs
        self._bm25 = BM25Okapi(self._tokenized)

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """BM25 检索，返回按分数降序的 dialogue 列表（score>0）。"""
        if self._bm25 is None:
            self._build()
        import jieba

        tokens = list(jieba.cut(query))
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        out: list[dict[str, Any]] = []
        for idx, score in ranked[:top_k]:
            if score <= 0:
                continue
            doc = dict(self._docs[idx])
            doc["score"] = float(score)
            doc["dialogue_id"] = doc["id"]
            doc.setdefault("source", "bm25")
            out.append(doc)
        return out

    @property
    def size(self) -> int:
        return len(self._docs)


def add_medical_terms(terms: list[str]) -> None:
    """注入医学自定义词典（如药名、疾病名），提升 jieba 切分准确度。

    应在首次 search 前调用。
    """
    import jieba

    for t in terms:
        jieba.add_word(t)


def load_medical_terms_from_neo4j(driver) -> list[str]:
    """从 Neo4j 拉全量实体名 + 合并 SYNONYM_DICT，组成医学词典。

    实体节点是单类型 label（Disease/Symptom/Drug/... 共 8 类），无通用 Entity label，
    故用 CALL db.labels() 动态遍历所有 label 取 name 属性去重。
    叠加 SYNONYM_DICT 的 key（异名），让 jieba 也能正确切分异名。

    Returns:
        去重后的医学词表（可空，Neo4j 无实体时仅含 SYNONYM_DICT）。
    """
    from src.extraction.normalizer import SYNONYM_DICT

    terms: set[str] = set()
    # Neo4j 内置词典异名
    terms.update(SYNONYM_DICT.keys())
    terms.update(SYNONYM_DICT.values())
    try:
        # 动态取所有 node label，逐个拉 name 属性
        labels_result = driver.execute_query(
            "CALL db.labels() YIELD label RETURN collect(label) AS labels"
        )
        labels = labels_result.records[0]["labels"] if labels_result.records else []
        # 过滤掉非实体 label（如 Dialogue）
        from src.extraction.schema import EntityType
        entity_labels = {e.value for e in EntityType}
        for label in labels:
            if label not in entity_labels:
                continue
            res = driver.execute_query(
                f"MATCH (n:{label}) RETURN collect(n.name) AS names"
            )
            if res.records:
                names = res.records[0]["names"] or []
                terms.update(n for n in names if n)
    except Exception as e:  # noqa: BLE001
        # Neo4j 不可用时仅用 SYNONYM_DICT，不阻断
        from src.config.logger import logger
        logger.warning(f"从 Neo4j 拉实体词表失败，仅用 SYNONYM_DICT：{e}")
    # 过滤掉单字（对 jieba 切分无意义）和空串
    return sorted(t for t in terms if len(t) >= 2)


def _ensure_medical_terms() -> None:
    """首次建索引前注入医学词典到 jieba（模块级缓存，仅执行一次）。

    优先从 Neo4j 拉实体名（实验1 验证 +0.10 Recall），Neo4j 不可用时
    降级为仅 SYNONYM_DICT。失败不阻断 BM25 构建（裸 jieba 仍可用）。
    """
    global _medical_terms_cache
    if _medical_terms_cache is not None:
        # 已加载过，仅需保证已注入（多次 add_word 无害但浪费，已注入则跳过）
        return
    from src.config.logger import logger
    try:
        from neo4j import GraphDatabase
        from src.config import config
        driver = GraphDatabase.driver(
            config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
        )
        try:
            driver.verify_connectivity()
            terms = load_medical_terms_from_neo4j(driver)
        finally:
            driver.close()
        _medical_terms_cache = terms
        add_medical_terms(terms)
        logger.info(f"BM25 已注入医学词典 {len(terms)} 词（Neo4j 实体 + SYNONYM_DICT）")
    except Exception as e:  # noqa: BLE001
        # Neo4j 不可用：降级仅用 SYNONYM_DICT
        from src.extraction.normalizer import SYNONYM_DICT
        terms = sorted(t for t in (set(SYNONYM_DICT.keys()) | set(SYNONYM_DICT.values())) if len(t) >= 2)
        _medical_terms_cache = terms
        add_medical_terms(terms)
        logger.warning(f"Neo4j 不可用，BM25 仅注入 SYNONYM_DICT {len(terms)} 词：{e}")


def reset_bm25_retriever() -> None:
    """重置 BM25 单例（实验需要对比"裸 BM25" vs "词典 BM25" 时重建索引用）。"""
    global _bm25_retriever
    _bm25_retriever = None


def get_bm25_retriever() -> BM25Retriever:
    """获取 BM25Retriever 单例（懒加载）。"""
    global _bm25_retriever
    if _bm25_retriever is None:
        _bm25_retriever = BM25Retriever()
    return _bm25_retriever
