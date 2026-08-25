"""稀疏检索（BM25）—— dialogue 全文关键词检索（Phase 5 可选钩子）。

用 rank_bm25 + jieba 对 dialogue 全文建 BM25 索引。
语料从 ChromaDB dialogue collection 加载（与向量索引同源，保证 id 一致）。

默认不启用；通过 config.LOCAL_DIALOGUE_MODE = "bm25" / "hybrid" 开启。
医疗术语分词可用 add_medical_terms() 注入自定义词典，提升专业词切分。
"""

from __future__ import annotations

from typing import Any

_bm25_retriever: "BM25Retriever | None" = None


class BM25Retriever:
    """对 dialogue 全文建 BM25Okapi 索引，支持 jieba 中文分词查询。

    单例懒加载：首次 search 时从 ChromaDB 拉全量语料建索引（300 条量级毫秒级）。
    """

    def __init__(self) -> None:
        self._bm25: Any = None
        self._docs: list[dict[str, Any]] = []
        self._tokenized: list[list[str]] = []

    def _build(self) -> None:
        from src.indexing.chroma_store import get_dialogue_db
        import jieba
        from rank_bm25 import BM25Okapi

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


def get_bm25_retriever() -> BM25Retriever:
    """获取 BM25Retriever 单例（懒加载）。"""
    global _bm25_retriever
    if _bm25_retriever is None:
        _bm25_retriever = BM25Retriever()
    return _bm25_retriever
