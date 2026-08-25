"""Phase 4 向量化与索引测试（ChromaDB 版）。

测试 ChromaDB 存储的检索逻辑，用 mock Collection 不依赖真实 chromadb。
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.indexing.chroma_store import (
    vector_search,
    keyword_search,
    hybrid_search,
)


class FakeCollection:
    """模拟 ChromaDB Collection。"""

    def __init__(self, metadatas: list[dict] | None = None):
        self._metadatas = metadatas or []

    def count(self) -> int:
        return len(self._metadatas)

    def query(self, query_texts, n_results):
        """模拟向量检索：返回前 n_results 条。"""
        n = min(n_results, len(self._metadatas))
        return {
            "ids": [[str(i) for i in range(n)]],
            "documents": [[m.get("full_text", "") for m in self._metadatas[:n]]],
            "metadatas": [self._metadatas[:n]],
            "distances": [[0.1 * i for i in range(n)]],  # distance 递增
        }

    def get(self):
        """模拟获取全部数据。"""
        return {
            "ids": [str(i) for i in range(len(self._metadatas))],
            "documents": [m.get("full_text", "") for m in self._metadatas],
            "metadatas": self._metadatas,
        }

    def add(self, ids, documents, metadatas):
        self._metadatas.extend(metadatas)


class TestVectorSearch:
    """向量检索测试。"""

    def test_vector_search_dialogue(self) -> None:
        fake_db = FakeCollection([
            {"id": "D1", "department": "儿科", "title": "t1", "ask": "a", "answer": "b", "full_text": "ft"},
        ])
        with patch("src.indexing.chroma_store.get_dialogue_db", return_value=fake_db):
            results = vector_search("感冒", top_k=5, node_label="Dialogue")
            assert len(results) == 1
            assert results[0]["id"] == "D1"
            assert "score" in results[0]

    def test_vector_search_empty(self) -> None:
        fake_db = FakeCollection([])
        with patch("src.indexing.chroma_store.get_dialogue_db", return_value=fake_db):
            results = vector_search("感冒", top_k=5, node_label="Dialogue")
            assert results == []


class TestKeywordSearch:
    """关键词检索测试。"""

    def test_keyword_search_returns_matches(self) -> None:
        fake_db = FakeCollection([
            {"id": "D1", "full_text": "感冒发热怎么办", "department": "儿科"},
            {"id": "D2", "full_text": "乳腺癌治疗方案", "department": "肿瘤科"},
        ])
        with patch("src.indexing.chroma_store.get_dialogue_db", return_value=fake_db):
            results = keyword_search(["感冒", "发热"], top_k=10)
            assert len(results) == 1
            assert results[0]["id"] == "D1"
            assert results[0]["hit_count"] == 2

    def test_keyword_search_empty_keywords(self) -> None:
        """空关键词列表直接返回空。"""
        results = keyword_search([], top_k=10)
        assert results == []


class TestHybridSearch:
    """混合检索测试。"""

    def test_hybrid_merges_and_dedupes(self) -> None:
        """向量与关键词结果去重合并。

        ChromaDB query 返回 D1; keyword "感冒" 命中 D1（full_text 含感冒）,
        D2 不含"感冒"只来自向量召回。
        """
        fake_db = FakeCollection([
            {"id": "D1", "department": "儿科", "title": "t1", "ask": "a1", "answer": "b1", "full_text": "感冒发热"},
            {"id": "D2", "department": "内科", "title": "t2", "ask": "a2", "answer": "b2", "full_text": "头痛乏力"},
        ])
        with patch("src.indexing.chroma_store.get_dialogue_db", return_value=fake_db):
            # vector_search 返回 D1+D2; keyword "感冒" 只命中 D1
            results = hybrid_search("感冒", keywords=["感冒"], top_k=5)

        assert len(results) == 2
        d1 = next(r for r in results if r["id"] == "D1")
        assert d1["source"] == "both"
        d2 = next(r for r in results if r["id"] == "D2")
        assert d2["source"] == "vector"

    def test_hybrid_department_filter(self) -> None:
        """科室过滤生效。"""
        fake_db = FakeCollection([
            {"id": "D1", "department": "儿科", "title": "t1", "ask": "a1", "answer": "b1", "full_text": "感冒"},
            {"id": "D2", "department": "内科", "title": "t2", "ask": "a2", "answer": "b2", "full_text": "感冒"},
        ])
        with patch("src.indexing.chroma_store.get_dialogue_db", return_value=fake_db):
            results = hybrid_search("感冒", keywords=None, top_k=5, department="儿科")

        assert len(results) == 1
        assert results[0]["department"] == "儿科"


class TestBuildIndex:
    """索引构建测试（mock driver + mock chromadb）。"""

    def test_build_dialogue_index(self) -> None:
        """验证 build_dialogue_index 从 Neo4j 读取并写入 ChromaDB。"""
        import sys
        from src.indexing.chroma_store import build_dialogue_index

        # mock driver 返回 2 条对话
        driver = MagicMock()
        driver.execute_query.return_value = MagicMock(records=[
            MagicMock(id="D1", department="儿科", sub_department="s1", title="t1",
                     ask="a1", answer="b1", full_text="感冒怎么办"),
            MagicMock(id="D2", department="内科", sub_department="s2", title="t2",
                     ask="a2", answer="b2", full_text="头痛怎么办"),
        ])
        embedder = MagicMock()

        # mock chromadb 模块（避免未安装时报错）
        mock_chromadb = MagicMock()
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_client.delete_collection.return_value = None
        mock_collection.count.return_value = 2
        mock_chromadb.PersistentClient.return_value = mock_client

        original = sys.modules.get("chromadb")
        sys.modules["chromadb"] = mock_chromadb
        try:
            count = build_dialogue_index(driver, embedder)
        finally:
            if original is not None:
                sys.modules["chromadb"] = original
            else:
                sys.modules.pop("chromadb", None)

        assert count == 2
        # 验证 add 被调用
        mock_collection.add.assert_called()
