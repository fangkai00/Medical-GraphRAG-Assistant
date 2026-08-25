"""DashScope Embedding 封装（text-embedding-v3）。

对应 sepc.md：Embedding 统一走 DashScope。

实现 LangChain Embeddings 接口，可直接传给 ChromaDB。
懒初始化模式：模块导入不触发 SDK 加载，首次调用 get_embedder 才初始化。
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import dashscope

from src.config import config


class DashScopeEmbedder:
    """DashScope text-embedding-v3 封装，实现 LangChain Embeddings 接口。

    提供两套方法：
    - LangChain 接口：embed_documents / embed_query（供 ChromaDB 使用）
    - 原生接口：embed_texts（供 Faiss 等直接调用，别名 embed_documents）
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        dimension: int | None = None,
    ) -> None:
        self._api_key = api_key or config.DASHSCOPE_API_KEY
        self._model = model or config.DASHSCOPE_EMBEDDING_MODEL
        self._dimension = dimension or config.EMBEDDING_DIMENSION

        if not self._api_key or self._api_key.startswith("sk-在此"):
            raise RuntimeError(
                "未配置 DASHSCOPE_API_KEY，请在 config.yaml 中填写真实密钥。"
            )

    def name(self) -> str:
        """ChromaDB 要求 embedding function 提供 name() 方法。"""
        return f"dashscope_{self._model}_d{self._dimension}"

    def embed_texts(self, texts: list[str], batch_size: int = 10) -> list[list[float]]:
        """批量向量化。

        DashScope text-embedding-v3 单次请求上限 10 条文本，自动分批。

        Args:
            texts: 待向量化的文本列表
            batch_size: 每批数量，默认 10（DashScope 上限）

        Returns:
            向量列表，顺序与输入一致
        """
        import dashscope

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = dashscope.TextEmbedding.call(
                model=self._model,
                input=batch,
                dimension=self._dimension,
                api_key=self._api_key,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Embedding 请求失败: HTTP {resp.status_code}, {resp.message}"
                )
            batch_embs = [item["embedding"] for item in resp.output["embeddings"]]
            all_embeddings.extend(batch_embs)
        return all_embeddings

    # ============ LangChain Embeddings 接口 ============

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """LangChain 接口：批量嵌入文档。"""
        return self.embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        """LangChain 接口：嵌入单个查询文本。"""
        return self.embed_texts([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> DashScopeEmbedder:
    """获取全局 Embedder 单例（懒初始化）。"""
    return DashScopeEmbedder()
