"""
LLM 访问层：ChatTongyi 懒初始化封装（参考 reference/hybrid_doc_advisor_langgraph.py）。

未配置 API Key 时仍可导入模块，仅在实际调用时抛出清晰错误。
"""

from __future__ import annotations

from functools import lru_cache

from src.config import config


@lru_cache(maxsize=1)
def get_llm():
    """懒初始化 ChatTongyi（DashScope 的 LangChain 封装）。

    API Key 取自 config.DASHSCOPE_API_KEY。
    """
    if not config.DASHSCOPE_API_KEY or config.DASHSCOPE_API_KEY.startswith("sk-在此"):
        raise RuntimeError(
            "未配置 DASHSCOPE_API_KEY，请在 src/config/config.py 顶部填写真实密钥。"
        )
    # 延迟导入，避免未装 langchain 时影响其他模块
    from langchain_community.chat_models import ChatTongyi

    return ChatTongyi(
        model=config.DASHSCOPE_LLM_MODEL,
        dashscope_api_key=config.DASHSCOPE_API_KEY,
    )
