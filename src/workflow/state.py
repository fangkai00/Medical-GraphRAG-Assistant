"""LangGraph QA 工作流的 State 定义。

State 字段说明：
- messages: 累积历史消息（HumanMessage + AIMessage），由 add_messages 自动累积
- query: 当前轮的用户原始问题
- rewritten_query: 改写节点输出（指代消解+模糊指令补全后的独立问题）
- retrieval_result: 检索节点输出的 RetrievalResult dict
- answer: 生成节点输出的最终答案
- department / mode: 检索配置（可选）
- rewrite_changed: 改写是否实际改变了问题（bool，UI 展示用）
"""
from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class QAState(TypedDict):
    """QA 工作流状态。"""
    # 累积历史消息（add_messages reducer 自动拼接）
    messages: Annotated[list[AnyMessage], add_messages]
    # 当前轮字段
    query: str
    rewritten_query: str
    retrieval_result: dict[str, Any]
    answer: str
    # 配置
    department: str | None
    mode: str
    # 元信息（UI 展示用）
    rewrite_changed: bool
