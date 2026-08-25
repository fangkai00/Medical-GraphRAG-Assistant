"""LangGraph 工作流模块。

编排：rewrite（指代消解+模糊指令补全） → retrieve（检索） → generate（生成）
短期记忆：MemorySaver checkpointer + thread_id 隔离对话线程
防溢出策略：节点拼 prompt 时只取最近 10 条 messages（窗口截断）
"""
from src.workflow.graph import (  # noqa: F401
    QAState,
    build_qa_app,
    get_qa_app,
    invoke_qa,
)
