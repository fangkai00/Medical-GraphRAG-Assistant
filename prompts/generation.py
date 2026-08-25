"""答案生成 Prompt（Phase 6）。

规则（task.md Phase 6 / sepc F11）：
- 仅基于检索到的知识回答
- 强制引用原始对话 ID 与科室
- 超出知识库诚实回答"知识库中暂无相关信息"
- 医疗免责声明由代码层拼接（DISCLAIMER），prompt 不重复要求 LLM 输出
"""

from __future__ import annotations

from typing import Any

# 医疗免责声明（代码层拼接，保证一定出现）
DISCLAIMER = "本回答仅供参考，不能替代专业医生诊断，请及时就医。"

GENERATION_SYSTEM_PROMPT = """你是医疗问答助手。仅依据【检索到的知识】回答用户问题，禁止使用检索之外的医学常识。

回答规则：
1. 答案必须基于下方"检索上下文"，不得编造或引入外部知识
2. 凡引用的事实，须在句末用 [对话ID] 标注来源，例如：糖尿病典型症状是多饮多尿 [d123]
3. 若检索上下文与问题无关或为空，直接回答："知识库中暂无相关信息。"不要编造
4. 回答简洁、专业，3~5 句
5. 不要输出免责声明（系统会自动追加）

检索模式：{mode}
科室过滤：{department}
"""


def _format_chunks(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "（无）"
    lines = []
    for c in chunks[:20]:
        dept = c.get("department") or ""
        title = c.get("title") or ""
        ask = c.get("ask") or ""
        ans = c.get("answer") or ""
        lines.append(
            f"[{c.get('dialogue_id')}] ({dept}) {title}\n  问：{ask}\n  答：{ans}"
        )
    return "\n".join(lines)


def _format_entities(entities: list[dict[str, Any]]) -> str:
    if not entities:
        return "（无）"
    return "\n".join(
        f"- {e.get('name')}[{e.get('type', '')}]" for e in entities[:30]
    )


def _format_communities(communities: list[dict[str, Any]]) -> str:
    if not communities:
        return ""
    return "\n### 社区摘要\n" + "\n".join(
        f"- {c.get('summary', '')}" for c in communities[:5]
    )


def build_generation_messages(
    result: dict[str, Any],
    history: list | None = None,
    rewritten_query: str | None = None,
) -> list[dict[str, str]]:
    """构建答案生成消息（system + 历史 + user）。

    Args:
        result: RetrievalResult（含 text_chunks/entities/communities/query/mode/department）
        history: 历史消息列表（HumanMessage/AIMessage 或 dict），None 时无多轮上下文
        rewritten_query: 改写后的问题（优先展示；None 时用 result.query）

    Returns:
        LangChain 消息列表（system + 历史 N 条 + user）
    """
    system = GENERATION_SYSTEM_PROMPT.format(
        mode=result.get("mode", ""),
        department=result.get("department") or "无",
    )
    parts = [
        "## 检索上下文",
        "### 相关问答",
        _format_chunks(result.get("text_chunks", [])),
    ]
    if result.get("entities"):
        parts.append("### 相关实体")
        parts.append(_format_entities(result["entities"]))
    comm = _format_communities(result.get("communities", []))
    if comm:
        parts.append(comm)
    display_query = rewritten_query or result.get("query", "")
    user = (
        "\n".join(parts)
        + f"\n\n## 用户问题\n{display_query}\n\n请依据上方检索上下文回答。"
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
    ]
    # 拼接历史（最近 10 条防溢出）
    if history:
        for msg in history[-10:]:
            if hasattr(msg, "type"):
                role = "user" if msg.type == "human" else "assistant"
                content = msg.content
            else:
                role = msg.get("role", "user")
                role = "user" if role in {"user", "human"} else "assistant"
                content = msg.get("content", "")
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user})
    return messages
