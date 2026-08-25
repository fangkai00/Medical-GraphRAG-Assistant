"""查询改写 Prompt（指代消解 + 模糊指令补全）。

输入：历史对话 + 当前问题
输出：独立、完整、清晰的问题
"""
from __future__ import annotations

REWRITE_SYSTEM_PROMPT = """你是医疗问答查询改写助手。把用户的当前问题改写成一个独立、完整、清晰的标准医学查询。

改写规则：
1. 口语化标准化：把口语表达转为标准医学术语
   - "我血压比较高"→"高血压"
   - "我肚子疼"→"腹痛"
   - "血糖偏高"→"糖尿病"
   - "拉肚子"→"腹泻"
2. 消解指代：把"它/这个药/这个病"替换为历史中提到的具体实体（药物名/疾病名/症状名）
3. 补全模糊指令：把"那X呢/这种呢"补全为完整问题（如"那高血压呢"→"高血压怎么治"）
4. 已是标准医学问题且独立完整时：直接返回原问题，不做任何修改
5. 不要回答问题，只输出改写后的问题文本
6. 不要任何前缀、引号、解释

示例：
当前: 我血压比较高，该怎么办
改写输出: 高血压的治疗方案

当前: 我肚子疼拉肚子
改写输出: 腹痛腹泻的治疗

历史 Q1: 糖尿病怎么治 → A1: ... 二甲双胍 ...
当前: 那这个药呢
改写输出: 二甲双胍的副作用有哪些

历史 Q1: 高血压 → A1: ...
当前: 糖尿病怎么治
改写输出: 糖尿病怎么治

只输出改写后的问题，不要其他文字。"""


def build_rewrite_messages(history: list, query: str) -> list[dict[str, str]]:
    """构建改写消息（system + user）。

    Args:
        history: 历史消息列表（HumanMessage / AIMessage 或 dict）
        query: 当前用户问题

    Returns:
        LangChain 消息列表（system + user）
    """
    # 把历史消息转成文本
    history_lines = []
    for msg in history[-10:]:  # 最近 10 条防溢出
        if hasattr(msg, "type"):  # LangChain Message 对象
            role = "Q" if msg.type == "human" else "A"
            content = msg.content
        else:  # 兼容 dict 形式
            role = msg.get("role", "user")
            role = "Q" if role in {"user", "human"} else "A"
            content = msg.get("content", "")
        history_lines.append(f"{role}: {content}")
    history_text = "\n".join(history_lines) if history_lines else "（无）"

    user = f"""## 历史对话
{history_text}

## 当前问题
{query}

请输出改写后的独立问题（仅问题文本，无其他）："""
    return [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
