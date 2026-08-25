"""JSON 提取工具：从 LLM 输出文本中提取 JSON 对象。"""

import json
import re

# 提取 JSON 内容（兼容带 ```json 代码块或裸 JSON）
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_BARE_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict | None:
    """从 LLM 输出文本中提取 JSON 对象，失败返回 None。"""
    if not text:
        return None
    # 优先匹配代码块
    m = _JSON_BLOCK_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # 裸 JSON
    m = _BARE_JSON_RE.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None
