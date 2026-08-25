"""Phase 6 答案生成层测试。

用 mock LLM 验证：超库兜底、强制引用、免责声明去重。
"""

from __future__ import annotations

from unittest.mock import MagicMock

from prompts.generation import DISCLAIMER
from src.generation import generate_answer
from src.generation.answer import NO_INFO_ANSWER


def _make_result(
    text_chunks: list[dict] | None = None,
    mode: str = "local",
    query: str = "x",
    department: str | None = None,
) -> dict:
    chunks = text_chunks or []
    return {
        "mode": mode,
        "query": query,
        "department": department,
        "text_chunks": chunks,
        "entities": [],
        "relationships": [],
        "communities": [],
        "source_dialogue_ids": [c["dialogue_id"] for c in chunks],
    }


def test_generate_answer_no_context_uses_fallback() -> None:
    llm = MagicMock()
    result = _make_result(text_chunks=[])
    out = generate_answer(result, llm=llm)

    assert out["has_info"] is False
    assert NO_INFO_ANSWER in out["answer"]
    assert DISCLAIMER in out["answer"]
    # 超库兜底不应调用 LLM（省成本）
    llm.invoke.assert_not_called()
    assert out["source_dialogue_ids"] == []


def test_generate_answer_with_context_calls_llm() -> None:
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="糖尿病典型症状是多饮多尿 [d1]。")
    result = _make_result(
        text_chunks=[
            {"dialogue_id": "d1", "department": "内科", "ask": "q", "answer": "a"}
        ],
        query="糖尿病症状",
    )
    out = generate_answer(result, llm=llm)

    assert out["has_info"] is True
    assert "多饮多尿" in out["answer"]
    assert DISCLAIMER in out["answer"]
    assert out["source_dialogue_ids"] == ["d1"]
    assert out["mode"] == "local"
    llm.invoke.assert_called_once()


def test_generate_answer_disclaimer_not_duplicated() -> None:
    llm = MagicMock()
    # LLM 已在答案末尾输出了免责声明
    llm.invoke.return_value = MagicMock(content=f"答案 [d1]\n\n{DISCLAIMER}")
    result = _make_result(
        text_chunks=[
            {"dialogue_id": "d1", "department": "内科", "ask": "q", "answer": "a"}
        ],
    )
    out = generate_answer(result, llm=llm)

    # DISCLAIMER 只应出现一次（代码层去重）
    assert out["answer"].count(DISCLAIMER) == 1
