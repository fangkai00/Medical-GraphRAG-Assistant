"""
Phase 2 实体关系抽取的 LangGraph 工作流。

工作流：START -> extract(调 LLM 抽取) -> normalize(实体归一化) -> END

设计参考 reference/hybrid_doc_advisor_langgraph.py：
- StateGraph + TypedDict 状态
- 节点函数返回 dict 更新 state
- LLM 懒初始化
- 容错：抽取失败记录 error，不中断批量流程
"""

from __future__ import annotations

from typing import Any, Optional, TypedDict

from src.extraction.json_utils import extract_json as _extract_json
from src.extraction.llm import get_llm
from src.extraction.normalizer import normalize_entities
from prompts.extraction import build_extraction_messages
from src.extraction.schema import Entity, ExtractionResult, Relation


class ExtractionState(TypedDict, total=False):
    """抽取工作流状态。"""

    record: dict  # DialogueRecord.model_dump()
    raw_output: Optional[str]
    entities: list[dict]
    relations: list[dict]
    applied_normalization: Optional[dict]
    error: Optional[str]
    status: str


# ===== 节点函数 =====


def extract_node(state: ExtractionState) -> dict[str, Any]:
    """调用 LLM 抽取实体与关系，解析 JSON。"""
    record = state["record"]
    messages = build_extraction_messages(
        department=record.get("department", ""),
        ask=record.get("cleaned_ask") or record.get("ask", ""),
        answer=record.get("cleaned_answer") or record.get("answer", ""),
    )
    try:
        llm = get_llm()
        response = llm.invoke(messages)
        raw = response.content if hasattr(response, "content") else str(response)
    except Exception as e:  # noqa: BLE001
        return {"error": f"LLM 调用失败: {e}", "status": "llm_failed", "raw_output": ""}

    data = _extract_json(raw)
    if data is None:
        return {"error": "JSON 解析失败", "status": "parse_failed", "raw_output": raw}

    # 解析为 schema（容错：逐条解析，跳过非法项）
    entities: list[dict] = []
    for item in data.get("entities", []):
        try:
            entities.append(Entity(**item).model_dump())
        except Exception:  # noqa: BLE001
            continue

    relations: list[dict] = []
    for item in data.get("relations", []):
        try:
            relations.append(Relation(**item).model_dump())
        except Exception:  # noqa: BLE001
            continue

    return {
        "raw_output": raw,
        "entities": entities,
        "relations": relations,
        "error": None,
        "status": "extracted",
    }


def normalize_node(state: ExtractionState) -> dict[str, Any]:
    """实体归一化：同义词合并，并同步更新关系中的 head/tail 名称。"""
    entities = state.get("entities") or []
    if not entities:
        return {"status": state.get("status", "done")}

    ent_objs = [Entity(**e) for e in entities]
    normalized, applied = normalize_entities(ent_objs)

    # 同步更新关系中的实体名
    relations = state.get("relations") or []
    updated_relations: list[dict] = []
    for r in relations:
        r = dict(r)
        r["head"] = applied.get(r.get("head", ""), r.get("head", ""))
        r["tail"] = applied.get(r.get("tail", ""), r.get("tail", ""))
        updated_relations.append(r)

    return {
        "entities": [e.model_dump() for e in normalized],
        "relations": updated_relations,
        "applied_normalization": applied,
        "status": "normalized",
    }


# ===== 构建工作流 =====


def build_extraction_workflow():
    """创建抽取工作流并编译。"""
    from langgraph.graph import END, StateGraph

    workflow = StateGraph(ExtractionState)
    workflow.add_node("extract", extract_node)
    workflow.add_node("normalize", normalize_node)
    workflow.set_entry_point("extract")
    workflow.add_edge("extract", "normalize")
    workflow.add_edge("normalize", END)
    return workflow.compile()


# ===== 单条抽取入口 =====

_compiled_graph = None


def _get_graph():
    """懒编译工作流（避免导入期依赖 langgraph 运行时）。"""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_extraction_workflow()
    return _compiled_graph


def extract_one(record: dict) -> ExtractionResult:
    """对单条对话记录执行抽取，返回 ExtractionResult。

    record 应为 DialogueRecord.model_dump()。
    """
    initial: ExtractionState = {
        "record": record,
        "entities": [],
        "relations": [],
        "status": "init",
    }
    result = _get_graph().invoke(initial)

    return ExtractionResult(
        dialogue_id=record.get("id", ""),
        entities=[Entity(**e) for e in result.get("entities", [])],
        relations=[Relation(**r) for r in result.get("relations", [])],
    )
