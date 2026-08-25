"""检索模式分派：local / global / auto。

供 workflow/nodes.py、scripts/evaluate.py、scripts/web_demo.py 共用，
消除各处重复的 _pick_retrieval 定义。

- local：实体链接 + 1-hop 子图 + MENTIONS 反查（具体实体问答）
- global：社区摘要向量召回 + 聚合社区实体（宏观/主题类问答）
- auto：同时跑 local 和 global，返回 text_chunks 更多的那个（数量启发式）
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.retrieval import global_search, local_search

if TYPE_CHECKING:
    from neo4j import Driver


def pick_retrieval(
    driver: "Driver",
    query: str,
    department: str | None,
    mode: str,
) -> dict[str, Any]:
    """检索模式分派。

    Args:
        driver: Neo4j 驱动
        query: 查询文本
        department: 科室过滤（None = 不限）
        mode: "local" / "global" / "auto"
              auto = 同时跑 local 和 global，返回 text_chunks 更多的那个

    Returns:
        RetrievalResult（dict）
    """
    if mode == "local":
        return local_search(driver, query, department=department)
    if mode == "global":
        return global_search(driver, query, department=department)
    loc = local_search(driver, query, department=department)
    glo = global_search(driver, query, department=department)
    return glo if len(glo.get("text_chunks", [])) > len(loc.get("text_chunks", [])) else loc
