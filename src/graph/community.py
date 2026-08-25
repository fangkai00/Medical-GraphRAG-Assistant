"""社区检测与社区摘要生成（Phase 5 Global Search 基础）。

对应 task.md Phase 5：
- Leiden 算法对实体图划分子图社区
- LLM 为每个社区生成摘要（供 Global Search）

设计：
- 仅对实体间关系图（不含 Dialogue→Entity 的 MENTIONS）做社区检测
- 检测结果写回 Neo4j：Entity.community_id 属性
- 社区摘要存 ChromaDB community collection（见 chroma_store）+ JSON 备份
- Leiden 优先；未安装时回退 networkx Louvain，保证流程可跑通
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from src.config import config

if TYPE_CHECKING:
    from neo4j import Driver


# ============ 从 Neo4j 读取实体图 ============

def _fetch_entity_graph(
    driver: "Driver",
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str, str]]]:
    """读取实体节点 + 实体间关系（不含 MENTIONS，那是 Dialogue→Entity）。

    Returns:
        (entities, edges) —— entities 每项含 name/type/description；
        edges 每项 (head_name, head_type, tail_name, tail_type)
    """
    ent_cypher = (
        "MATCH (e) WHERE NOT e:Dialogue "
        "RETURN e.name AS name, e.type AS type, e.description AS description"
    )
    rel_cypher = (
        "MATCH (h)-[r]->(t) "
        "WHERE NOT h:Dialogue AND NOT t:Dialogue AND NOT type(r)='MENTIONS' "
        "RETURN h.name AS hname, h.type AS htype, t.name AS tname, t.type AS ttype"
    )
    ents = [dict(r) for r in driver.execute_query(ent_cypher).records]
    edges = [
        (r["hname"], r["htype"], r["tname"], r["ttype"])
        for r in driver.execute_query(rel_cypher).records
    ]
    return ents, edges


# ============ 社区检测 ============

def _detect_communities(
    nodes: list[tuple[str, str]],
    edges: list[tuple[str, str, str, str]],
) -> list[list[tuple[str, str]]]:
    """运行社区检测，返回社区列表（每个社区是节点 key 列表）。

    优先 leidenalg（task.md 指定）；未安装回退 networkx Louvain。
    """
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(nodes)
    for hn, ht, tn, tt in edges:
        g.add_edge((hn, ht), (tn, tt))

    node_list = list(g.nodes())

    # 优先 Leiden
    try:
        import igraph as ig
        import leidenalg
    except ImportError:
        ig = None  # type: ignore[assignment]
        leidenalg = None  # type: ignore[assignment]

    if leidenalg is not None and node_list:
        idx = {n: i for i, n in enumerate(node_list)}
        ig_graph = ig.Graph(
            n=len(node_list),
            edges=[(idx[u], idx[v]) for u, v in g.edges()],
        )
        part = leidenalg.find_partition(
            ig_graph, leidenalg.ModularityVertexPartition, seed=config.SAMPLE_SEED
        )
        groups: dict[int, list[tuple[str, str]]] = {}
        for vid, cid in enumerate(part.membership):
            groups.setdefault(cid, []).append(node_list[vid])
        return list(groups.values())

    # 回退 networkx Louvain
    from networkx.algorithms.community import louvain_communities

    comms = louvain_communities(g, seed=config.SAMPLE_SEED)
    return [list(c) for c in comms]


def _write_community_ids(
    driver: "Driver", community_map: dict[tuple[str, str], int]
) -> int:
    """写回 Entity.community_id 属性。"""
    cypher = """
    UNWIND $rows AS row
    MATCH (e) WHERE NOT e:Dialogue AND e.name = row.name AND e.type = row.type
    SET e.community_id = row.community_id
    """
    rows = [
        {"name": n, "type": t, "community_id": cid}
        for (n, t), cid in community_map.items()
    ]
    batch = 500
    for i in range(0, len(rows), batch):
        driver.execute_query(cypher, rows=rows[i : i + batch])
    return len(rows)


def detect_communities(driver: "Driver") -> dict[str, Any]:
    """编排：读图 → 检测 → 过滤小社区 → 写回 Neo4j。

    Returns:
        n_total_entities / n_communities / n_entities_assigned / communities
        communities 每项含 community_id / size / entities(name+type+description)
    """
    ents, edges = _fetch_entity_graph(driver)
    nodes = [(e["name"], e["type"]) for e in ents]
    raw = _detect_communities(nodes, edges)

    # 实体描述索引，供摘要使用
    desc_map = {(e["name"], e["type"]): e.get("description") or "" for e in ents}

    min_size = config.COMMUNITY_MIN_SIZE
    communities: list[dict[str, Any]] = []
    community_map: dict[tuple[str, str], int] = {}
    cid = 0
    for group in raw:
        if len(group) < min_size:
            continue
        communities.append(
            {
                "community_id": cid,
                "size": len(group),
                "entities": [
                    {"name": n, "type": t, "description": desc_map.get((n, t), "")}
                    for n, t in group
                ],
            }
        )
        for key in group:
            community_map[key] = cid
        cid += 1

    written = _write_community_ids(driver, community_map)

    return {
        "n_total_entities": len(ents),
        "n_communities": len(communities),
        "n_entities_assigned": written,
        "communities": communities,
    }


# ============ 社区摘要生成 ============

def _fetch_community_relations(
    driver: "Driver", community_id: int
) -> list[dict[str, str]]:
    """读取社区内部关系三元组（供摘要使用，限 100 条）。"""
    cypher = """
    MATCH (h)-[r]->(t)
    WHERE NOT h:Dialogue AND NOT t:Dialogue
      AND h.community_id=$cid AND t.community_id=$cid AND NOT type(r)='MENTIONS'
    RETURN h.name AS hname, type(r) AS rel, t.name AS tname
    LIMIT 100
    """
    result = driver.execute_query(cypher, cid=community_id)
    return [dict(r) for r in result.records]


def generate_community_summaries(
    communities: list[dict[str, Any]],
    driver: "Driver",
    llm: Any = None,
) -> list[dict[str, Any]]:
    """为每个社区生成 LLM 摘要。

    Args:
        communities: detect_communities 返回的社区列表
        driver: Neo4j 驱动（查社区内关系）
        llm: ChatTongyi 实例，None 时懒加载

    Returns:
        摘要列表，每项含 community_id / summary / entities(名列表) / size
    """
    if llm is None:
        from src.extraction.llm import get_llm

        llm = get_llm()

    from prompts.retrieval import build_community_summary_messages

    out: list[dict[str, Any]] = []
    for comm in communities:
        cid = comm["community_id"]
        entities = comm["entities"]
        rels = _fetch_community_relations(driver, cid)
        messages = build_community_summary_messages(entities, rels)
        try:
            resp = llm.invoke(messages)
            summary = getattr(resp, "content", str(resp)).strip()
        except Exception:
            # 单社区失败不影响整体，摘要留空，检索时自然降权
            summary = ""
        out.append(
            {
                "community_id": cid,
                "summary": summary,
                "entities": [e["name"] for e in entities],
                "size": comm["size"],
            }
        )
    return out


# ============ 持久化 ============

def _save_communities_json(communities: list[dict[str, Any]]) -> str:
    """社区摘要 JSON 备份（data/extracted/communities.jsonl）。"""
    config.EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    path = config.EXTRACTED_DIR / "communities.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for c in communities:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return str(path)


def build_communities(
    driver: "Driver",
    embedder: Any = None,
    llm: Any = None,
) -> dict[str, Any]:
    """编排完整社区构建：检测 → 摘要 → 向量化入 ChromaDB → JSON 备份。

    Args:
        driver: Neo4j 驱动
        embedder: DashScopeEmbedder 实例（社区摘要向量化），None 时懒加载
        llm: ChatTongyi 实例（摘要生成），None 时懒加载

    Returns:
        各阶段产出统计
    """
    from src.indexing.chroma_store import build_community_index

    if embedder is None:
        from src.indexing.embedder import get_embedder

        embedder = get_embedder()

    # 1. 检测 + 写回 Neo4j
    det = detect_communities(driver)
    communities = det["communities"]

    # 2. 生成 LLM 摘要
    summarized = generate_community_summaries(communities, driver, llm)

    # 3. 向量化入 ChromaDB community collection
    n_indexed = build_community_index(summarized, embedder)

    # 4. JSON 备份
    json_path = _save_communities_json(summarized)

    return {
        "n_total_entities": det["n_total_entities"],
        "n_communities": det["n_communities"],
        "n_entities_assigned": det["n_entities_assigned"],
        "n_summarized": len(summarized),
        "n_indexed": n_indexed,
        "json_path": json_path,
    }
