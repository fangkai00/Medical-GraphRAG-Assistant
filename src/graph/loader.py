"""批量导入实体、关系、对话到 Neo4j。

对应 task.md Phase 3：
- 批量导入节点与关系
- 将每条 Dialogue 作为节点，与抽取实体建立 MENTIONS 关系

设计：
- 实体节点用 `Entity` label + type 属性，MERGE(name, type) 合并同名实体
- 对话节点用 `Dialogue` label，MERGE(id)
- 关系类型白名单校验后拼入 Cypher（防注入），按关系类型分组批量 MERGE
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tqdm import tqdm

from src.graph.schema import sanitize_entity_type, sanitize_relation_type

if TYPE_CHECKING:
    from neo4j import Driver

# 批量大小（每批 UNWIND 行数）
BATCH_SIZE = 500


def load_entities(driver: "Driver", entities: list[dict[str, Any]]) -> int:
    """批量 MERGE 实体节点（单类型 label：Disease/Symptom/Drug/...）。

    按 type 分组，每组一条 Cypher，类型经白名单校验后作为唯一 label 拼入。
    不挂通用 Entity label —— 让 Neo4j Browser 按 8 种类型自动分色可视化。
    type 属性与 label 一一对应，保留以兼容约束/MERGE 写法。

    Args:
        entities: 实体列表，每项含 name/type/description

    Returns:
        导入的实体数
    """
    # 按 type 分组（白名单校验在分组时进行）
    by_type: dict[str, list[dict[str, Any]]] = {}
    for row in entities:
        etype = sanitize_entity_type(row["type"])
        by_type.setdefault(etype, []).append(row)

    count = 0
    for etype, rows in by_type.items():
        # etype 已过白名单校验（EntityType 枚举值，均为合法 Cypher label 字符），
        # 可安全拼入 Cypher 作为唯一 label
        cypher = f"""
        UNWIND $rows AS row
        MERGE (e:{etype} {{name: row.name, type: row.type}})
        SET e.description = coalesce(row.description, '')
        """
        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            driver.execute_query(cypher, rows=batch)
            count += len(batch)
    return count


def load_dialogues(driver: "Driver", dialogues: list[dict[str, Any]]) -> int:
    """批量 MERGE 对话节点。

    Args:
        dialogues: 对话列表，每项含 id/department/sub_department/title/ask/answer/full_text

    Returns:
        导入的对话数
    """
    cypher = """
    UNWIND $rows AS row
    MERGE (d:Dialogue {id: row.id})
    SET d.department = row.department,
        d.sub_department = row.sub_department,
        d.title = row.title,
        d.ask = row.ask,
        d.answer = row.answer,
        d.full_text = row.full_text
    """
    count = 0
    for i in range(0, len(dialogues), BATCH_SIZE):
        batch = dialogues[i : i + BATCH_SIZE]
        driver.execute_query(cypher, rows=batch)
        count += len(batch)
    return count


def load_mentions(driver: "Driver", entities: list[dict[str, Any]]) -> int:
    """建立 Dialogue -[:MENTIONS]-> 实体 关系（按实体类型分组 MATCH）。

    实体节点不再挂 Entity label，MATCH 必须用具体类型 label。
    type 属性在实体上保留，但匹配由 label 完成（label 已与类型一一对应）。

    Args:
        entities: 实体列表，每项含 name/type/dialogue_id

    Returns:
        建立的 MENTIONS 数
    """
    # 按 type 分组（白名单校验在分组时进行）
    by_type: dict[str, list[dict[str, Any]]] = {}
    for row in entities:
        etype = sanitize_entity_type(row["type"])
        by_type.setdefault(etype, []).append(row)

    count = 0
    for etype, rows in by_type.items():
        cypher = f"""
        UNWIND $rows AS row
        MATCH (d:Dialogue {{id: row.dialogue_id}})
        MATCH (e:{etype} {{name: row.name, type: row.type}})
        MERGE (d)-[:MENTIONS]->(e)
        """
        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            driver.execute_query(cypher, rows=batch)
            count += len(batch)
    return count


def load_relations(driver: "Driver", relations: list[dict[str, Any]]) -> int:
    """批量导入实体间关系（按 head_type/tail_type/relation 三元分组）。

    实体节点不再挂 Entity label，MATCH 必须用具体类型 label。
    三元分组后，每组一条 Cypher，所有类型均经白名单校验后拼入（防 Cypher 注入）。

    Args:
        relations: 关系列表，每项含 head/head_type/relation/tail/tail_type/dialogue_id

    Returns:
        导入的关系数
    """
    # 按 (head_type, relation, tail_type) 三元分组
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for rel in relations:
        htype = sanitize_entity_type(rel["head_type"])
        ttype = sanitize_entity_type(rel["tail_type"])
        rtype = sanitize_relation_type(rel["relation"])
        by_key.setdefault((htype, rtype, ttype), []).append(rel)

    count = 0
    for (htype, rtype, ttype), rows in by_key.items():
        cypher = f"""
        UNWIND $rows AS row
        MATCH (h:{htype} {{name: row.head, type: row.head_type}})
        MATCH (t:{ttype} {{name: row.tail, type: row.tail_type}})
        MERGE (h)-[r:{rtype}]->(t)
        SET r.dialogue_id = row.dialogue_id
        """
        for i in range(0, len(rows), BATCH_SIZE):
            batch = rows[i : i + BATCH_SIZE]
            driver.execute_query(cypher, rows=batch)
            count += len(batch)
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取 jsonl 文件为字典列表。"""
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def build_graph(
    driver: "Driver",
    entities: list[dict[str, Any]],
    relations: list[dict[str, Any]],
    dialogues: list[dict[str, Any]],
) -> dict[str, int]:
    """编排完整入图流程。

    顺序：约束索引 → 对话节点 → 实体节点 → MENTIONS → 实体间关系
    （先建节点再建关系，避免 MATCH 不到）

    Args:
        entities: 实体列表
        relations: 关系列表
        dialogues: 对话列表

    Returns:
        各类导入数量统计
    """
    from src.graph.schema import create_constraints_and_indexes

    stats: dict[str, int] = {}

    # 1. 约束与索引（schema 返回 cypher 执行数）
    stats["constraints"] = create_constraints_and_indexes(driver)

    # 2. 对话节点
    stats["dialogues"] = load_dialogues(driver, dialogues)

    # 3. 实体节点
    stats["entities"] = load_entities(driver, entities)

    # 4. MENTIONS 关系（Dialogue -> Entity）
    stats["mentions"] = load_mentions(driver, entities)

    # 5. 实体间关系
    stats["relations"] = load_relations(driver, relations)

    return stats


def get_graph_stats(driver: "Driver") -> dict[str, int]:
    """查询图谱统计信息。

    实体节点不再挂 Entity label，按"非 Dialogue 节点"统计。
    """
    queries = {
        "entities": "MATCH (n) WHERE NOT n:Dialogue RETURN count(n) AS c",
        "dialogues": "MATCH (d:Dialogue) RETURN count(d) AS c",
        "mentions": "MATCH ()-[r:MENTIONS]->() RETURN count(r) AS c",
        "relations": "MATCH ()-[r]->() WHERE NOT type(r)='MENTIONS' RETURN count(r) AS c",
    }
    stats: dict[str, int] = {}
    for key, cypher in queries.items():
        result = driver.execute_query(cypher)
        stats[key] = result.records[0]["c"]
    return stats
