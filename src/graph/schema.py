"""Neo4j 图谱 Schema：节点标签、关系类型、约束与索引。

对应 sepc.md 5.1/5.2 与 task.md Phase 3。

节点设计：
- 实体节点：单类型 label（Disease/Symptom/Drug/Examination/Treatment/Department/
  Population/Other），不挂通用 Entity label —— 让 Neo4j Browser 按 8 种类型自动分色。
  唯一约束按类型 label 分别建立 (name, type)；type 属性与 label 一一对应，
  保留以兼容 MERGE 写法。同名同类型自动合并（配合抽取阶段归一化）。
- 对话节点：`Dialogue` label，唯一约束 id。

关系设计：
- 实体间关系：类型取自 RelationType 白名单（防 Cypher 注入），属性 dialogue_id 标注来源。
- MENTIONS 关系：Dialogue -> 实体（按类型 label MATCH）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neo4j import Driver

from src.extraction.schema import EntityType, RelationType

# 合法实体类型 label（白名单，防注入）
VALID_ENTITY_TYPES: frozenset[str] = frozenset(e.value for e in EntityType)

# 合法关系类型（白名单，防注入）
VALID_RELATION_TYPES: frozenset[str] = frozenset(r.value for r in RelationType)


def sanitize_entity_type(entity_type: str) -> str:
    """校验实体类型，返回合法 label；非法则抛 ValueError。"""
    if entity_type not in VALID_ENTITY_TYPES:
        raise ValueError(f"非法实体类型: {entity_type!r}，合法值: {sorted(VALID_ENTITY_TYPES)}")
    return entity_type


def sanitize_relation_type(relation_type: str) -> str:
    """校验关系类型，返回合法关系类型名；非法则抛 ValueError。"""
    if relation_type not in VALID_RELATION_TYPES:
        raise ValueError(f"非法关系类型: {relation_type!r}，合法值: {sorted(VALID_RELATION_TYPES)}")
    return relation_type


def create_constraints_and_indexes(driver: "Driver") -> int:
    """创建唯一约束与索引（幂等，重复执行不报错）。

    实体节点按类型 label 分别建唯一约束 (name, type) —— 同名同类型自动合并。
    不再使用通用 Entity label，故上一版的 Entity 约束/索引在此幂等清理。

    Returns:
        执行的 Cypher 语句总数
    """
    from src.extraction.schema import EntityType

    cyphers: list[str] = [
        # 对话唯一约束
        "CREATE CONSTRAINT dialogue_id_unique IF NOT EXISTS "
        "FOR (d:Dialogue) REQUIRE (d.id) IS UNIQUE",
        # 对话科室索引
        "CREATE INDEX dialogue_dept_index IF NOT EXISTS FOR (d:Dialogue) ON (d.department)",
        # 清理上一版（双 label / Entity 单 label）遗留的约束/索引（幂等）
        "DROP CONSTRAINT entity_name_type_unique IF EXISTS",
        "DROP INDEX entity_type_index IF EXISTS",
    ]
    # 每种实体类型一个唯一约束（label 已与 type 一一对应）
    for etype in EntityType:
        cyphers.append(
            f"CREATE CONSTRAINT entity_{etype.value.lower()}_name_type_unique IF NOT EXISTS "
            f"FOR (n:{etype.value}) REQUIRE (n.name, n.type) IS UNIQUE"
        )
    for cypher in cyphers:
        driver.execute_query(cypher)
    return len(cyphers)
