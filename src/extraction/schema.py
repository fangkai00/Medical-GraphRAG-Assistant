"""
实体与关系抽取的 Pydantic Schema（对应 sepc.md 5.1 / 5.2）。

用于：
1. 约束 LLM 输出的 JSON 结构
2. 抽取结果的校验与序列化
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    """预定义核心实体类型（spec 5.1）。"""

    DISEASE = "Disease"
    SYMPTOM = "Symptom"
    DRUG = "Drug"
    EXAMINATION = "Examination"
    TREATMENT = "Treatment"
    DEPARTMENT = "Department"
    POPULATION = "Population"
    OTHER = "Other"  # 开放扩展


class RelationType(str, Enum):
    """预定义核心关系类型（spec 5.2，spec 与 task 取并集）。"""

    CAUSES = "CAUSES"
    INDUCES = "INDUCES"
    HAS_SYMPTOM = "HAS_SYMPTOM"
    MANIFESTS_AS = "MANIFESTS_AS"
    EXAMINED_BY = "EXAMINED_BY"
    DIAGNOSED_BY = "DIAGNOSED_BY"
    TREATED_BY = "TREATED_BY"
    BELONGS_TO = "BELONGS_TO"
    COMMON_IN = "COMMON_IN"
    APPLICABLE_TO = "APPLICABLE_TO"
    CONTRAINDICATED = "CONTRAINDICATED"
    RELATED_TO = "RELATED_TO"


class Entity(BaseModel):
    """单个实体。"""

    name: str = Field(description="实体名称（中文，归一化前）")
    type: EntityType = Field(description="实体类型")
    description: Optional[str] = Field(default="", description="实体简要说明")


class Relation(BaseModel):
    """单个关系（三元组）。"""

    head: str = Field(description="头实体名称")
    head_type: EntityType = Field(description="头实体类型")
    relation: RelationType = Field(description="关系类型")
    tail: str = Field(description="尾实体名称")
    tail_type: EntityType = Field(description="尾实体类型")


class ExtractionResult(BaseModel):
    """单条对话的抽取结果。"""

    dialogue_id: str = Field(description="对话记录 ID")
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)


# 供 prompt 使用的类型说明文本
ENTITY_TYPES_DESC = "\n".join(
    f"- {e.value}: {desc}"
    for e, desc in [
        (EntityType.DISEASE, "疾病/诊断名，如高血压、糖尿病"),
        (EntityType.SYMPTOM, "临床症状，如头晕、多饮多尿"),
        (EntityType.DRUG, "药品，如降压药、胰岛素"),
        (EntityType.EXAMINATION, "检查/检验项，如血糖、血压测量"),
        (EntityType.TREATMENT, "治疗方案/非药物疗法，如透析、手术、饮食控制"),
        (EntityType.DEPARTMENT, "科室，如内科、儿科"),
        (EntityType.POPULATION, "人群特征：性别/年龄段/诱因/好发人群，如孕妇、老人"),
        (EntityType.OTHER, "其他无法归入上述类型的医学实体"),
    ]
)

RELATION_TYPES_DESC = "\n".join(
    f"- {r.value}: {desc}"
    for r, desc in [
        (RelationType.CAUSES, "X 导致疾病，如吸烟→肺癌"),
        (RelationType.INDUCES, "X 诱发疾病"),
        (RelationType.HAS_SYMPTOM, "疾病伴随症状"),
        (RelationType.MANIFESTS_AS, "疾病表现为某症状（与 HAS_SYMPTOM 近义，二选一）"),
        (RelationType.EXAMINED_BY, "疾病通过某检查发现"),
        (RelationType.DIAGNOSED_BY, "疾病由某检查诊断（与 EXAMINED_BY 近义，二选一）"),
        (RelationType.TREATED_BY, "疾病由某药物/方案治疗"),
        (RelationType.BELONGS_TO, "疾病所属科室"),
        (RelationType.COMMON_IN, "疾病好发于某人群"),
        (RelationType.APPLICABLE_TO, "药物适用于某人群"),
        (RelationType.CONTRAINDICATED, "药物禁忌于某人群"),
        (RelationType.RELATED_TO, "通用关联（兜底）"),
    ]
)
