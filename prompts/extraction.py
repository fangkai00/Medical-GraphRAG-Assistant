"""实体关系抽取 Prompt（Phase 2）。

few-shot + 严格 JSON 输出。类型描述来自 src.extraction.schema。
"""

from __future__ import annotations

from src.extraction.schema import ENTITY_TYPES_DESC, RELATION_TYPES_DESC

# 系统提示：定义任务与输出格式
EXTRACTION_SYSTEM_PROMPT = """你是一个医疗信息抽取专家。从医患问答对话中抽取实体与关系。

## 实体类型
{entity_types}

## 关系类型（三元组：头实体 -> 关系 -> 尾实体）
{relation_types}

## 输出要求
- 严格输出 JSON，不要输出任何解释文字、markdown 代码块标记
- JSON 结构：{{"entities": [{{"name": "...", "type": "...", "description": "..."}}, ...], "relations": [{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "..."}}, ...]}}
- 实体 name 用中文规范名称，去掉多余修饰
- 只抽取对话中明确出现的实体与关系，不要臆造
- 关系的 head/tail 必须与抽取出的某个实体 name 一致
- description 可留空字符串
"""

# few-shot 示例
FEW_SHOT_EXAMPLES = """## 示例

对话：
问：高血压患者能吃党参吗？我有高血压这两天女婿来的时候给我拿了些党参泡水喝，您好高血压可以吃党参吗？
答：高血压病人可以口服党参的。党参有降血脂，降血压的作用。

输出：
{{"entities":[{{"name":"高血压","type":"Disease","description":"血压持续升高"}},{{"name":"党参","type":"Drug","description":"降血脂降血压的中药"}}],"relations":[{{"head":"高血压","head_type":"Disease","relation":"TREATED_BY","tail":"党参","tail_type":"Drug"}}]}}

对话：
问：糖尿病症状有哪些？我是胖子，最近多饮多尿，血糖高，是不是糖尿病？
答：糖尿病典型症状是多饮多尿，建议查血糖确诊。

输出：
{{"entities":[{{"name":"糖尿病","type":"Disease","description":""}},{{"name":"多饮多尿","type":"Symptom","description":""}},{{"name":"血糖","type":"Examination","description":""}},{{"name":"胖子","type":"Population","description":"肥胖人群"}}],"relations":[{{"head":"糖尿病","head_type":"Disease","relation":"HAS_SYMPTOM","tail":"多饮多尿","tail_type":"Symptom"}},{{"head":"糖尿病","head_type":"Disease","relation":"DIAGNOSED_BY","tail":"血糖","tail_type":"Examination"}},{{"head":"糖尿病","head_type":"Disease","relation":"COMMON_IN","tail":"胖子","tail_type":"Population"}}]}}
"""

# 用户提示模板
EXTRACTION_USER_TEMPLATE = """## 任务
请抽取以下医患对话的实体与关系。

科室：{department}
对话：
问：{ask}
答：{answer}

请输出 JSON。"""


def build_extraction_messages(department: str, ask: str, answer: str) -> list[dict]:
    """构建抽取请求的消息列表（system + few-shot + user）。"""
    system = EXTRACTION_SYSTEM_PROMPT.format(
        entity_types=ENTITY_TYPES_DESC,
        relation_types=RELATION_TYPES_DESC,
    )
    user = EXTRACTION_USER_TEMPLATE.format(department=department, ask=ask, answer=answer)
    return [
        {"role": "system", "content": system + "\n\n" + FEW_SHOT_EXAMPLES},
        {"role": "user", "content": user},
    ]
