Phase 0：项目初始化
创建标准目录结构（见 sepc.md）。
编写 requirements.txt 与 .env.example。
编写 README.md（含快速启动说明）。
配置日志（loguru 或标准 logging）。

Phase 1：数据清洗与预处理
读取所有科室原始文件。
字段统一映射、去重、清洗。
生成 data/processed/medical_dialogues.jsonl。
输出数据统计报告（总条数、各科室分布、平均文本长度等）。

Phase 2：实体与关系抽取
定义严格的 JSON Schema（使用 pydantic）。
推荐实体类型：
Disease（疾病）
Symptom（症状）
Drug（药物）
Examination（检查）
Treatment（治疗方案）
Department（科室）
PatientFeature（性别、年龄段、诱因等）

推荐关系类型：
CAUSES / INDUCES
MANIFESTS_AS
EXAMINED_BY
TREATED_BY
BELONGS_TO_DEPARTMENT
COMMON_IN（好发于某人群）
RELATED_TO
使用 LLM 进行结构化抽取（few-shot + 严格 JSON 输出）。
实现实体归一化（同义词合并，简单词典 + LLM 辅助）。
输出：data/extracted/entities.jsonl、relations.jsonl、dialogue_entities.jsonl。

Phase 3：知识图谱构建
设计 Neo4j 节点标签与关系类型（写清约束与索引）。
批量导入节点与关系。
将每条 Dialogue 也作为节点，并与抽取出的实体建立 MENTIONS 关系。
提供基础 Cypher 查询验证脚本。

Phase 4：向量化与索引
对 full_text、实体描述、后续社区摘要进行 embedding。
存入向量数据库（ChromaDB/Elasticsearch/Faiss），并与图谱节点 ID 关联。
支持混合检索（向量 + 关键词）。

Phase 5：GraphRAG 核心能力
实现社区检测（推荐 Leiden 算法）。
为每个社区生成摘要（LLM）。
实现 Local Search 与 Global Search 两种检索策略。
检索结果必须返回：相关文本块、子图路径/实体、来源 dialogue_id、科室。

Phase 6：生成与安全
Prompt 必须包含：
仅基于检索到的知识回答
强制引用原始对话 ID 与科室
医疗免责声明（“本回答仅供参考，不能替代专业医生诊断，请及时就医”）
支持按科室过滤检索。对不确定或超出知识库的问题诚实回答“知识库中暂无相关信息”。

Phase 7：接口与 Demo
提供至少一种交互方式：
CLI 问答脚本或 Streamlit / Gradio Web Demo
Demo 需展示：回答内容、引用来源、使用的检索模式（Local/Global）。

Phase 8：评估与文档
构建至少 20–30 条人工测试问题（覆盖六个科室）。
简单评估：相关性、是否正确引用、是否出现明显幻觉。
更新 README，写明完整复现步骤、环境变量、已知限制。
