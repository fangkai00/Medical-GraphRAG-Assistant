# GraphRAG 医疗问答系统 — 规格说明 (Spec)

## 1. 项目概述

基于自研 GraphRAG 架构 + Neo4j 图数据库，构建覆盖 6 个科室（内科、男科、妇产科、肿瘤科、儿科、外科）的医疗问答 RAG 系统。通过 Streamlit 提供 Web 问答界面，结合知识图谱检索与向量检索，提升医疗问答的准确性与可解释性。

### 1.1 目标 (Goals)
- 构建统一医疗知识图谱，融合 6 科室问答数据。将原始表格对话数据转化为高质量 知识图谱 + 向量索引。
- 实现「图谱检索 + 向量检索」混合召回的 GraphRAG 问答流程。支持 Local Search（局部子图检索）与 Global Search（社区摘要全局检索）。
- 回答时强制引用原始对话来源，并优先同科室数据。
- 提供 Streamlit Web 界面，支持自然语言提问与答案溯源展示
- 支持图谱可视化浏览，提升答案可解释性
- 代码结构清晰、可扩展、可复现，方便后续接入更多科室或真实业务。
- 支持增量构建，方便数据更新。

### 1.2 非目标 (Non-Goals)
- 不做诊断/处方等医疗决策（仅做信息检索与知识问答）
- 不对接实时医院 HIS/EMR 系统
- 不做多模态（影像/检验单）处理
- 不追求生产级高并发部署
- 不做传统 RAG（纯向量）基线对比评测
- 不实现真实患者身份识别或在线问诊系统。
- 不替代专业医生诊断（必须加免责声明）。
- 不追求超大规模分布式部署（先以单机/小集群可跑通为准）。
- 不做复杂的多轮对话状态管理（首期以单轮问答为主）。

## 2. 技术栈

| 层级 | 选型 | 说明 |
|------|------|------|
| LLM | 阿里 DashScope（通义千问 Qwen 系列） | 统一走 DashScope API；具体模型名在 config 顶部配置，暂不锁定 | 
| Embedding | DashScope `text-embedding-v3` | 统一走 DashScope；注：非严格 BGE，为 DashScope 自家 GTE 系中文模型，dimension 可选 1024/768 |
| 编排框架 | LangGraph | 工作流编排（抽取/检索/生成分阶段状态图），LLM 用 `ChatTongyi`(LangChain 社区封装) |
| 图数据库 | Neo4j | 存储实体、关系、问答节点；本地部署（Desktop/Server/Docker 待定） |
| 向量库 | ChromaDB | 独立向量检索库，SQLite 持久化，元数据内置管理；存储到 outputs/chroma/ |
| Web 框架 | Streamlit | 问答界面 + 图谱可视化 |
| 语言 | Python 3.10+ | Conda 环境管理 |

> 说明：经讨论，LLM 与 Embedding 统一使用用户惯用的 DashScope 调用，避免维护多套 SDK。原 BGE 方案由 DashScope text-embedding-v3 替代。整体工作流编排使用 LangGraph（StateGraph 状态图），LLM 访问层使用 LangChain 的 ChatTongyi 封装，参考 `reference/hybrid_doc_advisor_langgraph.py` 的懒初始化与节点函数模式。

## 3. 数据说明

### 3.1 数据源
位于 `data/` 下 6 个科室子目录，CSV 格式，字段统一为：

```
department,title,ask,answer
```

- `department`：科室名（中文）
- `title`：问题标题
- `ask`：完整问题描述
- `answer`：医生回答
- 编码：GBK（读取时需指定 encoding）

### 3.2 数据规模
| 科室 | 文件 | 量级 |
|------|------|------|
| 内科 IM | 内科5000-33000.csv | ~2.8w |
| 男科 Andriatria | 男科5-13000.csv | ~1.3w |
| 妇产科 OAGD | 妇产科6-28000.csv | ~2.8w |
| 肿瘤科 Oncology | 肿瘤科5-10000.csv | ~1w |
| 儿科 Pediatric | 儿科5-14000.csv | ~1.4w |
| 外科 Surgical | 外科5-14000.csv | ~1.4w |

### 3.3 数据处理
将六个科室表格合并为一张统一表。
新增字段：id（唯一标识）、source_file、cleaned_ask、cleaned_answer、full_text（ask + answer 拼接）。
基础清洗：去重、去除空值/过短回复、统一标点与空白字符、处理明显乱码。
输出格式：data/processed/medical_dialogues.jsonl（每行一条完整记录）。

## 4. 系统架构

```
┌─────────────────────────────────────────────────────┐
│                   Streamlit Web UI                   │
│         (问答交互 / 答案溯源 / 图谱可视化)            │
└───────────────────────┬─────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────┐
│                   查询引擎层 (Query)                  │
│  意图识别 → 实体链接 → 图谱检索 + 向量检索 → 重排 → LLM 生成 │
└───────┬───────────────────────────────────┬─────────┘
        │                                   │
┌───────▼───────────────┐       ┌───────────▼───────────┐
│   Neo4j 知识图谱       │       │   向量索引 (DashScope) │
│ 实体/关系/社区/问答节点 │       │  问答块向量检索补充     │
└───────▲───────────────┘       └───────────▲───────────┘
        │                                   │
┌───────┴───────────────────────────────────┴─────────┐
│                 索引构建层 (Build)                     │
│  数据清洗 → 分块 → LLM 抽取实体关系 → 入图 → 向量化     │
└─────────────────────────────────────────────────────┘
```

## 5. 知识图谱 Schema（混合模式）

### 5.1 预定义核心实体类型（spec 与 task 合并）
| 类型 | 说明 | 示例 |
|------|------|------|
| `Disease` 疾病 | 疾病/诊断名 | 高血压、糖尿病 |
| `Symptom` 症状 | 临床症状 | 头晕、多饮多尿 |
| `Drug` 药物 | 药品 | 降压药、胰岛素 |
| `Examination` 检查 | 检查/检验项（原 `Exam` 统一为此命名） | 血糖、血压测量 |
| `Treatment` 治疗方案 | 非药物疗法/治法 | 透析、手术、饮食控制 |
| `Department` 科室 | 科室归属 | 内科、儿科 |
| `Population` 人群 | 人群特征：性别/年龄段/诱因/好发人群（合并 task 的 `PatientFeature`） | 孕妇、老人、儿童、男性 |

### 5.2 预定义核心关系（spec 与 task 取并集）
| 关系 | 方向 | 说明 |
|------|------|------|
| `CAUSES` / `INDUCES` | X→Disease | 病因/诱因 |
| `HAS_SYMPTOM` | Disease→Symptom | 伴随症状（与 `MANIFESTS_AS` 近义，实现可二选一） |
| `MANIFESTS_AS` | Disease→Symptom | 表现为症状 |
| `EXAMINED_BY` | Disease→Examination | 检查项（与 `DIAGNOSED_BY` 近义，可二选一） |
| `DIAGNOSED_BY` | Disease→Examination | 诊断检查 |
| `TREATED_BY` | Disease→Drug/Treatment | 治疗药物/方案 |
| `BELONGS_TO` | Disease→Department | 所属科室（合并 task 的 `BELONGS_TO_DEPARTMENT`） |
| `COMMON_IN` | Disease→Population | 好发人群 |
| `APPLICABLE_TO` | Drug→Population | 药物适用人群 |
| `CONTRAINDICATED` | Drug→Population | 药物禁忌人群 |
| `RELATED_TO` | Entity→Entity | 通用关联（兜底） |

### 5.3 开放扩展
- 允许 LLM 抽取预定义之外的实体/关系，类型标记为 `Other`，经统计后再决定是否纳入核心 Schema
- 每个 QA 对作为一个 `QAPair` 节点入图，与抽取出的实体建立 `MENTIONS` 关系，保证答案可溯源

## 6. 功能需求

### 6.1 索引构建 (Build)
- **F1 数据加载**：读取 6 科室 CSV（GBK），统一清洗、去重、字段校验
- **F2 分块**：以单条 QA 为基本单位（title+ask 合并为问题文本）
- **F3 实体关系抽取**：调用 LLM，按混合 Schema 抽取实体与关系（few-shot + 严格 JSON 输出，pydantic 校验）
- **F3b 实体归一化**：同义词合并（简单词典 + LLM 辅助），消除"高血压/高血压病"等异名同指
- **F4 入图**：写入 Neo4j，建立实体节点、关系、QAPair 节点及 MENTIONS 边
- **F5 向量化**：DashScope text-embedding-v3 对 QA 文本向量化，写入 ChromaDB（cosine 空间）
- **F6 增量构建**：支持指定科室/数量小批量构建，便于调试
- **F6b 社区检测与摘要**：Leiden 算法对实体图划分子图社区，LLM 为每个社区生成摘要（供 Global Search 使用）

### 6.2 查询问答 (Query)
- **F7 实体链接**：从用户问题抽取实体并在图中匹配
- **F8a Local Search**：局部子图检索，沿关系扩展相关实体、关联 QAPair（多跳）
- **F8b Global Search**：基于社区摘要的全局检索，回答跨实体/宏观问题
- **F9 向量检索**：DashScope embedding 检索 Top-K 相似 QAPair 作为补充召回
- **F9b 科室过滤**：检索支持按科室过滤，优先召回同科室数据
- **F10 融合重排**：合并图谱+向量召回结果去重排序
- **F11 答案生成**：将召回上下文送 LLM 生成最终答案；强制引用来源 dialogue_id + 科室；含医疗免责声明（见 1.2）；超出知识库时诚实回答"暂无相关信息"
- **F12 溯源展示**：答案附带引用的 QA 来源、相关实体/子图、使用的检索模式（Local/Global）

### 6.3 Web 界面 (UI)
- **F13 问答页**：输入框 + 答案区 + 引用来源列表 + 检索模式标识
- **F14 图谱浏览页**：选择实体查看其邻居关系（Neo4j 可视化或 pyvis）
- **F15 构建管理页**：触发/查看索引构建进度（可选）

### 6.4 评估 (Eval)
- **F16 测试集构建**：构建 20–30 条人工测试问题，覆盖六个科室
- **F17 评估指标**：相关性、引用正确性、是否出现明显幻觉

## 7. 非功能需求
- **编码规范**：统一 UTF-8；读 CSV 显式指定 GBK
- **配置管理**：API key、模型名、Neo4j 连接信息集中在代码顶部配置区
- **镜像源**：pip 安装使用国内镜像（清华/阿里云）
- **可复现**：构建过程记录日志，支持断点续跑
- **容错**：LLM 抽取失败的单条记录跳过并记录，不中断整体构建

## 8. 目录结构（建议）
```
GraphRAG-learn/
├── data/
│   ├── raw/                    # 原始五个科室文件
│   ├── processed/              # 清洗后的 jsonl
│   └── extracted/              # 实体关系抽取结果
├── src/
│   ├── config/                 # 配置与 schema
│   ├── data/                   # 数据加载与清洗
│   ├── extraction/             # 实体关系抽取
│   ├── graph/                  # Neo4j 操作与社区检测
│   ├── indexing/               # Embedding 与向量库
│   ├── retrieval/              # Local / Global Search
│   ├── generation/             # 回答生成
│   └── app/                    # CLI 或 Web Demo
├── scripts/                    # 一键运行脚本（etl.py, build_graph.py, ...）
├── tests/                      # 基础单元测试
├── prompts/                    # 所有 Prompt 模板
├── requirements.txt
├── .env.example
├── docker-compose.yml          # 可选
├── README.md
└── sepc.md                     # 本文件
```

## 9. 里程碑
| 阶段 | 内容 | 产出 |
|------|------|------|
| M1 | 环境搭建 + 数据加载 + 单科室小批量跑通抽取入图 | 图谱雏形 |
| M2 | 全量 6 科室构建 + 向量化 | 完整图谱+向量索引 |
| M3 | 检索+生成链路打通 | 端到端问答 |
| M4 | Streamlit 界面 + 溯源 + 图谱可视化 | 可用 Web 系统 |
| M5 | 评估测试 + 调优 + 文档 | 评估报告 + 最终交付 |

## 10. 待确认 / 开放问题
- [ ] Neo4j 本地部署具体方式：Desktop / Community Server / Docker？
- [ ] DashScope 具体模型名：LLM 用 qwen-plus / qwen-max / qwen-turbo？（影响成本与质量，建议先用 qwen-plus）
- [ ] Embedding dimension 选 1024 还是 768？
- [ ] 抽取阶段是否需要人工抽检校验集？

> 已确认：LLM/Embedding 统一走 DashScope；不做传统 RAG 基线对比（列为非目标）。
