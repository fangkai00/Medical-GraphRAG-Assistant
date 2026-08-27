# GraphRAG 医疗问答系统

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-00acc1.svg)](https://github.com/langchain-ai/langgraph)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-purple.svg)](https://python.langchain.com/)
[![DashScope](https://img.shields.io/badge/DashScope-Qwen-FF6F00.svg)](https://bailian.console.aliyun.com/)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.20+-008CC1.svg)](https://neo4j.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-FF4136.svg)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)](https://streamlit.io/)
[![Leiden](https://img.shields.io/badge/Leiden-0.10+-9B59B6.svg)](https://github.com/vtraag/leidenalg)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

基于 GraphRAG 思路构建的医疗问答 RAG 系统，采用双层混合检索——Dialogue 层向量（ChromaDB）+ BM25 经 RRF 融合，Local Search 层再与 Neo4j 图谱通道 max 合并去重，通过 LangGraph 工作流实现"查询改写 → 检索 → 引用生成"的端到端问答。覆盖内科、男科、妇产科、肿瘤科、儿科、外科 6 个科室的医患对话数据。

## 核心特性

- **双层混合检索**：Layer 1 向量（ChromaDB）+ BM25（rank_bm25 + jieba）→ RRF 融合（k = RRF_K）；Layer 2 图谱通道（Neo4j 子图，score=0.5 占位）∪ Layer 1 → max 合并去重。图谱通道无相关性分，不入 RRF
- **三种检索模式**：Local（实体链接 + 1-hop 子图）/ Global（社区摘要召回）/ Auto（双跑择优）
- **LangGraph 工作流**：查询改写（指代消解）→ 检索 → 生成
- **生成安全**：强制 `[对话ID]` 引用 + 医疗免责声明 + 知识库外兜底
- **数据规模**：1915 实体 + 300 对话 + 2182 关系 + 38 社区

## 系统架构

```mermaid
graph TB
    subgraph DATA["数据处理 Phase 0-2"]
        Raw["原始科室数据<br/>6 科室 CSV/TXT"]
        Clean["清洗 + 采样<br/>300 条对话"]
        Extract["LLM 实体关系抽取<br/>DashScope qwen-plus"]
    end
    subgraph STORE["存储层"]
        Neo4j[("Neo4j 图谱<br/>1915 实体 · 2182 关系 · 38 社区")]
        Chroma[("ChromaDB 向量<br/>dialogue + entity + community")]
    end
    subgraph RETRIEVE["检索层（双层混合 · 模式择优）"]
        Local["Local Search<br/>图谱通道 ∪ (向量+BM25 RRF 融合)"]
        Global["Global Search<br/>社区摘要向量召回 → 聚合实体"]
        Pick{"模式择优<br/>local/global 直通<br/>auto 取 text_chunks 多者"}
    end
    Gen["答案生成<br/>强制引用 + 免责声明 + 兜底"]
    UI["CLI / Web Demo<br/>Streamlit"]

    Raw --> Clean --> Extract
    Extract --> Neo4j
    Extract --> Chroma
    Neo4j --> Local
    Chroma --> Local
    Chroma --> Global
    Neo4j --> Global
    Local --> Pick
    Global --> Pick
    Pick --> Gen
    Gen --> UI
```

## 端到端流程

```mermaid
flowchart LR
    P0["Phase 0<br/>init_project.py<br/>初始化目录与配置"] --> P1["Phase 1<br/>sample.py<br/>清洗 + 每科室采样 50 条"]
    P1 --> P2["Phase 2<br/>extract.py<br/>LLM 抽取实体关系"]
    P2 --> P3["Phase 3<br/>build_graph.py<br/>Neo4j 图谱构建"]
    P2 --> P4["Phase 4<br/>build_vectors.py<br/>ChromaDB 向量化"]
    P3 --> P5["Phase 5<br/>build_communities.py<br/>Leiden + LLM 摘要"]
    P4 --> P5b["Phase 5b<br/>社区向量化"]
    P5 --> P5b
    P5b --> P6["Phase 6<br/>检索 + 生成"]
    P6 --> P7["Phase 7<br/>qa.py / web_demo.py<br/>问答 Demo"]
    P6 --> P8["Phase 8<br/>evaluate.py<br/>200 用例评估"]
```

## 检索流程（LangGraph 工作流）

```mermaid
flowchart TD
    Q["用户问题"] --> RW["查询改写<br/>指代消解 / 上下文承接"]
    RW --> DISP{"模式分派<br/>local / global / auto"}

    DISP -->|local| LOCAL["Local Search 编排（双层混合）"]
    DISP -->|global| GS["Global Search<br/>社区摘要召回 → 聚合实体 → MENTIONS 反查"]
    DISP -->|auto| PICK

    subgraph L1["Layer 1 · Dialogue 层 RRF 融合（向量 + BM25 同尺度）"]
        V["向量召回<br/>ChromaDB · Top-K"] --> RRF["RRF 融合<br/>score = Σ 1/(k+rank)<br/>k = RRF_K = 60"]
        BM["BM25 召回<br/>rank_bm25 + jieba · Top-K"] --> RRF
        RRF --> HY["hybrid Dialogue 列表<br/>（带 RRF 相关性分）"]
    end

    GRAPH["图谱通道<br/>实体链接 → 1-hop 子图 → MENTIONS 反查<br/>score = 0.5 占位（无相关性分 → 不入 RRF）"]

    subgraph L2["Layer 2 · Local Search 层 max 合并去重"]
        HY --> MERGE["max 合并去重<br/>重合取 max(score)"]
        GRAPH --> MERGE
        MERGE --> LCHUNKS["Local text_chunks"]
    end

    LOCAL --> L1
    LOCAL --> GRAPH
    GS --> GCHUNKS["Global text_chunks"]

    LCHUNKS --> PICK{"结果择优<br/>local: 直通 Local<br/>global: 直通 Global<br/>auto: 双跑后归一化分数择优（二选一，不合并）"}
    GCHUNKS --> PICK
    PICK --> GEN["答案生成<br/>强制 [对话ID] 引用 + 免责声明 + 兜底"]
    GEN --> OUT["输出答案"]
```

## 环境要求

- Python 3.10+、Neo4j 5.x（本地 `bolt://localhost:7687`）、DashScope（通义千问）API Key
- 依赖见 [requirements.txt](requirements.txt)

## 快速启动

```powershell
# 1. 创建环境并安装依赖
conda create -n graphrag python=3.10 -y
conda activate graphrag
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 填写配置：在 src/config/config.py 顶部填 DASHSCOPE_API_KEY 与 NEO4J_PASSWORD
#    或复制 config.yaml.example 为 config.yaml 填真实值（已被 .gitignore 忽略）

# 3. 启动 Neo4j（Desktop / Community Server / Docker 任选）

# 4. 完整复现流水线
python scripts/init_project.py              # Phase 0 初始化
python scripts/sample.py --per-dept 50      # Phase 1 采样 300 条
python scripts/extract.py                   # Phase 2 LLM 抽取（约 ¥4）
python scripts/build_graph.py --clear       # Phase 3 图谱构建
python scripts/build_vectors.py             # Phase 4 向量化
python scripts/build_communities.py         # Phase 5 社区检测 + 摘要
```

## 使用方式

```powershell
# CLI 单次问答
python scripts/qa.py "糖尿病的治疗方案"
python scripts/qa.py "孕妇高血压怎么办" --dept 妇产科
python scripts/qa.py "什么疾病适合透析" --mode global   # auto(默认)/local/global

# CLI 交互式
python scripts/qa.py --interactive

# Web 界面（Streamlit）
streamlit run scripts/web_demo.py

# 评估（200 用例，ID + LLM 语义双轨）
python scripts/evaluate.py
```

输出含：检索模式、命中上下文数、涉及实体、`[对话ID]` 来源标注、医疗免责声明、引用详情。

## 检索模式

| 模式 | 流程 | 适用 |
|---|---|---|
| **Local** | 实体链接 Top5 → 1-hop 子图 + 关系三元组 → MENTIONS 反查 Dialogue → 向量/BM25/hybrid 召回 | 具体单主题问题 |
| **Global** | 社区摘要向量召回 Top5 → 聚合社区实体 → MENTIONS 反查 Dialogue | 宏观/主题类问题 |
| **Auto** | 同时跑 Local + Global，取 `text_chunks` 更多者 | 不确定问题类型 |

- **混合检索（hybrid，默认）**：向量 + BM25 各取 Top-K，RRF 融合 `score(d) = Σ 1/(k + rank_i(d))`，k=60
- **检索模式配置**：`LOCAL_DIALOGUE_MODE`（vector/bm25/hybrid）、`TOP_K_VECTOR=20`、`COMMUNITY_TOP_K=5`

## 项目截图

### Neo4j 知识图谱界面

![Neo4j 知识图谱界面](Neo4j知识图谱界面.png)

### 检索模式展示

![检索模式展示](示例1：展示检索模式.png)

### 页面问答与上下文指代消解

![页面问答与上下文指代消解](示例2：展示页面问答及上下文指代消解等.png)

## 评估结果

测试集 200 条用例（6 科室 × 25 + 跨科室 50），ID 严格匹配 + LLM 语义双轨评估。

| 指标 | 结果 |
|---|---|
| 语义相关率（LLM 评估，high/medium） | 169/200 = **84.5%** |
| 免责声明率 | 200/200 = **100%** |
| 平均综合分（1-5） | **3.46** |
| 答案有依据率 | 113/200 = 56.5% |
| 幻觉率 | 55/200 = 27.5% |

按科室分组（语义相关率）：

| 科室 | 用例数 | 语义相关率 | 平均分 |
|---|---|---|---|
| 男科 | 25 | 23/25 (92%) | 3.96 |
| 外科 | 25 | 23/25 (92%) | 3.88 |
| 儿科 | 25 | 23/25 (92%) | 3.12 |
| 肿瘤科 | 25 | 23/25 (92%) | 2.92 |
| 内科 | 25 | 22/25 (88%) | 3.60 |
| 妇产科 | 25 | 19/25 (76%) | 3.52 |
| 跨科室 | 50 | 36/50 (72%) | 3.32 |

> 评估报告本地生成于 `outputs/`（已被 .gitignore 忽略），可用 `python scripts/evaluate.py` 重新生成。

## 目录结构

```
data/                数据：raw(6科室) / processed(采样) / extracted(抽取产物) / eval(测试集)
                       注：raw 与 processed 已 .gitignore 忽略，需自行采样生成
src/
  config/            配置与日志
  data/              数据加载与采样
  extraction/        LLM 实体关系抽取（LangGraph 工作流）
  graph/             Neo4j 操作 + Leiden 社区检测
  indexing/          Embedder + ChromaDB（FAISS 备用）
  retrieval/         Local/Global Search + BM25 + RRF + dispatcher 分派
  generation/        答案生成（强制引用 + 免责声明）
  workflow/          LangGraph 工作流（rewrite → retrieve → generate）
scripts/             一键脚本：init/sample/extract/build_graph/build_vectors/build_communities/qa/evaluate/web_demo
prompts/             Prompt 模板（extraction/retrieval/generation/rewrite）
outputs/             日志 + ChromaDB 持久化 + 评估报告（.gitignore 忽略，可重新生成）
```

## 检索策略验证

基于 200 条带 ground truth 的标注数据集，通过消融实验量化验证各检索策略的收益，以数据驱动选型决策。实验脚本 [`scripts/eval_retrieval_ablation.py`](scripts/eval_retrieval_ablation.py)，指标为 Recall@5、MRR、平均延迟。

**Dialogue 层融合策略对比**（Recall@5 / MRR）：

| 策略 | Recall@5 | MRR |
|---|---|---|
| 向量单路（ChromaDB） | 0.7500 | 0.7304 |
| BM25（裸 jieba 分词） | 0.5800 | 0.4897 |
| BM25（+ 医学词典，已固化） | 0.6800 | 0.6070 |
| 向量 + BM25（RRF 融合，k=60） | 0.7500 | 0.7167 |

**选型决策**：
- **医学词典固化**：从 Neo4j 实体表加载 1876 个医学实体词注入 jieba 分词，BM25 Recall@5 提升 **+0.10**（0.58→0.68），已作为默认行为集成到 `BM25Retriever`，零额外成本。
- **RRF 融合保留**：在当前数据集上向量单路已接近召回上限，RRF 主要价值在于**对术语精确匹配场景的鲁棒性兜底**——当查询含生僻药名/检查名而向量语义相似度不足时，词典增强的 BM25 通道可补充召回。融合常数 `rrf_k` 可经 config 调节。
- **不引入通用 LLM rerank**：实测通用对话 LLM（qwen-plus）重排 MRR 反降且 +1.1s/条延迟，专业 embedding 模型的排序质量已优于通用 LLM 的相关性判断，未来可探索专用 cross-encoder（如 bge-reranker）。

**检索模式对比**（Recall@5 / 平均延迟）：

| 模式 | Recall@5 | 延迟(ms) |
|---|---|---|
| Local（默认推荐） | 0.6800 | 412 |
| Global | 0.2250 | 425 |
| Auto（归一化择优） | 0.6450 | 806 |

**选型决策**：
- **Local 为默认模式**：具体问诊类问题占主流，Local 的图谱通道 + 向量召回最适配，召回率与延迟均最优。
- **Auto 择优算法优化**：初版按 `text_chunks` 数量择优存在尺度不可比问题（Local RRF 分 ~0.016 量级 vs Global cosine 分 ~0.5 量级），改为 **min-max 归一化 + top-K 分数均值**择优后，Auto Recall@5 从 0.395 提升至 0.645（+0.25），在 ~35% 用例上通过 Global 通路补全 Local 漏召回，适合不确定问题类型的场景。
- **Global 定位**：社区摘要链路擅长宏观/主题类问题，具体问诊召回较弱，作为 Auto 模式的互补通路保留。

## 已知限制

1. **样本规模**：300 条采样对话（每科室 50 条），跨科室问题语义相关率 72%，后续可扩大采样验证规模效应
2. **社区摘要层级**：当前 Leiden 单层 38 社区，未做层级 Map-Reduce 摘要，Global 模式对复杂主题问题的覆盖可进一步提升
3. **Rerank 升级空间**：未引入专用 cross-encoder rerank 模型，MRR 仍有提升潜力

## 免责声明

本系统仅供学习与信息检索用途，回答不能替代专业医生诊断，请及时就医。
