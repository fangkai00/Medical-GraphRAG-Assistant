"""
全局配置：API Key、模型、Neo4j 连接、路径、检索参数。

加载顺序：
1. 优先读取项目根目录的 config.yaml（用户在此填写密钥等敏感信息）
2. 若不存在 config.yaml，回退到本文件顶部的默认值（占位符需手动改）

config.yaml 已在 .gitignore 中，不会被提交；模板见 config.yaml.example。
"""

from pathlib import Path

# ============ 路径配置（固定，不从 yaml 读） ============
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR              # 原始科室子目录直接位于 data/ 下
PROCESSED_DIR = DATA_DIR / "processed"
EXTRACTED_DIR = DATA_DIR / "extracted"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
CHROMA_DIR = OUTPUTS_DIR / "chroma"      # ChromaDB 持久化目录

# ============ 默认值（无 config.yaml 时使用） ============
DASHSCOPE_API_KEY = "sk-在此填写DashScope密钥"
DASHSCOPE_LLM_MODEL = "qwen-plus"
DASHSCOPE_EMBEDDING_MODEL = "text-embedding-v3"
EMBEDDING_DIMENSION = 1024

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "在此填写Neo4j密码"

TOP_K_VECTOR = 20            # 召回数：10→20，让相关 chunk 更可能进入 LLM 上下文
TOP_K_GRAPH = 10
CHUNK_MAX_CHARS = 600
RRF_K = 60                   # RRF 融合常数（score = Σ 1/(k+rank)），越大对排名差距越不敏感

# Phase 5：社区检测与 Local/Global Search
COMMUNITY_MIN_SIZE = 3        # 小于此实体数的社区丢弃（不值得摘要）
COMMUNITY_TOP_K = 5          # Global Search 召回社区数
LOCAL_ENTITY_TOP_K = 5        # Local Search 实体链接召回数
LOCAL_DIALOGUE_MODE = "hybrid"  # vector / bm25 / hybrid：hybrid = 向量+BM25+RRF 融合

MIN_ASK_LEN = 5
MIN_ANSWER_LEN = 10
GARBAGE_RATIO_THRESHOLD = 0.3

SAMPLE_TARGET = 50000
SAMPLE_MIN_PER_DEPT = 3000
SAMPLE_SEED = 42
SAMPLE_QUALITY_ASK_RANGE = (10, 500)
SAMPLE_QUALITY_ANSWER_RANGE = (30, 2000)
SAMPLE_OUTPUT_NAME = "medical_dialogues_sampled.jsonl"


# ============ 从 config.yaml 覆盖默认值 ============

def _load_yaml_overrides(yaml_path: Path | None = None) -> None:
    """若存在 config.yaml，用它覆盖上方默认值。

    Args:
        yaml_path: 显式指定 yaml 路径（用于测试）；默认按优先级查找：
                   1. PROJECT_ROOT / config.yaml（项目根）
                   2. 本文件同目录 / config.yaml（src/config/）
    """
    global DASHSCOPE_API_KEY, DASHSCOPE_LLM_MODEL, DASHSCOPE_EMBEDDING_MODEL, EMBEDDING_DIMENSION
    global NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
    global TOP_K_VECTOR, TOP_K_GRAPH, CHUNK_MAX_CHARS, RRF_K
    global COMMUNITY_MIN_SIZE, COMMUNITY_TOP_K, LOCAL_ENTITY_TOP_K, LOCAL_DIALOGUE_MODE
    global MIN_ASK_LEN, MIN_ANSWER_LEN, GARBAGE_RATIO_THRESHOLD
    global SAMPLE_TARGET, SAMPLE_MIN_PER_DEPT, SAMPLE_SEED
    global SAMPLE_QUALITY_ASK_RANGE, SAMPLE_QUALITY_ANSWER_RANGE, SAMPLE_OUTPUT_NAME

    if yaml_path is None:
        candidates = [
            PROJECT_ROOT / "config.yaml",
            Path(__file__).parent / "config.yaml",
        ]
        yaml_path = next((p for p in candidates if p.exists()), None)
    if yaml_path is None or not yaml_path.exists():
        return

    import yaml  # 延迟导入，无 yaml 时仍可用默认值

    with yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    ds = cfg.get("dashscope", {})
    if ds.get("api_key"):
        DASHSCOPE_API_KEY = ds["api_key"]
    if ds.get("llm_model"):
        DASHSCOPE_LLM_MODEL = ds["llm_model"]
    if ds.get("embedding_model"):
        DASHSCOPE_EMBEDDING_MODEL = ds["embedding_model"]
    if ds.get("embedding_dimension"):
        EMBEDDING_DIMENSION = int(ds["embedding_dimension"])

    n4 = cfg.get("neo4j", {})
    if n4.get("uri"):
        NEO4J_URI = n4["uri"]
    if n4.get("user"):
        NEO4J_USER = n4["user"]
    if n4.get("password"):
        NEO4J_PASSWORD = n4["password"]

    ret = cfg.get("retrieval", {})
    if "top_k_vector" in ret:
        TOP_K_VECTOR = int(ret["top_k_vector"])
    if "top_k_graph" in ret:
        TOP_K_GRAPH = int(ret["top_k_graph"])
    if "chunk_max_chars" in ret:
        CHUNK_MAX_CHARS = int(ret["chunk_max_chars"])
    if "rrf_k" in ret:
        RRF_K = int(ret["rrf_k"])
    if "community_min_size" in ret:
        COMMUNITY_MIN_SIZE = int(ret["community_min_size"])
    if "community_top_k" in ret:
        COMMUNITY_TOP_K = int(ret["community_top_k"])
    if "local_entity_top_k" in ret:
        LOCAL_ENTITY_TOP_K = int(ret["local_entity_top_k"])
    if "local_dialogue_mode" in ret:
        LOCAL_DIALOGUE_MODE = str(ret["local_dialogue_mode"])

    cl = cfg.get("cleaning", {})
    if "min_ask_len" in cl:
        MIN_ASK_LEN = int(cl["min_ask_len"])
    if "min_answer_len" in cl:
        MIN_ANSWER_LEN = int(cl["min_answer_len"])
    if "garbage_ratio_threshold" in cl:
        GARBAGE_RATIO_THRESHOLD = float(cl["garbage_ratio_threshold"])

    sp = cfg.get("sampling", {})
    if "target" in sp:
        SAMPLE_TARGET = int(sp["target"])
    if "min_per_dept" in sp:
        SAMPLE_MIN_PER_DEPT = int(sp["min_per_dept"])
    if "seed" in sp:
        SAMPLE_SEED = int(sp["seed"])
    if sp.get("quality_ask_range"):
        SAMPLE_QUALITY_ASK_RANGE = tuple(sp["quality_ask_range"])
    if sp.get("quality_answer_range"):
        SAMPLE_QUALITY_ANSWER_RANGE = tuple(sp["quality_answer_range"])
    if sp.get("output_name"):
        SAMPLE_OUTPUT_NAME = sp["output_name"]


_load_yaml_overrides()

# ============ 固定映射（不从 yaml 读） ============
DEPARTMENTS = {
    "内科": "IM_内科",
    "男科": "Andriatria_男科",
    "妇产科": "OAGD_妇产科",
    "肿瘤科": "Oncology_肿瘤科",
    "儿科": "Pediatric_儿科",
    "外科": "Surgical_外科",
}

DEPT_CODES = {
    "内科": "IM",
    "男科": "AN",
    "妇产科": "OB",
    "肿瘤科": "ON",
    "儿科": "PE",
    "外科": "SU",
}

CSV_ENCODING = "gbk"

PATHS = {
    "project_root": PROJECT_ROOT,
    "data": DATA_DIR,
    "raw": RAW_DATA_DIR,
    "processed": PROCESSED_DIR,
    "extracted": EXTRACTED_DIR,
    "outputs": OUTPUTS_DIR,
    "logs": LOGS_DIR,
    "prompts": PROMPTS_DIR,
}


def ensure_dirs() -> None:
    """创建运行所需的目录（幂等）。"""
    for d in (PROCESSED_DIR, EXTRACTED_DIR, OUTPUTS_DIR, LOGS_DIR, PROMPTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


__all__ = [n for n in dir() if n.isupper()]
