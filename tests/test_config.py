"""基础配置测试（Phase 0 自检）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config  # noqa: E402


def test_departments_count():
    assert len(config.DEPARTMENTS) == 6


def test_ensure_dirs_creates_paths():
    config.ensure_dirs()
    assert config.PROCESSED_DIR.exists()
    assert config.EXTRACTED_DIR.exists()
    assert config.LOGS_DIR.exists()


def test_models_configured():
    assert config.DASHSCOPE_LLM_MODEL
    assert config.DASHSCOPE_EMBEDDING_MODEL
    assert config.EMBEDDING_DIMENSION in (768, 1024)


def test_yaml_override(tmp_path, monkeypatch):
    """config.yaml 存在时应覆盖默认值（直接调用加载函数验证）。"""
    import textwrap

    yaml_content = textwrap.dedent("""
        dashscope:
          api_key: "sk-test-key-123"
          llm_model: "qwen-max"
          embedding_model: "text-embedding-v3"
          embedding_dimension: 768
        neo4j:
          uri: "bolt://test:7687"
          user: "testuser"
          password: "testpass"
        sampling:
          target: 100
          seed: 99
          quality_ask_range: [20, 400]
    """).strip()
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text(yaml_content, encoding="utf-8")

    import src.config.config as cfg_mod

    # 用临时 yaml 触发覆盖
    cfg_mod._load_yaml_overrides(yaml_file)
    assert cfg_mod.DASHSCOPE_API_KEY == "sk-test-key-123"
    assert cfg_mod.DASHSCOPE_LLM_MODEL == "qwen-max"
    assert cfg_mod.EMBEDDING_DIMENSION == 768
    assert cfg_mod.NEO4J_URI == "bolt://test:7687"
    assert cfg_mod.NEO4J_PASSWORD == "testpass"
    assert cfg_mod.SAMPLE_TARGET == 100
    assert cfg_mod.SAMPLE_SEED == 99
    assert cfg_mod.SAMPLE_QUALITY_ASK_RANGE == (20, 400)

    # 还原：reload 模块（真实路径无 config.yaml，回到默认值）
    import importlib

    importlib.reload(cfg_mod)
