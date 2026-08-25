"""Phase 0 验证脚本：创建目录、初始化日志、检查原始数据、打印配置摘要。

用法：python scripts/init_project.py
"""

import sys
from pathlib import Path

# 将项目根目录加入 sys.path，便于直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config, setup_logger  # noqa: E402


def main() -> None:
    config.ensure_dirs()
    log = setup_logger()

    log.info("Phase 0 项目初始化开始")
    log.info(f"项目根目录: {config.PROJECT_ROOT}")
    log.info(f"科室数量: {len(config.DEPARTMENTS)} -> {list(config.DEPARTMENTS.keys())}")

    # 校验原始数据目录
    log.info("原始数据目录检查:")
    for dept, folder in config.DEPARTMENTS.items():
        p = config.RAW_DATA_DIR / folder
        log.info(f"  [{'OK' if p.exists() else 'MISSING'}] {dept} -> {folder}")

    print("\n=== 配置摘要 ===")
    print(f"项目根目录 : {config.PROJECT_ROOT}")
    print(f"LLM 模型   : {config.DASHSCOPE_LLM_MODEL}")
    print(f"Embedding  : {config.DASHSCOPE_EMBEDDING_MODEL} (dim={config.EMBEDDING_DIMENSION})")
    print(f"Neo4j      : {config.NEO4J_URI} (user={config.NEO4J_USER})")
    print(f"处理输出   : {config.PROCESSED_DIR}")
    print(f"抽取输出   : {config.EXTRACTED_DIR}")
    print(f"日志目录   : {config.LOGS_DIR}")
    print(
        "\nPhase 0 初始化完成。"
        "请确认 src/config/config.py 中的 DASHSCOPE_API_KEY 与 NEO4J_PASSWORD 已填写。"
    )
    log.info("Phase 0 项目初始化完成")


if __name__ == "__main__":
    main()
