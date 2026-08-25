"""Phase 5：社区检测与摘要构建脚本。

Leiden 社区检测 → LLM 摘要 → ChromaDB community collection 向量化 → JSON 备份。

用法：
    python scripts/build_communities.py                  # 完整构建
    python scripts/build_communities.py --detect-only    # 仅检测写回，不生成摘要
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 项目根加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import GraphDatabase

from src.config import config
from src.config.logger import logger
from src.graph.community import build_communities, detect_communities


def main() -> None:
    parser = argparse.ArgumentParser(description="社区检测与摘要构建")
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="仅检测写回 community_id，不生成 LLM 摘要",
    )
    args = parser.parse_args()

    driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )

    try:
        driver.verify_connectivity()
        logger.info("Neo4j 连接成功")
    except Exception as e:
        logger.error(f"Neo4j 连接失败: {e}")
        sys.exit(1)

    try:
        if args.detect_only:
            logger.info("仅执行社区检测（不生成摘要）...")
            det = detect_communities(driver)
            logger.info("=== 社区检测完成 ===")
            logger.info(f"  实体总数: {det['n_total_entities']}")
            logger.info(f"  社区数: {det['n_communities']}")
            logger.info(f"  已写回 community_id 实体数: {det['n_entities_assigned']}")
            return

        logger.info("开始社区构建：检测 → 摘要 → 向量化 → JSON 备份...")
        stats = build_communities(driver)
        logger.info("=== 社区构建完成 ===")
        for k, v in stats.items():
            logger.info(f"  {k}: {v}")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
