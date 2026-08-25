"""Phase 4：向量化与索引构建脚本（ChromaDB 版）。

从 Neo4j 读取 Dialogue 和 Entity 节点，存入 ChromaDB（自动向量化）。

用法：
    python scripts/build_vectors.py              # 建索引
    python scripts/build_vectors.py --test       # 测试检索
    python scripts/build_vectors.py --stats      # 仅查看统计
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import GraphDatabase

from src.config import config
from src.config.logger import logger
from src.indexing.embedder import get_embedder
from src.indexing.chroma_store import (
    build_dialogue_index,
    build_entity_index,
    get_stats,
    hybrid_search,
    vector_search,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="ChromaDB 向量化与索引构建")
    parser.add_argument("--test", action="store_true", help="测试检索")
    parser.add_argument("--stats", action="store_true", help="仅查看统计")
    args = parser.parse_args()

    if args.stats:
        stats = get_stats()
        logger.info("=== ChromaDB 索引统计 ===")
        for k, v in stats.items():
            logger.info(f"  {k}: {v}")
        return

    if args.test:
        query = "乳腺癌的治疗方案"
        logger.info(f"测试查询: {query}")

        # 向量检索
        results = vector_search(query, top_k=5, node_label="Dialogue")
        logger.info("=== 向量检索结果（top 5）===")
        for i, r in enumerate(results, 1):
            logger.info(f"  [{i}] score={r['score']:.4f} | {r['department']} | {r['title']}")
            logger.info(f"       ask: {r['ask'][:50]}...")

        # 混合检索
        hybrid = hybrid_search(query, keywords=["乳腺癌", "治疗"], top_k=5)
        logger.info("=== 混合检索结果（top 5）===")
        for i, r in enumerate(hybrid, 1):
            src = r.get("source", "?")
            logger.info(f"  [{i}] [{src}] | {r['department']} | {r['title']}")

        return

    # 构建索引
    driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )

    try:
        driver.verify_connectivity()
        logger.info("Neo4j 连接成功")
    except Exception as e:
        logger.error(f"Neo4j 连接失败: {e}")
        sys.exit(1)

    embedder = get_embedder()

    # 1. 向量化 Dialogue
    logger.info("开始向量化 Dialogue 节点 → ChromaDB...")
    n_dialogues = build_dialogue_index(driver, embedder)
    logger.info(f"Dialogue 索引完成: {n_dialogues} 个")

    # 2. 向量化 Entity
    logger.info("开始向量化 Entity 节点 → ChromaDB...")
    n_entities = build_entity_index(driver, embedder)
    logger.info(f"Entity 索引完成: {n_entities} 个")

    driver.close()

    # 3. 统计验证
    stats = get_stats()
    logger.info("=== ChromaDB 索引统计 ===")
    for k, v in stats.items():
        logger.info(f"  {k}: {v}")

    logger.info(f"索引存储目录: {config.CHROMA_DIR}")
    logger.info("完成")


if __name__ == "__main__":
    main()
