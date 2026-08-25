"""Phase 3：知识图谱构建脚本。

将抽取的实体、关系、对话导入 Neo4j。

用法：
    python scripts/build_graph.py                  # 导入默认文件
    python scripts/build_graph.py --clear          # 先清空再导入
    python scripts/build_graph.py --stats-only     # 仅查看统计
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 项目根加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import GraphDatabase
from tqdm import tqdm

from src.config import config
from src.config.logger import logger
from src.graph.loader import build_graph, get_graph_stats, read_jsonl


def clear_graph(driver) -> None:
    """清空图谱所有节点和关系（危险操作，需 --clear 确认）。"""
    logger.warning("正在清空图谱所有数据...")
    # 分批删除避免内存爆炸
    while True:
        result = driver.execute_query(
            "MATCH (n) WITH n LIMIT 10000 DETACH DELETE n RETURN count(*) AS c"
        )
        deleted = result.records[0]["c"]
        if deleted == 0:
            break
        logger.info(f"  已删除 {deleted} 个节点（继续...）")
    logger.info("清空完成")


def main() -> None:
    parser = argparse.ArgumentParser(description="知识图谱构建")
    parser.add_argument("--clear", action="store_true", help="导入前清空图谱")
    parser.add_argument("--stats-only", action="store_true", help="仅查看图谱统计")
    parser.add_argument(
        "--entities", default=str(config.EXTRACTED_DIR / "entities.jsonl"), help="实体文件路径"
    )
    parser.add_argument(
        "--relations", default=str(config.EXTRACTED_DIR / "relations.jsonl"), help="关系文件路径"
    )
    parser.add_argument(
        "--dialogues",
        default=str(config.PROCESSED_DIR / config.SAMPLE_OUTPUT_NAME),
        help="对话文件路径",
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

    if args.stats_only:
        stats = get_graph_stats(driver)
        logger.info("=== 图谱统计 ===")
        for k, v in stats.items():
            logger.info(f"  {k}: {v}")
        driver.close()
        return

    if args.clear:
        clear_graph(driver)

    # 读取数据
    entities_path = Path(args.entities)
    relations_path = Path(args.relations)
    dialogues_path = Path(args.dialogues)

    for p in [entities_path, relations_path, dialogues_path]:
        if not p.exists():
            logger.error(f"文件不存在: {p}")
            sys.exit(1)

    logger.info(f"读取实体: {entities_path}")
    entities = read_jsonl(entities_path)
    logger.info(f"  共 {len(entities)} 个实体记录")

    logger.info(f"读取关系: {relations_path}")
    relations = read_jsonl(relations_path)
    logger.info(f"  共 {len(relations)} 个关系记录")

    logger.info(f"读取对话: {dialogues_path}")
    dialogues = read_jsonl(dialogues_path)
    logger.info(f"  共 {len(dialogues)} 条对话")

    # 导入
    logger.info("开始导入 Neo4j...")
    stats = build_graph(driver, entities, relations, dialogues)

    logger.info("=== 导入完成 ===")
    for k, v in stats.items():
        logger.info(f"  {k}: {v}")

    # 验证
    logger.info("=== 图谱验证 ===")
    actual = get_graph_stats(driver)
    for k, v in actual.items():
        logger.info(f"  {k}: {v}")

    driver.close()
    logger.info("完成")


if __name__ == "__main__":
    main()
