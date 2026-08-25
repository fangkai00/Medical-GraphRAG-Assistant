"""Phase 3：基础 Cypher 查询验证脚本。

提供常用查询，验证图谱构建正确性。

用法：
    python scripts/query_graph.py                    # 默认概览
    python scripts/query_graph.py --disease 感冒     # 查某疾病的关联
    python scripts/query_graph.py --dialogue PE_054295  # 查某对话的实体
    python scripts/query_graph.py --department 儿科  # 按科室过滤
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import GraphDatabase

from src.config import config
from src.config.logger import logger


def run_query(driver, title: str, cypher: str, **params) -> None:
    """执行查询并打印结果。"""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")
    result = driver.execute_query(cypher, **params)
    if not result.records:
        print("  （无结果）")
        return
    keys = result.records[0].keys()
    # 表头
    print("  " + " | ".join(f"{k:>12}" for k in keys))
    print("  " + "-" * (16 * len(keys)))
    for rec in result.records[:20]:
        print("  " + " | ".join(f"{str(rec[k])[:12]:>12}" for k in keys))
    if len(result.records) > 20:
        print(f"  ... 共 {len(result.records)} 条（仅显示前 20）")


def main() -> None:
    parser = argparse.ArgumentParser(description="图谱查询验证")
    parser.add_argument("--disease", help="查询某疾病的关联实体与关系")
    parser.add_argument("--dialogue", help="查询某对话提及的实体")
    parser.add_argument("--department", help="按科室过滤对话与实体")
    args = parser.parse_args()

    driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )
    driver.verify_connectivity()

    if args.disease:
        # 查某疾病的关联
        run_query(
            driver,
            f"疾病「{args.disease}」的关联实体",
            """
            MATCH (d) WHERE NOT d:Dialogue AND d.name = $name AND d.type = 'Disease'
            MATCH (d)-[r]-(e) WHERE NOT e:Dialogue AND NOT type(r)='MENTIONS'
            RETURN type(r) AS relation, e.name AS entity, e.type AS entity_type
            ORDER BY relation, entity_type
            """,
            name=args.disease,
        )
        run_query(
            driver,
            f"提及「{args.disease}」的对话",
            """
            MATCH (d) WHERE NOT d:Dialogue AND d.name = $name AND d.type = 'Disease'
            MATCH (d)<-[:MENTIONS]-(diag:Dialogue)
            RETURN diag.id AS dialogue_id, diag.department AS dept,
                   left(diag.ask, 20) AS ask_preview
            LIMIT 10
            """,
            name=args.disease,
        )

    elif args.dialogue:
        # 查某对话的实体
        run_query(
            driver,
            f"对话「{args.dialogue}」提及的实体",
            """
            MATCH (diag:Dialogue {id: $id})-[:MENTIONS]->(e)
            WHERE NOT e:Dialogue
            RETURN e.name AS entity, e.type AS type
            ORDER BY type, entity
            """,
            id=args.dialogue,
        )
        run_query(
            driver,
            f"对话「{args.dialogue}」的实体间关系",
            """
            MATCH (diag:Dialogue {id: $id})-[:MENTIONS]->(h)
            WHERE NOT h:Dialogue
            MATCH (h)-[r]->(t)<-[:MENTIONS]-(diag)
            WHERE NOT t:Dialogue
            RETURN h.name AS head, type(r) AS relation, t.name AS tail
            """,
            id=args.dialogue,
        )

    elif args.department:
        # 按科室过滤
        run_query(
            driver,
            f"科室「{args.department}」的对话数与实体数",
            """
            MATCH (diag:Dialogue {department: $dept})
            WITH collect(diag) AS diags
            UNWIND diags AS d
            MATCH (d)-[:MENTIONS]->(e)
            WHERE NOT e:Dialogue
            RETURN count(DISTINCT d) AS dialogues, count(DISTINCT e) AS entities
            """,
            dept=args.department,
        )
        run_query(
            driver,
            f"科室「{args.department}」的高频实体 TOP 10",
            """
            MATCH (diag:Dialogue {department: $dept})-[:MENTIONS]->(e)
            WHERE NOT e:Dialogue
            RETURN e.name AS entity, e.type AS type, count(*) AS freq
            ORDER BY freq DESC, entity
            LIMIT 10
            """,
            dept=args.department,
        )

    else:
        # 默认概览
        run_query(
            driver,
            "节点类型分布",
            """
            MATCH (n)
            RETURN labels(n)[0] AS label, count(n) AS count
            ORDER BY count DESC
            """,
        )
        run_query(
            driver,
            "关系类型分布",
            """
            MATCH ()-[r]->()
            RETURN type(r) AS type, count(r) AS count
            ORDER BY count DESC
            """,
        )
        run_query(
            driver,
            "实体类型分布",
            """
            MATCH (e) WHERE NOT e:Dialogue
            RETURN e.type AS type, count(e) AS count
            ORDER BY count DESC
            """,
        )
        run_query(
            driver,
            "各科室对话数",
            """
            MATCH (d:Dialogue)
            RETURN d.department AS department, count(d) AS count
            ORDER BY count DESC
            """,
        )
        run_query(
            driver,
            "高频实体 TOP 10",
            """
            MATCH (e)<-[:MENTIONS]-(d:Dialogue)
            WHERE NOT e:Dialogue
            RETURN e.name AS entity, e.type AS type, count(d) AS mentioned_by
            ORDER BY mentioned_by DESC, entity
            LIMIT 10
            """,
        )

    driver.close()


if __name__ == "__main__":
    main()
