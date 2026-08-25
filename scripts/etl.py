"""Phase 1 一键 ETL 脚本：清洗 -> 输出 jsonl -> 打印统计报告。

用法：python scripts/etl.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import setup_logger  # noqa: E402
from src.data import loader  # noqa: E402


def main() -> None:
    log = setup_logger()
    log.info("Phase 1 数据清洗开始")

    records, stats, out_path = loader.run_etl()

    report = loader.stats_report(records, stats)
    for line in report.splitlines():
        log.info(line)

    log.info(f"输出文件: {out_path}")
    log.info(f"共写入 {len(records)} 条记录")
    log.info("Phase 1 数据清洗完成")


if __name__ == "__main__":
    main()
