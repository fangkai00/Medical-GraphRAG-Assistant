"""采样脚本：从清洗后的全量数据抽样，供 Phase 2 抽取。

用法：
  按比例采样（默认 5 万）：python scripts/sample.py
  临时调整总量          ：python scripts/sample.py --target 30000
  每科室固定数量（验证）：python scripts/sample.py --per-dept 50
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config, setup_logger  # noqa: E402
from src.data import sampler  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="数据采样")
    parser.add_argument("--target", type=int, default=None, help="按比例采样的目标总条数（默认用 config）")
    parser.add_argument("--per-dept", type=int, default=None, help="每科室固定采样条数（小批量验证用）")
    args = parser.parse_args()

    if args.target is not None and args.per_dept is not None:
        raise SystemExit("--target 与 --per-dept 不可同时指定")

    log = setup_logger()
    config.ensure_dirs()
    records = sampler._load_records()

    if args.per_dept is not None:
        log.info(f"采样开始（每科室 {args.per_dept} 条，种子 {config.SAMPLE_SEED}）")
        sampled, stats = sampler.sample_per_dept(records, args.per_dept)
        out_path = config.PROCESSED_DIR / f"medical_dialogues_perdept{args.per_dept}.jsonl"
    else:
        if args.target is not None:
            config.SAMPLE_TARGET = args.target
        log.info(f"采样开始（目标 {config.SAMPLE_TARGET} 条，种子 {config.SAMPLE_SEED}）")
        sampled, stats = sampler.sample_records(records)
        out_path = config.PROCESSED_DIR / config.SAMPLE_OUTPUT_NAME

    from src.data.sampler import save_sampled_jsonl
    out_path = save_sampled_jsonl(sampled, out_path)

    for line in sampler.sample_report(stats).splitlines():
        log.info(line)

    log.info(f"输出文件: {out_path}")
    log.info(f"共写入 {len(sampled)} 条采样记录")
    log.info("采样完成")


if __name__ == "__main__":
    main()
