"""
Phase 2 批量实体关系抽取脚本。

用法：
  默认抽取 perdept50 样本：python scripts/extract.py
  指定输入文件            ：python scripts/extract.py --input data/processed/xxx.jsonl
  限制条数（调试）        ：python scripts/extract.py --limit 10
  断点续跑（默认开启）    ：python scripts/extract.py --resume（跳过已处理 id）

输出（data/extracted/）：
  - entities.jsonl         每行一个实体（含 dialogue_id）
  - relations.jsonl        每行一个关系（含 dialogue_id）
  - dialogue_entities.jsonl 每行一条对话的抽取汇总（含 error/status）
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm  # noqa: E402

from src.config import config, setup_logger  # noqa: E402
from src.extraction import pipeline  # noqa: E402

# 输入文件默认顺序：优先 perdept50（最新小批量），其次 5万采样，最后全量
_DEFAULT_INPUTS = [
    config.PROCESSED_DIR / "medical_dialogues_perdept50.jsonl",
    config.PROCESSED_DIR / config.SAMPLE_OUTPUT_NAME,
    config.PROCESSED_DIR / "medical_dialogues.jsonl",
]


def _resolve_input(path: str | None) -> Path:
    if path:
        return Path(path)
    for p in _DEFAULT_INPUTS:
        if p.exists():
            return p
    raise FileNotFoundError(f"未找到输入数据，请先运行 ETL/采样。已尝试: {_DEFAULT_INPUTS}")


def _load_done_ids(dialogue_path: Path) -> set[str]:
    """读取已完成的 dialogue_id（断点续跑）。

    只把 status=ok 的视为已完成，error 的需要重试。
    """
    done: set[str] = set()
    if not dialogue_path.exists():
        return done
    with dialogue_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    done.add(rec["dialogue_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="批量实体关系抽取")
    parser.add_argument("--input", type=str, default=None, help="输入 jsonl 路径")
    parser.add_argument("--limit", type=int, default=None, help="最多处理条数（调试）")
    parser.add_argument("--resume", action="store_true", default=True, help="断点续跑（默认开启）")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="不续跑，从头开始")
    args = parser.parse_args()

    log = setup_logger()
    config.ensure_dirs()

    in_path = _resolve_input(args.input)
    out_dir = config.EXTRACTED_DIR
    ent_path = out_dir / "entities.jsonl"
    rel_path = out_dir / "relations.jsonl"
    dia_path = out_dir / "dialogue_entities.jsonl"

    # 读取输入
    records = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    log.info(f"输入文件: {in_path}（共 {len(records)} 条）")

    if args.limit:
        records = records[: args.limit]
        log.info(f"限制处理 {args.limit} 条")

    # 断点续跑
    done_ids: set[str] = set()
    if args.resume:
        done_ids = _load_done_ids(dia_path)
        if done_ids:
            log.info(f"断点续跑：已处理 {len(done_ids)} 条，将跳过")

    # 续跑时不覆盖已有输出，追加写；非续跑则清空
    ent_mode = "a" if (args.resume and done_ids) else "w"
    rel_mode = "a" if (args.resume and done_ids) else "w"
    dia_mode = "a" if (args.resume and done_ids) else "w"

    success = 0
    failed = 0
    total_ents = 0
    total_rels = 0

    with (
        ent_path.open(ent_mode, encoding="utf-8") as ef,
        rel_path.open(rel_mode, encoding="utf-8") as rf,
        dia_path.open(dia_mode, encoding="utf-8") as df,
    ):
        for rec in tqdm(records, desc="抽取", ncols=80):
            rid = rec.get("id", "")
            if rid in done_ids:
                continue
            try:
                result = pipeline.extract_one(rec)
                # 写实体
                for e in result.entities:
                    ef.write(json.dumps({**e.model_dump(), "dialogue_id": rid}, ensure_ascii=False) + "\n")
                # 写关系
                for r in result.relations:
                    rf.write(json.dumps({**r.model_dump(), "dialogue_id": rid}, ensure_ascii=False) + "\n")
                # 写对话汇总
                df.write(
                    json.dumps(
                        {
                            "dialogue_id": rid,
                            "department": rec.get("department", ""),
                            "entity_count": len(result.entities),
                            "relation_count": len(result.relations),
                            "status": "ok",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                success += 1
                total_ents += len(result.entities)
                total_rels += len(result.relations)
            except Exception as e:  # noqa: BLE001
                log.warning(f"抽取失败 {rid}: {e}")
                df.write(
                    json.dumps(
                        {"dialogue_id": rid, "department": rec.get("department", ""), "status": "error", "error": str(e)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                failed += 1

    log.info("=" * 50)
    log.info("抽取完成")
    log.info(f"成功: {success}  失败: {failed}")
    log.info(f"实体总数: {total_ents}  关系总数: {total_rels}")
    log.info(f"实体输出: {ent_path}")
    log.info(f"关系输出: {rel_path}")
    log.info(f"对话汇总: {dia_path}")


if __name__ == "__main__":
    main()
