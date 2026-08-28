"""加权融合消融实验——验证「vector 加权 > BM25」是否跑赢 vector 单路。

背景：实验1 RRF 融合即便 k=1 仍输给 vector 单路（MRR 0.7250 vs 0.7304）。
RRF 只用 rank 不用 score，丢失了 vector 的相关性强度信息。
本实验尝试「归一化 + 加权求和」替代 RRF：
  score(d) = w_vec * norm(vec_score(d)) + w_bm * norm(bm_score(d))

支持两种归一化（--norm 参数切换）：
- minmax：(s-min)/(max-min)，把分数压到 [0,1]，对离群点敏感
- zscore：(s-μ)/σ，均值 0 标准差 1，对极端分数更鲁棒但允许负值

仅跑检索，省 LLM 成本；不影响生产代码。
输出：outputs/ablation_weighted_{norm}.csv（已被 .gitignore 忽略）

用法：
    python scripts/eval_weighted_fuse.py --limit 5            # 小样本验证
    python scripts/eval_weighted_fuse.py --norm zscore         # z-score 全量
    python scripts/eval_weighted_fuse.py --norm minmax        # min-max 全量
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import GraphDatabase

from src.config import config
from src.config.logger import logger
from src.retrieval.sparse_retriever import (
    BM25Retriever,
    add_medical_terms,
    load_medical_terms_from_neo4j,
)
from src.retrieval.dialogue_retriever import _vector_retrieve
# 复用实验1的指标和路径，保证可比
from scripts.eval_retrieval_ablation import (
    _recall_at_k,
    _mrr,
    _mean,
    EVAL_DIR,
    TESTSET,
)


# ------------------ 加权融合核心 ------------------

def _minmax_norm_scores(items: list[dict]) -> dict[str, float]:
    """对一路召回的 top-K 做 min-max 归一化，返回 {dialogue_id: norm_score}。

    归一化在 top-K 内做：max→1，min→0。单元素或全相同分时归一化为 1（保留原序）。
    没召回到的文档视为 0（不在此 dict 中，后续加权按 0 处理）。
    """
    if not items:
        return {}
    scores = [float(it.get("score") or 0.0) for it in items]
    smin, smax = min(scores), max(scores)
    out: dict[str, float] = {}
    for it, s in zip(items, scores):
        did = it.get("dialogue_id") or it.get("id")
        if did is None:
            continue
        if smax - smin < 1e-9:
            out[did] = 1.0
        else:
            out[did] = (s - smin) / (smax - smin)
    return out


def _zscore_norm_scores(items: list[dict]) -> dict[str, float]:
    """对一路召回的 top-K 做 z-score 归一化，返回 {dialogue_id: norm_score}。

    z = (s - μ) / σ（总体方差，分母 n）。结果均值 0 标准差 1，允许负值。
    全相同分（σ=0）时归一化为 0（等价于均值，避免除零）。
    没召回到的文档不在此 dict 中——后续加权时按 0 处理，
    在 z-score 语义下相当于"未知分数用均值估计"，与 min-max 的"按 0 处理"
    语义略有差异（min-max 下 0 是最低分），但便于横向对比两种归一化策略。
    """
    if not items:
        return {}
    scores = [float(it.get("score") or 0.0) for it in items]
    n = len(scores)
    mean = sum(scores) / n
    var = sum((s - mean) ** 2 for s in scores) / n
    std = var ** 0.5
    out: dict[str, float] = {}
    for it, s in zip(items, scores):
        did = it.get("dialogue_id") or it.get("id")
        if did is None:
            continue
        if std < 1e-9:
            out[did] = 0.0
        else:
            out[did] = (s - mean) / std
    return out


_NORM_FN = {
    "minmax": _minmax_norm_scores,
    "zscore": _zscore_norm_scores,
}


def _weighted_fuse(
    vec: list[dict],
    bm: list[dict],
    w_vec: float,
    top_k: int,
    norm: str = "minmax",
) -> list[dict]:
    """加权融合：归一化 + 加权求和。

    score(d) = w_vec * norm_vec(d) + (1-w_vec) * norm_bm(d)
    缺失项按 0 处理（另一路没召回到）。
    元数据从 vec/bm 合并，vec 覆盖 bm（vec 字段更全）。
    """
    w_bm = 1.0 - w_vec
    norm_fn = _NORM_FN.get(norm, _minmax_norm_scores)
    nv = norm_fn(vec)
    nb = norm_fn(bm)
    all_ids = set(nv) | set(nb)
    # 元数据：bm 先填，vec 覆盖（vec 字段更全，含 full_text 等）
    meta: dict[str, dict] = {}
    for it in bm:
        did = it.get("dialogue_id") or it.get("id")
        if did and did not in meta:
            meta[did] = dict(it)
    for it in vec:
        did = it.get("dialogue_id") or it.get("id")
        if did:
            meta[did] = dict(it)
    scored = []
    for did in all_ids:
        s = w_vec * nv.get(did, 0.0) + w_bm * nb.get(did, 0.0)
        scored.append((did, s))
    # 稳定排序：分数降序（同分时由 all_ids 集合顺序决定，不显式打破）
    scored.sort(key=lambda x: x[1], reverse=True)
    out: list[dict] = []
    for did, s in scored[:top_k]:
        item = dict(meta.get(did, {"dialogue_id": did}))
        item["dialogue_id"] = did
        item["score"] = s
        item["source"] = "weighted"
        out.append(item)
    return out


# ------------------ 实验主流程 ------------------

W_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # 1.0 = vector 单路（归一化后等价）


def run_weighted_exp(
    cases: list[dict],
    top_k: int = 10,
    dict_terms: list[str] | None = None,
    norm: str = "minmax",
) -> list[dict]:
    """加权融合实验：vector / bm25_dict / weighted(w_vec 扫描)。"""
    if dict_terms:
        add_medical_terms(dict_terms)
        logger.info(f"[weighted] 注入医学词典 {len(dict_terms)} 词")
    dict_retriever = BM25Retriever()
    _ = dict_retriever.search("__warmup__", top_k=1)  # 触发建索引
    logger.info(f"[weighted] 词典 BM25 索引已构建，norm={norm}")

    rows: list[dict] = []

    def _eval_one(case, q, gt, mode, items, w_val=None):
        items_sorted = sorted(
            items, key=lambda x: float(x.get("score") or 0.0), reverse=True
        )
        retrieved = [it.get("dialogue_id") or it.get("id") for it in items_sorted]
        retrieved = [r for r in retrieved if r]
        r5 = _recall_at_k(retrieved, gt, 5)
        r10 = _recall_at_k(retrieved, gt, 10)
        mrr = _mrr(retrieved, gt)
        mode_label = mode if w_val is None else f"weighted_w{w_val:.1f}"
        rows.append({
            "case_id": case["id"], "question": q,
            "department": case.get("department") or "",
            "category": case.get("category", ""), "mode": mode_label,
            "w_vec": w_val if w_val is not None else "",
            "norm": norm,
            "gt_count": len(gt), "retrieved_count": len(retrieved),
            "recall@5": round(r5, 4), "recall@10": round(r10, 4),
            "mrr": round(mrr, 4),
            "retrieved_ids": "|".join(retrieved),
        })

    for i, case in enumerate(cases, 1):
        q = case["question"]
        gt = set(case.get("relevant_dialogue_ids", []))
        # vector 基线
        try:
            vec = _vector_retrieve(q, top_k)
            _eval_one(case, q, gt, "vector", vec)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[{i}/{len(cases)}] {case['id']} vector 失败：{e}")
            vec = []
        # bm25_dict 基线
        try:
            bm = dict_retriever.search(q, top_k=top_k)
            _eval_one(case, q, gt, "bm25_dict", bm)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[{i}/{len(cases)}] {case['id']} bm25_dict 失败：{e}")
            bm = []
        # weighted 各权重
        for w_val in W_GRID:
            try:
                items = _weighted_fuse(vec, bm, w_vec=w_val, top_k=top_k, norm=norm)
                _eval_one(case, q, gt, "weighted", items, w_val=w_val)
            except Exception as e:  # noqa: BLE001
                logger.error(f"[{i}/{len(cases)}] {case['id']} weighted_w{w_val:.1f} 失败：{e}")
        if i % 20 == 0:
            logger.info(f"[weighted] 进度 {i}/{len(cases)}")
    return rows


# ------------------ CSV 写入 ------------------

def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ------------------ 主入口 ------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="加权融合消融实验（归一化 + 加权求和，仅跑检索）"
    )
    parser.add_argument("--limit", type=int, help="只跑前 N 条（小样本验证）")
    parser.add_argument("--top_k", type=int, default=10, help="召回数（默认 10）")
    parser.add_argument(
        "--norm",
        choices=["minmax", "zscore"],
        default="zscore",
        help="归一化方法：zscore(默认) | minmax",
    )
    args = parser.parse_args()

    test_path = EVAL_DIR / TESTSET
    if not test_path.exists():
        logger.error(f"测试集不存在：{test_path}")
        sys.exit(1)
    with open(test_path, "r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    if args.limit:
        cases = cases[: args.limit]
    n_cases = len(cases)
    logger.info(f"加权融合实验：{n_cases} 条用例，top_k={args.top_k}，norm={args.norm}")

    # 从 Neo4j 拉医学词典（与生产代码一致）
    dict_terms = None
    driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )
    try:
        driver.verify_connectivity()
        dict_terms = load_medical_terms_from_neo4j(driver)
        logger.info(f"从 Neo4j 拉取医学词典 {len(dict_terms)} 词")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Neo4j 不可用，BM25 仅用 SYNONYM_DICT：{e}")
    finally:
        driver.close()

    rows = run_weighted_exp(cases, top_k=args.top_k, dict_terms=dict_terms, norm=args.norm)
    csv_path = config.OUTPUTS_DIR / f"ablation_weighted_{args.norm}.csv"
    _write_csv(rows, csv_path)
    logger.info(f"CSV：{csv_path}")

    # 终端摘要
    by_m: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_m[r["mode"]].append(r)
    norm_label = {"minmax": "min-max", "zscore": "z-score"}[args.norm]
    print(f"\n=== 加权融合摘要（{norm_label} 归一化 + 加权求和） ===")
    print(f"{'mode':<16}{'Recall@5':>10}{'Recall@10':>11}{'MRR':>8}")
    base_modes = ["vector", "bm25_dict"]
    w_modes = [f"weighted_w{w:.1f}" for w in W_GRID]
    for m in base_modes + w_modes:
        rs = by_m.get(m, [])
        if rs:
            print(f"{m:<16}{_mean(rs, 'recall@5'):>10.4f}"
                  f"{_mean(rs, 'recall@10'):>11.4f}{_mean(rs, 'mrr'):>8.4f}")

    # 论点对照
    v_r5 = _mean(by_m.get("vector", []), "recall@5") if by_m.get("vector") else 0.0
    v_mrr = _mean(by_m.get("vector", []), "mrr") if by_m.get("vector") else 0.0
    print(f"\nvector 基线：Recall@5={v_r5:.4f}, MRR={v_mrr:.4f}")
    print(f"\n各权重下 weighted 相对 vector 差值（norm={args.norm}）：")
    print(f"{'w_vec':>6}{'Recall@5':>12}{'delta_R@5':>11}{'MRR':>10}{'delta_MRR':>12}{'verdict':>10}")
    for w in W_GRID:
        m = f"weighted_w{w:.1f}"
        rs = by_m.get(m, [])
        if not rs:
            continue
        wr5 = _mean(rs, "recall@5")
        wmrr = _mean(rs, "mrr")
        dr5 = wr5 - v_r5
        dmrr = wmrr - v_mrr
        verdict = "OK" if (dr5 > 0 or dmrr > 0) else "X"
        print(f"{w:>6.1f}{wr5:>12.4f}{dr5:>+11.4f}{wmrr:>10.4f}{dmrr:>+12.4f}{verdict:>10}")


if __name__ == "__main__":
    main()
