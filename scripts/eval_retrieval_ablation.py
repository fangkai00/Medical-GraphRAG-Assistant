"""检索消融实验脚本——用 200 条标注数据集产出数据支撑架构设计论点。

两组实验，仅跑检索（不跑 LLM 生成），省成本：

【实验1】Dialogue 层 RRF 收益（vector / bm25 / hybrid）
  - 调用 retrieve_dialogues(query, top_k, mode) 绕过 Local/Global 编排
  - 指标：Recall@5 / Recall@10 / MRR
  - 论点：RRF 融合优于任一单路

【实验2】Local / Global / Auto 模式对比
  - 调用 pick_retrieval(driver, query, dept, mode)
  - 指标：Recall@5 / MRR / 平均延迟 ms
  - 论点：Auto 用延迟换稳定召回（召回 ≥ max(local, global)，延迟 ≈ local+global）

指标定义：
  Recall@K = |ground_truth ∩ 返回前K| / |ground_truth|
  MRR      = mean(1/rank)，rank=首个命中 ground truth 的排名（从1起），未命中记0
  延迟      = perf_counter 包住单次检索调用的墙钟时间 ms

用法：
    python scripts/eval_retrieval_ablation.py --limit 5 --exp all    # 小样本验证
    python scripts/eval_retrieval_ablation.py --exp all              # 全量 200 条
    python scripts/eval_retrieval_ablation.py --exp 1                # 只跑实验1
    python scripts/eval_retrieval_ablation.py --exp 2                # 只跑实验2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import GraphDatabase

from src.config import config
from src.config.logger import logger
from src.retrieval.dispatcher import pick_retrieval
from src.retrieval.dialogue_retriever import retrieve_dialogues


EVAL_DIR = config.DATA_DIR / "eval"
TESTSET = "test_cases_200.json"


# ------------------ 指标计算 ------------------

def _recall_at_k(retrieved_ids: list[str], ground_truth: set[str], k: int) -> float:
    """Recall@K = |G ∩ R_K| / |G|。ground_truth 为空记 0。"""
    if not ground_truth:
        return 0.0
    topk = retrieved_ids[:k]
    hits = ground_truth & set(topk)
    return len(hits) / len(ground_truth)


def _mrr(retrieved_ids: list[str], ground_truth: set[str]) -> float:
    """MRR = 1/rank，rank 为首个命中 ground truth 的排名（从1起），未命中记0。"""
    if not ground_truth:
        return 0.0
    for rank, did in enumerate(retrieved_ids, 1):
        if did in ground_truth:
            return 1.0 / rank
    return 0.0


def _mean(rows: list[dict], key: str) -> float:
    """某指标均值，空列表记 0。"""
    if not rows:
        return 0.0
    return sum(r[key] for r in rows) / len(rows)


# ------------------ 实验1：vector / bm25 / hybrid ------------------

def run_exp1(cases: list[dict], top_k: int = 10, dict_terms: list[str] | None = None) -> list[dict]:
    """Dialogue 层召回对比（绕过 Local/Global 编排）。

    对比路径：
    - vector / bm25（基准单路）
    - bm25_dict（启用医学词典的 BM25，验证词典是否提升 BM25 独立贡献）
    - hybrid_k{N}（裸 BM25 + vector RRF，多 k 扫描）
    - hybrid_dict_k{N}（词典 BM25 + vector RRF，验证词典+RRF 联合收益）

    retrieve_dialogues 返回项含 dialogue_id 或 id；各路内部已按相关度排序，
    这里再按 score 稳健排序一次后算指标。
    """
    from src.retrieval.sparse_retriever import BM25Retriever, add_medical_terms
    from src.retrieval.dialogue_retriever import _vector_retrieve, _rrf_fuse, _bm25_retrieve

    single_modes = ["vector", "bm25"]
    k_grid = [1, 3, 5, 10, 30, 60]
    has_dict = bool(dict_terms)

    # 关键：add_medical_terms 改的是全局 jieba，会污染所有后续 jieba.cut。
    # 为保证"裸 bm25"纯净，先用裸 jieba 构建裸 BM25 索引实例，建好后索引不再受词典影响；
    # 词典 BM25 用独立实例，在注入词典后构建。
    bare_retriever = BM25Retriever()
    # 触发裸索引构建（用当前未注入词典的 jieba 分词）
    _ = bare_retriever.search("__warmup__", top_k=1)
    logger.info("[exp1] 裸 BM25 索引已构建（未注入词典）")

    dict_retriever = None
    if has_dict:
        add_medical_terms(dict_terms)
        logger.info(f"[exp1] 已注入医学词典 {len(dict_terms)} 词")
        dict_retriever = BM25Retriever()
        _ = dict_retriever.search("__warmup__", top_k=1)
        logger.info("[exp1] 词典 BM25 索引已构建（已注入词典）")

    rows: list[dict] = []

    def _eval_one(case, q, gt, mode, items, k_val=None):
        items_sorted = sorted(
            items, key=lambda x: float(x.get("score") or 0.0), reverse=True
        )
        retrieved = [it.get("dialogue_id") or it.get("id") for it in items_sorted]
        retrieved = [r for r in retrieved if r]
        r5 = _recall_at_k(retrieved, gt, 5)
        r10 = _recall_at_k(retrieved, gt, 10)
        mrr = _mrr(retrieved, gt)
        mode_label = mode if k_val is None else f"{mode}_k{k_val}"
        rows.append({
            "case_id": case["id"], "question": q,
            "department": case.get("department") or "",
            "category": case.get("category", ""), "mode": mode_label,
            "rrf_k": k_val if k_val is not None else "",
            "gt_count": len(gt), "retrieved_count": len(retrieved),
            "recall@5": round(r5, 4), "recall@10": round(r10, 4),
            "mrr": round(mrr, 4),
            "retrieved_ids": "|".join(retrieved),
        })

    for i, case in enumerate(cases, 1):
        q = case["question"]
        gt = set(case.get("relevant_dialogue_ids", []))
        # vector 基准
        try:
            items = _vector_retrieve(q, top_k)
            _eval_one(case, q, gt, "vector", items)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[exp1][{i}/{len(cases)}] {case['id']} vector 失败：{e}")
            rows.append({"case_id": case["id"], "mode": "vector", "rrf_k": "",
                         "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0,
                         "retrieved_count": 0, "error": str(e)})
        # 裸 bm25（用独立 bare_retriever，保证分词纯净）
        try:
            items = bare_retriever.search(q, top_k=top_k)
            _eval_one(case, q, gt, "bm25", items)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[exp1][{i}/{len(cases)}] {case['id']} bm25 失败：{e}")
            rows.append({"case_id": case["id"], "mode": "bm25", "rrf_k": "",
                         "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0,
                         "retrieved_count": 0, "error": str(e)})
        # 词典 bm25
        if has_dict:
            try:
                items = dict_retriever.search(q, top_k=top_k)
                _eval_one(case, q, gt, "bm25_dict", items)
            except Exception as e:  # noqa: BLE001
                logger.error(f"[exp1][{i}/{len(cases)}] {case['id']} bm25_dict 失败：{e}")
                rows.append({"case_id": case["id"], "mode": "bm25_dict", "rrf_k": "",
                             "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0,
                             "retrieved_count": 0, "error": str(e)})
        # hybrid 扫描各 k（裸 bm25 + vector）
        for k_val in k_grid:
            try:
                vec = _vector_retrieve(q, top_k)
                bm = bare_retriever.search(q, top_k=top_k)
                items = _rrf_fuse(vec, bm, k=k_val, top_k=top_k)
                _eval_one(case, q, gt, "hybrid", items, k_val=k_val)
            except Exception as e:  # noqa: BLE001
                logger.error(f"[exp1][{i}/{len(cases)}] {case['id']} hybrid_k{k_val} 失败：{e}")
                rows.append({"case_id": case["id"], "mode": f"hybrid_k{k_val}", "rrf_k": k_val,
                             "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0,
                             "retrieved_count": 0, "error": str(e)})
        # hybrid_dict 扫描各 k（词典 bm25 + vector）
        if has_dict:
            for k_val in k_grid:
                try:
                    vec = _vector_retrieve(q, top_k)
                    bm_dict = dict_retriever.search(q, top_k=top_k)
                    items = _rrf_fuse(vec, bm_dict, k=k_val, top_k=top_k)
                    _eval_one(case, q, gt, "hybrid_dict", items, k_val=k_val)
                except Exception as e:  # noqa: BLE001
                    logger.error(f"[exp1][{i}/{len(cases)}] {case['id']} hybrid_dict_k{k_val} 失败：{e}")
                    rows.append({"case_id": case["id"], "mode": f"hybrid_dict_k{k_val}", "rrf_k": k_val,
                                 "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0,
                                 "retrieved_count": 0, "error": str(e)})
        if i % 20 == 0:
            logger.info(f"[exp1] 进度 {i}/{len(cases)}")
    return rows


# ------------------ 实验2：local / global / auto ------------------

def run_exp2(cases: list[dict], driver, top_k: int = 10) -> list[dict]:
    """三模式对比 + 延迟。

    pick_retrieval 返回的 text_chunks 在 local/global 下原始未按 score 排序
    （local 是 graph+retrieved 拼接，global 是 chunk_map 插入序），
    算 MRR 前必须先按 score 降序排序，否则排名失真。
    """
    modes = ["local", "global", "auto"]
    rows: list[dict] = []
    for i, case in enumerate(cases, 1):
        q = case["question"]
        dept = case.get("department")
        gt = set(case.get("relevant_dialogue_ids", []))
        for mode in modes:
            t0 = time.perf_counter()
            try:
                result = pick_retrieval(driver, q, dept, mode)
            except Exception as e:  # noqa: BLE001
                latency_ms = (time.perf_counter() - t0) * 1000
                logger.error(f"[exp2][{i}/{len(cases)}] {case['id']} {mode} 失败：{e}")
                rows.append({
                    "case_id": case["id"], "mode": mode,
                    "recall@5": 0.0, "mrr": 0.0, "latency_ms": round(latency_ms, 1),
                    "retrieved_count": 0, "error": str(e),
                })
                continue
            latency_ms = (time.perf_counter() - t0) * 1000
            chunks = result.get("text_chunks", [])
            # 关键：按 score 降序后再算 MRR/Recall（local/global 原始未排序）
            sorted_chunks = sorted(
                chunks, key=lambda c: float(c.get("score") or 0.0), reverse=True
            )
            retrieved = [c.get("dialogue_id") for c in sorted_chunks]
            retrieved = [r for r in retrieved if r]
            r5 = _recall_at_k(retrieved, gt, 5)
            mrr = _mrr(retrieved, gt)
            rows.append({
                "case_id": case["id"], "question": q,
                "department": dept or "",
                "category": case.get("category", ""), "mode": mode,
                "gt_count": len(gt), "retrieved_count": len(retrieved),
                "recall@5": round(r5, 4), "mrr": round(mrr, 4),
                "latency_ms": round(latency_ms, 1),
                "retrieved_ids": "|".join(retrieved),
            })
        if i % 20 == 0:
            logger.info(f"[exp2] 进度 {i}/{len(cases)}")
    return rows


# ------------------ 实验3：LLM rerank ------------------

def run_exp3(cases: list[dict], top_k: int = 10) -> list[dict]:
    """LLM rerank 收益验证。

    对两个 base 召回做 LLM 重排，对比 rerank 前后 MRR：
    - vector：vector 单路 top-K（最强召回基座）
    - hybrid_dict_k1：词典 BM25 + vector RRF（k=1，实验1 最优融合配置）

    每条用例对每个 base 产出两行：rerank 前（原序）+ rerank 后（LLM 重排）。
    LLM 失败时 rerank 后 = 原序，降级不阻断。
    """
    from src.retrieval.dialogue_retriever import _vector_retrieve, _rrf_fuse
    from src.retrieval.sparse_retriever import BM25Retriever, add_medical_terms, load_medical_terms_from_neo4j
    from src.retrieval.llm_rerank import llm_rerank
    from src.extraction.llm import get_llm
    from neo4j import GraphDatabase

    # 建词典 BM25 实例（实验3 直接用词典版，因实验1 已证词典更优）
    driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )
    try:
        driver.verify_connectivity()
        dict_terms = load_medical_terms_from_neo4j(driver)
    finally:
        driver.close()
    add_medical_terms(dict_terms)
    logger.info(f"[exp3] 已注入医学词典 {len(dict_terms)} 词")
    dict_retriever = BM25Retriever()
    _ = dict_retriever.search("__warmup__", top_k=1)  # 触发建索引

    llm = get_llm()
    logger.info("[exp3] LLM 已就绪")

    bases = ["vector", "hybrid_dict_k1"]
    rows: list[dict] = []

    def _eval_row(case, q, gt, base, reranked, is_rerank, latency_ms=None):
        retrieved = [c.get("dialogue_id") or c.get("id") for c in reranked]
        retrieved = [r for r in retrieved if r]
        r5 = _recall_at_k(retrieved, gt, 5)
        r10 = _recall_at_k(retrieved, gt, 10)
        mrr = _mrr(retrieved, gt)
        rows.append({
            "case_id": case["id"], "question": q,
            "department": case.get("department") or "",
            "category": case.get("category", ""), "base": base,
            "rerank": "yes" if is_rerank else "no",
            "gt_count": len(gt), "retrieved_count": len(retrieved),
            "recall@5": round(r5, 4), "recall@10": round(r10, 4),
            "mrr": round(mrr, 4),
            "rerank_latency_ms": round(latency_ms, 1) if latency_ms else "",
            "retrieved_ids": "|".join(retrieved),
        })

    for i, case in enumerate(cases, 1):
        q = case["question"]
        gt = set(case.get("relevant_dialogue_ids", []))
        for base in bases:
            # 召回（base 候选）
            try:
                if base == "vector":
                    cands = _vector_retrieve(q, top_k)
                else:  # hybrid_dict_k1
                    vec = _vector_retrieve(q, top_k)
                    bm = dict_retriever.search(q, top_k=top_k)
                    cands = _rrf_fuse(vec, bm, k=1, top_k=top_k)
            except Exception as e:  # noqa: BLE001
                logger.error(f"[exp3][{i}/{len(cases)}] {case['id']} {base} 召回失败：{e}")
                continue
            # rerank 前（原序，按 score 降序兜底）
            cands_sorted = sorted(
                cands, key=lambda x: float(x.get("score") or 0.0), reverse=True
            )
            _eval_row(case, q, gt, base, cands_sorted, is_rerank=False)
            # rerank 后
            t0 = time.perf_counter()
            try:
                reranked = llm_rerank(q, cands_sorted, llm=llm)
            except Exception as e:  # noqa: BLE001
                logger.error(f"[exp3][{i}/{len(cases)}] {case['id']} {base} rerank 失败：{e}")
                reranked = cands_sorted  # 降级
            latency_ms = (time.perf_counter() - t0) * 1000
            _eval_row(case, q, gt, base, reranked, is_rerank=True, latency_ms=latency_ms)
        if i % 10 == 0:
            logger.info(f"[exp3] 进度 {i}/{len(cases)}")
    return rows


# ------------------ 报告生成 ------------------

def _build_report(rows1: list[dict], rows2: list[dict], n_cases: int, rows3: list[dict] | None = None) -> str:
    """生成 Markdown 汇总报告，含论点对照。"""
    lines = [
        "# 检索消融实验报告",
        "",
        f"> 数据集：{TESTSET}（{n_cases} 条用例） | 仅跑检索，不含 LLM 生成。",
        f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    # ---- 实验1 ----
    if rows1:
        by_mode: dict[str, list[dict]] = defaultdict(list)
        for r in rows1:
            by_mode[r["mode"]].append(r)
        lines += [
            "## 实验1：Dialogue 层 RRF 收益 + k 扫描 + 医学词典对比",
            "",
            "### 基准单路",
            "",
            "| 模式 | Recall@5 | Recall@10 | MRR | 样本数 |",
            "|---|---|---|---|---|",
        ]
        summary1 = {}
        for mode in ["vector", "bm25", "bm25_dict"]:
            rs = by_mode.get(mode, [])
            n = len(rs)
            if n == 0:
                continue
            r5 = _mean(rs, "recall@5")
            r10 = _mean(rs, "recall@10")
            mrr = _mean(rs, "mrr")
            summary1[mode] = {"r5": r5, "r10": r10, "mrr": mrr}
            lines.append(f"| {mode} | {r5:.4f} | {r10:.4f} | {mrr:.4f} | {n} |")
        # 收集所有 hybrid_k{N} 和 hybrid_dict_k{N}，按 k 升序
        k_modes = []
        for m in by_mode:
            if m.startswith("hybrid_dict_k"):
                try:
                    k_modes.append((int(m.split("_k")[1]), m, "dict"))
                except (ValueError, IndexError):
                    continue
            elif m.startswith("hybrid_k"):
                try:
                    k_modes.append((int(m.split("_k")[1]), m, "bare"))
                except (ValueError, IndexError):
                    continue
        k_modes.sort(key=lambda x: x[0])
        has_dict = any(t == "dict" for _, _, t in k_modes)
        if k_modes:
            lines += [
                "",
                "### hybrid 在不同 RRF k 下（裸 BM25 vs 词典 BM25）",
                "",
            ]
            if has_dict:
                lines += [
                    "| RRF k | hybrid Recall@5 | hybrid MRR | hybrid_dict Recall@5 | hybrid_dict MRR | 样本数 |",
                    "|---|---|---|---|---|---|",
                ]
            else:
                lines += [
                    "| RRF k | Recall@5 | Recall@10 | MRR | 样本数 |",
                    "|---|---|---|---|---|",
                ]
        best_k = None
        best_k_r5 = -1.0
        best_dict_k = None
        best_dict_k_r5 = -1.0
        # 按 k 聚合（同 k 的 bare 和 dict 一行）
        k_set = sorted({k for k, _, _ in k_modes})
        for k_val in k_set:
            bare_m = f"hybrid_k{k_val}"
            dict_m = f"hybrid_dict_k{k_val}"
            bare_rs = by_mode.get(bare_m, [])
            dict_rs = by_mode.get(dict_m, [])
            if not bare_rs and not dict_rs:
                continue
            n = len(bare_rs) or len(dict_rs)
            if bare_rs:
                b_r5 = _mean(bare_rs, "recall@5")
                b_mrr = _mean(bare_rs, "mrr")
                summary1[bare_m] = {"r5": b_r5, "mrr": b_mrr, "k": k_val}
                if b_r5 > best_k_r5 or (b_r5 == best_k_r5 and best_k is None):
                    best_k_r5 = b_r5
                    best_k = k_val
            if dict_rs:
                d_r5 = _mean(dict_rs, "recall@5")
                d_mrr = _mean(dict_rs, "mrr")
                summary1[dict_m] = {"r5": d_r5, "mrr": d_mrr, "k": k_val}
                if d_r5 > best_dict_k_r5 or (d_r5 == best_dict_k_r5 and best_dict_k is None):
                    best_dict_k_r5 = d_r5
                    best_dict_k = k_val
            if has_dict:
                b_r5 = b_r5 if bare_rs else 0.0
                b_mrr = b_mrr if bare_rs else 0.0
                d_r5 = d_r5 if dict_rs else 0.0
                d_mrr = d_mrr if dict_rs else 0.0
                lines.append(
                    f"| {k_val} | {b_r5:.4f} | {b_mrr:.4f} | {d_r5:.4f} | {d_mrr:.4f} | {n} |"
                )
            else:
                b_r10 = _mean(bare_rs, "recall@10") if bare_rs else 0.0
                lines.append(f"| {k_val} | {b_r5:.4f} | {b_r10:.4f} | {b_mrr:.4f} | {n} |")
        lines.append("")
        # 论点对照1：词典是否提升 BM25 独立贡献
        if "bm25" in summary1 and "bm25_dict" in summary1:
            b = summary1["bm25"]
            bd = summary1["bm25_dict"]
            delta = bd["r5"] - b["r5"]
            verdict_dict = "成立" if delta > 0 else "不成立"
            lines += [
                f"**论点对照①**：医学词典是否提升 BM25 独立召回（bm25_dict vs bm25）",
                f"- Recall@5 差值：{delta:+.4f}（bm25={b['r5']:.4f} → bm25_dict={bd['r5']:.4f}）",
                f"- 结论：词典收益论点 **{verdict_dict}**"
                + ("（词典显著提升 BM25 召回）" if verdict_dict == "成立"
                   else "（词典未提升 BM25 召回，分词非瓶颈）"),
                "",
            ]
        # 论点对照2：词典+RRF 是否跑赢 vector
        best_overall = None
        best_overall_r5 = -1.0
        for cand_k in [best_k, best_dict_k]:
            if cand_k is None:
                continue
            for prefix in ["hybrid_k", "hybrid_dict_k"]:
                key = f"{prefix}{cand_k}"
                if key in summary1 and summary1[key]["r5"] > best_overall_r5:
                    best_overall_r5 = summary1[key]["r5"]
                    best_overall = key
        if best_overall and "vector" in summary1:
            v = summary1["vector"]
            h = summary1[best_overall]
            delta_r5 = h["r5"] - v["r5"]
            delta_mrr = h["mrr"] - v["mrr"]
            verdict = "成立" if (delta_r5 > 0 or delta_mrr > 0) else "不成立"
            lines += [
                f"**论点对照②**：最优配置 {best_overall} vs vector 单路（Recall@5={v['r5']:.4f}）",
                f"- Recall@5 差值：{delta_r5:+.4f}",
                f"- MRR 差值：{delta_mrr:+.4f}",
                f"- 结论：RRF 收益论点 **{verdict}**"
                + ("（hybrid 终于跑赢 vector）" if verdict == "成立"
                   else "（hybrid 仍未跑赢 vector，BM25 即便加词典也无独立贡献，建议方向B LLM rerank）"),
                "",
            ]
        lines.append("")

    # ---- 实验2 ----
    if rows2:
        by_mode2: dict[str, list[dict]] = defaultdict(list)
        for r in rows2:
            by_mode2[r["mode"]].append(r)
        lines += [
            "## 实验2：Local / Global / Auto 模式对比",
            "",
            "| 模式 | Recall@5 | MRR | 平均延迟(ms) | 样本数 |",
            "|---|---|---|---|---|",
        ]
        summary2 = {}
        for mode in ["local", "global", "auto"]:
            rs = by_mode2.get(mode, [])
            n = len(rs)
            if n == 0:
                continue
            r5 = _mean(rs, "recall@5")
            mrr = _mean(rs, "mrr")
            lat = _mean(rs, "latency_ms")
            summary2[mode] = {"r5": r5, "mrr": mrr, "lat": lat}
            lines.append(
                f"| {mode} | {r5:.4f} | {mrr:.4f} | {lat:.1f} | {n} |"
            )
        lines.append("")
        # 论点对照
        if "auto" in summary2 and "local" in summary2 and "global" in summary2:
            a = summary2["auto"]
            loc = summary2["local"]
            glo = summary2["global"]
            max_single_r5 = max(loc["r5"], glo["r5"])
            sum_lat = loc["lat"] + glo["lat"]
            recall_ok = a["r5"] >= max_single_r5
            latency_ok = a["lat"] >= 0.9 * sum_lat  # auto 含 local+global 串行
            verdict = "成立" if (recall_ok and latency_ok) else "部分成立/不成立"
            lines += [
                f"**论点对照**：Auto 用延迟换稳定召回",
                f"- Auto Recall@5={a['r5']:.4f} vs max(local, global)={max_single_r5:.4f} → "
                + ("Auto ≥ 单路最佳 ✓" if recall_ok else "Auto < 单路最佳 ✗"),
                f"- Auto 延迟={a['lat']:.1f}ms vs (local+global)={sum_lat:.1f}ms → "
                + ("延迟≈二者之和 ✓" if latency_ok else "延迟未达二者之和（可能并行/缓存）"),
                f"- 结论：用延迟换稳定召回论点 **{verdict}**",
                "",
            ]

    # ---- 实验3 ----
    if rows3:
        # 按 (base, rerank) 分组
        by_br: dict[tuple, list[dict]] = defaultdict(list)
        for r in rows3:
            by_br[(r["base"], r["rerank"])].append(r)
        lines += [
            "## 实验3：LLM rerank 收益验证",
            "",
            "对 base 召回的 top-K 候选用 LLM 语义重排，对比 rerank 前后 MRR。",
            "",
            "| base | rerank | Recall@5 | Recall@10 | MRR | 平均rerank延迟(ms) | 样本数 |",
            "|---|---|---|---|---|---|---|",
        ]
        summary3 = {}
        for base in ["vector", "hybrid_dict_k1"]:
            for rr in ["no", "yes"]:
                rs = by_br.get((base, rr), [])
                n = len(rs)
                if n == 0:
                    continue
                r5 = _mean(rs, "recall@5")
                r10 = _mean(rs, "recall@10")
                mrr = _mean(rs, "mrr")
                lat_rs = [r for r in rs if r.get("rerank_latency_ms") != ""]
                lat = _mean(lat_rs, "rerank_latency_ms") if lat_rs else 0.0
                summary3[(base, rr)] = {"r5": r5, "r10": r10, "mrr": mrr, "lat": lat}
                lines.append(
                    f"| {base} | {rr} | {r5:.4f} | {r10:.4f} | {mrr:.4f} | {lat:.1f} | {n} |"
                )
        lines.append("")
        # 论点对照：rerank 是否提升 MRR（对每个 base 分别对照）
        for base in ["vector", "hybrid_dict_k1"]:
            before = summary3.get((base, "no"))
            after = summary3.get((base, "yes"))
            if before and after:
                delta_mrr = after["mrr"] - before["mrr"]
                delta_r5 = after["r5"] - before["r5"]
                verdict = "成立" if delta_mrr > 0 else "不成立"
                lines += [
                    f"**论点对照（{base}）**：LLM rerank 是否提升排名质量",
                    f"- MRR：{before['mrr']:.4f} → {after['mrr']:.4f}（{delta_mrr:+.4f}）",
                    f"- Recall@5：{before['r5']:.4f} → {after['r5']:.4f}（{delta_r5:+.4f}，rerank 不改召回集合，理论应=0）",
                    f"- rerank 延迟：{after['lat']:.1f}ms/条",
                    f"- 结论：LLM rerank 收益论点 **{verdict}**"
                    + ("（rerank 显著提升 MRR）" if verdict == "成立"
                       else "（rerank 未提升 MRR，LLM 重排质量未超原排序）"),
                    "",
                ]
        # 终极对照：rerank 后的 base 是否跑赢裸 vector
        v_rerank = summary3.get(("vector", "yes"))
        v_bare = summary3.get(("vector", "no"))
        if v_rerank and v_bare:
            delta = v_rerank["mrr"] - v_bare["mrr"]
            lines += [
                f"**终极对照**：vector+rerank vs 裸 vector",
                f"- MRR：{v_bare['mrr']:.4f} → {v_rerank['mrr']:.4f}（{delta:+.4f}）",
                f"- 结论：" + ("rerank 让 vector 突破原天花板 ✓" if delta > 0
                               else "rerank 未突破 vector 原排序"),
                "",
            ]

    lines += [
        "## 说明",
        "- 实验1 的 hybrid 只融合 vector+bm25（Dialogue 层 RRF），不含图谱通道，正是 RRF 收益的隔离验证。",
        "- 实验2 的 text_chunks 已按 score 降序排序后再算 MRR（local/global 原始未排序）。",
        "- auto 模式内部串行跑 local+global 后取 text_chunks 多者（见 dispatcher.py:42-44），延迟含二者。",
        "- 实验3 的 LLM rerank 不改召回集合，只重排顺序，故 Recall 理论不变、只看 MRR 变化。",
        "- 失败用例的指标记 0，样本数 = 成功跑通的用例数。",
    ]
    return "\n".join(lines)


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
    parser = argparse.ArgumentParser(description="检索消融实验（仅跑检索，省 LLM 成本）")
    parser.add_argument("--exp", choices=["1", "2", "3", "all"], default="1",
                        help="实验组：1=RRF收益 2=模式对比 3=LLM rerank all=全部（默认先单独跑实验1）")
    parser.add_argument("--limit", type=int, help="只跑前 N 条（小样本验证）")
    parser.add_argument("--top_k", type=int, default=10, help="召回数（默认 10）")
    parser.add_argument("--bm25_dict", action="store_true",
                        help="启用医学词典 BM25 对比（从 Neo4j 拉实体名喂 jieba）")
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
    logger.info(f"消融实验：{n_cases} 条用例，exp={args.exp}，top_k={args.top_k}，bm25_dict={args.bm25_dict}")

    rows1: list[dict] = []
    rows2: list[dict] = []
    rows3: list[dict] = []

    if args.exp in ("1", "all"):
        # 启用医学词典时从 Neo4j 拉实体名
        dict_terms = None
        if args.bm25_dict:
            from src.retrieval.sparse_retriever import load_medical_terms_from_neo4j
            driver_tmp = GraphDatabase.driver(
                config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
            )
            try:
                driver_tmp.verify_connectivity()
                dict_terms = load_medical_terms_from_neo4j(driver_tmp)
                logger.info(f"从 Neo4j 拉取医学词典 {len(dict_terms)} 词")
            finally:
                driver_tmp.close()
        logger.info("=== 实验1：vector / bm25 / bm25_dict / hybrid(k 扫描) / hybrid_dict(k 扫描) ===")
        rows1 = run_exp1(cases, top_k=args.top_k, dict_terms=dict_terms)
        csv1 = config.OUTPUTS_DIR / "ablation_exp1.csv"
        _write_csv(rows1, csv1)
        logger.info(f"实验1 CSV：{csv1}")
        # 终端摘要
        by_m = defaultdict(list)
        for r in rows1:
            by_m[r["mode"]].append(r)
        print("\n=== 实验1 摘要（k 扫描 + 词典对比） ===")
        print(f"{'mode':<16}{'Recall@5':>10}{'Recall@10':>11}{'MRR':>8}")
        for m in ["vector", "bm25", "bm25_dict"]:
            rs = by_m.get(m, [])
            if rs:
                print(f"{m:<16}{_mean(rs,'recall@5'):>10.4f}"
                      f"{_mean(rs,'recall@10'):>11.4f}{_mean(rs,'mrr'):>8.4f}")
        # hybrid_k{N} 和 hybrid_dict_k{N} 按 k 升序，同 k 并排
        k_modes = sorted(
            [(int(m.split('_k')[1]), m) for m in by_m
             if m.startswith('hybrid_k') and not m.startswith('hybrid_dict_')],
            key=lambda x: x[0],
        )
        for k_val, m in k_modes:
            rs = by_m.get(m, [])
            md = f"hybrid_k{k_val}"
            if rs:
                print(f"{md:<16}{_mean(rs,'recall@5'):>10.4f}"
                      f"{_mean(rs,'recall@10'):>11.4f}{_mean(rs,'mrr'):>8.4f}")
            if args.bm25_dict:
                md2 = f"hybrid_dict_k{k_val}"
                rs2 = by_m.get(md2, [])
                if rs2:
                    print(f"{md2:<16}{_mean(rs2,'recall@5'):>10.4f}"
                          f"{_mean(rs2,'recall@10'):>11.4f}{_mean(rs2,'mrr'):>8.4f}")

    if args.exp in ("2", "all"):
        logger.info("=== 实验2：local / global / auto ===")
        driver = GraphDatabase.driver(
            config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
        )
        try:
            driver.verify_connectivity()
        except Exception as e:  # noqa: BLE001
            logger.error(f"Neo4j 连接失败：{e}")
            sys.exit(1)
        try:
            rows2 = run_exp2(cases, driver, top_k=args.top_k)
        finally:
            driver.close()
        csv2 = config.OUTPUTS_DIR / "ablation_exp2.csv"
        _write_csv(rows2, csv2)
        logger.info(f"实验2 CSV：{csv2}")
        by_m2 = defaultdict(list)
        for r in rows2:
            by_m2[r["mode"]].append(r)
        print("\n=== 实验2 摘要 ===")
        print(f"{'mode':<8}{'Recall@5':>10}{'MRR':>8}{'latency(ms)':>13}")
        for m in ["local", "global", "auto"]:
            rs = by_m2.get(m, [])
            if rs:
                print(f"{m:<8}{_mean(rs,'recall@5'):>10.4f}"
                      f"{_mean(rs,'mrr'):>8.4f}{_mean(rs,'latency_ms'):>13.1f}")

    if args.exp in ("3", "all"):
        logger.info("=== 实验3：LLM rerank 收益验证 ===")
        rows3 = run_exp3(cases, top_k=args.top_k)
        csv3 = config.OUTPUTS_DIR / "ablation_exp3.csv"
        _write_csv(rows3, csv3)
        logger.info(f"实验3 CSV：{csv3}")
        # 终端摘要
        by_br = defaultdict(list)
        for r in rows3:
            by_br[(r["base"], r["rerank"])].append(r)
        print("\n=== 实验3 摘要（LLM rerank） ===")
        print(f"{'base':<18}{'rerank':>8}{'Recall@5':>10}{'MRR':>8}{'lat(ms)':>9}")
        for base in ["vector", "hybrid_dict_k1"]:
            for rr in ["no", "yes"]:
                rs = by_br.get((base, rr), [])
                if rs:
                    lat_rs = [r for r in rs if r.get("rerank_latency_ms") != ""]
                    lat = _mean(lat_rs, "rerank_latency_ms") if lat_rs else 0.0
                    print(f"{base:<18}{rr:>8}{_mean(rs,'recall@5'):>10.4f}"
                          f"{_mean(rs,'mrr'):>8.4f}{lat:>9.1f}")

    # 汇总报告
    report_path = config.OUTPUTS_DIR / "ablation_report.md"
    report = _build_report(rows1, rows2, n_cases, rows3=rows3 if rows3 else None)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"报告：{report_path}")
    print(f"\n报告：{report_path}")


if __name__ == "__main__":
    main()
