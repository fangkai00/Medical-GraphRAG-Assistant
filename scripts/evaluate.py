"""Phase 8：评估脚本（task.md Phase 8）—— ID 指标 + LLM 语义评估双轨。

对 data/eval/test_cases_*.json 中的每条用例跑完整 qa 链路，
两套指标并行评估：

【ID 指标】（严格匹配，参考用）
- recall_hit：是否召回 relevant_dialogue_ids 中任一
- citation_hit：答案是否含 [对话ID] 引用且 ID 在 expected_ids 中
- has_disclaimer：是否带医疗免责声明
- fallback_correct：兜底正确性
- hallucination_risk：误答/漏答

【LLM 语义指标】（主要指标，更贴近真实质量）
- relevance：答案与问题的相关度 high/medium/low/none
- grounded：答案主要观点是否有召回对话支撑
- hallucination：是否存在召回对话外的具体陈述（编造）
- fallback_correct：兜底正确性（语义判断）
- score：综合评分 1-5
- reason：简要理由

输出：
- outputs/eval_report_<stem>.md：Markdown 汇总报告
- outputs/eval_results_<stem>.csv：每条用例详细 CSV

用法：
    python scripts/evaluate.py --testset test_cases_200.json
    python scripts/evaluate.py --testset test_cases_200.json --no-llm   # 跳过 LLM 评估省成本
    python scripts/evaluate.py --limit 5                                 # 只跑前 5 条
    python scripts/evaluate.py --case T04                                  # 只跑指定用例
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import GraphDatabase

from src.config import config
from src.config.logger import logger
from src.retrieval.dispatcher import pick_retrieval
from src.generation.answer import generate_answer, DISCLAIMER

try:
    from src.extraction.llm import get_llm
    _HAS_LLM = True
except Exception:  # noqa: BLE001
    _HAS_LLM = False


EVAL_DIR = config.DATA_DIR / "eval"

# LLM 评估 prompt 模板
_LLM_EVAL_PROMPT = """你是医疗问答系统评估员。基于以下信息评估系统回答的质量。

【用户问题】
{question}

【系统回答】
{answer}

【系统召回的对话（前5条）】
{context}

请评估以下维度，输出严格 JSON：
{{
  "relevance": "high|medium|low|none",
  "grounded": true|false,
  "hallucination": true|false,
  "fallback_correct": true|false,
  "score": 1-5,
  "reason": "50字内简要理由"
}}

维度说明：
- relevance：答案与问题的相关度（high=直接回答 / medium=部分相关 / low=边缘相关 / none=完全无关）
- grounded：答案主要观点是否有召回对话支撑（无召回对话时=false）
- hallucination：是否存在召回对话中没有的具体陈述（如编造药物/检查/病因）
- fallback_correct：该兜底时是否正确兜底（问题超出知识库范围时回答"暂无相关信息"）
- score：5=完美, 4=良好, 3=一般, 2=有缺陷, 1=严重错误

只输出 JSON，不要其他文字。"""


def _extract_cited_ids(answer: str) -> list[str]:
    """从答案中提取所有 [XXX_数字] 形式的对话 ID 引用。"""
    return re.findall(r"\[([A-Z]{2}_\d+)\]", answer)


def _safe_json_parse(text: str) -> list | dict | None:
    """容错 JSON 解析：剥离 markdown 代码块和前后噪声。"""
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if m:
        text = m.group(1)
    s_arr = text.find("[")
    s_obj = text.find("{")
    if s_arr == -1 and s_obj == -1:
        return None
    if s_arr == -1:
        start, end = s_obj, text.rfind("}")
    elif s_obj == -1:
        start, end = s_arr, text.rfind("]")
    else:
        if s_arr < s_obj:
            start, end = s_arr, text.rfind("]")
        else:
            start, end = s_obj, text.rfind("}")
    snippet = text[start : end + 1]
    try:
        return json.loads(snippet)
    except Exception:
        return None


def _evaluate_id_metrics(case: dict, result: dict, gen: dict) -> dict:
    """ID 严格匹配指标（参考用）。"""
    answer = gen.get("answer", "")
    cited_ids = set(_extract_cited_ids(answer))
    retrieved_ids = {c.get("dialogue_id") for c in result.get("text_chunks", [])}
    expected_ids = set(case.get("relevant_dialogue_ids", []))
    expected_has_info = case.get("expected_has_info", True)

    recall_hit = bool(expected_ids & retrieved_ids) if expected_ids else False
    citation_hit = bool(expected_ids & cited_ids) if expected_ids else False
    has_disclaimer = DISCLAIMER in answer
    is_fallback = "知识库中暂无相关信息" in answer
    if not expected_has_info:
        fallback_correct = is_fallback
        hallucination_risk = not is_fallback
    else:
        fallback_correct = not is_fallback
        hallucination_risk = is_fallback

    return {
        "recall_hit": recall_hit,
        "citation_hit": citation_hit,
        "has_disclaimer": has_disclaimer,
        "fallback_correct_id": fallback_correct,
        "hallucination_risk_id": hallucination_risk,
    }


def _evaluate_llm_metrics(case: dict, result: dict, gen: dict, llm) -> dict:
    """LLM 语义评估指标（主要）。"""
    answer = gen.get("answer", "")
    chunks = result.get("text_chunks", [])[:5]
    context_parts = []
    for i, c in enumerate(chunks, 1):
        ans_text = (c.get("answer") or "")[:300]
        context_parts.append(
            f"[{i}] id={c.get('dialogue_id')} dept={c.get('department')}\n"
            f"标题: {c.get('title') or ''}\n"
            f"问: {c.get('ask') or ''}\n"
            f"答: {ans_text}"
        )
    context = "\n\n".join(context_parts) if context_parts else "（无召回对话）"

    prompt = _LLM_EVAL_PROMPT.format(
        question=case["question"],
        answer=answer,
        context=context,
    )
    try:
        resp = llm.invoke(prompt)
        text = resp.content if hasattr(resp, "content") else str(resp)
        parsed = _safe_json_parse(text)
        if not isinstance(parsed, dict):
            return _default_llm_metrics(parse_failed=True)
        return {
            "relevance": parsed.get("relevance", "unknown"),
            "grounded": bool(parsed.get("grounded", False)),
            "hallucination": bool(parsed.get("hallucination", False)),
            "fallback_correct_llm": bool(parsed.get("fallback_correct", False)),
            "score": int(parsed.get("score", 0) or 0),
            "reason": parsed.get("reason", "")[:80],
            "parse_failed": False,
        }
    except Exception as e:
        logger.warning(f"  LLM 评估失败: {e}")
        return _default_llm_metrics(parse_failed=True)


def _default_llm_metrics(parse_failed: bool = False) -> dict:
    return {
        "relevance": "unknown",
        "grounded": False,
        "hallucination": True,
        "fallback_correct_llm": False,
        "score": 0,
        "reason": "LLM 评估失败" if parse_failed else "",
        "parse_failed": parse_failed,
    }


def _evaluate_one(case: dict, result: dict, gen: dict, llm) -> dict:
    """合并 ID + LLM 指标。"""
    row = {
        "case_id": case["id"],
        "question": case["question"],
        "department": case.get("department") or "",
        "category": case.get("category", ""),
        "mode": gen.get("mode", ""),
        "retrieved_count": len(result.get("text_chunks", [])),
        "answer_preview": gen.get("answer", "")[:200].replace("\n", " "),
    }
    row.update(_evaluate_id_metrics(case, result, gen))
    if llm is not None:
        row.update(_evaluate_llm_metrics(case, result, gen, llm))
    else:
        row.update(_default_llm_metrics(parse_failed=True))
    return row


def _is_bad_case(r: dict) -> bool:
    """badcase 判定：LLM 评分 ≤2 或存在幻觉（与报告"待改进用例"口径一致）。"""
    try:
        sc = r.get("score", 5)
        sc = float(sc) if sc is not None else 5.0
    except (TypeError, ValueError):
        sc = 5.0
    return sc <= 2 or bool(r.get("hallucination"))


# CSV 中需还原为 bool 的字段（写入时为 True/False 字符串）
_CSV_BOOL_FIELDS = {
    "recall_hit", "citation_hit", "has_disclaimer", "fallback_correct_id",
    "hallucination_risk_id", "grounded", "hallucination",
    "fallback_correct_llm", "parse_failed",
}
# 真实 LLM 语义评估产出的 relevance 取值（用于区分 has_llm / --no-llm 运行）
_LLM_RELEVANCE_VALUES = {"high", "medium", "low", "none"}


def _load_rows_from_csv(csv_path: Path) -> tuple[list[dict], bool]:
    """从已有评估结果 CSV 重新加载 rows（用于 --regenerate）。

    将 CSV 字符串字段还原为 _build_report 所需的 bool/int 类型；
    同时推断 has_llm（是否存在真实 LLM 语义评估，而非 --no-llm 的默认占位值）。
    """
    rows: list[dict] = []
    has_llm = False
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            # 剥离 BOM 前缀（utf-8-sig 已去 BOM，但首字段名可能仍残留 \ufeff）
            r = {k.lstrip("\ufeff"): v for k, v in raw.items()}
            for k in _CSV_BOOL_FIELDS:
                if k in r:
                    r[k] = str(r[k]).strip().lower() in ("true", "1", "yes", "t", "✓")
            if r.get("score") not in (None, ""):
                try:
                    r["score"] = int(float(r["score"]))
                except (TypeError, ValueError):
                    r["score"] = 0
            if str(r.get("relevance", "")).strip().lower() in _LLM_RELEVANCE_VALUES:
                has_llm = True
            rows.append(r)
    return rows, has_llm


def _build_report(rows: list[dict], cases_count: int, has_llm: bool) -> str:
    """生成 Markdown 汇总报告。"""
    total = len(rows)
    if total == 0:
        return "（无评估结果）"

    # ID 指标
    n_recall = sum(1 for r in rows if r["recall_hit"])
    n_cite = sum(1 for r in rows if r["citation_hit"])
    n_disc = sum(1 for r in rows if r["has_disclaimer"])
    n_fallback_id = sum(1 for r in rows if r["fallback_correct_id"])
    n_hallu_id = sum(1 for r in rows if r["hallucination_risk_id"])

    lines = [
        "# Phase 8 评估报告",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 用例总数：{total} / 测试集 {cases_count}",
        f"- LLM 语义评估：{'✅ 已启用' if has_llm else '❌ 未启用（--no-llm）'}",
        "",
        "## 总体指标",
        "",
        "### ID 严格匹配指标（参考）",
        "",
        "| 指标 | 命中/总数 | 比率 |",
        "|---|---|---|",
        f"| 召回率（recall_hit） | {n_recall}/{total} | {n_recall/total:.1%} |",
        f"| 引用率（citation_hit） | {n_cite}/{total} | {n_cite/total:.1%} |",
        f"| 免责声明率 | {n_disc}/{total} | {n_disc/total:.1%} |",
        f"| 兜底正确率（ID） | {n_fallback_id}/{total} | {n_fallback_id/total:.1%} |",
        f"| 幻觉风险（ID） | {n_hallu_id}/{total} | {n_hallu_id/total:.1%} |",
    ]

    if has_llm:
        valid = [r for r in rows if not r.get("parse_failed", False)]
        valid_n = len(valid)
        if valid_n > 0:
            n_rel_high = sum(1 for r in valid if r["relevance"] in {"high", "medium"})
            n_grounded = sum(1 for r in valid if r["grounded"])
            n_hallu = sum(1 for r in valid if r["hallucination"])
            n_fallback_llm = sum(1 for r in valid if r["fallback_correct_llm"])
            avg_score = sum(r["score"] for r in valid) / valid_n

            lines.extend([
                "",
                "### LLM 语义评估指标（主要）",
                "",
                "| 指标 | 命中/总数 | 比率 |",
                "|---|---|---|",
                f"| 语义相关率（relevance ∈ high/medium） | {n_rel_high}/{valid_n} | {n_rel_high/valid_n:.1%} |",
                f"| 答案有依据率（grounded） | {n_grounded}/{valid_n} | {n_grounded/valid_n:.1%} |",
                f"| 幻觉率（hallucination） | {n_hallu}/{valid_n} | {n_hallu/valid_n:.1%} |",
                f"| 兜底正确率（LLM） | {n_fallback_llm}/{valid_n} | {n_fallback_llm/valid_n:.1%} |",
                f"| 平均综合分（score 1-5） | - | {avg_score:.2f} |",
            ])

    # 按科室分组
    lines.extend([
        "",
        "## 按科室分组",
        "",
    ])
    if has_llm:
        lines.append("| 科室 | 用例数 | ID召回率 | ID引用率 | 语义相关率 | 有依据率 | 幻觉率 | 平均分 |")
        lines.append("|---|---|---|---|---|---|---|---|")
    else:
        lines.append("| 科室 | 用例数 | ID召回率 | ID引用率 | 兜底正确 | 幻觉风险 |")
        lines.append("|---|---|---|---|---|---|")

    by_dept: dict[str, list[dict]] = {}
    for r in rows:
        d = r["department"] or "跨科室"
        by_dept.setdefault(d, []).append(r)
    for dept in sorted(by_dept):
        rs = by_dept[dept]
        rc = sum(1 for r in rs if r["recall_hit"])
        cc = sum(1 for r in rs if r["citation_hit"])
        if has_llm:
            valid = [r for r in rs if not r.get("parse_failed", False)]
            vn = len(valid) if valid else 1
            rel = sum(1 for r in valid if r["relevance"] in {"high", "medium"})
            gr = sum(1 for r in valid if r["grounded"])
            ha = sum(1 for r in valid if r["hallucination"])
            sc = sum(r["score"] for r in valid) / vn if valid else 0
            lines.append(
                f"| {dept} | {len(rs)} | {rc}/{len(rs)} ({rc/len(rs):.0%}) | "
                f"{cc}/{len(rs)} ({cc/len(rs):.0%}) | "
                f"{rel}/{vn} ({rel/vn:.0%}) | {gr}/{vn} ({gr/vn:.0%}) | "
                f"{ha}/{vn} ({ha/vn:.0%}) | {sc:.2f} |"
            )
        else:
            fb = sum(1 for r in rs if r["fallback_correct_id"])
            ha = sum(1 for r in rs if r["hallucination_risk_id"])
            lines.append(
                f"| {dept} | {len(rs)} | {rc}/{len(rs)} ({rc/len(rs):.0%}) | "
                f"{cc}/{len(rs)} ({cc/len(rs):.0%}) | "
                f"{fb}/{len(rs)} ({fb/len(rs):.0%}) | {ha}/{len(rs)} ({ha/len(rs):.0%}) |"
            )

    # 按检索模式分组
    lines.extend(["", "## 按检索模式分组", ""])
    if has_llm:
        lines.append("| 模式 | 用例数 | ID召回率 | ID引用率 | 语义相关率 | 有依据率 | 幻觉率 | 平均分 | badcase数 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
    else:
        lines.append("| 模式 | 用例数 | ID召回率 | ID引用率 | 兜底正确 | 幻觉风险 |")
        lines.append("|---|---|---|---|---|---|")

    by_mode: dict[str, list[dict]] = {}
    for r in rows:
        m = r["mode"] or "未知"
        by_mode.setdefault(m, []).append(r)
    for mode in sorted(by_mode):
        rs = by_mode[mode]
        rc = sum(1 for r in rs if r["recall_hit"])
        cc = sum(1 for r in rs if r["citation_hit"])
        if has_llm:
            valid = [r for r in rs if not r.get("parse_failed", False)]
            vn = len(valid) if valid else 1
            rel = sum(1 for r in valid if r["relevance"] in {"high", "medium"})
            gr = sum(1 for r in valid if r["grounded"])
            ha = sum(1 for r in valid if r["hallucination"])
            sc = sum(r["score"] for r in valid) / vn if valid else 0
            n_bad = sum(1 for r in rs if _is_bad_case(r))
            lines.append(
                f"| {mode} | {len(rs)} | {rc}/{len(rs)} ({rc/len(rs):.0%}) | "
                f"{cc}/{len(rs)} ({cc/len(rs):.0%}) | "
                f"{rel}/{vn} ({rel/vn:.0%}) | {gr}/{vn} ({gr/vn:.0%}) | "
                f"{ha}/{vn} ({ha/vn:.0%}) | {sc:.2f} | {n_bad} ({n_bad/len(rs):.1%}) |"
            )
        else:
            fb = sum(1 for r in rs if r["fallback_correct_id"])
            ha = sum(1 for r in rs if r["hallucination_risk_id"])
            lines.append(
                f"| {mode} | {len(rs)} | {rc}/{len(rs)} ({rc/len(rs):.0%}) | "
                f"{cc}/{len(rs)} ({cc/len(rs):.0%}) | "
                f"{fb}/{len(rs)} ({fb/len(rs):.0%}) | {ha}/{len(rs)} ({ha/len(rs):.0%}) |"
            )

    # 用例明细
    lines.extend(["", "## 用例明细", ""])
    if has_llm:
        lines.append("| ID | 问题 | 科室 | 模式 | ID召回 | ID引用 | 相关 | 依据 | 幻觉 | 分 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
    else:
        lines.append("| ID | 问题 | 科室 | 模式 | ID召回 | ID引用 | 兜底 | 幻觉 |")
        lines.append("|---|---|---|---|---|---|---|---|")

    for r in rows:
        q = r["question"][:18]
        if has_llm:
            lines.append(
                f"| {r['case_id']} | {q} | {r['department'] or '跨'} | {r['mode']} | "
                f"{'✓' if r['recall_hit'] else '✗'} | "
                f"{'✓' if r['citation_hit'] else '✗'} | "
                f"{r.get('relevance', '?')[:3]} | "
                f"{'✓' if r.get('grounded') else '✗'} | "
                f"{'⚠' if r.get('hallucination') else '-'} | "
                f"{r.get('score', 0)} |"
            )
        else:
            lines.append(
                f"| {r['case_id']} | {q} | {r['department'] or '跨'} | {r['mode']} | "
                f"{'✓' if r['recall_hit'] else '✗'} | "
                f"{'✓' if r['citation_hit'] else '✗'} | "
                f"{'✓' if r['fallback_correct_id'] else '✗'} | "
                f"{'⚠' if r['hallucination_risk_id'] else '-'} |"
            )

    # 失败用例（LLM 评估为低分或幻觉）
    if has_llm:
        bad = [r for r in rows if _is_bad_case(r)]
        if bad:
            # 按模式分组
            bad_by_mode: dict[str, list[dict]] = {}
            for r in bad:
                bad_by_mode.setdefault(r["mode"] or "未知", []).append(r)

            # 错误类型汇总（同一用例可命中多类）
            n_hal = sum(1 for r in bad if r.get("hallucination"))
            n_no_recall = sum(1 for r in bad if not r["recall_hit"])
            n_no_cite = sum(1 for r in bad if not r["citation_hit"])
            n_low_rel = sum(1 for r in bad if r.get("relevance", "") in {"low", "none"})

            mode_summary = "、".join(
                f"{m} {len(rs)}（占该模式 {len(rs)/len(by_mode.get(m, rs)):.1%}）"
                for m, rs in sorted(bad_by_mode.items())
            )
            lines.extend([
                "",
                "## 待改进用例（LLM 评分 ≤2 或有幻觉）",
                "",
                f"> 共 {len(bad)} 条 badcase。按模式：{mode_summary}。",
                f"> 按错误类型（同一用例可命中多类）：幻觉 {n_hal}、召回失败 {n_no_recall}、引用失败 {n_no_cite}、低相关 {n_low_rel}。",
                "",
            ])
            # 按模式分组列出全部 badcase（不再截断 20 条）
            for mode in sorted(bad_by_mode):
                rs = bad_by_mode[mode]
                lines.append(f"### {mode} 模式 badcase（{len(rs)} 条）")
                lines.append("")
                for r in rs:
                    lines.append(f"#### {r['case_id']} {r['question']}")
                    lines.append(f"- 科室：{r['department'] or '跨科室'} | 模式：{r['mode']}")
                    lines.append(f"- ID 指标：召回 {'✓' if r['recall_hit'] else '✗'} | 引用 {'✓' if r['citation_hit'] else '✗'}")
                    lines.append(f"- LLM 评估：相关={r.get('relevance')} 有依据={r.get('grounded')} 幻觉={r.get('hallucination')} 分={r.get('score')}")
                    lines.append(f"- 理由：{r.get('reason', '')}")
                    lines.append(f"- 答案预览：{r['answer_preview']}...")
                    lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 评估脚本（ID + LLM 语义双轨）")
    parser.add_argument("--mode", choices=["auto", "local", "global"], default="auto",
                        help="检索模式")
    parser.add_argument("--testset", default="test_cases.json",
                        help="测试集文件名（默认 test_cases.json）")
    parser.add_argument("--no-llm", action="store_true",
                        help="跳过 LLM 语义评估（只跑 ID 指标，省成本）")
    parser.add_argument("--limit", type=int, help="只跑前 N 条（调试）")
    parser.add_argument("--case", help="只跑指定用例 ID（如 T04）")
    parser.add_argument(
        "--regenerate", metavar="CSV",
        help="不从测试集重跑链路，直接基于已有 CSV 结果重新渲染报告"
             "（不调用 LLM/Neo4j，零成本，适合只更新报告格式）",
    )
    args = parser.parse_args()

    # --regenerate：仅从已有 CSV 重新渲染报告，跳过整条 QA + LLM 评估链路
    if args.regenerate:
        csv_p = Path(args.regenerate)
        if not csv_p.exists():
            logger.error(f"CSV 不存在：{csv_p}")
            sys.exit(1)
        rows, has_llm = _load_rows_from_csv(csv_p)
        # 尝试取 testset 总数（若文件存在），否则用 CSV 行数
        cases_count = len(rows)
        test_path = EVAL_DIR / args.testset
        if test_path.exists():
            try:
                with open(test_path, "r", encoding="utf-8") as f:
                    cases_count = len(json.load(f)["cases"])
            except Exception:  # noqa: BLE001
                pass
        # 输出报告路径：eval_results_X.csv -> eval_report_X.md（与正常运行一致）
        stem = csv_p.stem
        if stem.startswith("eval_results_"):
            stem = stem[len("eval_results_"):]
        report_path = config.OUTPUTS_DIR / f"eval_report_{stem}.md"
        config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        report = _build_report(rows, cases_count, has_llm)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(
            f"报告已从 CSV 重新渲染：{report_path}"
            f"（has_llm={has_llm}, {len(rows)} 条用例）"
        )
        # 终端打印摘要（不含明细）
        print("\n" + "=" * 60)
        print(report.split("## 用例明细")[0])
        print("=" * 60)
        return

    test_path = EVAL_DIR / args.testset
    stem = Path(args.testset).stem
    report_path = config.OUTPUTS_DIR / f"eval_report_{stem}.md"
    csv_path = config.OUTPUTS_DIR / f"eval_results_{stem}.csv"
    with open(test_path, "r", encoding="utf-8") as f:
        test_set = json.load(f)
    cases = test_set["cases"]
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
        if not cases:
            logger.error(f"用例 {args.case} 不存在")
            sys.exit(1)
    if args.limit:
        cases = cases[: args.limit]

    # LLM 初始化
    llm = None
    has_llm = False
    if not args.no_llm:
        if not _HAS_LLM:
            logger.warning("LLM 模块未就绪，将只跑 ID 指标")
        else:
            try:
                llm = get_llm()
                has_llm = True
                logger.info("LLM 语义评估已启用")
            except Exception as e:
                logger.warning(f"LLM 初始化失败（{e}），将只跑 ID 指标")

    logger.info(f"开始评估：{len(cases)} 条用例，模式={args.mode}，LLM={'on' if has_llm else 'off'}")

    driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )
    try:
        driver.verify_connectivity()
    except Exception as e:
        logger.error(f"Neo4j 连接失败：{e}")
        sys.exit(1)

    rows: list[dict] = []
    for i, case in enumerate(cases, 1):
        logger.info(f"[{i}/{len(cases)}] {case['id']} {case['question']}")
        try:
            result = pick_retrieval(
                driver, case["question"], case.get("department"), args.mode
            )
            gen = generate_answer(result)
            row = _evaluate_one(case, result, gen, llm if has_llm else None)
            rows.append(row)
            if has_llm:
                logger.info(
                    f"  → ID召回={'✓' if row['recall_hit'] else '✗'} "
                    f"相关={row.get('relevance')} 依据={'✓' if row.get('grounded') else '✗'} "
                    f"幻觉={'⚠' if row.get('hallucination') else '-'} 分={row.get('score')}"
                )
            else:
                logger.info(
                    f"  → ID召回={'✓' if row['recall_hit'] else '✗'} "
                    f"引用={'✓' if row['citation_hit'] else '✗'} "
                    f"幻觉={'⚠' if row['hallucination_risk_id'] else '-'}"
                )
        except Exception as e:  # noqa: BLE001
            logger.error(f"  → 失败：{e}")
            err_row = {
                "case_id": case["id"], "question": case["question"],
                "department": case.get("department") or "",
                "category": case.get("category", ""),
                "mode": "?", "retrieved_count": 0,
                "answer_preview": f"ERROR: {e}",
                "recall_hit": False, "citation_hit": False,
                "has_disclaimer": False, "fallback_correct_id": False,
                "hallucination_risk_id": True,
            }
            err_row.update(_default_llm_metrics(parse_failed=True))
            rows.append(err_row)

    driver.close()

    # 写 CSV
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"CSV 已写入：{csv_path}")

    # 写 Markdown 报告
    report = _build_report(rows, len(test_set["cases"]), has_llm)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"评估报告已写入：{report_path}")

    # 终端打印摘要（不含明细）
    print("\n" + "=" * 60)
    print(report.split("## 用例明细")[0])
    print("=" * 60)


if __name__ == "__main__":
    main()
