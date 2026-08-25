"""Phase 8：自动派生测试集（200 条）。

设计：
- 主科室用例 150 条：每科室 25 条，从 300 条对话派生（每条对话生成 1 个变体问法）
- 跨科室用例 50 条：合并 2-3 个不同科室对话主题，由 LLM 生成跨主题问题

每条用例自动带 expected_dialogue_ids（源对话 ID），用于召回率评估。

输出：data/eval/test_cases_200.json

用法：
    python scripts/generate_testset.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import GraphDatabase

from src.config import config
from src.config.logger import logger
from src.extraction.llm import get_llm

EVAL_DIR = config.DATA_DIR / "eval"
OUT_PATH = EVAL_DIR / "test_cases_200.json"

# 主科室用例数（每科室 25 条 × 6 = 150）
PER_DEPT_COUNT = 25
# 跨科室用例数
CROSS_DEPT_COUNT = 50


def _fetch_all_dialogues(driver) -> dict[str, list[dict]]:
    """从 Neo4j 拉所有对话，按科室分组。"""
    cypher = """
    MATCH (d:Dialogue)
    RETURN d.id AS id, d.department AS department, d.title AS title,
           d.ask AS ask, d.answer AS answer
    """
    result = driver.execute_query(cypher)
    by_dept: dict[str, list[dict]] = {}
    for r in result.records:
        d = dict(r)
        by_dept.setdefault(d["department"], []).append(d)
    return by_dept


def _generate_variant_prompt(dialogues: list[dict]) -> str:
    """批量生成变体问题的 prompt。"""
    items = []
    for i, d in enumerate(dialogues, 1):
        items.append(
            f"[{i}] ID={d['id']} 科室={d['department']}\n"
            f"标题: {d.get('title') or ''}\n"
            f"原问: {d['ask']}\n"
            f"原答: {(d.get('answer') or '')[:200]}"
        )
    joined = "\n\n".join(items)
    return f"""你是医疗问答测试集生成助手。为下面每条对话生成 1 个变体问题。

{joined}

要求：
1. 每个变体问题必须能用对应的原对话回答
2. 改写问法（不要照抄原 ask），可换角度：症状询问、治疗询问、药物询问、原因探讨等
3. 问题简洁明了，10-30 字
4. 输出严格 JSON 数组，长度等于输入对话数，按顺序对应：
[{{"id":"原对话ID","question":"变体问题","category":"症状|治疗|药物|检查|诊断|护理"}}]

只输出 JSON 数组，不要其他文字。"""


def _generate_cross_prompt(dialogues: list[dict]) -> str:
    """生成跨科室问题的 prompt。"""
    items = []
    for i, d in enumerate(dialogues, 1):
        items.append(
            f"[{i}] 科室={d['department']} 标题={d.get('title') or ''} 原问={d['ask']}"
        )
    joined = "\n".join(items)
    return f"""你是医疗问答测试集生成助手。基于下面不同科室的对话，生成 1 个跨科室综合问题。

{joined}

要求：
1. 问题主题应跨多个科室，能从上面任一对话得到部分答案
2. 问题简洁，10-30 字
3. 输出严格 JSON：
{{"question":"跨科室问题","category":"症状|治疗|药物|检查|诊断|护理","source_ids":["原对话ID1","原对话ID2"]}}

只输出 JSON，不要其他文字。"""


def _safe_json_parse(text: str) -> list | dict | None:
    """容错 JSON 解析：剥离 markdown 代码块和前后噪声。"""
    import re
    # 去除 ```json ... ``` 包裹
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if m:
        text = m.group(1)
    # 截取第一个 [ 或 { 到最后一个 ] 或 }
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


def _generate_main_dept_cases(by_dept: dict[str, list[dict]], llm) -> list[dict]:
    """主科室用例：每科室 25 条，每条对话派生 1 个变体问题。"""
    cases: list[dict] = []
    case_no = 1
    for dept, dialogues in by_dept.items():
        random.seed(42 + hash(dept) % 1000)
        sampled = random.sample(dialogues, min(PER_DEPT_COUNT, len(dialogues)))
        # 按 5 条/批调 LLM
        for i in range(0, len(sampled), 5):
            batch = sampled[i : i + 5]
            prompt = _generate_variant_prompt(batch)
            try:
                resp = llm.invoke(prompt)
                text = resp.content if hasattr(resp, "content") else str(resp)
                parsed = _safe_json_parse(text)
                if not isinstance(parsed, list):
                    logger.warning(f"  {dept} batch {i//5+1} 解析失败，跳过")
                    continue
                for item in parsed:
                    did = item.get("id")
                    q = item.get("question")
                    cat = item.get("category", "治疗")
                    if not did or not q:
                        continue
                    cases.append({
                        "id": f"M{case_no:03d}",
                        "question": q,
                        "department": dept,
                        "expected_keywords": [],
                        "relevant_dialogue_ids": [did],
                        "expected_has_info": True,
                        "category": cat,
                    })
                    case_no += 1
                logger.info(f"  {dept} batch {i//5+1}/{(len(sampled)+4)//5} → +{len(parsed)} 条")
            except Exception as e:
                logger.error(f"  {dept} batch {i//5+1} 调用失败: {e}")
    return cases


def _generate_cross_dept_cases(by_dept: dict[str, list[dict]], llm) -> list[dict]:
    """跨科室用例：合并 2-3 个不同科室对话生成跨主题问题。"""
    cases: list[dict] = []
    case_no = 1
    depts = list(by_dept.keys())
    random.seed(2024)
    for _ in range(CROSS_DEPT_COUNT):
        # 随机抽 2-3 个不同科室
        n = random.choice([2, 3])
        chosen_depts = random.sample(depts, n)
        picked = []
        for d in chosen_depts:
            picked.append(random.choice(by_dept[d]))
        prompt = _generate_cross_prompt(picked)
        try:
            resp = llm.invoke(prompt)
            text = resp.content if hasattr(resp, "content") else str(resp)
            parsed = _safe_json_parse(text)
            if not isinstance(parsed, dict):
                continue
            q = parsed.get("question")
            cat = parsed.get("category", "治疗")
            sids = parsed.get("source_ids", [])
            # 用所有参与对话的 ID 作为 expected（兜底用 parsed 的）
            expected_ids = sids or [d["id"] for d in picked]
            if not q or not expected_ids:
                continue
            cases.append({
                "id": f"C{case_no:03d}",
                "question": q,
                "department": None,
                "expected_keywords": [],
                "relevant_dialogue_ids": expected_ids,
                "expected_has_info": True,
                "category": cat,
            })
            case_no += 1
        except Exception as e:
            logger.error(f"  跨科室用例生成失败: {e}")
        if case_no > CROSS_DEPT_COUNT:
            break
    return cases


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )
    try:
        driver.verify_connectivity()
    except Exception as e:
        logger.error(f"Neo4j 连接失败: {e}")
        sys.exit(1)

    logger.info("从 Neo4j 拉取所有对话...")
    by_dept = _fetch_all_dialogues(driver)
    driver.close()
    for d, lst in by_dept.items():
        logger.info(f"  {d}: {len(lst)} 条")

    llm = get_llm()

    logger.info(f"=== 生成主科室用例（每科室 {PER_DEPT_COUNT} 条）===")
    main_cases = _generate_main_dept_cases(by_dept, llm)
    logger.info(f"主科室用例: {len(main_cases)} 条")

    logger.info(f"=== 生成跨科室用例（目标 {CROSS_DEPT_COUNT} 条）===")
    cross_cases = _generate_cross_dept_cases(by_dept, llm)
    logger.info(f"跨科室用例: {len(cross_cases)} 条")

    test_set = {
        "_meta": {
            "description": "Phase 8 自动派生测试集（200 条）",
            "version": "2.0",
            "created": "2026-08-24",
            "total": len(main_cases) + len(cross_cases),
            "main_dept_cases": len(main_cases),
            "cross_dept_cases": len(cross_cases),
        },
        "cases": main_cases + cross_cases,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(test_set, f, ensure_ascii=False, indent=2)
    logger.info(f"测试集已写入: {OUT_PATH}")
    logger.info(f"总计: {len(main_cases) + len(cross_cases)} 条")


if __name__ == "__main__":
    main()
