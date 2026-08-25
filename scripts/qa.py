"""Phase 7：CLI 问答 Demo（task.md Phase 7）。

端到端打通 GraphRAG 检索 + 生成链路，输出：
- 回答内容（含医疗免责声明）
- 引用来源 dialogue_id + 科室
- 使用的检索模式（Local/Global）
- 多轮记忆：LangGraph StateGraph + MemorySaver，按 thread_id 累积历史

用法：
    python scripts/qa.py "糖尿病的治疗方案"
    python scripts/qa.py "孕妇高血压怎么办" --dept 妇产科
    python scripts/qa.py "什么疾病适合透析" --mode global
    python scripts/qa.py --interactive          # 交互式连续问答（带记忆）
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import config
from src.config.logger import logger
from src.workflow import get_qa_app, invoke_qa


def _print_result(qa_result: dict) -> None:
    """格式化输出：改写 + 模式 + 来源 + 实体 + 答案 + 引用详情。"""
    result = qa_result.get("retrieval_result", {})
    answer = qa_result.get("answer", "")
    mode = qa_result.get("mode", "?").upper()
    src_ids = [c.get("dialogue_id") for c in result.get("text_chunks", [])[:5]]
    rewrite_changed = qa_result.get("rewrite_changed", False)
    rewritten = qa_result.get("rewritten_query", "")

    print("\n" + "=" * 60)
    if rewrite_changed:
        print(f"  🔄 查询改写：{qa_result.get('rewritten_query', '') if False else ''}")
        # 显示原问题→改写后（qa_result 不含原问题，用 rewritten 反推）
        print(f"  → 改写为：{rewritten}")
    print(f"  检索模式：{mode}")
    print(f"  命中上下文：{len(result.get('text_chunks', []))} 条")
    print(f"  引用对话：{', '.join(src_ids) if src_ids else '（无）'}")
    if result.get("entities"):
        ents = result["entities"][:8]
        ent_str = ", ".join(f"{e['name']}[{e['type']}]" for e in ents)
        suffix = " ..." if len(result["entities"]) > 8 else ""
        print(f"  涉及实体：{ent_str}{suffix}")
    print("=" * 60)

    print(f"\n{answer}")

    print("\n" + "-" * 60)
    print("引用详情：")
    for c in result.get("text_chunks", [])[:5]:
        title = (c.get("title") or "")[:30]
        ask = (c.get("ask") or "")[:60]
        print(f"  [{c.get('dialogue_id')}] ({c.get('department')}) {title}")
        print(f"      问：{ask}")
    print("-" * 60)


def _ask_once(query: str, dept: str | None, mode: str, thread_id: str) -> None:
    """跑一次问答并打印结果（走 LangGraph 工作流）。"""
    qa_result = invoke_qa(
        query=query, department=dept, mode=mode, thread_id=thread_id
    )
    _print_result(qa_result)


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphRAG CLI 问答 Demo")
    parser.add_argument("query", nargs="?", help="用户问题")
    parser.add_argument("--dept", help="科室过滤：内科/男科/妇产科/肿瘤科/儿科/外科")
    parser.add_argument(
        "--mode",
        choices=["auto", "local", "global"],
        default="auto",
        help="检索模式：auto(默认)/local/global",
    )
    parser.add_argument("--interactive", action="store_true", help="交互式连续问答（带多轮记忆）")
    args = parser.parse_args()

    # 初始化工作流 app（含 Neo4j driver 单例 + MemorySaver）
    get_qa_app()
    thread_id = str(uuid.uuid4())[:8]

    try:
        if args.interactive:
            print(f"GraphRAG 问答（thread_id={thread_id}，输入 quit/exit 退出）")
            print("=" * 60)
            while True:
                try:
                    query = input("\n问题> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n再见")
                    break
                if not query or query.lower() in {"quit", "exit", "q"}:
                    print("再见")
                    break
                try:
                    _ask_once(query, args.dept, args.mode, thread_id)
                except Exception as e:  # noqa: BLE001
                    logger.error(f"问答失败：{e}")
        else:
            if not args.query:
                parser.error("请提供问题，或使用 --interactive 进入交互模式")
            _ask_once(args.query, args.dept, args.mode, thread_id)
    finally:
        from src.workflow.graph import _driver_singleton
        if _driver_singleton is not None:
            _driver_singleton.close()


if __name__ == "__main__":
    main()
