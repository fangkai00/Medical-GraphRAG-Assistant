"""Phase 7：Streamlit Web Demo（task.md Phase 7）。

黑底色 + 蓝色高亮的医疗问答 Web 界面，参考 ChatGLM 三栏式布局：
- 左 sidebar：标题 + 智能体信息 + 历史对话 + 新建对话
- 主区：检索模式 + 科室过滤 + 对话消息流 + 输入框
- 右侧浮层：当前查询统计（命中数、涉及实体、引用对话）

启动：
    streamlit run scripts/web_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from neo4j import GraphDatabase

from src.config import config
from src.generation.answer import generate_answer
from src.workflow import get_qa_app, invoke_qa


@st.cache_resource
def get_driver():
    """单例 Neo4j driver。"""
    d = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )
    d.verify_connectivity()
    return d


@st.cache_resource
def get_qa_app_cached():
    """单例 LangGraph QA app（含 MemorySaver checkpointer）。

    用 @st.cache_resource 确保 streamlit rerun 时返回同一实例，
    MemorySaver 中的历史 state 才能跨轮累积。
    """
    return get_qa_app()


def _init_state() -> None:
    """初始化 session_state。"""
    if "messages" not in st.session_state:
        st.session_state.messages = []  # [{role, content, retrieval, gen}]
    if "history" not in st.session_state:
        st.session_state.history = []  # [{question, mode, dept, ts}]
    if "stats" not in st.session_state:
        st.session_state.stats = {"total_q": 0, "total_chunks": 0}
    # LangGraph 工作流：thread_id 隔离对话记忆
    if "thread_id" not in st.session_state:
        import uuid
        st.session_state.thread_id = str(uuid.uuid4())[:8]
    # 新建对话时重置 thread_id（清空记忆）
    # 用 pop 一次性消费标记，避免下次 rerun 误触发
    if st.session_state.pop("_new_conversation", False):
        import uuid
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.session_state.history = []


def _render_sidebar(driver) -> None:
    """左 sidebar：标题 + 智能体信息 + 新建对话 + 历史。"""
    with st.sidebar:
        st.markdown("## 🩺 GraphRAG 医疗助手")
        st.caption("v1.0 · Neo4j + ChromaDB + BM25")

        st.markdown("### 🤖 智能体信息")
        st.markdown(
            """
            <div style='background:#1a1a1a;padding:12px;border-radius:8px;border-left:3px solid #3b82f6'>
            <b>GraphRAG 检索增强生成</b><br/>
            <span style='color:#94a3b8;font-size:0.85em'>
            · 知识图谱：1915 实体 + 38 社区<br/>
            · 向量库：300 对话 + 1915 实体<br/>
            · 混合检索：向量 + BM25 + RRF<br/>
            · 答案生成：qwen-plus + 引用 + 免责
            </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        if st.button("➕ 新建对话", use_container_width=True):
            st.session_state._new_conversation = True
            st.rerun()

        st.markdown("### 📜 最近对话")
        history = st.session_state.history[-10:][::-1]  # 最近 10 条，倒序
        if not history:
            st.caption("暂无历史")
        for i, h in enumerate(history):
            q = h["question"][:24] + ("..." if len(h["question"]) > 24 else "")
            label = f"#{len(st.session_state.history) - i} [{h['mode']}] {q}"
            st.caption(label)


def _render_query_stats(result: dict, gen: dict) -> None:
    """右侧浮层：当前查询统计。"""
    mode = gen.get("mode", "?").upper()
    chunks = result.get("text_chunks", [])
    entities = result.get("entities", [])
    src_ids = gen.get("source_dialogue_ids", [])

    st.markdown(
        f"""
        <div style='background:#1a1a1a;padding:12px;border-radius:8px;border-left:3px solid #10b981'>
        <b style='color:#10b981'>📊 本次检索统计</b><br/>
        <span style='color:#cbd5e1;font-size:0.9em'>
        · 检索模式：<b>{mode}</b><br/>
        · 命中上下文：<b>{len(chunks)}</b> 条<br/>
        · 涉及实体：<b>{len(entities)}</b> 个<br/>
        · 引用对话：<b>{len(src_ids)}</b> 条<br/>
        · 兜底回答：{'是 ⚠' if not gen.get('has_info', True) else '否 ✅'}
        </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if entities:
        st.markdown("##### 涉及实体（前 8）")
        for e in entities[:8]:
            color = {
                "Disease": "#ef4444", "Symptom": "#f59e0b",
                "Drug": "#10b981", "Treatment": "#3b82f6",
                "Examination": "#a855f7", "Department": "#06b6d4",
            }.get(e.get("type", ""), "#94a3b8")
            st.markdown(
                f"<span style='color:{color}'>●</span> "
                f"<b>{e['name']}</b> <span style='color:#64748b'>({e.get('type')})</span>",
                unsafe_allow_html=True,
            )


def _render_citations(result: dict) -> None:
    """渲染引用详情。"""
    chunks = result.get("text_chunks", [])[:5]
    if not chunks:
        return
    with st.expander(f"📚 引用详情（前 5 条）", expanded=False):
        for c in chunks:
            dept = c.get("department") or ""
            title = c.get("title") or ""
            ask = c.get("ask") or ""
            ans = (c.get("answer") or "")[:200]
            st.markdown(
                f"""
                <div style='background:#111;padding:10px;border-radius:6px;
                            border-left:3px solid #3b82f6;margin-bottom:8px'>
                <b style='color:#3b82f6'>[{c.get('dialogue_id')}]</b>
                <span style='color:#94a3b8'>({dept})</span>
                <b>{title}</b><br/>
                <span style='color:#cbd5e1;font-size:0.9em'>问：{ask}</span><br/>
                <span style='color:#94a3b8;font-size:0.85em'>答：{ans}...</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="GraphRAG 医疗问答助手",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _init_state()
    driver = get_driver()
    # 初始化 LangGraph 工作流 app（用 cache_resource 确保 MemorySaver 单例）
    get_qa_app_cached()

    _render_sidebar(driver)

    # 主区
    st.markdown(
        "<h1 style='color:#3b82f6'>🩺 GraphRAG 医疗问答助手</h1>"
        "<p style='color:#94a3b8'>基于 Neo4j 知识图谱 + ChromaDB 向量 + BM25 混合检索</p>",
        unsafe_allow_html=True,
    )

    # 控制栏：检索模式 + 科室过滤
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        mode = st.selectbox("检索模式", ["auto", "local", "global"], index=0)
    with col2:
        dept = st.selectbox("科室过滤", ["不限", "内科", "男科", "妇产科", "肿瘤科", "儿科", "外科"])
    with col3:
        st.markdown(
            "<div style='height:38px'></div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # 双栏：主对话 + 右侧统计
    chat_col, info_col = st.columns([3, 1])

    with chat_col:
        # 渲染历史消息
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    st.markdown(msg["content"])
                    if msg.get("gen"):
                        _render_citations(msg["retrieval"])
                else:
                    st.markdown(msg["content"])

        # 输入框
        if q := st.chat_input("请输入医疗问题，如：糖尿病的治疗方案"):
            # 用户消息
            st.session_state.messages.append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)

            # 助手回复（走 LangGraph 工作流：rewrite → retrieve → generate）
            with st.chat_message("assistant"):
                with st.spinner("改写+检索+生成中…"):
                    try:
                        qa_result = invoke_qa(
                            query=q,
                            department=(dept if dept != "不限" else None),
                            mode=mode,
                            thread_id=st.session_state.thread_id,
                            app=get_qa_app_cached(),  # 用 cache_resource 确保单例
                        )
                        result = qa_result["retrieval_result"]
                        answer = qa_result["answer"]
                        gen = {
                            "answer": answer,
                            "mode": qa_result.get("mode", mode),
                            "has_info": bool(result.get("text_chunks")),
                            "source_dialogue_ids": [
                                c.get("dialogue_id")
                                for c in result.get("text_chunks", [])[:5]
                            ],
                        }
                    except Exception as e:
                        st.error(f"问答失败：{e}")
                        return

                # 改写过程展示（仅在改写发生时）
                if qa_result.get("rewrite_changed"):
                    with st.expander(
                        "🔄 查询改写（指代消解 + 模糊指令补全）",
                        expanded=False,
                    ):
                        st.markdown(
                            f"<span style='color:#94a3b8'>原问题：</span><b>{q}</b><br/>"
                            f"<span style='color:#3b82f6'>改写后：</span>"
                            f"<b style='color:#3b82f6'>{qa_result['rewritten_query']}</b>",
                            unsafe_allow_html=True,
                        )

                st.markdown(answer)
                _render_citations(result)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "retrieval": result,
                "gen": gen,
            })
            st.session_state.history.append({
                "question": q, "mode": mode, "dept": dept, "ts": "",
                "rewritten": qa_result["rewritten_query"] if qa_result.get("rewrite_changed") else None,
            })
            st.session_state.stats["total_q"] += 1
            st.session_state.stats["total_chunks"] += len(result.get("text_chunks", []))
            st.rerun()

    with info_col:
        st.markdown("### 📊 当前查询")
        if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
            last = st.session_state.messages[-1]
            _render_query_stats(last["retrieval"], last["gen"])
        else:
            st.info("提交问题后将显示检索统计")

        st.markdown("---")
        st.markdown("### 📈 累计统计")
        st.metric("已问答次数", st.session_state.stats["total_q"])
        st.metric("累计召回片段", st.session_state.stats["total_chunks"])

        st.markdown("---")
        st.markdown(
            "<div style='background:#1a1a1a;padding:10px;border-radius:6px;border-left:3px solid #ef4444'>"
            "<b style='color:#ef4444'>⚠ 医疗免责声明</b><br/>"
            "<span style='color:#94a3b8;font-size:0.85em'>"
            "本回答仅供参考，不能替代专业医生诊断，请及时就医。"
            "</span></div>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
