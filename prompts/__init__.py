"""项目所有 Prompt 模板集中管理。

按阶段分模块（对应 sepc.md 目录结构 prompts/）：
- extraction：实体关系抽取 prompt（Phase 2）
- retrieval：社区摘要 prompt（Phase 5 Global Search 基础）
- generation：答案生成 prompt（Phase 6，含强制引用/超库兜底）

类型定义（RetrievalResult 等 TypedDict）留在 src/retrieval/types.py，
本包只放 prompt 文本与 message 构建函数，避免与 src 循环依赖。
"""
