"""Local / Global Search 检索与融合重排（Phase 5）。

统一返回结构 RetrievalResult，下游生成（Phase 6）直接消费：
- text_chunks：相关文本块
- entities：子图实体
- relationships：关系三元组（Local Search）
- communities：社区摘要（Global Search）
- source_dialogue_ids / department：来源与科室
"""

from src.retrieval.global_search import global_search
from src.retrieval.local_search import local_search
from src.retrieval.types import RetrievalResult

__all__ = ["local_search", "global_search", "RetrievalResult"]
