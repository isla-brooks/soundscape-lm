"""音频-文本检索：把音频与文本嵌入放入同一空间并计算相似度。"""

from soundscape.retrieval.index import EmbeddingIndex
from soundscape.retrieval.search import SearchResult, batch_search, search

__all__ = ["EmbeddingIndex", "SearchResult", "search", "batch_search"]
