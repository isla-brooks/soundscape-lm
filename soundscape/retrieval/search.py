"""Rank an index against queries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from soundscape.retrieval.index import EmbeddingIndex


@dataclass
class SearchResult:
    """A single retrieved item."""

    id: str
    score: float
    rank: int


def _rank_indices(scores: NDArray[np.float64]) -> NDArray[np.intp]:
    """Indices that sort a 1-D score vector from most to least similar.

    ``kind="stable"`` keeps ties in their original order so results are
    deterministic across runs and platforms.
    """
    return np.argsort(-scores, kind="stable")


def search(
    index: EmbeddingIndex,
    query: NDArray[np.float64],
    top_k: int | None = None,
) -> list[SearchResult]:
    """Return the ``top_k`` most similar items to a single query."""
    scores = index.similarity(query)[0]
    order = _rank_indices(scores)
    if top_k is not None:
        order = order[:top_k]
    return [
        SearchResult(id=index.ids[i], score=float(scores[i]), rank=rank)
        for rank, i in enumerate(order)
    ]


def batch_search(
    index: EmbeddingIndex,
    queries: NDArray[np.float64],
    top_k: int | None = None,
) -> list[list[SearchResult]]:
    """Run :func:`search` for each query row."""
    queries = np.atleast_2d(np.asarray(queries, dtype=np.float64))
    return [search(index, q, top_k) for q in queries]
