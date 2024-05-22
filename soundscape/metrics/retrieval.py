"""Cross-modal retrieval metrics (recall@k, mAP@k).

Both operate on a similarity matrix of shape ``(n_queries, n_items)`` together
with, for each query, the set of relevant item indices. For the common 1:1
audio<->text setup use :func:`identity_relevance`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def identity_relevance(n: int) -> list[list[int]]:
    """Relevance for a 1:1 correspondence: query ``i`` matches item ``i``."""
    return [[i] for i in range(n)]


def rank_items(similarity: NDArray[np.float64]) -> NDArray[np.intp]:
    """Per-query item indices sorted from most to least similar."""
    similarity = np.atleast_2d(np.asarray(similarity, dtype=np.float64))
    return np.argsort(-similarity, axis=1, kind="stable")


def recall_at_k(
    similarity: NDArray[np.float64],
    relevant: Sequence[Sequence[int]],
    k: int,
) -> float:
    """Fraction of queries with at least one relevant item in the top ``k``."""
    if k <= 0:
        raise ValueError("k must be positive")
    ranking = rank_items(similarity)
    hits = 0
    for query_idx, relevant_items in enumerate(relevant):
        top_k = ranking[query_idx, :k]
        if any(item in set(relevant_items) for item in top_k.tolist()):
            hits += 1
    return hits / len(relevant) if relevant else 0.0


def average_precision_at_k(
    ranked_items: Sequence[int],
    relevant_items: Sequence[int],
    k: int,
) -> float:
    """Average precision at ``k`` for one query."""
    relevant_set = set(relevant_items)
    if not relevant_set:
        return 0.0
    hits = 0
    score = 0.0
    for position, item in enumerate(ranked_items[:k], start=1):
        if item in relevant_set:
            hits += 1
            score += hits / position
    denom = min(len(relevant_set), k)
    return score / denom if denom > 0 else 0.0


def mean_average_precision_at_k(
    similarity: NDArray[np.float64],
    relevant: Sequence[Sequence[int]],
    k: int,
) -> float:
    """Mean of :func:`average_precision_at_k` over all queries."""
    if k <= 0:
        raise ValueError("k must be positive")
    ranking = rank_items(similarity)
    scores = [
        average_precision_at_k(ranking[i].tolist(), relevant[i], k)
        for i in range(len(relevant))
    ]
    return float(np.mean(scores)) if scores else 0.0


def retrieval_report(
    similarity: NDArray[np.float64],
    relevant: Sequence[Sequence[int]] | None = None,
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Summarise recall@k for several ``k`` plus mAP@10."""
    similarity = np.atleast_2d(np.asarray(similarity, dtype=np.float64))
    if relevant is None:
        relevant = identity_relevance(similarity.shape[0])
    report = {f"R@{k}": recall_at_k(similarity, relevant, k) for k in ks}
    report["mAP@10"] = mean_average_precision_at_k(similarity, relevant, 10)
    return report
