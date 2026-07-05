"""An in-memory embedding index backed by cosine similarity."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def l2_normalize(x: NDArray[np.float64], eps: float = 1e-8) -> NDArray[np.float64]:
    """Row-wise L2 normalisation."""
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (norm + eps)


class EmbeddingIndex:
    """Stores database embeddings and scores queries by cosine similarity.

    Embeddings are L2-normalised on construction, so the similarity between a
    query and a stored item is simply their dot product.
    """

    def __init__(
        self,
        embeddings: NDArray[np.float64],
        ids: Sequence[str] | None = None,
    ) -> None:
        embeddings = np.asarray(embeddings, dtype=np.float64)
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be a 2-D (n_items, dim) array")
        if ids is None:
            ids = [str(i) for i in range(embeddings.shape[0])]
        if len(ids) != embeddings.shape[0]:
            raise ValueError("number of ids must match number of embeddings")
        self.embeddings = l2_normalize(embeddings)
        self.ids = list(ids)

    def __len__(self) -> int:
        return self.embeddings.shape[0]

    @property
    def dim(self) -> int:
        return self.embeddings.shape[1]

    def similarity(self, queries: NDArray[np.float64]) -> NDArray[np.float64]:
        """Cosine similarity matrix of shape ``(n_queries, n_items)``."""
        queries = np.atleast_2d(np.asarray(queries, dtype=np.float64))
        if queries.shape[1] != self.dim:
            raise ValueError("query dimension does not match the index")
        return l2_normalize(queries) @ self.embeddings.T
