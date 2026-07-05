"""Pool a variable-length ``(frames, bands)`` feature into a fixed vector."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def mean_pool(features: NDArray[np.float64]) -> NDArray[np.float64]:
    """Average over time -> ``(bands,)``."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError("expected a 2-D (frames, bands) array")
    return features.mean(axis=0)


def mean_std_pool(features: NDArray[np.float64]) -> NDArray[np.float64]:
    """Concatenate per-band mean and standard deviation -> ``(2 * bands,)``.

    Adding the standard deviation gives the classifier a cheap sense of how
    much each band fluctuates over the clip, which mean pooling discards.
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError("expected a 2-D (frames, bands) array")
    return np.concatenate([features.mean(axis=0), features.std(axis=0)])
