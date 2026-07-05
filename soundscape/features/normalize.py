"""Per-band feature normalisation.

A tiny standardiser that stores per-mel-band statistics so training-set stats
can be reused at inference time, mirroring the usual ``StandardScaler`` flow
but without a scikit-learn dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def compute_band_stats(
    features: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return per-band ``(mean, std)`` over the time axis of ``(frames, bands)``."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError("expected a 2-D (frames, bands) array")
    return features.mean(axis=0), features.std(axis=0)


@dataclass
class Standardizer:
    """Zero-mean, unit-variance normalisation with stored statistics."""

    mean: NDArray[np.float64] | None = None
    std: NDArray[np.float64] | None = None
    eps: float = 1e-8

    def fit(self, features: NDArray[np.float64]) -> Standardizer:
        self.mean, self.std = compute_band_stats(features)
        return self

    def transform(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.mean is None or self.std is None:
            raise RuntimeError("Standardizer must be fitted before transform")
        return (features - self.mean) / (self.std + self.eps)

    def fit_transform(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.fit(features).transform(features)
