"""Acoustic scene classification models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class SceneClassifier(Protocol):
    """Minimal interface an ASC backend is expected to provide."""

    def predict(self, features: NDArray[np.float64]) -> list[str]: ...

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]: ...


def _l2_normalize(x: NDArray[np.float64], eps: float = 1e-8) -> NDArray[np.float64]:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (norm + eps)


class PrototypeSceneClassifier:
    """Nearest-prototype classifier over clip-level embeddings.

    Each scene is summarised by the mean of its L2-normalised training
    embeddings; prediction picks the class with highest cosine similarity. It
    is intentionally simple — a transparent baseline for early experiments,
    not a state-of-the-art model.
    """

    def __init__(self) -> None:
        self.classes_: list[str] = []
        self.prototypes_: NDArray[np.float64] | None = None
        self.temperature: float = 10.0

    def fit(
        self,
        features: NDArray[np.float64],
        labels: Sequence[str],
    ) -> PrototypeSceneClassifier:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("features must be a 2-D (n_samples, dim) array")
        if len(labels) != x.shape[0]:
            raise ValueError("number of labels must match number of samples")

        classes = sorted(set(labels))
        normed = _l2_normalize(x)
        prototypes = np.zeros((len(classes), x.shape[1]), dtype=np.float64)
        for i, cls in enumerate(classes):
            mask = np.array([label == cls for label in labels])
            prototypes[i] = normed[mask].mean(axis=0)

        self.classes_ = classes
        self.prototypes_ = _l2_normalize(prototypes)
        return self

    def _similarity(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.prototypes_ is None:
            raise RuntimeError("classifier must be fitted before use")
        x = _l2_normalize(np.asarray(features, dtype=np.float64))
        return x @ self.prototypes_.T

    def predict(self, features: NDArray[np.float64]) -> list[str]:
        sims = self._similarity(features)
        return [self.classes_[i] for i in np.argmax(sims, axis=1)]

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """Softmax over temperature-scaled cosine similarities."""
        sims = np.atleast_2d(self._similarity(features)) * self.temperature
        sims -= sims.max(axis=1, keepdims=True)  # stabilise the exponential
        exp = np.exp(sims)
        return exp / exp.sum(axis=1, keepdims=True)
