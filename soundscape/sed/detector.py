"""Sound event detection driven by a frame-level probability model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from soundscape.features import FeatureConfig, logmel_spectrogram
from soundscape.sed.events import Event
from soundscape.sed.postprocess import decode_events


class FrameModel(Protocol):
    """Maps ``(frames, bands)`` features to ``(frames, classes)`` probabilities."""

    def __call__(self, features: NDArray[np.float64]) -> NDArray[np.float64]: ...


def sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-x))


class LinearFrameModel:
    """A single linear layer followed by a sigmoid — a minimal frame model.

    Useful as a baseline and for exercising the detection pipeline without a
    heavyweight neural network. Weights can be supplied directly or drawn from
    a seeded RNG.
    """

    def __init__(
        self,
        weights: NDArray[np.float64],
        bias: NDArray[np.float64] | None = None,
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        n_classes = self.weights.shape[1]
        self.bias = np.zeros(n_classes) if bias is None else np.asarray(bias, dtype=np.float64)

    @classmethod
    def random(cls, n_bands: int, n_classes: int, seed: int = 0) -> LinearFrameModel:
        rng = np.random.default_rng(seed)
        return cls(rng.standard_normal((n_bands, n_classes)) * 0.1)

    def __call__(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        return sigmoid(np.asarray(features, dtype=np.float64) @ self.weights + self.bias)


class SoundEventDetector:
    """Extract features, run a frame model and decode probabilities to events."""

    def __init__(
        self,
        frame_model: FrameModel,
        labels: Sequence[str],
        feature_config: FeatureConfig | None = None,
        *,
        threshold: float = 0.5,
        median_kernel: int = 5,
        min_duration: float = 0.0,
    ) -> None:
        self.frame_model = frame_model
        self.labels = list(labels)
        self.feature_config = feature_config or FeatureConfig()
        self.threshold = threshold
        self.median_kernel = median_kernel
        self.min_duration = min_duration

    def detect_from_features(self, features: NDArray[np.float64]) -> list[Event]:
        probabilities = self.frame_model(features)
        return decode_events(
            probabilities,
            self.labels,
            self.feature_config.frame_rate,
            threshold=self.threshold,
            median_kernel=self.median_kernel,
            min_duration=self.min_duration,
        )

    def detect(self, signal: NDArray[np.float64]) -> list[Event]:
        features = logmel_spectrogram(signal, self.feature_config)
        return self.detect_from_features(features)
