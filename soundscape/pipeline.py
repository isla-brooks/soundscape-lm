"""端到端分析流程：特征 → 场景 + 事件 → 自然语言描述。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from soundscape.asc.classifier import SceneClassifier
from soundscape.asc.pooling import mean_std_pool
from soundscape.features import FeatureConfig, logmel_spectrogram
from soundscape.llm.describe import SceneNarrator
from soundscape.sed.detector import SoundEventDetector
from soundscape.sed.events import Event


@dataclass
class AnalysisResult:
    """The combined output of one analysis pass."""

    scene: str
    events: list[Event]
    description: str


class AnalysisPipeline:
    """Wire an ASC classifier, a SED detector and a narrator together.

    The classifier is expected to have been trained on the same clip-level
    pooling (:func:`mean_std_pool`) that this pipeline applies.
    """

    def __init__(
        self,
        classifier: SceneClassifier,
        detector: SoundEventDetector,
        narrator: SceneNarrator | None = None,
        feature_config: FeatureConfig | None = None,
    ) -> None:
        self.classifier = classifier
        self.detector = detector
        self.narrator = narrator or SceneNarrator()
        self.feature_config = feature_config or FeatureConfig()

    def analyze(self, signal: NDArray[np.float64]) -> AnalysisResult:
        features = logmel_spectrogram(signal, self.feature_config)
        pooled = mean_std_pool(features)[np.newaxis, :]
        # print("pooled", pooled.shape)  # debug
        scene = self.classifier.predict(pooled)[0]
        # TODO: batch multiple clips through the detector for throughput
        events = self.detector.detect_from_features(features)
        description = self.narrator.describe(scene, events)
        return AnalysisResult(scene=scene, events=events, description=description)
