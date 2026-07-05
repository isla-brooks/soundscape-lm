import numpy as np

from soundscape.asc.classifier import PrototypeSceneClassifier
from soundscape.asc.pooling import mean_std_pool
from soundscape.features import FeatureConfig, logmel_spectrogram
from soundscape.pipeline import AnalysisPipeline, AnalysisResult
from soundscape.sed import LinearFrameModel, SoundEventDetector
from soundscape.sed.labels import DESED_EVENTS


def test_pipeline_end_to_end():
    cfg = FeatureConfig(sample_rate=16000, n_fft=512, hop_length=256, win_length=512, n_mels=32)
    rng = np.random.default_rng(0)

    # two synthetic "scenes" separated by a DC offset
    quiet = rng.standard_normal(16000) * 0.1
    loud = rng.standard_normal(16000) * 0.1 + 0.5
    pooled = np.vstack([mean_std_pool(logmel_spectrogram(s, cfg)) for s in (quiet, loud)])
    classifier = PrototypeSceneClassifier().fit(pooled, ["park", "street_traffic"])

    model = LinearFrameModel.random(cfg.n_mels, len(DESED_EVENTS), seed=1)
    detector = SoundEventDetector(model, DESED_EVENTS, cfg)
    pipeline = AnalysisPipeline(classifier, detector, feature_config=cfg)

    result = pipeline.analyze(quiet)
    assert isinstance(result, AnalysisResult)
    assert result.scene in {"park", "street_traffic"}
    assert isinstance(result.description, str)
    assert result.description
