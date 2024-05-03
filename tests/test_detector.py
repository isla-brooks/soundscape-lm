import numpy as np

from soundscape.features import FeatureConfig
from soundscape.sed.detector import LinearFrameModel, SoundEventDetector, sigmoid


def test_sigmoid_range_and_midpoint():
    y = sigmoid(np.array([-100.0, 0.0, 100.0]))
    assert y.min() >= 0.0 and y.max() <= 1.0
    assert abs(y[1] - 0.5) < 1e-9


def test_detector_detects_injected_activation():
    # frame model fires only when band 0 is active
    weights = np.zeros((4, 1))
    weights[0, 0] = 50.0
    model = LinearFrameModel(weights, bias=np.array([-25.0]))

    features = np.zeros((20, 4))
    features[5:10, 0] = 1.0

    cfg = FeatureConfig(sample_rate=16000, hop_length=1600)  # 10 frames/sec
    detector = SoundEventDetector(model, ["Dog"], cfg, median_kernel=1)
    events = detector.detect_from_features(features)

    assert len(events) == 1
    assert events[0].label == "Dog"
    assert abs(events[0].onset - 0.5) < 1e-9
    assert abs(events[0].offset - 1.0) < 1e-9


def test_random_model_output_is_probability():
    model = LinearFrameModel.random(8, 3, seed=2)
    probs = model(np.random.default_rng(0).standard_normal((15, 8)))
    assert probs.shape == (15, 3)
    assert probs.min() >= 0.0 and probs.max() <= 1.0
