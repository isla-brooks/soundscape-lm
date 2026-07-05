import numpy as np

from soundscape.asc.classifier import PrototypeSceneClassifier
from soundscape.asc.pooling import mean_pool, mean_std_pool


def test_pooling_shapes():
    feats = np.random.default_rng(0).standard_normal((50, 8))
    assert mean_pool(feats).shape == (8,)
    assert mean_std_pool(feats).shape == (16,)


def test_prototype_classifier_separates_clusters():
    rng = np.random.default_rng(1)
    # two well separated clusters in feature space
    a = rng.standard_normal((20, 4)) + np.array([5.0, 0, 0, 0])
    b = rng.standard_normal((20, 4)) + np.array([0, 0, 0, 5.0])
    x = np.vstack([a, b])
    y = ["park"] * 20 + ["metro"] * 20

    clf = PrototypeSceneClassifier().fit(x, y)
    assert set(clf.classes_) == {"metro", "park"}
    preds = clf.predict(x)
    accuracy = np.mean([p == t for p, t in zip(preds, y)])
    assert accuracy > 0.9


def test_predict_proba_rows_sum_to_one():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((10, 4))
    y = ["a"] * 5 + ["b"] * 5
    clf = PrototypeSceneClassifier().fit(x, y)
    proba = clf.predict_proba(x)
    assert proba.shape == (10, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_predict_before_fit_raises():
    clf = PrototypeSceneClassifier()
    try:
        clf.predict(np.zeros((1, 4)))
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")
