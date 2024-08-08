import numpy as np

from soundscape.features.normalize import Standardizer, compute_band_stats


def test_standardizer_zero_mean_unit_variance():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 4)) * 3.0 + 5.0
    normed = Standardizer().fit_transform(x)
    assert np.allclose(normed.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(normed.std(axis=0), 1.0, atol=1e-2)


def test_transform_before_fit_raises():
    try:
        Standardizer().transform(np.zeros((2, 2)))
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError before fit")


def test_compute_band_stats_shapes():
    mean, std = compute_band_stats(np.zeros((10, 5)))
    assert mean.shape == (5,)
    assert std.shape == (5,)


def test_compute_band_stats_rejects_1d():
    try:
        compute_band_stats(np.zeros(5))
    except ValueError:
        return
    raise AssertionError("expected ValueError for 1-D input")
