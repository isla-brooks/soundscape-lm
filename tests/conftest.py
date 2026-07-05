"""Shared pytest fixtures."""

import numpy as np
import pytest

from soundscape.features import FeatureConfig


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def small_config():
    return FeatureConfig(
        sample_rate=16000,
        n_fft=512,
        hop_length=256,
        win_length=512,
        n_mels=32,
    )


@pytest.fixture
def noise_signal(rng):
    """One second of low-level white noise at 16 kHz."""
    return rng.standard_normal(16000) * 0.1
