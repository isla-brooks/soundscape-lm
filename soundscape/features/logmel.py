"""Log-mel spectrogram extraction."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from soundscape.features.config import FeatureConfig
from soundscape.features.melfilter import mel_filterbank
from soundscape.features.stft import power_spectrogram


def logmel_spectrogram(
    signal: NDArray[np.float64],
    config: FeatureConfig | None = None,
) -> NDArray[np.float64]:
    """Compute a log-mel spectrogram of shape ``(n_frames, n_mels)``.

    A small ``log_offset`` is added before the logarithm to avoid ``-inf`` on
    silent frames.
    """
    if config is None:
        config = FeatureConfig()
    power = power_spectrogram(
        signal,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
    )
    fb = mel_filterbank(
        sample_rate=config.sample_rate,
        n_fft=config.n_fft,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.effective_fmax,
    )
    mel_power = power @ fb.T
    return np.log(mel_power + config.log_offset)
