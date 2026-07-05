"""Triangular mel filterbank construction (Slaney-normalised)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def hz_to_mel(freq: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """HTK mel scale."""
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def mel_to_hz(mel: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Inverse of :func:`hz_to_mel`."""
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
    *,
    norm: str | None = "slaney",
) -> NDArray[np.float64]:
    """Build a ``(n_mels, n_fft // 2 + 1)`` mel filterbank matrix.

    Each row is a triangular filter; with ``norm="slaney"`` filters are scaled
    to unit area so louder low-frequency bands do not dominate.
    """
    if fmax is None:
        fmax = sample_rate / 2.0
    # filters above Nyquist carry no energy; clamp so callers can pass a loose
    # upper bound without producing empty rows.
    fmax = min(fmax, sample_rate / 2.0)
    if fmin >= fmax:
        raise ValueError("fmin must be smaller than fmax")

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min = 2595.0 * np.log10(1.0 + fmin / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + fmax / 700.0)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = hz_points[m - 1], hz_points[m], hz_points[m + 1]
        left = (fft_freqs - f_left) / (f_center - f_left)
        right = (f_right - fft_freqs) / (f_right - f_center)
        weights[m - 1] = np.maximum(0.0, np.minimum(left, right))

    if norm == "slaney":
        enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels])
        weights *= enorm[:, np.newaxis]
    return weights
