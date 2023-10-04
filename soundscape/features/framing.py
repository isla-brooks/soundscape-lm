"""Signal framing and analysis windows."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def hann_window(length: int, *, periodic: bool = True) -> NDArray[np.float64]:
    """Return a Hann window.

    A *periodic* window (the default) is the right choice for spectral
    analysis; a symmetric one is meant for filter design.
    """
    if length <= 0:
        raise ValueError("window length must be positive")
    if length == 1:
        return np.ones(1, dtype=np.float64)
    denom = length if periodic else length - 1
    n = np.arange(length, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)


def num_frames(n_samples: int, frame_length: int, hop_length: int) -> int:
    """Number of frames produced by :func:`frame_signal`."""
    if n_samples <= frame_length:
        return 1
    return 1 + int(np.ceil((n_samples - frame_length) / hop_length))


def frame_signal(
    signal: NDArray[np.float64],
    frame_length: int,
    hop_length: int,
) -> NDArray[np.float64]:
    """Slice a 1-D signal into overlapping frames.

    The tail is zero-padded so every sample belongs to at least one frame.
    Returns an array of shape ``(n_frames, frame_length)``.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("expected a 1-D signal")
    frames = num_frames(signal.shape[0], frame_length, hop_length)
    padded_len = (frames - 1) * hop_length + frame_length
    if padded_len > signal.shape[0]:
        signal = np.pad(signal, (0, padded_len - signal.shape[0]))
    windows = np.lib.stride_tricks.sliding_window_view(signal, frame_length)
    return np.ascontiguousarray(windows[::hop_length])
