"""Short-time Fourier transform built on :func:`numpy.fft.rfft`.

Kept dependency-free on purpose: the magnitude spectrogram here matches what
``librosa.stft`` would produce for the same window, but without pulling in the
heavier audio stack.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from soundscape.features.framing import frame_signal, hann_window


def stft_magnitude(
    signal: NDArray[np.float64],
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
) -> NDArray[np.float64]:
    """Return the magnitude spectrogram of ``signal``.

    Output shape is ``(n_frames, n_fft // 2 + 1)``. Frames shorter than
    ``n_fft`` (only the last one after tail padding) are zero-padded up to the
    FFT size before the transform.
    """
    if win_length is None:
        win_length = n_fft
    if win_length > n_fft:
        raise ValueError("win_length cannot exceed n_fft")

    frames = frame_signal(signal, win_length, hop_length)
    window = hann_window(win_length)
    frames = frames * window

    if win_length < n_fft:
        pad = n_fft - win_length
        left = pad // 2
        frames = np.pad(frames, ((0, 0), (left, pad - left)))

    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    return np.abs(spectrum)


def power_spectrogram(
    signal: NDArray[np.float64],
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
) -> NDArray[np.float64]:
    """Squared magnitude spectrogram."""
    return np.square(stft_magnitude(signal, n_fft, hop_length, win_length))
