"""Convert per-frame probabilities into discrete sound events."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.signal import medfilt

from soundscape.sed.decode import binarize, contiguous_segments
from soundscape.sed.events import Event, sort_events


def smooth_probabilities(
    probabilities: NDArray[np.float64],
    kernel_size: int = 5,
) -> NDArray[np.float64]:
    """Median-filter class probabilities along the time axis.

    Median filtering removes isolated one-frame spikes that would otherwise
    fragment an event. ``kernel_size`` must be odd; ``1`` is a no-op.
    """
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if kernel_size == 1:
        return probabilities
    if probabilities.ndim == 1:
        return medfilt(probabilities, kernel_size)
    smoothed = np.empty_like(probabilities)
    for c in range(probabilities.shape[1]):
        smoothed[:, c] = medfilt(probabilities[:, c], kernel_size)
    return smoothed


def decode_events(
    probabilities: NDArray[np.float64],
    labels: Sequence[str],
    frame_rate: float,
    *,
    threshold: float = 0.5,
    median_kernel: int = 5,
    min_duration: float = 0.0,
) -> list[Event]:
    """Decode a ``(frames, classes)`` probability matrix into events.

    Each class is smoothed, thresholded and split into contiguous active runs;
    frame indices are converted to seconds via ``frame_rate``. Runs shorter
    than ``min_duration`` seconds are dropped.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2:
        raise ValueError("expected a 2-D (frames, classes) array")
    if probabilities.shape[1] != len(labels):
        raise ValueError("number of columns must match number of labels")
    if frame_rate <= 0:
        raise ValueError("frame_rate must be positive")

    smoothed = smooth_probabilities(probabilities, median_kernel)
    mask = binarize(smoothed, threshold)

    events: list[Event] = []
    for c, label in enumerate(labels):
        for start, end in contiguous_segments(mask[:, c]):
            onset = start / frame_rate
            offset = end / frame_rate
            if offset - onset >= min_duration:
                events.append(Event(onset, offset, label))
    return sort_events(events)
