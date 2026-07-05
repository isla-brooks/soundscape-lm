"""Convert per-frame probabilities into discrete sound events."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import medfilt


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
