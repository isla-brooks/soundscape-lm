"""Turn per-frame probabilities into binary activity masks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def binarize(
    probabilities: NDArray[np.float64],
    threshold: float = 0.5,
) -> NDArray[np.bool_]:
    """Threshold a probability array into a boolean activity mask.

    Works on 1-D ``(frames,)`` or 2-D ``(frames, classes)`` inputs.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1]")
    return np.asarray(probabilities, dtype=np.float64) >= threshold


def contiguous_segments(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Find runs of ``True`` in a 1-D boolean mask.

    Returns half-open ``(start, end)`` index pairs, so a run covering frames
    ``2, 3, 4`` yields ``(2, 5)``.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("expected a 1-D boolean mask")
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return list(zip(starts.tolist(), ends.tolist()))
