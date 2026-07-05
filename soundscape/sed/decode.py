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
