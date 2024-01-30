"""Precision / recall / F-measure from raw TP/FP/FN counts."""

from __future__ import annotations


def precision(tp: float, fp: float) -> float:
    denom = tp + fp
    return tp / denom if denom > 0 else 0.0


def recall(tp: float, fn: float) -> float:
    denom = tp + fn
    return tp / denom if denom > 0 else 0.0


def f_measure(tp: float, fp: float, fn: float, beta: float = 1.0) -> float:
    """F-beta score. Returns 0.0 when precision and recall are both zero."""
    p = precision(tp, fp)
    r = recall(tp, fn)
    denom = (beta**2) * p + r
    if denom <= 0:
        return 0.0
    return (1.0 + beta**2) * p * r / denom
