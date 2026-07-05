"""Segment-based sound-event-detection metrics.

Events are rasterised onto a fixed time grid (``time_resolution`` seconds) and
scored per segment, following the DCASE / ``sed_eval`` convention. Metrics can
be accumulated across many files before reading the aggregated result.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from soundscape.metrics.prf import f_measure, precision, recall
from soundscape.sed.events import Event


def event_roll(
    events: Sequence[Event],
    labels: Sequence[str],
    time_resolution: float,
    n_segments: int,
) -> NDArray[np.bool_]:
    """Rasterise events onto a ``(n_segments, n_labels)`` boolean grid."""
    index = {label: i for i, label in enumerate(labels)}
    roll = np.zeros((n_segments, len(labels)), dtype=bool)
    for event in events:
        if event.label not in index:
            continue
        start = int(math.floor(event.onset / time_resolution))
        end = int(math.ceil(event.offset / time_resolution))
        start = max(0, min(start, n_segments))
        end = max(0, min(end, n_segments))
        roll[start:end, index[event.label]] = True
    return roll


class SegmentBasedMetrics:
    """Accumulate segment-based precision, recall and F-score."""

    def __init__(self, labels: Sequence[str], time_resolution: float = 1.0) -> None:
        if time_resolution <= 0:
            raise ValueError("time_resolution must be positive")
        self.labels = list(labels)
        self.time_resolution = time_resolution
        n = len(self.labels)
        self._tp = np.zeros(n, dtype=np.int64)
        self._fp = np.zeros(n, dtype=np.int64)
        self._fn = np.zeros(n, dtype=np.int64)
        # error-rate accounting (substitutions / deletions / insertions)
        self._sub = 0
        self._del = 0
        self._ins = 0
        self._nref = 0

    def evaluate(
        self,
        reference: Sequence[Event],
        estimated: Sequence[Event],
        duration: float | None = None,
    ) -> SegmentBasedMetrics:
        """Score one file's reference vs. estimated events."""
        if duration is None:
            offsets = [e.offset for e in reference] + [e.offset for e in estimated]
            duration = max(offsets) if offsets else 0.0
        n_segments = max(1, int(math.ceil(duration / self.time_resolution)))

        ref = event_roll(reference, self.labels, self.time_resolution, n_segments)
        est = event_roll(estimated, self.labels, self.time_resolution, n_segments)

        self._tp += (ref & est).sum(axis=0)
        self._fp += (~ref & est).sum(axis=0)
        self._fn += (ref & ~est).sum(axis=0)

        # Per-segment error rate: within each segment the false negatives and
        # false positives are paired up into substitutions, and the surplus
        # becomes deletions or insertions (Mesaros et al., 2016).
        seg_fn = (ref & ~est).sum(axis=1)
        seg_fp = (~ref & est).sum(axis=1)
        self._sub += int(np.minimum(seg_fn, seg_fp).sum())
        self._del += int(np.maximum(seg_fn - seg_fp, 0).sum())
        self._ins += int(np.maximum(seg_fp - seg_fn, 0).sum())
        self._nref += int(ref.sum())
        return self

    def results(self) -> dict[str, object]:
        """Return overall (micro) and per-class metrics."""
        tp, fp, fn = int(self._tp.sum()), int(self._fp.sum()), int(self._fn.sum())
        # guard against reading results before any file was evaluated
        nref = self._nref if self._nref > 0 else 1
        error_rate = (self._sub + self._del + self._ins) / nref
        overall = {
            "precision": precision(tp, fp),
            "recall": recall(tp, fn),
            "f_measure": f_measure(tp, fp, fn),
            "error_rate": error_rate,
            "substitution_rate": self._sub / nref,
            "deletion_rate": self._del / nref,
            "insertion_rate": self._ins / nref,
        }
        per_class = {
            label: {
                "precision": precision(int(self._tp[i]), int(self._fp[i])),
                "recall": recall(int(self._tp[i]), int(self._fn[i])),
                "f_measure": f_measure(int(self._tp[i]), int(self._fp[i]), int(self._fn[i])),
            }
            for i, label in enumerate(self.labels)
        }
        return {"overall": overall, "class_wise": per_class}
