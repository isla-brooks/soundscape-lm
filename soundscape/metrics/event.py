"""Event-based sound-event-detection metrics.

An estimated event matches a reference event of the *same label* when its onset
falls within ``t_collar`` seconds and its offset within a tolerance that grows
with the reference duration. This mirrors the DCASE event-based scoring.
"""

from __future__ import annotations

from collections.abc import Sequence

from soundscape.metrics.prf import f_measure, precision, recall
from soundscape.sed.events import Event


def onset_close(reference: Event, estimated: Event, t_collar: float) -> bool:
    return abs(reference.onset - estimated.onset) <= t_collar


def offset_close(
    reference: Event,
    estimated: Event,
    t_collar: float,
    offset_ratio: float,
) -> bool:
    tolerance = max(t_collar, offset_ratio * reference.duration)
    return abs(reference.offset - estimated.offset) <= tolerance


def _match_label(
    references: list[Event],
    estimates: list[Event],
    t_collar: float,
    offset_ratio: float,
) -> tuple[int, int, int]:
    """Greedy one-to-one matching within a single label."""
    used: set[int] = set()
    tp = 0
    for ref in references:
        for j, est in enumerate(estimates):
            if j in used:
                continue
            if onset_close(ref, est, t_collar) and offset_close(
                ref, est, t_collar, offset_ratio
            ):
                used.add(j)
                tp += 1
                break
    fp = len(estimates) - tp
    fn = len(references) - tp
    return tp, fp, fn


class EventBasedMetrics:
    """Accumulate event-based precision, recall and F-score."""

    def __init__(
        self,
        labels: Sequence[str],
        t_collar: float = 0.2,
        offset_ratio: float = 0.2,
    ) -> None:
        if t_collar < 0:
            raise ValueError("t_collar must be non-negative")
        self.labels = list(labels)
        self.t_collar = t_collar
        self.offset_ratio = offset_ratio
        self._tp = 0
        self._fp = 0
        self._fn = 0

    def evaluate(
        self,
        reference: Sequence[Event],
        estimated: Sequence[Event],
    ) -> EventBasedMetrics:
        for label in self.labels:
            refs = [e for e in reference if e.label == label]
            ests = [e for e in estimated if e.label == label]
            tp, fp, fn = _match_label(refs, ests, self.t_collar, self.offset_ratio)
            self._tp += tp
            self._fp += fp
            self._fn += fn
        return self

    def results(self) -> dict[str, float]:
        return {
            "precision": precision(self._tp, self._fp),
            "recall": recall(self._tp, self._fn),
            "f_measure": f_measure(self._tp, self._fp, self._fn),
        }
