import numpy as np

from soundscape.sed.decode import binarize, contiguous_segments
from soundscape.sed.postprocess import decode_events, smooth_probabilities


def test_contiguous_segments_half_open():
    mask = np.array([0, 1, 1, 1, 0, 1, 0], dtype=bool)
    assert contiguous_segments(mask) == [(1, 4), (5, 6)]


def test_binarize_threshold():
    probs = np.array([0.1, 0.5, 0.9])
    assert binarize(probs, 0.5).tolist() == [False, True, True]


def test_median_filter_removes_single_spike():
    probs = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    smoothed = smooth_probabilities(probs, kernel_size=3)
    assert smoothed.max() == 0.0


def test_decode_events_recovers_block():
    # 10 frames, one class, active on frames 3..6 inclusive
    probs = np.zeros((10, 1))
    probs[3:7, 0] = 1.0
    events = decode_events(probs, ["Dog"], frame_rate=10.0, median_kernel=1)
    assert len(events) == 1
    ev = events[0]
    assert ev.label == "Dog"
    assert abs(ev.onset - 0.3) < 1e-9
    assert abs(ev.offset - 0.7) < 1e-9


def test_decode_events_min_duration_filter():
    probs = np.zeros((10, 1))
    probs[3, 0] = 1.0  # single frame -> 0.1s
    events = decode_events(probs, ["Dog"], frame_rate=10.0, median_kernel=1, min_duration=0.2)
    assert events == []
