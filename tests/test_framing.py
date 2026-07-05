import numpy as np

from soundscape.features.framing import frame_signal, hann_window, num_frames


def test_hann_window_length_and_endpoint():
    w = hann_window(8, periodic=True)
    assert len(w) == 8
    assert w[0] == 0.0


def test_hann_symmetric_endpoints_zero():
    w = hann_window(5, periodic=False)
    assert abs(w[0]) < 1e-12
    assert abs(w[-1]) < 1e-12


def test_hann_length_one():
    assert hann_window(1).tolist() == [1.0]


def test_num_frames_short_signal_is_one():
    assert num_frames(10, 16, 8) == 1


def test_frame_signal_shapes():
    signal = np.arange(100.0)
    frames = frame_signal(signal, 16, 8)
    assert frames.shape[1] == 16
    assert frames.shape[0] == num_frames(100, 16, 8)


def test_frame_signal_rejects_2d():
    try:
        frame_signal(np.zeros((2, 2)), 4, 2)
    except ValueError:
        return
    raise AssertionError("expected ValueError for 2-D input")
