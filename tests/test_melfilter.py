import numpy as np

from soundscape.features.melfilter import hz_to_mel, mel_filterbank, mel_to_hz


def test_hz_mel_roundtrip():
    freqs = np.array([0.0, 100.0, 440.0, 1000.0, 8000.0])
    recovered = mel_to_hz(hz_to_mel(freqs))
    assert np.allclose(recovered, freqs, atol=1e-6)


def test_filterbank_shape():
    fb = mel_filterbank(sample_rate=16000, n_fft=512, n_mels=40)
    assert fb.shape == (40, 512 // 2 + 1)


def test_filters_are_nonnegative():
    fb = mel_filterbank(sample_rate=16000, n_fft=512, n_mels=40)
    assert np.all(fb >= 0.0)


def test_each_filter_has_support():
    fb = mel_filterbank(sample_rate=16000, n_fft=1024, n_mels=32)
    # every mel band should place weight on at least one FFT bin
    assert np.all(fb.sum(axis=1) > 0.0)
