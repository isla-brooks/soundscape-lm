import numpy as np

from soundscape.features import FeatureConfig, logmel_spectrogram


def _sine(freq, sr, seconds):
    t = np.arange(int(sr * seconds)) / sr
    return np.sin(2.0 * np.pi * freq * t)


def test_logmel_shape_matches_config():
    cfg = FeatureConfig(sample_rate=16000, n_fft=512, hop_length=256, win_length=512, n_mels=40)
    sig = _sine(440.0, cfg.sample_rate, 1.0)
    feat = logmel_spectrogram(sig, cfg)
    assert feat.shape[1] == 40
    assert feat.shape[0] >= 1


def test_logmel_is_deterministic():
    cfg = FeatureConfig(sample_rate=16000, n_fft=512, hop_length=256, win_length=512, n_mels=40)
    sig = _sine(440.0, cfg.sample_rate, 0.5)
    a = logmel_spectrogram(sig, cfg)
    b = logmel_spectrogram(sig, cfg)
    assert np.array_equal(a, b)


def test_tone_energy_localised_in_band():
    cfg = FeatureConfig(sample_rate=16000, n_fft=1024, hop_length=512, win_length=1024, n_mels=40)
    low = logmel_spectrogram(_sine(200.0, cfg.sample_rate, 1.0), cfg).mean(axis=0)
    high = logmel_spectrogram(_sine(6000.0, cfg.sample_rate, 1.0), cfg).mean(axis=0)
    # peak mel band of a 200 Hz tone sits below that of a 6 kHz tone
    assert int(np.argmax(low)) < int(np.argmax(high))
