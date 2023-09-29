"""Feature-extraction configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters for log-mel feature extraction.

    The defaults follow common low-complexity acoustic-scene-classification
    setups (32 kHz sampling, 1024-point FFT, 10 ms hop, 64 mel bands). All
    values are immutable so a config can be shared safely across models.
    """

    sample_rate: int = 32_000
    n_fft: int = 1024
    hop_length: int = 320
    win_length: int = 800
    n_mels: int = 64
    fmin: float = 0.0
    fmax: float | None = None
    log_offset: float = 1e-6

    def __post_init__(self) -> None:
        if self.n_fft <= 0:
            raise ValueError("n_fft must be positive")
        if self.hop_length <= 0:
            raise ValueError("hop_length must be positive")
        if self.win_length <= 0 or self.win_length > self.n_fft:
            raise ValueError("win_length must be in (0, n_fft]")
        if self.n_mels <= 0:
            raise ValueError("n_mels must be positive")
        if self.fmin < 0:
            raise ValueError("fmin must be non-negative")

    @property
    def effective_fmax(self) -> float:
        """Upper frequency bound, defaulting to the Nyquist frequency."""
        return self.fmax if self.fmax is not None else self.sample_rate / 2.0

    @property
    def frame_rate(self) -> float:
        """Number of feature frames produced per second of audio."""
        return self.sample_rate / self.hop_length
