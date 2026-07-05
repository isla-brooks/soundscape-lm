"""特征提取子包：帧切分、STFT 与 log-mel 频谱。"""

from soundscape.features.config import FeatureConfig
from soundscape.features.melspec import logmel_spectrogram

__all__ = ["FeatureConfig", "logmel_spectrogram"]
