"""最小示例：对一段合成音频做特征提取与声音事件检测。

运行方式::

    python examples/analyze_clip.py

这里用随机权重的线性帧模型代替训练好的网络，仅用于演示数据流。
"""

from __future__ import annotations

import numpy as np

from soundscape.features import FeatureConfig, logmel_spectrogram
from soundscape.sed import LinearFrameModel, SoundEventDetector
from soundscape.sed.labels import DESED_EVENTS


def make_signal(sample_rate: int, seconds: float = 4.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal(int(sample_rate * seconds)) * 0.05


def main() -> None:
    cfg = FeatureConfig()
    signal = make_signal(cfg.sample_rate)

    features = logmel_spectrogram(signal, cfg)
    print(f"log-mel 特征形状: {features.shape}  (帧数, 梅尔频带)")
    print(f"帧率: {cfg.frame_rate:.1f} 帧/秒")

    model = LinearFrameModel.random(cfg.n_mels, len(DESED_EVENTS), seed=1)
    detector = SoundEventDetector(model, DESED_EVENTS, cfg, threshold=0.5)
    events = detector.detect(signal)

    print(f"检测到 {len(events)} 个事件")
    for event in events[:10]:
        print(f"  {event.onset:6.2f}-{event.offset:6.2f}s  {event.label}")


if __name__ == "__main__":
    main()
