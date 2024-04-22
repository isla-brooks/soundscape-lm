"""声音事件检测（SED）相关的数据结构与后处理。"""

from soundscape.sed.detector import LinearFrameModel, SoundEventDetector
from soundscape.sed.events import Event, sort_events
from soundscape.sed.postprocess import decode_events

__all__ = [
    "Event",
    "sort_events",
    "decode_events",
    "SoundEventDetector",
    "LinearFrameModel",
]
