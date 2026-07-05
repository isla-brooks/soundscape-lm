"""soundscape-lm — 环境声音理解工具包。

对外暴露最常用的配置、数据结构与标签集合。更细的功能位于各子包中：
``soundscape.features`` / ``soundscape.asc`` / ``soundscape.sed`` /
``soundscape.metrics`` / ``soundscape.retrieval`` / ``soundscape.llm``。
"""

from soundscape.asc.labels import TAU_SCENES
from soundscape.features import FeatureConfig
from soundscape.sed.events import Event, sort_events
from soundscape.sed.labels import DESED_EVENTS
from soundscape.version import __version__

__all__ = [
    "__version__",
    "FeatureConfig",
    "Event",
    "sort_events",
    "TAU_SCENES",
    "DESED_EVENTS",
]
