"""标签文件与元数据的读写。"""

from soundscape.io.labels import (
    read_event_list,
    read_scene_labels,
    write_event_list,
    write_scene_labels,
)

__all__ = [
    "read_event_list",
    "read_scene_labels",
    "write_event_list",
    "write_scene_labels",
]
