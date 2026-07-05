"""DCASE 风格的标签文件读写。

事件列表文件每行三列（制表符分隔）：``onset<TAB>offset<TAB>label``。
场景标签文件每行两列：``filename<TAB>scene_label``。以 ``#`` 开头的行视为注释。
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

from soundscape.sed.events import Event

PathLike = Union[str, Path]


def read_event_list(path: PathLike) -> list[Event]:
    """Read a tab-separated ``onset offset label`` file into events."""
    events: list[Event] = []
    text = Path(path).read_text(encoding="utf-8")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            raise ValueError(f"{path}:{lineno}: expected 3 tab-separated fields")
        onset, offset, label = parts[0], parts[1], parts[2]
        events.append(Event(float(onset), float(offset), label.strip()))
    return events


def write_event_list(path: PathLike, events: list[Event]) -> None:
    """Write events to a tab-separated file with millisecond precision."""
    lines = [f"{e.onset:.3f}\t{e.offset:.3f}\t{e.label}" for e in events]
    body = "\n".join(lines)
    Path(path).write_text(body + "\n" if body else "", encoding="utf-8")


def read_scene_labels(path: PathLike) -> dict[str, str]:
    """Read a ``filename<TAB>scene`` mapping."""
    mapping: dict[str, str] = {}
    text = Path(path).read_text(encoding="utf-8")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"{path}:{lineno}: expected 2 tab-separated fields")
        mapping[parts[0].strip()] = parts[1].strip()
    return mapping


def write_scene_labels(path: PathLike, mapping: dict[str, str]) -> None:
    """Write a ``filename<TAB>scene`` mapping, sorted by filename."""
    lines = [f"{name}\t{label}" for name, label in sorted(mapping.items())]
    body = "\n".join(lines)
    Path(path).write_text(body + "\n" if body else "", encoding="utf-8")
