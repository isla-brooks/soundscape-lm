"""把声学场景分类与声音事件检测的结果转成自然语言描述。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from soundscape.llm.backend import LLMBackend
from soundscape.llm.prompt import build_prompt
from soundscape.sed.events import Event, sort_events


def _dominant_labels(events: Sequence[Event], top: int = 3) -> list[str]:
    counts = Counter(e.label for e in events)
    return [label for label, _ in counts.most_common(top)]


def render_description(scene: str, events: Sequence[Event], language: str = "zh") -> str:
    """A deterministic, model-free description — the offline default."""
    events = sort_events(list(events))
    if language == "zh":
        if not events:
            return f"这段音频的声学场景很可能是「{scene}」，未检测到明显的前景声音事件。"
        labels = "、".join(_dominant_labels(events))
        return (
            f"这段音频的声学场景很可能是「{scene}」，"
            f"共检测到 {len(events)} 个声音事件，主要包括 {labels}。"
        )
    if language == "en":
        if not events:
            return (
                f"The acoustic scene is most likely '{scene}', "
                "with no salient foreground events."
            )
        labels = ", ".join(_dominant_labels(events))
        return (
            f"The acoustic scene is most likely '{scene}'. "
            f"{len(events)} sound events were detected, mainly {labels}."
        )
    raise ValueError(f"unsupported language: {language!r}")


class SceneNarrator:
    """Produce a scene description, optionally via an LLM backend.

    With no backend the deterministic :func:`render_description` is used, which
    keeps the toolkit fully offline. Supplying a backend routes a natural
    prompt through it instead.
    """

    def __init__(self, backend: LLMBackend | None = None, language: str = "zh") -> None:
        self.backend = backend
        self.language = language

    def describe(self, scene: str, events: Sequence[Event]) -> str:
        events = list(events)
        if self.backend is None:
            return render_description(scene, events, self.language)
        return self.backend.complete(build_prompt(scene, events, self.language))
