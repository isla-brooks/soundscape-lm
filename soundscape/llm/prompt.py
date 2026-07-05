"""场景描述的提示词模板与离线渲染。

支持中文（``"zh"``）与英文（``"en"``）两种输出。``render_description`` 给出不依赖
任何模型的确定性描述，``build_prompt`` 则拼装成可交给大语言模型的提示词。
"""

from __future__ import annotations

from collections.abc import Sequence

from soundscape.sed.events import Event

_INSTRUCTION = {
    "zh": "你是一名声音场景分析助手。请根据以下声学分析结果，用一段简洁自然的中文描述这个环境：",
    "en": (
        "You are a sound-scene analyst. Using the acoustic analysis below, "
        "describe the environment in one concise English paragraph:"
    ),
}
_SCENE_LINE = {"zh": "声学场景：{scene}", "en": "Acoustic scene: {scene}"}
_EVENTS_HEADER = {"zh": "检测到的声音事件：", "en": "Detected sound events:"}
_NO_EVENTS = {"zh": "（未检测到明显的声音事件）", "en": "(no salient sound events detected)"}


def _pick(mapping: dict[str, str], language: str) -> str:
    if language not in mapping:
        raise ValueError(f"unsupported language: {language!r}")
    return mapping[language]


def _format_events(events: Sequence[Event], language: str) -> str:
    if not events:
        return _pick(_NO_EVENTS, language)
    return "\n".join(f"- {e.label} ({e.onset:.1f}-{e.offset:.1f}s)" for e in events)


def render_facts(scene: str, events: Sequence[Event], language: str = "zh") -> str:
    """A compact, machine-friendly summary of the analysis."""
    scene_line = _pick(_SCENE_LINE, language).format(scene=scene)
    header = _pick(_EVENTS_HEADER, language)
    return f"{scene_line}\n{header}\n{_format_events(events, language)}"


def build_prompt(scene: str, events: Sequence[Event], language: str = "zh") -> str:
    """Instruction + facts, ready to hand to an LLM backend."""
    return f"{_pick(_INSTRUCTION, language)}\n\n{render_facts(scene, events, language)}"
