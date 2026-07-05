"""场景描述示例：由场景标签 + 事件列表生成中/英文描述。

运行方式::

    python examples/describe_scene.py
"""

from __future__ import annotations

from soundscape.llm import SceneNarrator, TemplateBackend
from soundscape.sed.events import Event


def main() -> None:
    scene = "home"
    events = [
        Event(0.5, 2.0, "Speech"),
        Event(1.0, 1.4, "Dishes"),
        Event(3.0, 6.0, "Frying"),
    ]

    print("中文：", SceneNarrator(language="zh").describe(scene, events))
    print("English:", SceneNarrator(language="en").describe(scene, events))

    # 演示可插拔后端：这里用离线占位后端，替换成 OpenAIBackend 即可接入真实模型。
    narrator = SceneNarrator(backend=TemplateBackend(), language="zh")
    print("\n交给后端的提示词：")
    print(narrator.describe(scene, events))


if __name__ == "__main__":
    main()
