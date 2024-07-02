"""命令行入口。

子命令：

* ``scenes`` / ``events`` —— 打印内置的场景 / 事件标签集合
* ``describe`` —— 根据场景标签与事件列表生成一段场景描述
* ``evaluate`` —— 比较参考与预测的事件列表并输出指标
* ``demo`` —— 在一段合成音频上跑通完整流程
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from soundscape.version import __version__


def _cmd_scenes(args: argparse.Namespace) -> int:
    from soundscape.asc.labels import TAU_SCENES

    for scene in TAU_SCENES:
        print(scene)
    return 0


def _cmd_events(args: argparse.Namespace) -> int:
    from soundscape.sed.labels import DESED_EVENTS

    for event in DESED_EVENTS:
        print(event)
    return 0


def _cmd_describe(args: argparse.Namespace) -> int:
    from soundscape.io.labels import read_event_list
    from soundscape.llm.describe import SceneNarrator

    events = read_event_list(args.events) if args.events else []
    narrator = SceneNarrator(language=args.lang)
    print(narrator.describe(args.scene, events))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soundscape",
        description="环境声音理解工具包（声学场景分类 + 声音事件检测）。",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"soundscape-lm {__version__}",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    sub.add_parser("scenes", help="列出内置声学场景标签").set_defaults(handler=_cmd_scenes)
    sub.add_parser("events", help="列出内置声音事件标签").set_defaults(handler=_cmd_events)

    p_describe = sub.add_parser("describe", help="生成场景描述")
    p_describe.add_argument("--scene", required=True, help="声学场景标签")
    p_describe.add_argument("--events", help="事件列表文件（onset offset label）")
    p_describe.add_argument("--lang", default="zh", choices=["zh", "en"], help="描述语言")
    p_describe.set_defaults(handler=_cmd_describe)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    return int(handler(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
