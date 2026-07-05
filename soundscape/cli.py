"""命令行入口。

子命令在后续版本中逐步加入，这里先搭好参数解析骨架。
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from soundscape.version import __version__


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
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    return int(handler(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
