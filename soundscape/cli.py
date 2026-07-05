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


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from typing import cast

    from soundscape.io.labels import read_event_list

    reference = read_event_list(args.reference)
    estimated = read_event_list(args.estimated)
    labels = sorted({e.label for e in reference} | {e.label for e in estimated})

    result: dict[str, float]
    if args.mode == "segment":
        from soundscape.metrics.segment import SegmentBasedMetrics

        seg = SegmentBasedMetrics(labels, time_resolution=args.resolution)
        overall = seg.evaluate(reference, estimated).results()["overall"]
        result = cast("dict[str, float]", overall)
    else:
        from soundscape.metrics.event import EventBasedMetrics

        ev = EventBasedMetrics(labels, t_collar=args.collar)
        result = ev.evaluate(reference, estimated).results()

    for key, value in result.items():
        print(f"{key}: {float(value):.4f}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    import numpy as np

    from soundscape.features import FeatureConfig
    from soundscape.llm.describe import SceneNarrator
    from soundscape.sed import LinearFrameModel, SoundEventDetector
    from soundscape.sed.labels import DESED_EVENTS

    cfg = FeatureConfig()
    rng = np.random.default_rng(args.seed)
    signal = rng.standard_normal(int(cfg.sample_rate * args.seconds)) * 0.05

    model = LinearFrameModel.random(cfg.n_mels, len(DESED_EVENTS), seed=args.seed)
    detector = SoundEventDetector(model, DESED_EVENTS, cfg)
    events = detector.detect(signal)

    print(f"检测到 {len(events)} 个事件")
    print(SceneNarrator(language="zh").describe("street_traffic", events))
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

    p_eval = sub.add_parser("evaluate", help="计算声音事件检测指标")
    p_eval.add_argument("--reference", required=True, help="参考事件列表文件")
    p_eval.add_argument("--estimated", required=True, help="预测事件列表文件")
    p_eval.add_argument("--mode", default="segment", choices=["segment", "event"])
    p_eval.add_argument("--resolution", type=float, default=1.0, help="分段时间分辨率（秒）")
    p_eval.add_argument("--collar", type=float, default=0.2, help="事件匹配时间容差（秒）")
    p_eval.set_defaults(handler=_cmd_evaluate)

    p_demo = sub.add_parser("demo", help="在合成音频上运行完整流程")
    p_demo.add_argument("--seconds", type=float, default=4.0)
    p_demo.add_argument("--seed", type=int, default=0)
    p_demo.set_defaults(handler=_cmd_demo)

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
