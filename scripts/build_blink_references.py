"""从完整源片段 Blendshape 与逐帧证据生成眨眼参照 sidecar。

检测阈值没有生产默认值；正式运行必须显式提供证据冻结的判据与规则版本。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.blink_references import (  # noqa: E402
    BlinkDetectionSettings,
    build_blink_source_reference,
    write_blink_source_reference,
)
from src.data.missing_evidence import (  # noqa: E402
    MissingEvidenceSettings,
    load_blendshape_evidence,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析显式判据。"""
    parser = argparse.ArgumentParser(
        description="从完整源片段建立眨眼事件与匹配窗口参照"
    )
    parser.add_argument("blendshape", type=Path, help="源片段 (T, 52) .npy")
    parser.add_argument("--clip-id", required=True, help="源片段身份")
    parser.add_argument("--fps", type=int, required=True, help="源片段帧率")
    parser.add_argument(
        "--close-threshold",
        type=float,
        required=True,
        help="闭合幅度阈值；无生产默认值",
    )
    parser.add_argument(
        "--pair-tolerance-frames",
        type=int,
        required=True,
        help="双眼时间配对容差（帧）；无生产默认值",
    )
    parser.add_argument(
        "--plateau-atol",
        type=float,
        required=True,
        help="最大闭合平台绝对容差；无生产默认值",
    )
    parser.add_argument(
        "--rule-version",
        required=True,
        help="冻结判据/规则版本，必须可追溯到本轮协议",
    )
    parser.add_argument(
        "--source-start-unknown",
        action="store_true",
        help="源切片起点被上游截断，开始/前状态不可知",
    )
    parser.add_argument(
        "--source-end-unknown",
        action="store_true",
        help="源切片终点被上游截断，恢复/后状态不可知",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """生成并原子写入 ``{clip_id}_blink_reference.json``。"""
    args = parse_args(argv)
    blendshape_path = Path(args.blendshape)
    sequence = np.load(blendshape_path)
    evidence = load_blendshape_evidence(
        blendshape_path,
        frame_count=int(sequence.shape[0]),
        settings=MissingEvidenceSettings(enabled=True, unknown_policy="fail"),
        clip_id=args.clip_id,
    )
    reference = build_blink_source_reference(
        clip_id=args.clip_id,
        sequence=sequence,
        evidence_statuses=evidence.statuses,
        fps=args.fps,
        settings=BlinkDetectionSettings(
            close_threshold=args.close_threshold,
            pair_tolerance_frames=args.pair_tolerance_frames,
            plateau_atol=args.plateau_atol,
            source_start_known=not args.source_start_unknown,
            source_end_known=not args.source_end_unknown,
        ),
        rule_version=args.rule_version,
    )
    path = write_blink_source_reference(blendshape_path, reference)
    print(
        json.dumps(
            {
                "clip_id": args.clip_id,
                "event_count": len(reference.events),
                "path": str(path),
                "rule_version": args.rule_version,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
