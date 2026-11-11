"""v2 在优化前登记的合成反例；不是人工标注或真实训练样本。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from scripts.experiments.blink_candidate.run import fixture as legacy_fixture
from src.blendshape import BLENDSHAPE_NAMES


@dataclass(frozen=True)
class FixtureSpec:
    """在观察优化结果之前确定每个反例的验收用途。"""

    name: str
    check: str
    legacy_hard_required: bool = True


FIXTURE_SPECS = (
    FixtureSpec("exact", "stable"),
    FixtureSpec("shifted", "hard_improvement"),
    FixtureSpec("low_amplitude", "hard_improvement"),
    FixtureSpec("missing", "hard_improvement"),
    FixtureSpec("extra_one", "hard_improvement"),
    FixtureSpec("extra_two", "hard_improvement"),
    FixtureSpec("missing_eye", "hard_improvement"),
    FixtureSpec("long_closure", "hard_improvement"),
    FixtureSpec("no_recovery", "hard_improvement"),
    FixtureSpec("merged_events", "hard_improvement"),
    FixtureSpec("explicit_none", "stable"),
    FixtureSpec("unknown_boundary", "hard_nonregression"),
    FixtureSpec("all_closed", "hard_improvement"),
    FixtureSpec("outside_window", "hard_improvement"),
    FixtureSpec("closing_short", "hard_improvement"),
    FixtureSpec("holding_short", "hard_improvement"),
    FixtureSpec("recovery_short", "hard_improvement"),
    FixtureSpec("swapped_events", "hard_improvement"),
    FixtureSpec("wavy", "stable"),
    FixtureSpec("combined_low_incomplete", "hard_improvement"),
    FixtureSpec("subthreshold_truth", "stable"),
    FixtureSpec("subthreshold_extra", "ordinary_improvement"),
    FixtureSpec("bilateral_offset_missing", "hard_improvement"),
    FixtureSpec("changed_baseline_exact", "stable"),
    FixtureSpec("all_unknown", "unknown", legacy_hard_required=False),
)


def fixture_spec(name: str) -> FixtureSpec:
    """返回预登记规则；未知名称不能退化为 exact 反例。"""
    for spec in FIXTURE_SPECS:
        if spec.name == name:
            return spec
    raise ValueError(f"unregistered fixture: {name}")


def fixture(
    name: str, config: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """复用历史 19 例，并以显式配置构造新增语义反例。"""
    fixture_spec(name)
    legacy_names = {spec.name for spec in FIXTURE_SPECS[:19]}
    raw = dict(config)
    if name in legacy_names:
        return legacy_fixture(name, raw)
    parameters = config["fixtures"]
    gt, pred, statuses = legacy_fixture("exact", raw)
    indices = [
        BLENDSHAPE_NAMES.index("eyeBlinkLeft"),
        BLENDSHAPE_NAMES.index("eyeBlinkRight"),
    ]
    baseline = float(parameters["baseline"])
    if name == "combined_low_incomplete":
        gt, pred, statuses = legacy_fixture("no_recovery", raw)
        pred[:, indices] = baseline + float(parameters["amplitude_scale"]) * (
            pred[:, indices] - baseline
        )
    elif name in {"subthreshold_truth", "subthreshold_extra"}:
        target_peak = float(parameters["subthreshold_amplitude"])
        scale = (target_peak - baseline) / (float(parameters["amplitude"]) - baseline)
        low = baseline + scale * (gt[:, indices] - baseline)
        if name == "subthreshold_truth":
            gt[:, indices] = low
            pred = gt.copy()
        else:
            gt[:, indices] = baseline
            pred[:, indices] = low
    elif name == "bilateral_offset_missing":
        eye_offset = int(parameters["bilateral_offset_frames"])
        movement = int(parameters["shift_frames"])
        if not 0 < eye_offset < len(gt) or not 0 < movement < len(gt):
            raise ValueError("bilateral and prediction offsets must fit source")
        right = indices[1]
        gt[eye_offset:, right] = gt[:-eye_offset, right].copy()
        gt[:eye_offset, right] = baseline
        pred[:, indices] = baseline
        pred[movement:, indices[0]] = gt[:-movement, indices[0]]
    elif name == "changed_baseline_exact":
        center = float(parameters["centers"][0])
        recovery_start = center + float(parameters["plateau_frames"]) / 2
        recovery_end = recovery_start + float(parameters["half_width"])
        post_change = float(parameters["changed_baseline"]) - baseline
        offset = np.interp(
            np.arange(len(gt)), [recovery_start, recovery_end], [0.0, post_change]
        )
        gt[:, indices] += offset[:, None]
        pred = gt.copy()
    elif name == "all_unknown":
        statuses = ["unknown"] * len(gt)
        pred[:, indices] = baseline
    return gt, pred, statuses
