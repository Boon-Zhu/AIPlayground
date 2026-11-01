"""源片段活动范围参照与双门限迟滞；参数须由调用者显式提供。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.blendshape import action_channel_indices
from src.training.loss_scale_calibration import (
    LossScaleCalibration,
    validate_change_spans,
)


@dataclass(frozen=True)
class ActivityReference:
    """独立活动参照；不得使用端点变化尺度替代。"""

    channel_names: tuple[str, ...]
    spans: tuple[int, ...]
    values: Mapping[tuple[int, str], float]
    floor: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        action_channel_indices(
            self.channel_names, expected_dimension=len(self.channel_names)
        )
        if "_neutral" in self.channel_names:
            raise ValueError("活动参照不包含 _neutral")
        validate_change_spans(self.spans)
        if not all(math.isfinite(x) for x in (self.floor, self.alpha, self.beta)):
            raise ValueError("活动门限参数必须有限")
        if self.floor <= 0 or self.alpha < 0 or self.alpha >= self.beta:
            raise ValueError("活动下限须为正，且 0 <= alpha < beta")
        expected = {(span, name) for span in self.spans for name in self.channel_names}
        if set(self.values) != expected:
            raise ValueError("活动资产的通道和跨度必须精确匹配")
        if any(not math.isfinite(v) or v < 0 for v in self.values.values()):
            raise ValueError("活动参照必须有限且非负")


def build_activity_states(
    ground_truth: torch.Tensor,
    reference: ActivityReference,
    *,
    reliable_frames: torch.Tensor | None = None,
) -> dict[int, torch.Tensor]:
    """一次处理完整源片段，返回逐 pair 的 -1 未定、0 静止、1 活动。"""
    if ground_truth.ndim != 2 or ground_truth.shape[1] != len(reference.channel_names):
        raise ValueError("源片段通道与活动资产不匹配")
    if not torch.isfinite(ground_truth).all():
        raise ValueError("源片段必须有限")
    if reliable_frames is None:
        reliable_frames = torch.ones(
            ground_truth.shape[0], dtype=torch.bool, device=ground_truth.device
        )
    if (
        reliable_frames.shape != (ground_truth.shape[0],)
        or reliable_frames.dtype != torch.bool
    ):
        raise ValueError("reliable_frames 必须是源片段长度的布尔掩码")
    reliable_frames = reliable_frames.to(ground_truth.device)
    gt = ground_truth.detach()
    result: dict[int, torch.Tensor] = {}
    for span in reference.spans:
        length = max(gt.shape[0] - span, 0)
        states = torch.full(
            (length, gt.shape[1]), -1, dtype=torch.int8, device=gt.device
        )
        refs = gt.new_tensor(
            [
                max(reference.values[span, name], reference.floor)
                for name in reference.channel_names
            ]
        )
        previous = torch.full((gt.shape[1],), -1, dtype=torch.int8, device=gt.device)
        for start in range(length):
            if not bool(reliable_frames[start : start + span + 1].all()):
                previous.fill_(-1)
                continue
            interval = gt[start : start + span + 1]
            extent = interval.amax(dim=0) - interval.amin(dim=0)
            previous = torch.where(
                extent > reference.beta * refs,
                1,
                torch.where(extent < reference.alpha * refs, 0, previous),
            ).to(torch.int8)
            states[start] = previous
        result[span] = states
    return result


def crop_activity_states(
    states: Mapping[int, torch.Tensor], *, start: int, length: int
) -> dict[int, torch.Tensor]:
    """按窗口起点裁源片段 pair；padding 与越界 pair 标为未定。"""
    if start < 0 or length < 0:
        raise ValueError("窗口起点和长度必须非负")
    cropped = {}
    for span, source in states.items():
        count = max(length - span, 0)
        window = source.new_full((count, source.shape[1]), -1)
        available = source[start : start + count]
        window[: len(available)] = available
        cropped[span] = window
    return cropped


def activity_reference_from_calibration(
    calibration: LossScaleCalibration,
    *,
    spans: tuple[int, ...],
    quantile: str,
    alpha: float,
    beta: float,
) -> ActivityReference:
    """消费 04 已校验资产中的独立活动统计和活动下限。"""
    from src.blendshape import ACTION_CHANNEL_NAMES

    floor = calibration.payload["floors"]["activity_reference"]["value"]
    if floor is None:
        raise ValueError("活动资产缺少独立 activity_reference 下限")
    if calibration.payload.get("spans") != list(spans):
        raise ValueError("活动资产跨度不匹配")
    values = {
        (span, name): calibration.activity_reference(name, span, quantile)
        for span in spans
        for name in ACTION_CHANNEL_NAMES
    }
    return ActivityReference(
        ACTION_CHANNEL_NAMES, spans, values, float(floor), alpha, beta
    )
