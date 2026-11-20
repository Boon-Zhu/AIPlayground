"""完整源片段的有限位置锚点；参数仅用于显式冻结的实验。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Sequence

import torch

from src.blendshape import action_channel_indices


@dataclass(frozen=True)
class AnchorSettings:
    """显式候选网格、通道上限、显著性与去冗余配置。"""

    grid_spacing: int
    max_per_channel: int
    prominence: float
    min_separation: int

    def __post_init__(self) -> None:
        if any(
            type(v) is not int
            for v in (self.grid_spacing, self.max_per_channel, self.min_separation)
        ):
            raise ValueError("网格间距、上限和去冗余间距必须为整数")
        if self.grid_spacing < 1 or self.max_per_channel < 2 or self.min_separation < 1:
            raise ValueError("网格间距、去冗余间距须为正，上限须至少为 2")
        if (
            isinstance(self.prominence, bool)
            or not math.isfinite(self.prominence)
            or self.prominence <= 0
        ):
            raise ValueError("prominence 必须为有限正数")


def select_key_state_anchors(
    target: torch.Tensor,
    reliable: torch.Tensor,
    channel_names: Sequence[str],
    settings: AnchorSettings,
    *,
    stage: int,
) -> torch.Tensor:
    """基于完整片段可靠 GT 选点，返回源时间轴上的逐通道布尔掩码。

    在可靠连续段的共享网格上识别峰谷、平台和返回初始水平的恢复；
    显著性比较段内两侧范围，平坦状态只取首个网格点。
    不可靠区间不插值、不推断关键状态。
    """
    if (
        target.ndim != 2
        or reliable.shape != target.shape[:1]
        or reliable.dtype != torch.bool
    ):
        raise ValueError("target 或 reliable 形状/类型错误")
    if not torch.isfinite(target).all() or stage not in (1, 2):
        raise ValueError("GT 必须有限且 stage 必须为 1 或 2")
    indices = action_channel_indices(channel_names, expected_dimension=target.shape[1])
    valid = reliable.nonzero().flatten().tolist()
    if not valid:
        raise ValueError("源片段没有可靠锚点")
    result = torch.zeros_like(target, dtype=torch.bool)
    first, last = valid[0], valid[-1]
    grid = list(range(0, target.shape[0], settings.grid_spacing))
    for c in indices:
        if stage == 2 and channel_names[c] in {"eyeBlinkLeft", "eyeBlinkRight"}:
            continue
        selected = [first] if first == last else [first, last]
        candidates: list[tuple[float, int]] = []
        # 可靠连续段各自分析；端点仅为邻域参照，不把非网格帧变成内部锚点。
        segments: list[list[int]] = []
        for t in valid:
            if not segments or t != segments[-1][-1] + 1:
                segments.append([])
            segments[-1].append(t)
        for segment in segments:
            points = sorted(
                set(
                    [
                        segment[0],
                        segment[-1],
                        *(t for t in grid if segment[0] <= t <= segment[-1]),
                    ]
                )
            )
            values = [float(target[t, c]) for t in points]
            i = 1
            while i < len(points) - 1:
                j = i
                while j + 1 < len(points) and values[j + 1] == values[i]:
                    j += 1
                if j + 1 >= len(points):
                    break
                value = values[i]
                left, right = values[i - 1], values[j + 1]
                peak = value > left and value > right
                trough = value < left and value < right
                if peak or trough:
                    left_extent = max(abs(value - v) for v in values[:i])
                    right_extent = max(abs(value - v) for v in values[j + 1 :])
                    score = min(left_extent, right_extent)
                    if score >= settings.prominence and points[i] in grid:
                        candidates.append((score, points[i]))
                # 恢复：先远离该连续段初始状态，再回到其显著性范围内。
                if (trough or peak) and points[i] in grid:
                    excursion = max(abs(v - values[0]) for v in values[:i])
                    if (
                        excursion >= settings.prominence
                        and abs(value - values[0]) < settings.prominence
                    ):
                        candidates.append((excursion, points[i]))
                i = j + 1
        for _, t in sorted(candidates, key=lambda item: (-item[0], item[1])):
            if len(selected) >= settings.max_per_channel:
                break
            if all(
                abs(t - previous) >= settings.min_separation for previous in selected
            ):
                selected.append(t)
        result[selected, c] = True
    if not result.any():
        raise ValueError("没有可用动作锚点")
    return result


def crop_key_state_anchors(anchors: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """裁取源锚点，保留原时间身份，不在窗口边缘补选。"""
    if (
        anchors.ndim != 2
        or anchors.dtype != torch.bool
        or not 0 <= start < end <= anchors.shape[0]
    ):
        raise ValueError("锚点或窗口坐标无效")
    return anchors[start:end].clone()


@dataclass(frozen=True)
class AnchorWindowReference:
    """源掩码及窗口身份；支持校验源上存在锚点但窗口自然为空。"""

    clip_id: str
    start_frame: int
    end_frame: int
    source_mask: torch.Tensor


def validate_anchor_window_reference(
    reference: AnchorWindowReference,
    mask: torch.Tensor,
    *,
    clip_id: str,
    start_frame: int,
    valid_frames: int,
) -> None:
    """校验源身份、坐标和完整源裁窗，拒绝伪造的空窗口。"""
    if not isinstance(reference, AnchorWindowReference):
        raise ValueError("缺少有效源锚点参照")
    source = reference.source_mask
    end = start_frame + valid_frames
    if (
        not clip_id
        or reference.clip_id != clip_id
        or reference.start_frame != start_frame
        or reference.end_frame != end
        or source.ndim != 2
        or source.dtype != torch.bool
        or not source.any()
        or source.shape[1] != mask.shape[1]
        or not 0 <= start_frame < end <= source.shape[0]
        or valid_frames > mask.shape[0]
    ):
        raise ValueError("源锚点参照身份、坐标或内容无效")
    expected = torch.nn.functional.pad(
        source[start_frame:end], (0, 0, 0, mask.shape[0] - valid_frames)
    )
    if not torch.equal(expected.to(mask.device), mask):
        raise ValueError("锚点掩码与源参照裁窗不一致")
