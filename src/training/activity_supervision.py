"""按状态、通道和功能组归约已归一化的变化误差。"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch

from src.blendshape import action_channel_indices

GROUPS = ("mouth_jaw", "eyelid", "eye_direction", "brow", "cheek_nose")


def functional_groups(
    channel_names: Sequence[str], *, stage: int
) -> dict[str, tuple[int, ...]]:
    """返回互斥的实际通道索引；阶段 2 的眨眼交给事件监督。"""
    action_channel_indices(channel_names, expected_dimension=len(channel_names))
    if stage not in (1, 2):
        raise ValueError("stage 只允许 1 或 2")
    groups: dict[str, list[int]] = {group: [] for group in GROUPS}
    for index, name in enumerate(channel_names):
        if name == "_neutral" or (
            stage == 2 and name in {"eyeBlinkLeft", "eyeBlinkRight"}
        ):
            continue
        if name.startswith(("mouth", "jaw")):
            group = "mouth_jaw"
        elif name.startswith(("eyeBlink", "eyeSquint", "eyeWide")):
            group = "eyelid"
        elif name.startswith("eyeLook"):
            group = "eye_direction"
        elif name.startswith("brow"):
            group = "brow"
        elif name.startswith(("cheek", "noseSneer")):
            group = "cheek_nose"
        else:
            raise ValueError(f"未分组通道: {name}")
        groups[group].append(index)
    return {group: tuple(indices) for group, indices in groups.items()}


def validate_activity_weights(
    state_weights: Mapping[int, float], group_weights: Mapping[str, float]
) -> None:
    """所有状态和组保留正权，防止消除基础监督覆盖。"""
    if set(state_weights) != {0, 1} or set(group_weights) != set(GROUPS):
        raise ValueError("必须显式提供完整状态与功能组权重")
    if any(
        not math.isfinite(float(value)) or value <= 0
        for value in (*state_weights.values(), *group_weights.values())
    ):
        raise ValueError("活动状态和功能组权重必须有限且大于零")


def reduce_activity_change(
    errors: torch.Tensor,
    pair_weights: torch.Tensor,
    states: torch.Tensor,
    channel_names: Sequence[str],
    *,
    stage: int,
    state_weights: Mapping[int, float],
    group_weights: Mapping[str, float],
) -> torch.Tensor:
    """对每个非空状态均值加权，组内均值后应用组权；空项跳过。"""
    stats = checked_activity_statistics(errors, pair_weights, states)
    return reduce_activity_statistics(
        stats,
        channel_names,
        stage=stage,
        state_weights=state_weights,
        group_weights=group_weights,
    )


def checked_activity_statistics(
    errors: torch.Tensor, pair_weights: torch.Tensor, states: torch.Tensor
) -> torch.Tensor:
    """核验输入后按状态和通道并行累计误差和权重。"""
    if (
        errors.ndim != 3
        or errors.shape != states.shape
        or errors.shape[:2] != pair_weights.shape
    ):
        raise ValueError("活动归约张量形状不一致")
    if (
        not torch.isfinite(errors).all()
        or not torch.isfinite(pair_weights).all()
        or (pair_weights < 0).any()
    ):
        raise ValueError("误差和 pair 权重必须有限且权重非负")
    if not torch.isin(states, states.new_tensor([-1, 0, 1])).all():
        raise ValueError("未知活动状态")
    return activity_statistics(errors, pair_weights, states)


def activity_statistics(
    errors: torch.Tensor, pair_weights: torch.Tensor, states: torch.Tensor
) -> torch.Tensor:
    """输出状态×通道×(误差分子, 权重分母)，可跨 batch 相加。"""
    weighted = torch.stack(
        [pair_weights.unsqueeze(-1) * (states == state) for state in (-1, 0, 1)]
    )
    return torch.stack(
        ((weighted * errors.unsqueeze(0)).sum(dim=(1, 2)), weighted.sum(dim=(1, 2))),
        dim=-1,
    )


def reduce_activity_statistics(
    stats: torch.Tensor,
    channel_names: Sequence[str],
    *,
    stage: int,
    state_weights: Mapping[int, float],
    group_weights: Mapping[str, float],
) -> torch.Tensor:
    """合并所有 batch 后从充分统计量计算全局状态及组归约。"""
    if stats.shape != (3, len(channel_names), 2):
        raise ValueError("活动统计形状不一致")
    validate_activity_weights(state_weights, group_weights)
    factors = stats.new_tensor([1.0, state_weights[0], state_weights[1]]).unsqueeze(-1)
    valid = stats[..., 1] > 0
    means = stats[..., 0] / torch.where(valid, stats[..., 1], 1)
    denominator = (factors * valid).sum(dim=0)
    channels = (means * factors * valid).sum(dim=0) / torch.where(
        denominator > 0, denominator, 1
    )
    result = channels.sum() * 0
    for name, indices in functional_groups(channel_names, stage=stage).items():
        if indices:
            count = (denominator[list(indices)] > 0).sum()
            result = result + group_weights[name] * channels[
                list(indices)
            ].sum() / count.clamp_min(1)
    return result
