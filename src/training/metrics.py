"""训练评估指标（第四批，docs/plans/training-scripts-plan.md §五）。

帧级指标（MSE / MAE / Velocity MAE）按 valid_frames 掩码（T-11），码级
准确率按 valid_codes 掩码。目标阈值（MSE<0.01 / MAE<0.05 / Velocity
MAE<0.02）仅记录于 ModelConstruction §五，不在代码硬编码。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from src.blendshape import action_channel_indices


def _valid_mask(T: int, valid: Tensor, device: torch.device) -> Tensor:
    """帧/码级有效掩码 (1, T)：位置 i < valid 为 True。"""
    return torch.arange(T, device=device)[None, :] < valid.to(device=device)[:, None]


def compute_blendshape_metrics(
    pred: Tensor,
    target: Tensor,
    valid_frames: Tensor,
    *,
    channel_names: Sequence[str] | None = None,
) -> dict[str, float]:
    """计算帧级直接动作指标（按 valid_frames 掩码平均）。

    Args:
        pred: 预测 Blendshape (B, T, 52)，值域 [0, 1]。
        target: 目标 Blendshape (B, T, 52)。
        valid_frames: 每样本有效帧数 (B,)。
        channel_names: 与最后一维对应的通道元数据；默认使用当前 52 维契约。
    Returns:
        {"mse", "mae", "velocity_mae"}；``_neutral`` 不参与计算。
    """
    indices = action_channel_indices(
        channel_names,
        expected_dimension=pred.shape[-1],
    )
    pred_action = pred[..., indices]
    target_action = target[..., indices]
    arange = _valid_mask(pred.shape[1], valid_frames, pred.device)  # (B, T)
    mask = arange.unsqueeze(-1)  # (B, T, 1)
    n_channels = len(indices)
    n = mask.sum().clamp(min=1.0) * n_channels

    mse = ((pred_action - target_action) ** 2 * mask).sum() / n
    mae = ((pred_action - target_action).abs() * mask).sum() / n

    mask_v = arange[:, 1:] & arange[:, :-1]  # 帧 i 与 i-1 均有效
    pred_v = pred_action[:, 1:] - pred_action[:, :-1]
    target_v = target_action[:, 1:] - target_action[:, :-1]
    velocity_mae = ((pred_v - target_v).abs() * mask_v.unsqueeze(-1)).sum() / (
        mask_v.sum().clamp(min=1.0) * n_channels
    )

    return {
        "mse": float(mse.item()),
        "mae": float(mae.item()),
        "velocity_mae": float(velocity_mae.item()),
    }


def code_accuracy(
    logits: Tensor,
    codes: Tensor,
    valid_codes: Tensor,
) -> float:
    """离散码预测准确率（按 valid_codes 掩码）。

    Args:
        logits: 码预测 logits (B, T, K)。
        codes: 目标离散码 (B, T)。
        valid_codes: 每样本有效码数 (B,)。
    Returns:
        掩码正确率（float，0~1）。
    """
    mask = _valid_mask(codes.shape[1], valid_codes, logits.device)
    correct = (logits.argmax(dim=-1) == codes) & mask
    return float(correct.sum().item() / mask.sum().clamp(min=1).item())
