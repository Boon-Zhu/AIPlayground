"""训练损失函数集合（第四批，docs/plans/training-scripts-plan.md §四）。

阶段 1（VQ-VAE）：重建 L1 + velocity L1（T-4）+ commitment（量化器内置，决议 #18）。
阶段 2（Transformer）：离散码交叉熵（valid_codes 掩码，B3-31）+ 直通估计（STE）
velocity 一致性（T-2/ADR 0004：前向 argmax 硬解码、反向 soft 权重梯度）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from src.models.vq_vae import VQVAE


def _frame_diff(x: torch.Tensor) -> torch.Tensor:
    """帧间差分 (B, T, C) → (B, T-1, C)。"""
    return x[:, 1:] - x[:, :-1]


def vqvae_loss(
    out: dict[str, torch.Tensor],
    target: torch.Tensor,
    weights: DictConfig,
    valid_frames: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """VQ-VAE 阶段 1 损失（T-4：velocity 用 L1）。

    Args:
        out: VQVAE.forward 输出（reconstructed / commitment_loss）。
        target: 目标 Blendshape (B, T, 52)。
        weights: cfg.loss_weights（l1 / velocity / commitment）。
        valid_frames: 可选有效帧数；仅有效帧及其内部帧间差分计入损失。
    Returns:
        {"total", "l1", "velocity", "commitment"}，各分量已乘权重。
    """
    recon = out["reconstructed"]
    if valid_frames is None:
        l1 = F.l1_loss(recon, target)
        velocity = F.l1_loss(_frame_diff(recon), _frame_diff(target))
    else:
        mask = (
            torch.arange(target.shape[1], device=target.device)[None, :]
            < valid_frames.to(target.device)[:, None]
        )
        l1 = ((recon - target).abs() * mask.unsqueeze(-1)).sum() / (
            mask.sum().clamp(min=1) * target.shape[-1]
        )
        mask_v = mask[:, 1:] & mask[:, :-1]
        velocity = (
            (_frame_diff(recon) - _frame_diff(target)).abs() * mask_v.unsqueeze(-1)
        ).sum() / (mask_v.sum().clamp(min=1) * target.shape[-1])
    commitment = out["commitment_loss"]

    l1_w = weights.l1 * l1
    velocity_w = weights.velocity * velocity
    commitment_w = weights.commitment * commitment
    return {
        "total": l1_w + velocity_w + commitment_w,
        "l1": l1_w,
        "velocity": velocity_w,
        "commitment": commitment_w,
    }


def cross_entropy_loss(
    logits: torch.Tensor,
    codes: torch.Tensor,
    valid_codes: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """离散码交叉熵（B3-31：按 valid_codes 掩码后平均）。

    Args:
        logits: 码预测 logits (B, T, K)。
        codes: 目标离散码 (B, T)。
        valid_codes: 每样本有效码数 (B,)。
    Returns:
        {"ce"}。
    """
    T = codes.shape[1]
    ce = F.cross_entropy(logits.permute(0, 2, 1), codes, reduction="none")  # (B, T)
    mask = (
        torch.arange(T, device=logits.device)[None, :]
        < valid_codes.to(device=logits.device)[:, None]
    )
    loss = (ce * mask).sum() / mask.sum().clamp(min=1.0)
    return {"ce": loss}


def velocity_consistency_loss(
    logits: torch.Tensor,
    blendshape: torch.Tensor,
    valid_frames: torch.Tensor,
    vqvae: VQVAE,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """阶段 2 辅助损失：直通估计（STE）velocity 一致性（T-2/ADR 0004）。

    前向用 argmax 离散码经冻结 VQ-VAE 解码得到真实重建；反向经
    softmax(logits/t) @ 冻结码本 的软权重路径回传梯度到 logits。

    Args:
        logits: 码预测 logits (B, T_code, K)。
        blendshape: 目标 Blendshape (B, 3*T_code, 52)。
        valid_frames: 每样本有效帧数 (B,)。
        vqvae: 冻结的 VQVAE（B3-21）。
        temperature: softmax 温度。
    Returns:
        {"velocity_consistency"}。
    """
    hard_idx = logits.argmax(dim=-1)  # (B, T_code)
    z_q_hard = vqvae.quantizer.decode_from_codes(hard_idx)  # (B, T_code, D)
    soft = F.softmax(logits / temperature, dim=-1)  # (B, T_code, K)
    z_q_soft = soft @ vqvae.quantizer.codebook  # (B, T_code, D)
    # STE：前向值 = z_q_hard（真实离散码），反向梯度经 z_q_soft 回传 logits
    z_q = z_q_soft + (z_q_hard - z_q_soft).detach()
    pred = vqvae.decoder(z_q)  # (B, 3*T_code, 52)

    T_frames = pred.shape[1]
    arange = (
        torch.arange(T_frames, device=pred.device)[None, :]
        < valid_frames.to(device=pred.device)[:, None]
    )
    mask_v = arange[:, 1:] & arange[:, :-1]  # 帧 i 与 i-1 均有效
    diff = (
        (pred[:, 1:] - pred[:, :-1]) - (blendshape[:, 1:] - blendshape[:, :-1])
    ).abs()
    loss = (diff * mask_v.unsqueeze(-1)).sum() / (
        mask_v.sum().clamp(min=1.0) * pred.shape[2]
    )
    return {"velocity_consistency": loss}
