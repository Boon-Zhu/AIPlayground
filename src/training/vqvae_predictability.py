"""配对目标探针的统计：3 帧目标、训练归一化、同来源错配与片段等权。"""

from __future__ import annotations

from typing import Any

import torch

from src.blendshape import ACTION_CHANNEL_INDICES
from src.training.vqvae_experiment import MOUTH_CHANNELS
from src.training.vqvae_diagnostics import source_of


def blendshape_blocks(blendshape: torch.Tensor, valid_codes: int) -> torch.Tensor:
    """每个有效离散码对应完整 3 帧，排除补零和不足 3 帧的尾部。"""
    if valid_codes < 1 or 3 * valid_codes > len(blendshape):
        raise ValueError("有效离散码必须对应至少一个完整 3 帧目标")
    return blendshape[: 3 * valid_codes].reshape(valid_codes, -1)


def training_normalization(
    values: torch.Tensor, floor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """仅对调用方提供的训练行拟合统计；常量维度也保持有限尺度。"""
    if floor <= 0 or not torch.isfinite(values).all():
        raise ValueError("归一化要求正的尺度下限与有限训练数据")
    return values.mean(0), values.std(0, unbiased=False).clamp_min(floor)


def temporal_context(
    values: torch.Tensor, lengths: list[int], radius: int
) -> torch.Tensor:
    """拼接码率网格上前后上下文；边界复制，不跨片段、不读无效补零。"""
    if radius < 0 or any(n < 1 for n in lengths) or sum(lengths) != len(values):
        raise ValueError("上下文半径与片段边界不合法")
    if radius == 0:
        return values
    blocks = []
    offset = 0
    for n in lengths:
        clip = values[offset : offset + n]
        positions = torch.arange(n, device=values.device)
        blocks.append(
            torch.cat(
                [
                    clip[(positions + shift).clamp(0, n - 1)]
                    for shift in range(-radius, radius + 1)
                ],
                dim=1,
            )
        )
        offset += n
    return torch.cat(blocks)


def ridge_weights(x: torch.Tensor, y: torch.Tensor, strength: float) -> torch.Tensor:
    """最小化 mean(||XW-Y||²) + strength*||W||²；归一化由训练统计完成。"""
    if strength <= 0 or len(x) != len(y):
        raise ValueError("岭回归要求正则强度为正且训练行数一致")
    gram = x.T @ x / len(x)
    gram = gram + torch.eye(x.shape[1], device=x.device, dtype=x.dtype) * strength
    return torch.linalg.solve(gram, x.T @ y / len(x))


def nearest_codes(vectors: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """以平方欧氏距离选最近码；诊断的预测向量不更新冻结码本。"""
    if vectors.ndim != 2 or codebook.ndim != 2 or vectors.shape[1] != codebook.shape[1]:
        raise ValueError("预测向量与码本必须具有相同特征维数")
    distances = (
        vectors.square().sum(1, keepdim=True)
        + codebook.square().sum(1)[None]
        - 2 * vectors @ codebook.T
    )
    return distances.argmin(1)


def mismatched_rows(ids: list[str], lengths: list[int]) -> torch.Tensor:
    """同来源循环选择其他片段，按相对位置映射；两种目标使用同一错配。"""
    if len(ids) != len(lengths) or any(n < 1 for n in lengths):
        raise ValueError("片段清单与有效码数不一致")
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    rows: list[torch.Tensor] = []
    for index, clip_id in enumerate(ids):
        peers = [i for i, c in enumerate(ids) if source_of(c) == source_of(clip_id)]
        if len(peers) < 2:
            raise ValueError("同来源错配至少需要两个片段")
        donor = peers[(peers.index(index) + 1) % len(peers)]
        positions = torch.arange(lengths[index]) * lengths[donor] // lengths[index]
        rows.append(positions + offsets[donor])
    return torch.cat(rows)


def physical_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    ids: list[str],
    lengths: list[int],
) -> dict[str, Any]:
    """在同一 30 FPS 真值上计分；每片段等权，velocity 不跨片段。"""
    if prediction.shape != target.shape or sum(lengths) != len(target):
        raise ValueError("预测、目标与片段边界必须一致")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("非有限预测不能纳入统计")
    rows: list[dict[str, Any]] = []
    offset = 0
    for clip_id, n in zip(ids, lengths, strict=True):
        p = prediction[offset : offset + n].reshape(-1, 52).double()
        y = target[offset : offset + n].reshape(-1, 52).double()
        offset += n
        p_action = p[..., ACTION_CHANNEL_INDICES]
        y_action = y[..., ACTION_CHANNEL_INDICES]
        error = p_action - y_action
        p_mouth = p[..., MOUTH_CHANNELS]
        y_mouth = y[..., MOUTH_CHANNELS]
        mouth_error = p_mouth - y_mouth
        p_10hz_full = p.reshape(n, 3, 52).mean(1)
        y_10hz_full = y.reshape(n, 3, 52).mean(1)
        rows.append(
            {
                "clip_id": clip_id,
                "source": source_of(clip_id),
                "mae": float(error.abs().mean()),
                "mse": float(error.square().mean()),
                "mouth_mae": float(mouth_error.abs().mean()),
                "mouth_mse": float(mouth_error.square().mean()),
                "mouth_centered_mse": float(
                    ((p_mouth - p_mouth.mean(0)) - (y_mouth - y_mouth.mean(0)))
                    .square()
                    .mean()
                ),
                "mouth_centered_mse_10hz": float(
                    (
                        (
                            p_10hz_full[:, MOUTH_CHANNELS]
                            - p_10hz_full[:, MOUTH_CHANNELS].mean(0)
                        )
                        - (
                            y_10hz_full[:, MOUTH_CHANNELS]
                            - y_10hz_full[:, MOUTH_CHANNELS].mean(0)
                        )
                    )
                    .square()
                    .mean()
                ),
                "mouth_velocity_mae": float(
                    torch.diff(mouth_error, dim=0).abs().mean()
                ),
                "mouth_amplitude": float(
                    torch.std(p[:, MOUTH_CHANNELS], dim=0, unbiased=False).mean()
                ),
                "truth_mouth_amplitude": float(
                    torch.std(y[:, MOUTH_CHANNELS], dim=0, unbiased=False).mean()
                ),
            }
        )
    keys = [key for key in rows[0] if key not in {"clip_id", "source"}]

    def average(selected: list[dict[str, Any]]) -> dict[str, float]:
        return {key: sum(r[key] for r in selected) / len(selected) for key in keys}

    return {
        "aggregate": average(rows),
        "by_source": {
            source: average([r for r in rows if r["source"] == source])
            for source in dict.fromkeys(source_of(i) for i in ids)
        },
        "clips": rows,
    }
