"""训练损失函数集合（第四批，docs/plans/training-scripts-plan.md §四）。

阶段 1（VQ-VAE）：重建 L1 + velocity L1（T-4）+ commitment（量化器内置，决议 #18）。
阶段 2（Transformer）：离散码交叉熵（valid_codes 掩码，B3-31）+ 直通估计（STE）
velocity 一致性（T-2/ADR 0004：前向 argmax 硬解码、反向 soft 权重梯度）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from src.blendshape import ACTION_CHANNEL_NAMES, action_channel_indices
from src.data.key_state_anchors import (
    AnchorWindowReference,
    validate_anchor_window_reference,
)
from src.models.vq_vae import VQVAE
from src.training.activity_supervision import (
    activity_statistics,
    reduce_activity_change,
)
from src.training.loss_scale_calibration import (
    LossScaleCalibration,
    validate_change_span_weights,
    validate_change_spans,
)

_CHANGE_OBJECTIVES = {
    "adjacent_velocity",
    "multi_span_directional_change",
}


def _frame_diff(x: torch.Tensor) -> torch.Tensor:
    """帧间差分 (B, T, C) → (B, T-1, C)。"""
    return x[:, 1:] - x[:, :-1]


def vqvae_loss(
    out: dict[str, torch.Tensor],
    target: torch.Tensor,
    weights: DictConfig,
    valid_frames: torch.Tensor | None = None,
    *,
    channel_names: Sequence[str] | None = None,
    direct_frame_mask: torch.Tensor | None = None,
    change_endpoint_weights: torch.Tensor | None = None,
    scale_calibration: LossScaleCalibration | None = None,
    scale_quantile: str = "0.95",
    change_objective: str = "adjacent_velocity",
    change_spans: Sequence[int] | None = None,
    change_span_weights: Mapping[int, float] | None = None,
    change_penalty: str = "l1",
    change_huber_delta: float | None = None,
    activity_states: Mapping[int, torch.Tensor] | None = None,
    activity_state_weights: Mapping[int, float] | None = None,
    activity_group_weights: Mapping[str, float] | None = None,
    activity_statistics_out: dict[int, torch.Tensor] | None = None,
    position_objective: str = "dense_l1",
    anchor_mask: torch.Tensor | None = None,
    anchor_channel_weights: Mapping[str, float] | None = None,
    anchor_references: Sequence[AnchorWindowReference] | None = None,
    anchor_clip_ids: Sequence[str] | None = None,
    anchor_start_frames: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """VQ-VAE 阶段 1 损失（T-4：velocity 用 L1）。

    Args:
        out: VQVAE.forward 输出（reconstructed / commitment_loss）。
        target: 目标 Blendshape (B, T, 52)。
        weights: cfg.loss_weights（l1 / velocity / commitment）。
        valid_frames: 可选有效帧数；仅有效帧及其内部帧间差分计入损失。
        channel_names: 与最后一维对应的通道元数据；默认使用当前 52 维契约。
        direct_frame_mask: 可选直接动作监督掩码 (B, T)；覆盖 valid_frames 的
            帧资格，但不改变 commitment 等内部训练项。
        change_endpoint_weights: 可选变化端点权重 (B, T)。相邻 pair 使用
            ``min(w[t], w[t+1])``；零权端点不参与，插值端点的有限非零权重由
            Dataset 证据配置显式提供。
        scale_calibration: 可选的版本化训练尺度资产。提供时只对既有相邻
            ``span=1`` 变化项使用固定 channel×span 尺度；缺省保持历史行为。
        scale_quantile: 资产分位数键；只接受资产显式列出的候选。
        change_objective: 动态目标选择。``adjacent_velocity`` 保留旧相邻
            差分；``multi_span_directional_change`` 使用多跨度原始增量。
            两种动态目标互斥，不会同时从总损失取得梯度。
        change_spans: 多跨度模式的显式跨度组合；要求资产包含同集合。
        change_span_weights: 多跨度模式各跨度先独立归约后的显式权重。
        change_penalty: ``l1`` 主候选或 ``huber`` 对照。
        change_huber_delta: Huber 的显式正 delta；L1 模式不使用。
    Returns:
        loss 分项字典，各分量已乘权重。多跨度模式额外返回每个
        ``change_span_<k>`` 的加权贡献；``_neutral`` 不参与动作分项。
    """
    recon = out["reconstructed"]
    indices = action_channel_indices(
        channel_names,
        expected_dimension=target.shape[-1],
    )
    recon_action = recon[..., indices]
    target_action = target[..., indices]
    if (
        activity_states is not None
        and change_objective != "multi_span_directional_change"
    ):
        raise ValueError("活动归约只适用于多跨度变化目标")
    if change_objective not in _CHANGE_OBJECTIVES:
        raise ValueError(
            f"未知阶段 1 变化目标 {change_objective!r}；"
            f"可选 {sorted(_CHANGE_OBJECTIVES)}"
        )

    if position_objective not in {"dense_l1", "finite_anchors"}:
        raise ValueError("未知位置目标")
    if position_objective == "dense_l1" and (
        anchor_mask is not None or anchor_channel_weights is not None
    ):
        raise ValueError("dense_l1 与有限锚点配置互斥")
    anchor_loss = torch.zeros((), device=recon.device, dtype=recon.dtype)
    if position_objective == "finite_anchors":
        if (
            anchor_mask is None
            or anchor_mask.shape != target.shape
            or anchor_mask.dtype != torch.bool
        ):
            raise ValueError("有限锚点需要与目标同形的布尔掩码")
        names = (
            tuple(channel_names)
            if channel_names is not None
            else ("_neutral", *ACTION_CHANNEL_NAMES)
        )
        active_names = [names[i] for i in indices]
        if anchor_channel_weights is None or set(anchor_channel_weights) != set(
            active_names
        ):
            raise ValueError("须为全部动作通道显式提供锚点权重")
        frame_mask = _valid_frame_mask(target, valid_frames)
        if direct_frame_mask is not None:
            if direct_frame_mask.shape != frame_mask.shape:
                raise ValueError("direct_frame_mask 形状错误")
            frame_mask = frame_mask & direct_frame_mask.to(
                device=target.device, dtype=torch.bool
            )
        mask = anchor_mask.to(target.device)
        if (mask & ~frame_mask.unsqueeze(-1)).any() or mask[
            ..., [i for i in range(target.shape[-1]) if i not in indices]
        ].any():
            raise ValueError("锚点包含不可靠帧或非动作通道")
        if anchor_references is not None:
            if (
                anchor_clip_ids is None
                or anchor_start_frames is None
                or valid_frames is None
                or len(anchor_references) != target.shape[0]
                or len(anchor_clip_ids) != target.shape[0]
                or anchor_start_frames.shape != (target.shape[0],)
            ):
                raise ValueError("源锚点参照缺少窗口身份")
            for i, reference in enumerate(anchor_references):
                validate_anchor_window_reference(
                    reference,
                    mask[i],
                    clip_id=anchor_clip_ids[i],
                    start_frame=int(anchor_start_frames[i].item()),
                    valid_frames=int(valid_frames[i].item()),
                )
        elif not mask.any(dim=(1, 2)).all():
            raise ValueError("空窗口缺少源锚点参照")
        contributions = []
        used_weights = []
        for i, name in zip(indices, active_names, strict=True):
            weight = float(anchor_channel_weights[name])
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("锚点通道权重必须有限非负")
            chosen = mask[..., i]
            if chosen.any():
                contributions.append(
                    (recon[..., i] - target[..., i]).abs()[chosen].mean() * weight
                )
                used_weights.append(weight)
        if not contributions or sum(used_weights) <= 0:
            if mask.any():
                raise ValueError("锚点集为空或有效权重为零")
        else:
            anchor_loss = torch.stack(contributions).sum() / sum(used_weights)
        l1 = torch.zeros_like(anchor_loss)
    elif valid_frames is None and direct_frame_mask is None:
        l1 = F.l1_loss(recon_action, target_action)
    else:
        mask = _valid_frame_mask(target, valid_frames)
        if direct_frame_mask is not None:
            if direct_frame_mask.shape != mask.shape:
                raise ValueError(
                    f"direct_frame_mask 形状 {tuple(direct_frame_mask.shape)} "
                    f"与目标帧范围 {tuple(mask.shape)} 不一致"
                )
            mask = mask & direct_frame_mask.to(device=target.device, dtype=torch.bool)
        l1 = ((recon_action - target_action).abs() * mask.unsqueeze(-1)).sum() / (
            mask.sum().clamp(min=1) * len(indices)
        )

    valid_mask = _valid_frame_mask(target, valid_frames)
    if change_endpoint_weights is None:
        pair_weights = valid_mask[:, 1:].to(dtype=recon.dtype) * valid_mask[:, :-1].to(
            dtype=recon.dtype
        )
    else:
        if change_endpoint_weights.shape != valid_mask.shape:
            raise ValueError(
                f"change_endpoint_weights 形状 "
                f"{tuple(change_endpoint_weights.shape)} 与目标帧范围 "
                f"{tuple(valid_mask.shape)} 不一致"
            )
        endpoint_weights = change_endpoint_weights.to(
            device=target.device, dtype=recon.dtype
        )
        if not torch.isfinite(endpoint_weights).all():
            raise ValueError("change_endpoint_weights 必须全部有限")
        if (endpoint_weights < 0).any():
            raise ValueError("change_endpoint_weights 必须非负")
        endpoint_weights = endpoint_weights * valid_mask.to(dtype=recon.dtype)
        pair_weights = torch.minimum(endpoint_weights[:, 1:], endpoint_weights[:, :-1])

    velocity = torch.zeros((), device=recon.device, dtype=recon.dtype)
    multi_span_change = torch.zeros((), device=recon.device, dtype=recon.dtype)
    span_components: dict[int, torch.Tensor] = {}
    if change_objective == "adjacent_velocity":
        change_error = (_frame_diff(recon_action) - _frame_diff(target_action)).abs()
        if scale_calibration is not None and bool((pair_weights > 0).any()):
            change_error = change_error / _channel_scales(
                scale_calibration,
                channel_names=channel_names,
                span=1,
                quantile=scale_quantile,
                device=change_error.device,
                dtype=change_error.dtype,
            )
        velocity = (change_error * pair_weights.unsqueeze(-1)).sum() / (
            pair_weights.sum().clamp(min=1e-8) * len(indices)
        )
    else:
        multi_span_change, span_components = _multi_span_change_loss(
            recon_action,
            target_action,
            valid_mask,
            change_endpoint_weights,
            scale_calibration,
            channel_names=channel_names,
            spans=change_spans,
            span_weights=change_span_weights,
            quantile=scale_quantile,
            penalty=change_penalty,
            huber_delta=change_huber_delta,
            activity_states=activity_states,
            activity_state_weights=activity_state_weights,
            activity_group_weights=activity_group_weights,
            activity_statistics_out=activity_statistics_out,
        )
    commitment = out["commitment_loss"]

    l1_w = weights.l1 * l1
    velocity_w = (
        weights.velocity * velocity
        if change_objective == "adjacent_velocity"
        else torch.zeros_like(velocity)
    )
    if change_objective == "multi_span_directional_change":
        multi_span_weight = weights.get("multi_span_change")
        if multi_span_weight is None:
            raise ValueError(
                "多跨度变化目标必须显式配置 loss_weights.multi_span_change"
            )
        multi_span_w = multi_span_weight * multi_span_change
    else:
        multi_span_w = torch.zeros_like(multi_span_change)
    if position_objective == "finite_anchors":
        if weights.get("anchors") is None:
            raise ValueError("有限锚点必须显式配置 loss_weights.anchors")
        anchor_weight = float(weights.anchors)
        if not math.isfinite(anchor_weight) or anchor_weight <= 0:
            raise ValueError("锚点总权重必须有限且为正")
        anchor_w = anchor_weight * anchor_loss
    else:
        anchor_w = torch.zeros_like(anchor_loss)
    commitment_w = weights.commitment * commitment
    result = {
        "total": l1_w + anchor_w + velocity_w + multi_span_w + commitment_w,
        "l1": l1_w,
        "anchors": anchor_w,
        "velocity": velocity_w,
        "multi_span_change": multi_span_w,
        "commitment": commitment_w,
    }
    for span, component in span_components.items():
        result[f"change_span_{span}"] = component * float(weights.multi_span_change)
    return result


def _multi_span_change_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    endpoint_weights: torch.Tensor | None,
    scale_calibration: LossScaleCalibration | None,
    *,
    channel_names: Sequence[str] | None,
    spans: Sequence[int] | None,
    span_weights: Mapping[int, float] | None,
    quantile: str,
    penalty: str,
    huber_delta: float | None,
    activity_states: Mapping[int, torch.Tensor] | None,
    activity_state_weights: Mapping[int, float] | None,
    activity_group_weights: Mapping[str, float] | None,
    activity_statistics_out: dict[int, torch.Tensor] | None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """按跨度独立归约原始带方向增量，再显式组合跨度。"""
    span_values = tuple(validate_change_spans(spans))
    normalized_weights = validate_change_span_weights(span_weights, span_values)
    weight_values = tuple(normalized_weights[span] for span in span_values)
    if activity_states is not None:
        if (
            set(activity_states) != set(span_values)
            or activity_state_weights is None
            or activity_group_weights is None
        ):
            raise ValueError("活动状态、跨度和显式归约权重必须完整匹配")
    elif activity_state_weights is not None or activity_group_weights is not None:
        raise ValueError("活动权重需要活动状态")
    delta = _validate_change_penalty(penalty, huber_delta)
    if scale_calibration is None:
        raise ValueError("多跨度变化目标必须提供版本化 scale_calibration")
    span_scales = {
        span: _channel_scales(
            scale_calibration,
            channel_names=channel_names,
            span=span,
            quantile=quantile,
            device=prediction.device,
            dtype=prediction.dtype,
        )
        for span in span_values
    }
    combined = target.new_zeros(())
    components: dict[int, torch.Tensor] = {}
    for span, span_weight in zip(span_values, weight_values, strict=True):
        pair_mask = valid_mask[:, span:] & valid_mask[:, :-span]
        if endpoint_weights is None:
            pair_weights = pair_mask.to(dtype=prediction.dtype)
        else:
            endpoints = endpoint_weights.to(
                device=prediction.device,
                dtype=prediction.dtype,
            )
            pair_weights = torch.minimum(endpoints[:, span:], endpoints[:, :-span])
            pair_weights = pair_weights * pair_mask.to(dtype=prediction.dtype)
        if not bool((pair_weights > 0).any()):
            continue
        signed_error = (prediction[:, span:] - prediction[:, :-span]) - (
            target[:, span:] - target[:, :-span]
        )
        scales = span_scales[span]
        normalized_error = signed_error / scales
        if penalty == "l1":
            per_pair_error = normalized_error.abs()
        else:
            assert delta is not None
            per_pair_error = F.smooth_l1_loss(
                normalized_error,
                torch.zeros_like(normalized_error),
                reduction="none",
                beta=delta,
            )
        if activity_states is None:
            per_channel = (per_pair_error * pair_weights.unsqueeze(-1)).sum(
                dim=(0, 1)
            ) / pair_weights.sum().clamp(min=1e-8)
            span_value = per_channel.mean()
        else:
            assert (
                activity_state_weights is not None
                and activity_group_weights is not None
            )
            action_names = (
                ACTION_CHANNEL_NAMES
                if channel_names is None
                else tuple(name for name in channel_names if name != "_neutral")
            )
            if activity_statistics_out is not None:
                activity_statistics_out[span] = activity_statistics(
                    per_pair_error,
                    pair_weights,
                    activity_states[span].to(prediction.device),
                ).detach()
            span_value = reduce_activity_change(
                per_pair_error,
                pair_weights,
                activity_states[span].to(prediction.device),
                action_names,
                stage=1,
                state_weights=activity_state_weights,
                group_weights=activity_group_weights,
            )
        component = span_value * span_weight
        components[span] = component
        combined = combined + component
    return combined, components


def _channel_scales(
    calibration: LossScaleCalibration,
    *,
    channel_names: Sequence[str] | None,
    span: int,
    quantile: str,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """读取固定 channel×span 尺度并校验为有限正数。"""
    action_names = (
        ACTION_CHANNEL_NAMES
        if channel_names is None
        else tuple(name for name in channel_names if name != "_neutral")
    )
    values = [calibration.endpoint_scale(name, span, quantile) for name in action_names]
    scales = torch.tensor(values, device=device, dtype=dtype)
    if scales.shape != (len(action_names),):
        raise ValueError("标定尺度数量与动作通道不一致")
    if not torch.isfinite(scales).all() or bool((scales <= 0).any()):
        raise ValueError("标定尺度必须全部有限且大于零")
    return scales


def _validate_change_penalty(
    penalty: str,
    huber_delta: float | None,
) -> float | None:
    if penalty not in {"l1", "huber"}:
        raise ValueError("change_penalty 只允许 l1 / huber")
    if penalty == "l1":
        if huber_delta is not None:
            raise ValueError("L1 变化目标不应同时提供 change_huber_delta")
        return None
    if huber_delta is None:
        raise ValueError("Huber 变化目标必须显式提供 change_huber_delta")
    delta = float(huber_delta)
    if not math.isfinite(delta) or delta <= 0.0:
        raise ValueError("change_huber_delta 必须有限且大于零")
    return delta


def _valid_frame_mask(
    target: torch.Tensor,
    valid_frames: torch.Tensor | None,
) -> torch.Tensor:
    """返回 (B, T) 的窗口有效帧掩码；缺省时全部有效。"""
    if valid_frames is None:
        return torch.ones(target.shape[:2], device=target.device, dtype=torch.bool)
    return (
        torch.arange(target.shape[1], device=target.device)[None, :]
        < valid_frames.to(target.device)[:, None]
    )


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
    *,
    channel_names: Sequence[str] | None = None,
    change_endpoint_weights: torch.Tensor | None = None,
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
        channel_names: 与 Blendshape 最后一维对应的通道元数据；默认使用当前
            52 维契约。
        change_endpoint_weights: 可选逐帧证据权重 (B, 3*T_code)。相邻
            Blendshape 帧 pair 使用 ``min(w[t], w[t+1])``；未知/边缘复制/
            padding 为零，内部插值使用 Dataset 显式配置的有限非零权重。
    Returns:
        {"velocity_consistency"}；``_neutral`` 不参与直接动作项。
    """
    hard_idx = logits.argmax(dim=-1)  # (B, T_code)
    z_q_hard = vqvae.quantizer.decode_from_codes(hard_idx)  # (B, T_code, D)
    soft = F.softmax(logits / temperature, dim=-1)  # (B, T_code, K)
    z_q_soft = soft @ vqvae.quantizer.codebook  # (B, T_code, D)
    # STE：前向值 = z_q_hard（真实离散码），反向梯度经 z_q_soft 回传 logits
    z_q = z_q_soft + (z_q_hard - z_q_soft).detach()
    pred = vqvae.decoder(z_q)  # (B, 3*T_code, 52)
    indices = action_channel_indices(
        channel_names,
        expected_dimension=pred.shape[-1],
    )
    pred_action = pred[..., indices]
    target_action = blendshape[..., indices]

    T_frames = pred.shape[1]
    arange = (
        torch.arange(T_frames, device=pred.device)[None, :]
        < valid_frames.to(device=pred.device)[:, None]
    )
    mask_v = arange[:, 1:] & arange[:, :-1]  # 帧 i 与 i-1 均有效
    diff = (
        (pred_action[:, 1:] - pred_action[:, :-1])
        - (target_action[:, 1:] - target_action[:, :-1])
    ).abs()
    if change_endpoint_weights is None:
        pair_weights = mask_v.to(dtype=diff.dtype)
    else:
        if change_endpoint_weights.shape != arange.shape:
            raise ValueError(
                f"change_endpoint_weights 形状 "
                f"{tuple(change_endpoint_weights.shape)} 与预测帧范围 "
                f"{tuple(arange.shape)} 不一致"
            )
        endpoints = change_endpoint_weights.to(device=pred.device, dtype=diff.dtype)
        if not torch.isfinite(endpoints).all():
            raise ValueError("change_endpoint_weights 必须全部有限")
        if (endpoints < 0).any():
            raise ValueError("change_endpoint_weights 必须非负")
        endpoints = endpoints * arange.to(dtype=diff.dtype)
        pair_weights = torch.minimum(endpoints[:, 1:], endpoints[:, :-1])
    loss = (diff * pair_weights.unsqueeze(-1)).sum() / (
        pair_weights.sum().clamp(min=1e-8) * len(indices)
    )
    return {"velocity_consistency": loss}
