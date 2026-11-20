"""阶段 1 全可靠帧的原时间位置与相邻变化监督。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from omegaconf import DictConfig

from src.blendshape import ACTION_CHANNEL_INDICES, ACTION_CHANNEL_NAMES, N_BLENDSHAPE
from src.data.missing_evidence import EvidenceStatusCode, MissingEvidenceSettings

OBJECTIVE = "dense_original_time_v3"


@dataclass(frozen=True)
class DenseOriginalTimeSettings:
    """显式 Hydra 参数；不继承历史位置、跨度或通道尺度权重。"""

    residual_epsilon: float
    amplitude_scale: float
    position_weight: float
    change_weight: float
    commitment_weight: float

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} 必须有限非负")
        if self.amplitude_scale <= 0 or self.position_weight <= 0:
            raise ValueError("幅度尺度和位置权重必须为正")

    def contract(self) -> dict[str, Any]:
        """checkpoint 绑定完整动作通道、公式与证据归约。"""
        return {
            "objective": OBJECTIVE,
            "version": 1,
            "parameters": asdict(self),
            "channels": list(ACTION_CHANNEL_NAMES),
            "evidence": "reliable_frames_and_reliable_adjacent_pairs",
            "reduction": "global_position_and_pair_means_separately",
        }


def configured_dense_supervision(cfg: DictConfig) -> DenseOriginalTimeSettings | None:
    """明确选择新模式后拒绝残留旧监督依赖，旧配置仍走历史路径。"""
    raw = cfg.training.get("dense_original_time")
    if raw is None:
        return None
    if raw.get("objective") != OBJECTIVE:
        raise ValueError("未知 dense_original_time.objective")
    if cfg.training.position_supervision.objective != OBJECTIVE:
        raise ValueError("原时间监督要求全帧位置目标")
    if cfg.training.change_supervision.objective != OBJECTIVE:
        raise ValueError("原时间监督要求配套相邻变化目标")
    if bool(cfg.training.loss_calibration.enabled) or bool(
        cfg.training.activity_supervision.enabled
    ):
        raise ValueError("原时间监督不得启用旧尺度标定或活动归约")
    if (
        cfg.training.change_supervision.get("span_weights")
        or cfg.training.change_supervision.get("huber_delta") is not None
    ):
        raise ValueError("原时间监督不得设置旧跨度或 Huber 参数")
    if cfg.training.position_supervision.get("channel_weights") is not None:
        raise ValueError("原时间监督不得设置旧锚点通道权重")
    if any(
        cfg.training.loss_weights.get(key) not in (None, 0, 0.0)
        for key in ("l1", "velocity", "anchors", "multi_span_change")
    ):
        raise ValueError("原时间监督必须关闭旧 loss 权重")
    if (
        not cfg.data.synthetic.enabled
        and not MissingEvidenceSettings.from_config(cfg.data).enabled
    ):
        raise ValueError("真实原时间监督必须启用逐帧证据")
    keys = ("residual_epsilon", "amplitude_scale", "position_weight", "change_weight")
    if any(raw.get(key) is None or isinstance(raw.get(key), bool) for key in keys):
        raise ValueError("原时间监督参数必须显式完整配置")
    return DenseOriginalTimeSettings(
        **{key: float(raw[key]) for key in keys},
        commitment_weight=float(cfg.training.loss_weights.commitment),
    )


def reliable_masks(
    target: torch.Tensor,
    valid_frames: torch.Tensor,
    direct_frame_mask: torch.Tensor,
    evidence_status: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """可靠位置与相邻 pair 同一口径；未知、插值及 padding 不参与。"""
    if target.ndim != 3 or target.shape[-1] != N_BLENDSHAPE:
        raise ValueError("原时间监督需要 (B,T,52) Blendshape")
    if valid_frames.shape != target.shape[:1] or valid_frames.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("valid_frames 必须是逐样本整数长度")
    if bool(((valid_frames < 0) | (valid_frames > target.shape[1])).any()):
        raise ValueError("valid_frames 超出窗口")
    if (
        direct_frame_mask.shape != target.shape[:2]
        or direct_frame_mask.dtype != torch.bool
    ):
        raise ValueError("direct_frame_mask 必须与时间轴相同的布尔掩码")
    if evidence_status.shape != target.shape[:2]:
        raise ValueError("evidence_status 形状不匹配")
    valid = (
        torch.arange(target.shape[1], device=target.device)[None]
        < valid_frames[:, None]
    )
    reliable = (
        valid
        & direct_frame_mask
        & (evidence_status == int(EvidenceStatusCode.RELIABLE))
    )
    return reliable, reliable[:, 1:] & reliable[:, :-1]


def dense_original_time_loss(
    out: dict[str, torch.Tensor],
    target: torch.Tensor,
    valid_frames: torch.Tensor,
    direct_frame_mask: torch.Tensor,
    evidence_status: torch.Tensor,
    settings: DenseOriginalTimeSettings,
    *,
    statistics_out: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """各可靠位置/相邻 pair 分别取均值，再对 51 动作通道等权归约。"""
    prediction = out["reconstructed"]
    if prediction.shape != target.shape:
        raise ValueError("预测与真值形状不一致")
    frames, pairs = reliable_masks(
        target, valid_frames, direct_frame_mask, evidence_status
    )
    residual = (
        prediction[..., ACTION_CHANNEL_INDICES] - target[..., ACTION_CHANNEL_INDICES]
    )
    if not bool(torch.isfinite(residual[frames]).all()):
        raise ValueError("可靠位置残差必须有限")
    # 先清除不可靠残差，再运算，避免未知区 NaN 乘零污染可靠损失。
    residual = torch.where(frames[..., None], residual, 0)

    def penalty(error: torch.Tensor) -> torch.Tensor:
        return (
            (error.abs() - settings.residual_epsilon).relu() / settings.amplitude_scale
        ).square()

    values = penalty(residual) * frames[..., None]
    changes = penalty(residual[:, 1:] - residual[:, :-1]) * pairs[..., None]
    count = frames.sum() * len(ACTION_CHANNEL_NAMES)
    pair_count = pairs.sum() * len(ACTION_CHANNEL_NAMES)
    position = values.sum() / count.clamp_min(1) * settings.position_weight
    change = changes.sum() / pair_count.clamp_min(1) * settings.change_weight
    commitment = out["commitment_loss"] * settings.commitment_weight
    if statistics_out is not None:
        statistics_out.update(
            position_sum=values.detach().to(torch.float64).sum(),
            position_count=count.detach(),
            change_sum=changes.detach().to(torch.float64).sum(),
            change_count=pair_count.detach(),
            commitment_sum=commitment.detach().to(torch.float64)
            * (valid_frames // 3).sum(),
            commitment_count=(valid_frames // 3).sum().detach(),
        )
    zero = residual.sum() * 0
    return {
        "total": position + change + commitment,
        "dense_position": position,
        "dense_change": change,
        "commitment": commitment,
        "l1": zero,
        "anchors": zero,
        "velocity": zero,
        "multi_span_change": zero,
    }


def validate_dense_resume(
    state: dict[str, Any], settings: DenseOriginalTimeSettings | None
) -> None:
    """在任何模型/优化器状态加载之前拒绝跨监督或新公式参数变化。"""
    previous = state.get("stage1_dense_supervision")
    current = None if settings is None else settings.contract()
    if previous != current:
        raise ValueError("resume 的阶段 1 原时间监督合同不兼容；请使用独立新实验")
