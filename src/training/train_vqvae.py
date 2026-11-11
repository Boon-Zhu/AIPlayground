"""阶段 1 训练脚本：VQ-VAE 预训练（第四批，docs/plans/training-scripts-plan.md §六）。

数据：SyntheticBlendshapeDataset（data.synthetic.enabled=true，T-8）或真实
BlendshapeDataset（按文件随机划分，T-5）。损失：vqvae_loss（T-4）。
checkpoint：完整状态每 epoch + 滚动保留 + 里程碑（T-3）+ 裸 vqvae_final.pt
（B3-21 / feature_extract 契约）。
"""

from __future__ import annotations

from src.training.compact_checkpoint import (
    capture_rng,
    restore_rng,
    restore_best,
    check_metrics,
    enabled,
    prepare,
    record_failure,
)

import json
import logging
import math
import os
import random
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
from src.data.activity_references import (
    ActivityReference,
    activity_reference_from_calibration,
)
from src.training.activity_supervision import (
    GROUPS,
    reduce_activity_statistics,
    validate_activity_weights,
)
from src.data.key_state_anchors import AnchorSettings, validate_anchor_window_reference
from src.data.dataset import (
    BlendshapeDataset,
    BlendshapeBatch,
    BlendshapeSample,
    SyntheticBlendshapeDataset,
    blendshape_collate,
)
from src.data.blink_references import BlinkReferenceConsumerSettings
from src.data.missing_evidence import (
    EvidenceStatusCode,
    LongGapRecord,
    MissingEvidenceSettings,
    write_isolation_report,
)
from src.data.utils import resolve_device
from src.models.vq_vae import VQVAE
from src.training.loss_scale_calibration import (
    LossScaleCalibration,
    load_configured_loss_scale_calibration,
    validate_change_span_weights,
    validate_change_spans,
)
from src.training.losses import vqvae_loss
from src.training.dense_original_time import (
    OBJECTIVE as DENSE_OBJECTIVE,
    configured_dense_supervision,
    dense_original_time_loss,
    reliable_masks,
    validate_dense_resume,
)
from src.training.stage1_data_scope import configured_stage1_files
from src.training.metrics import compute_blendshape_metrics

logger = logging.getLogger(__name__)

#: 本进程注册过的文件日志 handler（按解析后的路径去重/替换，避免重复写与句柄泄漏）
_LOG_FILE_HANDLERS: dict[Path, logging.FileHandler] = {}

# 阶段 1 数据源：真实 BlendshapeDataset 或合成数据的 Subset 包装
BlendshapeSource = (
    BlendshapeDataset
    | SyntheticBlendshapeDataset
    | Subset[torch.Tensor | BlendshapeSample]
)


class CalibrationIsolationError(ValueError):
    """标定范围与实际隔离不一致，携带本次数据构建的隔离证据。"""

    def __init__(self, records: list[LongGapRecord]) -> None:
        super().__init__("标定 admitted train 与长缺失隔离后的训练范围不一致")
        self.records = records


@dataclass(frozen=True)
class Stage1ChangeSupervision:
    """阶段 1 动态监督的互斥选择与显式跨度参数。"""

    objective: str
    penalty: str
    spans: tuple[int, ...] | None
    span_weights: dict[int, float] | None
    huber_delta: float | None
    activity_reference: ActivityReference | None = None
    activity_state_weights: dict[int, float] | None = None
    activity_group_weights: dict[str, float] | None = None
    activity_quantile: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """转成可写入 checkpoint 的审计字段。"""
        result: dict[str, Any] = {
            "objective": self.objective,
            "penalty": self.penalty,
            "spans": None if self.spans is None else list(self.spans),
            "span_weights": self.span_weights,
            "huber_delta": self.huber_delta,
        }
        if self.activity_reference is not None:
            result["activity"] = {
                "alpha": self.activity_reference.alpha,
                "beta": self.activity_reference.beta,
                "floor": self.activity_reference.floor,
                "quantile": self.activity_quantile,
                "state_weights": self.activity_state_weights,
                "group_weights": self.activity_group_weights,
            }
        return result


def _configured_change_supervision(
    cfg: DictConfig,
    scale_calibration: LossScaleCalibration | None,
) -> Stage1ChangeSupervision:
    """从 Hydra 读取并校验阶段 1 动态目标选择。"""
    if configured_dense_supervision(cfg) is not None:
        if scale_calibration is not None:
            raise ValueError("原时间监督不得传入旧数值标定资产")
        return Stage1ChangeSupervision(
            objective=DENSE_OBJECTIVE,
            penalty="epsilon_squared",
            spans=(1,),
            span_weights={1: 1.0},
            huber_delta=None,
        )
    raw = cfg.training.get("change_supervision")
    if raw is None:
        activity = cfg.training.get("activity_supervision")
        if activity is not None and bool(activity.get("enabled", False)):
            raise ValueError("活动监督要求多跨度变化目标")
        _require_adjacent_span_one(cfg)
        return Stage1ChangeSupervision(
            objective="adjacent_velocity",
            penalty="l1",
            spans=None,
            span_weights=None,
            huber_delta=None,
        )
    objective = str(raw.get("objective", ""))
    activity_config = cfg.training.get("activity_supervision")
    if (
        activity_config is not None
        and bool(activity_config.get("enabled", False))
        and objective != "multi_span_directional_change"
    ):
        raise ValueError("活动监督要求多跨度变化目标")
    penalty = str(raw.get("penalty", ""))
    huber_raw = raw.get("huber_delta")
    huber_delta = None if huber_raw is None else float(huber_raw)
    if penalty not in {"l1", "huber"}:
        raise ValueError("training.change_supervision.penalty 只允许 l1 / huber")
    if objective == "adjacent_velocity":
        if penalty != "l1" or huber_delta is not None:
            raise ValueError("旧 adjacent_velocity 只允许 L1，且不得提供 Huber delta")
        _require_adjacent_span_one(cfg)
        return Stage1ChangeSupervision(
            objective=objective,
            penalty=penalty,
            spans=None,
            span_weights=None,
            huber_delta=huber_delta,
        )
    if objective != "multi_span_directional_change":
        raise ValueError(
            "training.change_supervision.objective 只允许 "
            "adjacent_velocity / multi_span_directional_change"
        )
    if scale_calibration is None:
        raise ValueError("多跨度变化目标必须启用并成功加载 training.loss_calibration")
    evidence_cfg = cfg.data.get("missing_evidence")
    if not isinstance(evidence_cfg, Mapping) or not bool(
        evidence_cfg.get("enabled", False)
    ):
        raise ValueError(
            "多跨度变化目标要求 data.missing_evidence.enabled=true，"
            "不得把历史 edge_copy 当作可靠动作端点"
        )
    evidence_settings = MissingEvidenceSettings.from_config(cfg.data)
    if not evidence_settings.endpoint_weight_configured:
        raise ValueError(
            "多跨度变化目标必须显式配置 "
            "data.missing_evidence.interpolated_endpoint_weight 与 pair_weight_floor"
        )
    calibration_cfg = cfg.training.get("loss_calibration")
    if calibration_cfg is None:
        raise ValueError("多跨度变化目标缺少 training.loss_calibration.spans")
    spans = tuple(validate_change_spans(calibration_cfg.get("spans", [])))
    raw_weights = raw.get("span_weights")
    span_weights = validate_change_span_weights(raw_weights, spans)
    global_weight = cfg.training.loss_weights.get("multi_span_change")
    if global_weight is None:
        raise ValueError("多跨度变化目标必须显式配置 multi_span_change 权重")
    if not math.isfinite(float(global_weight)) or float(global_weight) <= 0:
        raise ValueError("multi_span_change 权重必须有限且大于零")
    if penalty == "huber" and (
        huber_delta is None or not math.isfinite(huber_delta) or huber_delta <= 0.0
    ):
        raise ValueError("Huber 变化目标必须提供有限正 huber_delta")
    if penalty == "l1" and huber_delta is not None:
        raise ValueError("L1 变化目标不得同时提供 huber_delta")
    activity = cfg.training.get("activity_supervision")
    reference = None
    activity_quantile = None
    state_weights = None
    group_weights = None
    if activity is not None and bool(activity.get("enabled", False)):
        required = ("quantile", "alpha", "beta", "state_weights", "group_weights")
        if any(activity.get(key) is None for key in required):
            raise ValueError("活动监督需要显式冻结分位数、门限比例和归约权重")
        if not isinstance(activity.state_weights, Mapping) or set(
            activity.state_weights
        ) != {"static", "active"}:
            raise ValueError("活动状态权重必须完整包含 static 和 active")
        if not isinstance(activity.group_weights, Mapping) or set(
            activity.group_weights
        ) != set(GROUPS):
            raise ValueError("活动功能组权重必须完整匹配五组")
        if any(
            v is None
            for v in (
                *activity.state_weights.values(),
                *activity.group_weights.values(),
            )
        ):
            raise ValueError("活动状态和功能组权重不能为 null")
        state_weights = {
            0: float(activity.state_weights["static"]),
            1: float(activity.state_weights["active"]),
        }
        group_weights = {name: float(activity.group_weights[name]) for name in GROUPS}
        validate_activity_weights(state_weights, group_weights)
        activity_quantile = str(activity.quantile)
        reference = activity_reference_from_calibration(
            scale_calibration,
            spans=spans,
            quantile=activity_quantile,
            alpha=float(activity.alpha),
            beta=float(activity.beta),
        )
    return Stage1ChangeSupervision(
        activity_reference=reference,
        activity_quantile=activity_quantile,
        activity_state_weights=state_weights,
        activity_group_weights=group_weights,
        objective=objective,
        penalty=penalty,
        spans=spans,
        span_weights=span_weights,
        huber_delta=huber_delta,
    )


def _require_adjacent_span_one(cfg: DictConfig) -> None:
    """旧相邻 velocity 只在启用标定资产时要求 span=1。"""
    calibration_cfg = cfg.training.get("loss_calibration")
    if calibration_cfg is None or not bool(calibration_cfg.get("enabled", False)):
        return
    spans = validate_change_spans(calibration_cfg.get("spans"))
    if 1 not in spans:
        raise ValueError("adjacent_velocity 标定消费必须包含相邻跨度 span=1")


def _configured_anchors(
    cfg: DictConfig,
) -> tuple[AnchorSettings | None, dict[str, float] | None]:
    """仅消费显式冻结的实验配置，默认沿用密集基线。"""
    if configured_dense_supervision(cfg) is not None:
        return None, None
    raw = cfg.training.get("position_supervision")
    if raw is None or raw.get("objective", "dense_l1") == "dense_l1":
        return None, None
    if raw.get("objective") != "finite_anchors" or raw.get("frozen") is not True:
        raise ValueError("有限锚点必须明确选择并冻结实验配置")
    if (
        not bool(cfg.data.synthetic.enabled)
        and not MissingEvidenceSettings.from_config(cfg.data).enabled
    ):
        raise ValueError("有限锚点要求启用可靠帧证据")
    keys = ("grid_spacing", "max_per_channel", "prominence", "min_separation")
    if any(raw.get(key) is None for key in keys):
        raise ValueError("有限锚点参数未完整配置")
    settings = AnchorSettings(
        grid_spacing=raw.grid_spacing,
        max_per_channel=raw.max_per_channel,
        prominence=float(raw.prominence),
        min_separation=raw.min_separation,
    )
    weights = raw.get("channel_weights")
    if not isinstance(weights, Mapping) or set(weights) != set(ACTION_CHANNEL_NAMES):
        raise ValueError("有限锚点需要全部动作通道的显式权重")
    values = {str(k): float(v) for k, v in weights.items()}
    if (
        any(not math.isfinite(v) or v < 0 for v in values.values())
        or sum(values.values()) <= 0
    ):
        raise ValueError("锚点通道权重须有限非负且总和为正")
    weight = cfg.training.loss_weights.get("anchors")
    change_cfg = cfg.training.get("change_supervision")
    change = (
        cfg.training.loss_weights.get("multi_span_change")
        if change_cfg is not None
        and change_cfg.get("objective") == "multi_span_directional_change"
        else cfg.training.loss_weights.velocity
    )
    if (
        weight is None
        or change is None
        or not math.isfinite(float(weight))
        or not 0 < float(weight) < float(change)
    ):
        raise ValueError("锚点权重必须显式为正并小于变化项权重")
    return settings, values


def _window_valid_frames(ds: BlendshapeSource, idx: int) -> int:
    """取窗口有效帧数（支持 Subset 包装，T-11）。"""
    if isinstance(ds, Subset):
        inner = ds.dataset
        assert isinstance(inner, (BlendshapeDataset, SyntheticBlendshapeDataset))
        return inner.window_valid_frames(ds.indices[idx])
    return ds.window_valid_frames(idx)


def _split_train_val(n: int, seed: int) -> tuple[list[int], list[int]]:
    """按文件/样本随机划分 train/val（T-5，复用 §7.2 同款 n_val 规则）。

    n≥2 时 n_val = max(1, floor(0.1·n))，否则 0；其余归 train。
    """
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).tolist()
    n_val = max(1, int(0.1 * n)) if n >= 2 else 0
    return perm[n_val:], perm[:n_val]


def _discover_blendshape_files(data_dir: str) -> list[str]:
    """递归发现真实 Blendshape 数据文件（优先 *_blendshape.npy，兼容平铺目录）。"""
    root = Path(data_dir)
    files = sorted(str(p) for p in root.rglob("*_blendshape.npy"))
    if not files:
        files = sorted(str(p) for p in root.glob("*.npy")) + sorted(
            str(p) for p in root.glob("*.pt")
        )
    if not files:
        raise FileNotFoundError(
            f"在 {data_dir} 中未找到 *_blendshape.npy（或平铺 .npy/.pt）文件，"
            f"请先运行数据管线与 feature_extract"
        )
    return files


def build_data(
    cfg: DictConfig, *, activity_reference: ActivityReference | None = None
) -> tuple[BlendshapeSource, BlendshapeSource]:
    """构造阶段 1 train/val 数据集（T-8/T-5）。

    Returns:
        (train_dataset, val_dataset)。
    """
    seq_len = int(cfg.data.seq_len)
    evidence_settings = MissingEvidenceSettings.from_config(cfg.data)
    anchor_settings, _ = _configured_anchors(cfg)
    blink_reference_settings = BlinkReferenceConsumerSettings.from_config(cfg.data)
    if cfg.data.synthetic.enabled:
        ds: Dataset = SyntheticBlendshapeDataset(
            num_samples=int(cfg.data.synthetic.num_samples),
            seq_len=seq_len,
            noise_std=float(cfg.data.synthetic.noise_std),
            seed=int(cfg.data.synthetic.seed),
            return_evidence=True,
            activity_reference=activity_reference,
            anchor_settings=anchor_settings,
        )
        train_idx, val_idx = _split_train_val(len(ds), int(cfg.seed))
        return Subset(ds, train_idx), Subset(ds, val_idx)

    calibration_settings = cfg.training.get("loss_calibration")
    dense_settings = configured_dense_supervision(cfg)
    if dense_settings is not None:
        train_files, val_files = configured_stage1_files(cfg)
    elif calibration_settings is not None and bool(
        calibration_settings.get("enabled", False)
    ):
        calibration = load_configured_loss_scale_calibration(
            calibration_settings, data_root=cfg.training.data_dir
        )
        assert calibration is not None
        splits = json.loads(
            Path(str(calibration_settings.splits_file)).read_text(encoding="utf-8")
        )
        root = Path(str(cfg.training.data_dir))
        train_ids = calibration.payload["scope"]["admitted_clip_ids"]
        train_files = [
            str(root / clip_id / f"{clip_id}_blendshape.npy") for clip_id in train_ids
        ]
        val_files = [
            str(root / clip_id / f"{clip_id}_blendshape.npy")
            for clip_id in splits["val"]
        ]
    else:
        files = _discover_blendshape_files(str(cfg.training.data_dir))
        train_idx, val_idx = _split_train_val(len(files), int(cfg.seed))
        train_files = [files[i] for i in train_idx]
        val_files = [files[i] for i in val_idx]
    train_dataset = BlendshapeDataset(
        str(cfg.training.data_dir),
        seq_len=seq_len,
        stride=int(cfg.data.stride),
        files=train_files,
        return_evidence=True,
        missing_evidence=evidence_settings,
        blink_references=blink_reference_settings,
        activity_reference=activity_reference,
        anchor_settings=anchor_settings,
    )
    val_dataset = BlendshapeDataset(
        str(cfg.training.data_dir),
        seq_len=seq_len,
        stride=int(cfg.data.stride),
        files=val_files,
        return_evidence=True,
        missing_evidence=evidence_settings,
        blink_references=blink_reference_settings,
        activity_reference=activity_reference,
        anchor_settings=anchor_settings,
    )
    if (
        dense_settings is not None
        or (
            calibration_settings is not None
            and bool(calibration_settings.get("enabled", False))
        )
    ) and train_dataset.isolated_clips:
        raise CalibrationIsolationError(
            [*train_dataset.isolated_clips, *val_dataset.isolated_clips]
        )
    return train_dataset, val_dataset


def _isolated_records(source: BlendshapeSource) -> list[LongGapRecord]:
    """取数据源中的整片段长缺失隔离记录。"""
    dataset = source.dataset if isinstance(source, Subset) else source
    return list(getattr(dataset, "isolated_clips", []))


def _move_blendshape_batch(
    batch: BlendshapeBatch, device: torch.device
) -> BlendshapeBatch:
    """迁移阶段 1 批次，并将监督范围对齐到完整的 3 帧分组。"""
    moved = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
    result = cast(BlendshapeBatch, moved)
    original = result["valid_frames"]
    lengths = original // 3 * 3
    if bool((lengths < 3).any()):
        raise ValueError("阶段 1 有效长度向下取整后不足 3 帧")
    if torch.equal(original, lengths):
        return result
    frame_mask = (
        torch.arange(result["blendshape"].shape[1], device=device)[None, :]
        < lengths[:, None]
    )
    if "anchor_reference" in result and "anchor_mask" in result:
        references = result["anchor_reference"]
        # 先核验原身份，避免通过裁剪掩盖错误参照或错误锚点。
        for i, reference in enumerate(references):
            validate_anchor_window_reference(
                reference,
                result["anchor_mask"][i],
                clip_id=result["clip_id"][i],
                start_frame=int(result["start_frame"][i]),
                valid_frames=int(original[i]),
            )
        result["anchor_reference"] = [
            replace(ref, end_frame=ref.start_frame + int(lengths[i]))
            for i, ref in enumerate(references)
        ]
    if "anchor_mask" in result:
        result["anchor_mask"] = result["anchor_mask"] & frame_mask.unsqueeze(-1)
    result["valid_frames"] = lengths
    result["direct_frame_mask"] = result["direct_frame_mask"] & frame_mask
    result["change_endpoint_weights"] = result["change_endpoint_weights"] * frame_mask
    return result


def build_model(cfg: DictConfig) -> VQVAE:
    """构造 VQVAE（参数全部来自 cfg.model，决议 #10）。"""
    return VQVAE(cfg.model)


def build_optimizer(cfg: DictConfig, model: nn.Module) -> torch.optim.Optimizer:
    """AdamW 优化器（决议 #20）。"""
    tcfg = cfg.training
    if tcfg.optimizer.name != "adamw":
        raise ValueError(f"不支持的优化器: {tcfg.optimizer.name}（仅支持 adamw）")
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg.lr),
        betas=(float(tcfg.optimizer.betas[0]), float(tcfg.optimizer.betas[1])),
        weight_decay=float(tcfg.optimizer.weight_decay),
    )


def _lr_lambda(step: int, warmup: int, total: int, min_ratio: float) -> float:
    """Warmup + Cosine 学习率因子（§6.3）。"""
    if step < warmup:
        return step / max(warmup, 1)
    if total <= warmup:
        return min_ratio
    progress = (step - warmup) / (total - warmup)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def build_scheduler(
    cfg: DictConfig,
    optimizer: torch.optim.Optimizer,
    steps_per_epoch: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Warmup + Cosine 调度器（决议 #20）。"""
    tcfg = cfg.training
    warmup = int(tcfg.lr_scheduler.warmup_steps)
    total = int(tcfg.epochs) * steps_per_epoch
    min_ratio = float(tcfg.lr_scheduler.min_lr) / float(tcfg.lr)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: _lr_lambda(step, warmup, total, min_ratio)
    )


def _stage1_batch_loss(
    out: dict[str, torch.Tensor],
    batch: BlendshapeBatch,
    cfg: DictConfig,
    scale_calibration: LossScaleCalibration | None,
    scale_quantile: str,
    change_supervision: Stage1ChangeSupervision,
    anchor_settings: AnchorSettings | None,
    anchor_weights: dict[str, float] | None,
    activity_statistics: dict[int, torch.Tensor] | None = None,
    dense_statistics: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """训练与验证共享完全相同的监督参数。"""
    dense_settings = configured_dense_supervision(cfg)
    if dense_settings is not None:
        if (
            scale_calibration is not None
            or anchor_settings is not None
            or anchor_weights is not None
        ):
            raise ValueError("原时间监督不得混入旧尺度或锚点参照")
        if change_supervision.objective != DENSE_OBJECTIVE:
            raise ValueError("阶段 1 监督分派不一致")
        return dense_original_time_loss(
            out,
            batch["blendshape"],
            batch["valid_frames"],
            batch["direct_frame_mask"],
            batch["evidence_status"],
            dense_settings,
            statistics_out=dense_statistics,
        )
    return vqvae_loss(
        out,
        batch["blendshape"],
        cfg.training.loss_weights,
        valid_frames=batch["valid_frames"],
        direct_frame_mask=batch["direct_frame_mask"],
        change_endpoint_weights=batch["change_endpoint_weights"],
        scale_calibration=scale_calibration,
        scale_quantile=scale_quantile,
        change_objective=change_supervision.objective,
        change_spans=change_supervision.spans,
        change_span_weights=change_supervision.span_weights,
        change_penalty=change_supervision.penalty,
        change_huber_delta=change_supervision.huber_delta,
        activity_states=batch.get("activity_states"),
        activity_state_weights=change_supervision.activity_state_weights,
        activity_group_weights=change_supervision.activity_group_weights,
        position_objective="finite_anchors"
        if anchor_settings is not None
        else "dense_l1",
        anchor_mask=batch.get("anchor_mask"),
        anchor_channel_weights=anchor_weights,
        anchor_references=batch.get("anchor_reference"),
        anchor_clip_ids=batch["clip_id"],
        anchor_start_frames=batch["start_frame"],
        activity_statistics_out=activity_statistics,
    )


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    cfg: DictConfig,
    writer: SummaryWriter,
    global_step: int,
    *,
    scale_calibration: LossScaleCalibration | None = None,
    scale_quantile: str = "0.95",
    change_supervision: Stage1ChangeSupervision | None = None,
) -> tuple[dict[str, float], int]:
    """跑一个训练 epoch，返回各项损失均值与更新后的全局步数。"""
    model.train()
    change_supervision = change_supervision or _configured_change_supervision(
        cfg,
        scale_calibration,
    )
    anchor_settings, anchor_weights = _configured_anchors(cfg)
    dense_settings = configured_dense_supervision(cfg)
    sums: dict[str, float] = {
        "total": 0.0,
        "l1": 0.0,
        "anchors": 0.0,
        "velocity": 0.0,
        "multi_span_change": 0.0,
        "commitment": 0.0,
    }
    evidence_sums: dict[str, float] = {
        "direct_frames": 0.0,
        "interpolated_endpoints": 0.0,
        "edge_copy_endpoints": 0.0,
        "unknown_endpoints": 0.0,
        "change_pairs": 0.0,
        "pair_weight_mass": 0.0,
    }
    n = 0
    log_interval = int(cfg.training.log_interval)
    for batch_idx, raw_batch in enumerate(loader):
        batch = _move_blendshape_batch(raw_batch, device)
        x = batch["blendshape"]
        if anchor_settings is not None and "anchor_reference" not in batch:
            raise ValueError("训练批次缺少源锚点参照")
        out = model(x, valid_frames=batch["valid_frames"])
        loss_dict = _stage1_batch_loss(
            out,
            batch,
            cfg,
            scale_calibration,
            scale_quantile,
            change_supervision,
            anchor_settings,
            anchor_weights,
        )
        if enabled(cfg):
            check_metrics(
                {key: float(value.item()) for key, value in loss_dict.items()},
                "train_batch",
            )
        optimizer.zero_grad()
        loss_dict["total"].backward()
        nn.utils.clip_grad_norm_(
            model.parameters(),
            float(cfg.training.grad_clip_norm),
            error_if_nonfinite=enabled(cfg),
        )
        optimizer.step()
        scheduler.step()

        for key in loss_dict:
            sums.setdefault(key, 0.0)
        for key in loss_dict:
            sums[key] += float(loss_dict[key].item())
        if dense_settings is None:
            supervision_frames = batch["direct_frame_mask"]
            supervision_endpoints = batch["change_endpoint_weights"]
        else:
            supervision_frames, _ = reliable_masks(
                x,
                batch["valid_frames"],
                batch["direct_frame_mask"],
                batch["evidence_status"],
            )
            supervision_endpoints = supervision_frames.to(x.dtype)
        direct_frames = float(supervision_frames.sum().item())
        valid_positions = (
            torch.arange(x.shape[1], device=device)[None, :]
            < batch["valid_frames"][:, None]
        )
        interpolated_endpoints = float(
            (
                (batch["evidence_status"] == int(EvidenceStatusCode.INTERPOLATED))
                & valid_positions
            ).sum()
        )
        edge_copy_endpoints = float(
            (
                (batch["evidence_status"] == int(EvidenceStatusCode.EDGE_COPY))
                & valid_positions
            ).sum()
        )
        unknown_endpoints = float(
            (
                (batch["evidence_status"] == int(EvidenceStatusCode.UNKNOWN))
                & valid_positions
            ).sum()
        )
        pair_weights = torch.minimum(
            supervision_endpoints[:, 1:],
            supervision_endpoints[:, :-1],
        )
        change_pairs = float((pair_weights > 0).sum().item())
        pair_weight_mass = float(pair_weights.sum().item())
        normalized_endpoints = supervision_endpoints * valid_positions.to(
            dtype=supervision_endpoints.dtype
        )
        span_pair_stats: dict[str, float] = {}
        for span in change_supervision.spans or (1,):
            span_pair_weights = torch.minimum(
                normalized_endpoints[:, span:],
                normalized_endpoints[:, :-span],
            )
            span_pair_stats[f"change_span_{span}_pairs"] = float(
                (span_pair_weights > 0).sum().item()
            )
            span_pair_stats[f"change_span_{span}_weight_mass"] = float(
                span_pair_weights.sum().item()
            )
        evidence_values = {
            "direct_frames": direct_frames,
            "interpolated_endpoints": interpolated_endpoints,
            "edge_copy_endpoints": edge_copy_endpoints,
            "unknown_endpoints": unknown_endpoints,
            "change_pairs": change_pairs,
            "pair_weight_mass": pair_weight_mass,
            **span_pair_stats,
        }
        for key, value in evidence_values.items():
            evidence_sums.setdefault(key, 0.0)
            evidence_sums[key] += value
        n += 1
        global_step += 1

        if log_interval > 0 and global_step % log_interval == 0:
            lr = scheduler.get_last_lr()[0]
            logger.info(
                f"step {global_step} lr={lr:.2e} loss={loss_dict['total'].item():.4f}"
            )
            writer.add_scalar(
                "train/loss", float(loss_dict["total"].item()), global_step
            )
            for component, value in loss_dict.items():
                writer.add_scalar(
                    f"train/loss/{component}",
                    float(value.item()),
                    global_step,
                )
            writer.add_scalar("train/lr", lr, global_step)
            writer.add_scalar(
                "train/evidence_direct_frames", direct_frames, global_step
            )
            writer.add_scalar(
                "train/evidence_interpolated_endpoints",
                interpolated_endpoints,
                global_step,
            )
            writer.add_scalar(
                "train/evidence_edge_copy_endpoints",
                edge_copy_endpoints,
                global_step,
            )
            writer.add_scalar(
                "train/evidence_unknown_endpoints",
                unknown_endpoints,
                global_step,
            )
            writer.add_scalar("train/evidence_change_pairs", change_pairs, global_step)
            writer.add_scalar(
                "train/evidence_pair_weight_mass",
                pair_weight_mass,
                global_step,
            )
            for key, value in span_pair_stats.items():
                writer.add_scalar(
                    f"train/evidence_{key}",
                    value,
                    global_step,
                )
    metrics = {key: value / max(n, 1) for key, value in sums.items()}
    metrics.update({key: value / max(n, 1) for key, value in evidence_sums.items()})
    return metrics, global_step


def evaluate(
    model: nn.Module,
    val_dataset: BlendshapeSource,
    device: torch.device,
    cfg: DictConfig,
    *,
    scale_calibration: LossScaleCalibration | None = None,
    scale_quantile: str = "0.95",
    change_supervision: Stage1ChangeSupervision | None = None,
) -> dict[str, float]:
    """阶段 1 验证：手动切批 + valid_frames 掩码（T-11）。

    返回 {"loss", "mse", "mae", "velocity_mae"}；loss 为验证加权总损失（T-3）。
    验证集为空时返回空 dict（调用方跳过 best 选择）。
    """
    n = len(val_dataset)
    if n == 0:
        return {}
    model.eval()
    change_supervision = change_supervision or _configured_change_supervision(
        cfg,
        scale_calibration,
    )
    anchor_settings, anchor_weights = _configured_anchors(cfg)
    batch_size = int(cfg.training.batch_size)
    sums: dict[str, float] = {"loss": 0.0, "mse": 0.0, "mae": 0.0, "velocity_mae": 0.0}
    count = 0
    activity_totals: dict[int, torch.Tensor] = {}
    dense_settings = configured_dense_supervision(cfg)
    dense_totals: dict[str, torch.Tensor] = {}
    anchor_error_sums = torch.zeros(
        len(BLENDSHAPE_NAMES), dtype=torch.float64, device=device
    )
    anchor_counts = torch.zeros(len(BLENDSHAPE_NAMES), dtype=torch.int64, device=device)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idxs = list(range(start, min(start + batch_size, n)))
            batch = _move_blendshape_batch(
                blendshape_collate([val_dataset[j] for j in idxs]),
                device,
            )
            x = batch["blendshape"]
            if anchor_settings is not None and "anchor_reference" not in batch:
                raise ValueError("验证批次缺少源锚点参照")
            out = model(x, valid_frames=batch["valid_frames"])
            activity_batch: dict[int, torch.Tensor] = {}
            dense_batch: dict[str, torch.Tensor] = {}
            loss_dict = _stage1_batch_loss(
                out,
                batch,
                cfg,
                scale_calibration,
                scale_quantile,
                change_supervision,
                anchor_settings,
                anchor_weights,
                activity_batch,
                dense_batch,
            )
            for key, statistic in dense_batch.items():
                dense_totals[key] = (
                    dense_totals.get(key, torch.zeros_like(statistic)) + statistic
                )
            for span, stats in activity_batch.items():
                activity_totals[span] = (
                    activity_totals.get(span, torch.zeros_like(stats)) + stats
                )
            if anchor_settings is not None:
                anchor_mask = batch.get("anchor_mask")
                if anchor_mask is None:
                    raise ValueError("验证批次缺少锚点掩码")
                anchor_error_sums += (
                    (out["reconstructed"] - x).abs().to(torch.float64) * anchor_mask
                ).sum(dim=(0, 1))
                anchor_counts += anchor_mask.sum(dim=(0, 1))
            metrics = compute_blendshape_metrics(
                out["reconstructed"], x, batch["valid_frames"]
            )
            sums["loss"] += float(loss_dict["total"].item()) * len(idxs)
            for key, value in loss_dict.items():
                metric_key = f"loss_{key}"
                sums.setdefault(metric_key, 0.0)
                sums[metric_key] += float(value.item()) * len(idxs)
            for key, value in metrics.items():
                sums[key] += value * len(idxs)
            count += len(idxs)
    result = {key: value / max(count, 1) for key, value in sums.items()}
    if dense_settings is not None:
        # 位置、pair、有效离散码分别归约，验证结果不依赖 batch 分组。
        position = (
            float(
                (
                    dense_totals["position_sum"]
                    / dense_totals["position_count"].clamp_min(1)
                ).item()
            )
            * dense_settings.position_weight
        )
        change = (
            float(
                (
                    dense_totals["change_sum"]
                    / dense_totals["change_count"].clamp_min(1)
                ).item()
            )
            * dense_settings.change_weight
        )
        commitment = float(
            (
                dense_totals["commitment_sum"]
                / dense_totals["commitment_count"].clamp_min(1)
            ).item()
        )
        result.update(
            loss_dense_position=position,
            loss_dense_change=change,
            loss_commitment=commitment,
        )
        result["loss"] = result["loss_total"] = position + change + commitment
    if change_supervision.activity_reference is not None:
        assert (
            change_supervision.activity_state_weights is not None
            and change_supervision.activity_group_weights is not None
            and change_supervision.span_weights is not None
        )
        combined = 0.0
        for span, span_weight in change_supervision.span_weights.items():
            stats = activity_totals.get(span)
            component = (
                0.0
                if stats is None
                else float(
                    reduce_activity_statistics(
                        stats,
                        ACTION_CHANNEL_NAMES,
                        stage=1,
                        state_weights=change_supervision.activity_state_weights,
                        group_weights=change_supervision.activity_group_weights,
                    ).item()
                )
                * span_weight
                * float(cfg.training.loss_weights.multi_span_change)
            )
            result[f"loss_change_span_{span}"] = component
            combined += component
        previous = result["loss_multi_span_change"]
        result["loss_multi_span_change"] = combined
        result["loss_total"] += combined - previous
        result["loss"] += combined - previous
    if anchor_settings is not None:
        assert anchor_weights is not None
        weighted_error = 0.0
        weight_sum = 0.0
        for index, name in enumerate(BLENDSHAPE_NAMES):
            if name in anchor_weights and anchor_counts[index].item() > 0:
                weight = anchor_weights[name]
                weighted_error += (
                    weight * (anchor_error_sums[index] / anchor_counts[index]).item()
                )
                weight_sum += weight
        if weight_sum <= 0:
            raise ValueError("验证集锚点集为空或有效权重为零")
        aggregate = (
            float(cfg.training.loss_weights.anchors) * weighted_error / weight_sum
        )
        difference = aggregate - result["loss_anchors"]
        result["loss_anchors"] = aggregate
        result["loss"] += difference
        result["loss_total"] += difference
    return result


def _save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """原子写 checkpoint（tmp + os.replace，沿用 B3-36 风格）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _is_milestone(epoch: int, interval: int) -> bool:
    """里程碑 epoch：interval>0 且 epoch ∈ {1, 1+interval, ...}（T-3）。"""
    return interval > 0 and (epoch - 1) % interval == 0


def _cleanup_old_checkpoints(
    ckpt_dir: Path,
    current_epoch: int,
    keep_last: int,
    milestone_interval: int,
) -> None:
    """滚动保留最近 keep_last 个完整 checkpoint，里程碑永久保留（T-3）。"""
    for path in ckpt_dir.glob("checkpoint_epoch_*.pt"):
        try:
            epoch = int(path.stem.rsplit("_", 1)[1])
        except (ValueError, IndexError):
            continue
        if epoch < current_epoch - keep_last + 1 and not _is_milestone(
            epoch, milestone_interval
        ):
            path.unlink(missing_ok=True)


def _setup_logging(log_path: Path) -> None:
    """stdout + 文件日志（CodeStandards §八）。

    训练脚本以 ``python -m src.training.train_vqvae`` 运行时，模块 logger 名为
    ``__main__``，不在 ``src`` 层级下；因此文件 handler 挂到 root logger，保证训练
    过程（epoch / val / 保存）完整落盘。控制台输出复用 root 既有 handler（Hydra 已
    配置），没有时才补一个，避免重复打印。
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    resolved = log_path.resolve()
    for old_path, handler in list(_LOG_FILE_HANDLERS.items()):
        if old_path == resolved:
            continue
        root.removeHandler(handler)
        handler.close()
        del _LOG_FILE_HANDLERS[old_path]
    if resolved not in _LOG_FILE_HANDLERS:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
        _LOG_FILE_HANDLERS[resolved] = file_handler

    has_console = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root.handlers
    )
    if not has_console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        root.addHandler(stream_handler)


def _run(cfg: DictConfig, provenance: dict[str, Any] | None) -> None:
    """阶段 1 训练主流程（§6.2）。"""
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    torch.backends.cudnn.benchmark = bool(cfg.training.cudnn_benchmark)

    output_dir = Path(str(cfg.training.output_dir))
    ckpt_dir = Path(str(cfg.training.checkpoint_dir)) / "vqvae"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(output_dir / "train_vqvae.log")

    device = resolve_device(str(cfg.training.device))
    calibration_settings = cfg.training.get("loss_calibration")
    scale_calibration = (
        load_configured_loss_scale_calibration(
            calibration_settings,
            data_root=cfg.training.data_dir,
        )
        if calibration_settings is not None
        else None
    )
    scale_quantile = str(
        calibration_settings.get("quantile", "0.95")
        if calibration_settings is not None
        else "0.95"
    )
    change_supervision = _configured_change_supervision(cfg, scale_calibration)
    dense_settings = configured_dense_supervision(cfg)
    _configured_anchors(cfg)
    model = build_model(cfg).to(device)
    try:
        train_ds, val_ds = build_data(
            cfg, activity_reference=change_supervision.activity_reference
        )
    except CalibrationIsolationError as exc:
        records = sorted(exc.records, key=lambda record: record.clip_id)
        report_path = output_dir / "missing_evidence_vqvae.json"
        write_isolation_report(
            report_path,
            stage="stage1",
            records=records,
            evidence_summary={"isolated_clips": len(records)},
        )
        logger.error("标定范围与长缺失隔离不一致，记录见 %s", report_path)
        raise
    isolated = {
        record.clip_id: record
        for source in (train_ds, val_ds)
        for record in _isolated_records(source)
    }
    write_isolation_report(
        output_dir / "missing_evidence_vqvae.json",
        stage="stage1",
        records=sorted(isolated.values(), key=lambda record: record.clip_id),
        evidence_summary={"isolated_clips": len(isolated)},
    )
    if isolated:
        logger.warning(
            "缺失证据长缺失隔离: %d 个源片段，记录见 %s",
            len(isolated),
            output_dir / "missing_evidence_vqvae.json",
        )
    if len(train_ds) == 0:
        raise ValueError(
            "阶段 1 训练集为空（可能全部被长缺失隔离）；记录见 "
            f"{output_dir / 'missing_evidence_vqvae.json'}"
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        drop_last=False,
        collate_fn=blendshape_collate,
    )
    if provenance is not None and (
        len(val_ds) == 0 or int(cfg.training.eval_interval) != 1
    ):
        raise ValueError("紧凑实验要求每 epoch 有验证数据")
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, len(train_loader))
    writer = SummaryWriter(str(output_dir / "tb" / "vqvae"))

    try:
        start_epoch = 1
        state: dict[str, Any] = {}
        if cfg.training.resume:
            resume_path = str(cfg.training.resume)
            if not Path(resume_path).is_file():
                raise ValueError(f"resume checkpoint 不存在: {resume_path}")
            state = torch.load(resume_path, weights_only=True)
            validate_dense_resume(state, dense_settings)
            # BERT 等冻结子模块键懒加载后才有 → 非严格加载（权重冻结，不影响训练参数）
            model.load_state_dict(state["model_state_dict"], strict=False)
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
            start_epoch = int(state["epoch"]) + 1
            logger.info(f"从 {resume_path} 恢复，epoch={state['epoch']}")

        best_val: float | None = None
        global_step = 0
        if provenance is not None and cfg.training.resume:
            best_val = restore_best(
                state, provenance, Path(str(cfg.training.resume)), ckpt_dir
            )
            restore_rng(state)
            global_step = int(state.get("global_step", 0))
        total_epochs = int(cfg.training.epochs)
        logger.info(
            f"阶段 1 训练开始：epochs={total_epochs}, train={len(train_ds)}, "
            f"val={len(val_ds)}, device={device}"
        )

        for epoch in range(start_epoch, total_epochs + 1):
            train_metrics, global_step = train_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                device,
                cfg,
                writer,
                global_step,
                scale_calibration=scale_calibration,
                scale_quantile=scale_quantile,
                change_supervision=change_supervision,
            )
            if provenance is not None:
                check_metrics(train_metrics, "train")
            for key, value in train_metrics.items():
                writer.add_scalar(f"train_epoch/{key}", value, epoch)
            logger.info(
                f"epoch {epoch}: "
                + ", ".join(f"{k}={v:.4f}" for k, v in train_metrics.items())
            )

            val_metrics: dict[str, float] = {}
            if epoch % int(cfg.training.eval_interval) == 0 and len(val_ds) > 0:
                val_metrics = evaluate(
                    model,
                    val_ds,
                    device,
                    cfg,
                    scale_calibration=scale_calibration,
                    scale_quantile=scale_quantile,
                    change_supervision=change_supervision,
                )
                if provenance is not None:
                    check_metrics(val_metrics, "val")
                for key, value in val_metrics.items():
                    writer.add_scalar(f"val/{key}", value, epoch)
                logger.info(
                    f"epoch {epoch} val: "
                    + ", ".join(f"{k}={v:.4f}" for k, v in val_metrics.items())
                )
            elif len(val_ds) == 0:
                logger.warning("验证集为空，跳过评估与 best 选择（T-3）")

            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_metrics": val_metrics,
                "loss_calibration": (
                    None
                    if scale_calibration is None
                    else {
                        "asset_fingerprint": scale_calibration.payload[
                            "asset_fingerprint"
                        ],
                        "coverage": scale_calibration.payload["coverage"],
                        "quantile": scale_quantile,
                        "change_supervision": change_supervision.to_dict(),
                    }
                ),
                "stage1_change_supervision": change_supervision.to_dict(),
                "stage1_dense_supervision": None
                if dense_settings is None
                else dense_settings.contract(),
            }
            improved = bool(val_metrics) and (
                best_val is None or val_metrics["loss"] < best_val
            )
            if improved:
                best_val = val_metrics["loss"]
            if provenance is not None:
                state.update(
                    rng_state=capture_rng(),
                    best_val_loss=best_val,
                    global_step=global_step,
                    train_metrics=train_metrics,
                    run_provenance=provenance,
                    invocation_config=OmegaConf.to_container(cfg, resolve=True),
                )
            _save_checkpoint(ckpt_dir / f"checkpoint_epoch_{epoch}.pt", state)
            if improved:
                _save_checkpoint(ckpt_dir / "best.pt", state)
                logger.info(f"epoch {epoch}: 更新 best.pt（val loss={best_val:.4f}）")
            _cleanup_old_checkpoints(
                ckpt_dir,
                epoch,
                int(cfg.training.keep_last_epochs),
                int(cfg.training.milestone_interval),
            )

        _save_checkpoint(ckpt_dir / "vqvae_final.pt", model.state_dict())
        logger.info("阶段 1 训练完成，已导出 vqvae_final.pt")
    finally:
        writer.close()


def run(cfg: DictConfig) -> None:
    """运行训练；紧凑实验失败时保留恢复点并记录异常。"""
    provenance = None
    try:
        provenance = prepare(cfg, "vqvae") if enabled(cfg) else None
        _run(cfg, provenance)
    except BaseException as exc:
        pending = (
            Path(str(cfg.training.checkpoint_dir)) / "vqvae" / "compact_preparing.json"
        )
        if provenance is not None or (enabled(cfg) and pending.is_file()):
            try:
                record_failure(cfg, "vqvae", exc)
            except BaseException:
                logger.exception("无法写入紧凑实验失败记录")
        raise


@hydra.main(config_path="../../configs", config_name="stage1_v3", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """CLI 入口（CodeStandards §十二 训练脚本模板）。"""
    run(cfg)


if __name__ == "__main__":
    main()
