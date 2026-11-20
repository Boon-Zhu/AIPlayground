"""阶段 2 训练脚本：Fusion Transformer 训练（第四批，docs/plans/training-scripts-plan.md §七）。

数据：真实 MultimodalDataset（clip_id 粒度 80/10/10，splits_file 优先，T-1/T-10）
或 SyntheticMultimodalDataset（T-8）。损失：离散码 CE + STE velocity 一致性
（T-2/ADR 0004）。验证：teacher-forced 3 指标 + 码准确率 + 低频自回归冒烟（T-3）。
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
import random
from pathlib import Path
from typing import Any, cast

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.blendshape import N_ACTION_CHANNELS
from src.data.blink_references import BlinkReferenceConsumerSettings
from src.data.dataset import (
    MultimodalBatch,
    MultimodalDataset,
    MultimodalSample,
    SyntheticMultimodalDataset,
    multimodal_collate,
)
from src.data.missing_evidence import (
    EvidenceStatusCode,
    LongGapRecord,
    MissingEvidenceSettings,
    write_isolation_report,
)
from src.data.utils import resolve_device
from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE
from src.training.context_admission import (
    ContextAdmissionError,
    apply_context_admission,
)
from src.training.losses import cross_entropy_loss, velocity_consistency_loss
from src.training.stage2_admission import (
    require_vq_admission,
    require_cache_binding,
    require_resume_vq_binding,
)
from src.data.stage2_dataset import prepare_stage2_dataset
from src.training.stage2_supervision import Stage2Objective
from src.training.metrics import code_accuracy, compute_blendshape_metrics
from src.training.train_vqvae import (
    _cleanup_old_checkpoints,
    _lr_lambda,
    _save_checkpoint,
    _setup_logging,
)

logger = logging.getLogger(__name__)

# 阶段 2 数据源：真实 MultimodalDataset 或合成数据的 Subset 包装
TransformerSource = MultimodalDataset | Subset[MultimodalSample]


def discover_clip_ids(data_dir: str) -> list[str]:
    """发现含五件套完整产物的片段（B3-27，缺失片段跳过并 WARNING）。"""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")
    clip_ids: list[str] = []
    for clip_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        clip_id = clip_dir.name
        missing = [
            f"{clip_id}{suffix}"
            for suffix in MultimodalDataset._REQUIRED_FILES
            if not (clip_dir / f"{clip_id}{suffix}").is_file()
        ]
        if missing:
            logger.warning(f"{clip_id}: 缺少文件 {', '.join(missing)}，跳过（B2-12）")
            continue
        clip_ids.append(clip_id)
    return clip_ids


def load_splits(
    path: str, known_ids: list[str], *, validate_test: bool = True
) -> dict[str, list[str]]:
    """读取并校验 splits 文件（T-10：未知 id 抛 ValueError，允许子集）。"""
    if not Path(path).is_file():
        raise FileNotFoundError(f"splits 文件不存在: {path}")
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"splits 文件 {path} 顶层必须是 JSON 对象")
    result: dict[str, list[str]] = {}
    known = set(known_ids)
    seen: set[str] = set()
    for key in ("train", "val", "test"):
        value = raw.get(key)
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"splits 文件 {path} 的 {key} 必须是非空字符串列表")
        ids = [str(v) for v in value]
        if not ids:
            raise ValueError(f"splits 文件 {path} 的 {key} 不能为空")
        if len(set(ids)) != len(ids):
            raise ValueError(f"splits 文件 {path} 的 {key} 存在重复 id")
        if seen.intersection(ids):
            raise ValueError(f"splits 文件 {path} 存在跨划分重复 id")
        seen.update(ids)
        unknown = (
            [i for i in ids if i not in known] if key != "test" or validate_test else []
        )
        if unknown:
            raise ValueError(f"splits 文件 {path} 含未知 clip_id: {unknown}（T-10）")
        result[key] = ids
    return result


def split_clip_ids(
    clip_ids: list[str], seed: int
) -> tuple[list[str], list[str], list[str]]:
    """clip_id 粒度随机 80/10/10（T-1，精确切分规则见 §7.2）。"""
    n = len(clip_ids)
    generator = torch.Generator().manual_seed(seed)
    perm = [clip_ids[i] for i in torch.randperm(n, generator=generator).tolist()]
    n_val = max(1, int(0.1 * n)) if n >= 2 else 0
    n_test = max(1, int(0.1 * n)) if n - n_val >= 2 else 0
    n_train = n - n_val - n_test
    return (
        perm[:n_train],
        perm[n_train : n_train + n_val],
        perm[n_train + n_val :],
    )


def _split_indices(n: int, seed: int) -> tuple[list[int], list[int], list[int]]:
    """合成数据样本索引 80/10/10（T-1，与 split_clip_ids 同规则）。"""
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).tolist()
    n_val = max(1, int(0.1 * n)) if n >= 2 else 0
    n_test = max(1, int(0.1 * n)) if n - n_val >= 2 else 0
    n_train = n - n_val - n_test
    return perm[:n_train], perm[n_train : n_train + n_val], perm[n_train + n_val :]


def build_data(
    cfg: DictConfig,
) -> tuple[TransformerSource, TransformerSource, TransformerSource]:
    """构造阶段 2 train/val/test 数据集（T-1/T-8）。

    Returns:
        (train_dataset, val_dataset, test_dataset)。v0.1 仅评估验证集，test 只打印规模。
    """
    seq_len = int(cfg.data.seq_len)
    evidence_settings = MissingEvidenceSettings.from_config(cfg.data)
    blink_reference_settings = BlinkReferenceConsumerSettings.from_config(cfg.data)
    if cfg.data.synthetic.enabled:
        if _action_enabled(cfg):
            raise ValueError(
                "动作接入使用带完整源证据的 fixture 或真实数据，不能用无源合成 Dataset"
            )
        ds = SyntheticMultimodalDataset(
            num_samples=int(cfg.data.synthetic.num_samples),
            seq_len=seq_len,
            max_words=int(cfg.data.max_words),
            codebook_size=int(cfg.model.codebook_size),
            noise_std=float(cfg.data.synthetic.noise_std),
            seed=int(cfg.data.synthetic.seed),
        )
        train_idx, val_idx, test_idx = _split_indices(len(ds), int(cfg.seed))
        return (
            Subset(ds, train_idx),
            Subset(ds, val_idx),
            Subset(ds, test_idx),
        )

    data_dir = str(cfg.training.data_dir)
    clip_ids = discover_clip_ids(data_dir)
    if not clip_ids:
        raise FileNotFoundError(f"在 {data_dir} 中未发现五件套完整的片段")
    splits_path = cfg.training.transformer.splits_file
    build_test = bool(cfg.training.transformer.get("build_test_dataset", True))
    if splits_path:
        splits = load_splits(str(splits_path), clip_ids, validate_test=build_test)
        train_ids, val_ids, test_ids = (
            splits["train"],
            splits["val"],
            splits["test"],
        )
    else:
        train_ids, val_ids, test_ids = split_clip_ids(clip_ids, int(cfg.seed))

    context_gate = cfg.training.transformer.get("context_gate")
    if context_gate is None or not bool(context_gate.get("enabled", False)):
        raise ContextAdmissionError("真实阶段 2 必须启用 Context 冻结准入门禁")
    if context_gate is not None and bool(context_gate.get("enabled", False)):
        manifest_value = context_gate.get("manifest")
        if not isinstance(manifest_value, str) or not manifest_value:
            raise ValueError(
                "training.transformer.context_gate.manifest 必须提供已冻结清单"
            )
        admitted = apply_context_admission(
            {"train": train_ids, "val": val_ids, "test": test_ids},
            Path(manifest_value),
            data_dir=Path(data_dir),
        )
        train_ids, val_ids, test_ids = (
            admitted["train"],
            admitted["val"],
            admitted["test"],
        )

    def _make(ids: list[str]) -> MultimodalDataset:
        return MultimodalDataset(
            data_dir,
            ids,
            seq_len=seq_len,
            stride=int(cfg.data.stride),
            fps=int(cfg.data.fps),
            max_words=int(cfg.data.max_words),
            audio_feature_dim=int(cfg.data.audio_feature_dim),
            audio_feature_fps=float(cfg.data.audio_feature_fps),
            max_cached_clips=int(cfg.data.max_cached_clips),
            missing_evidence=evidence_settings,
            blink_references=blink_reference_settings,
        )

    train_dataset, val_dataset = _make(train_ids), _make(val_ids)
    test_dataset: TransformerSource = (
        _make(test_ids) if build_test else Subset(train_dataset, [])
    )
    if _action_enabled(cfg):
        for dataset in (train_dataset, val_dataset, test_dataset):
            if isinstance(dataset, MultimodalDataset):
                prepare_stage2_dataset(dataset, cfg)
    return train_dataset, val_dataset, test_dataset


def _isolated_records(source: TransformerSource) -> list[LongGapRecord]:
    """取阶段 2 数据源中的整片段长缺失隔离记录。"""
    dataset = source.dataset if isinstance(source, Subset) else source
    return list(getattr(dataset, "isolated_clips", []))


def build_model(cfg: DictConfig) -> BlendshapeGenerator:
    """构造主模型并加载 VQ-VAE checkpoint（B3-21，文件不存在抛 ValueError）。"""
    ckpt = str(cfg.training.transformer.vqvae_checkpoint)
    if not Path(ckpt).is_file():
        raise ValueError(f"vqvae_checkpoint 不存在: {ckpt}")
    vqvae = VQVAE(cfg.model)
    generator = BlendshapeGenerator(cfg.model, vqvae)
    generator.load_vqvae_checkpoint(ckpt)
    return generator


def build_optimizer(cfg: DictConfig, model: nn.Module) -> torch.optim.Optimizer:
    """AdamW 优化器（仅可训练参数，B3-3/B3-21）。"""
    tcfg = cfg.training.transformer
    if tcfg.optimizer.name != "adamw":
        raise ValueError(f"不支持的优化器: {tcfg.optimizer.name}（仅支持 adamw）")
    params = (p for p in model.parameters() if p.requires_grad)
    return torch.optim.AdamW(
        params,
        lr=float(tcfg.lr),
        betas=(float(tcfg.optimizer.betas[0]), float(tcfg.optimizer.betas[1])),
        weight_decay=float(tcfg.optimizer.weight_decay),
    )


def build_scheduler(
    cfg: DictConfig,
    optimizer: torch.optim.Optimizer,
    steps_per_epoch: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Warmup + Cosine 调度器（读 cfg.training.transformer.lr_scheduler）。"""
    tcfg = cfg.training.transformer
    warmup = int(tcfg.lr_scheduler.warmup_steps)
    total = int(tcfg.epochs) * steps_per_epoch
    min_ratio = float(tcfg.lr_scheduler.min_lr) / float(tcfg.lr)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: _lr_lambda(step, warmup, total, min_ratio)
    )


def _move_batch(batch: MultimodalBatch, device: torch.device) -> MultimodalBatch:
    """多模态 batch 张量迁移到设备（text/clip_id 保持原样）。"""
    moved: dict[str, Any] = dict(batch)
    for key in (
        "audio_features",
        "timestamps",
        "memory_mask",
        "codes",
        "blendshape",
        "valid_frames",
        "valid_codes",
        "start_frame",
        "evidence_status",
        "direct_frame_mask",
        "change_endpoint_weights",
    ):
        if key in moved:
            moved[key] = moved[key].to(device)
    return cast(MultimodalBatch, moved)


def _action_enabled(cfg: DictConfig) -> bool:
    settings = cfg.training.transformer.get("action_supervision")
    return settings is not None and bool(settings.get("enabled", False))


def _objective(dataset: Any, cfg: DictConfig) -> Stage2Objective | None:
    if not _action_enabled(cfg):
        return None
    sources = getattr(dataset, "stage2_sources", None)
    if sources is None:
        raise ValueError("阶段 2 动作参照未在 Dataset 建立")
    if float(cfg.training.transformer.loss_weights.velocity_consistency) != 0:
        raise ValueError("新动作主项与历史 velocity_consistency 互斥")
    return sources.objective


def train_epoch(
    model: BlendshapeGenerator,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    cfg: DictConfig,
    writer: SummaryWriter,
    global_step: int,
) -> tuple[dict[str, float], int]:
    """跑一个训练 epoch，返回损失均值与更新后的全局步数。"""
    model.train()
    objective = _objective(loader.dataset, cfg)
    tcfg = cfg.training.transformer
    sums: dict[str, float] = {
        "total": 0.0,
        "ce": 0.0,
        "velocity_consistency": 0.0,
    }
    evidence_sums: dict[str, float] = {
        "direct_frames": 0.0,
        "interpolated_endpoints": 0.0,
        "edge_copy_endpoints": 0.0,
        "unknown_endpoints": 0.0,
        "change_pairs": 0.0,
        "pair_weight_mass": 0.0,
        "ce_codes": 0.0,
    }
    n = 0
    log_interval = int(cfg.training.log_interval)
    for batch in loader:
        batch = _move_batch(batch, device)
        out = model.forward(
            batch["audio_features"],
            batch["text"],
            batch["timestamps"],
            batch["codes"],
            batch["memory_mask"],
        )
        if objective is not None:
            components, _ = objective(
                out["logits"], batch, model.vqvae, float(tcfg.softmax_temperature)
            )
            ce, total = components["ce"], components["total"]
            vel = total.new_zeros(())
        else:
            ce = cross_entropy_loss(
                out["logits"], batch["codes"], batch["valid_codes"]
            )["ce"]
            vel = velocity_consistency_loss(
                out["logits"],
                batch["blendshape"],
                batch["valid_frames"],
                model.vqvae,
                float(tcfg.softmax_temperature),
                change_endpoint_weights=batch["change_endpoint_weights"],
            )["velocity_consistency"]
            total = (
                tcfg.loss_weights.ce * ce + tcfg.loss_weights.velocity_consistency * vel
            )
            components = {"total": total, "ce": ce, "velocity_consistency": vel}

        if enabled(cfg):
            check_metrics(
                {
                    "total": float(total.item()),
                    "ce": float(ce.item()),
                    "velocity_consistency": float(vel.item()),
                },
                "train_batch",
            )
        optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(),
            float(tcfg.grad_clip_norm),
            error_if_nonfinite=enabled(cfg),
        )
        optimizer.step()
        scheduler.step()

        for key, value in components.items():
            sums[key] = sums.get(key, 0.0) + float(value.item())
        direct_frames = float(batch["direct_frame_mask"].sum().item())
        interpolated_endpoints = float(
            (batch["evidence_status"] == int(EvidenceStatusCode.INTERPOLATED)).sum()
        )
        valid_positions = (
            torch.arange(batch["blendshape"].shape[1], device=device)[None, :]
            < batch["valid_frames"][:, None]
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
            batch["change_endpoint_weights"][:, 1:],
            batch["change_endpoint_weights"][:, :-1],
        )
        change_pairs = float((pair_weights > 0).sum().item())
        pair_weight_mass = float(pair_weights.sum().item())
        ce_codes = float(batch["valid_codes"].sum().item())
        evidence_values = {
            "direct_frames": direct_frames,
            "interpolated_endpoints": interpolated_endpoints,
            "edge_copy_endpoints": edge_copy_endpoints,
            "unknown_endpoints": unknown_endpoints,
            "change_pairs": change_pairs,
            "pair_weight_mass": pair_weight_mass,
            "ce_codes": ce_codes,
        }
        for key, value in evidence_values.items():
            evidence_sums[key] += value
        n += 1
        global_step += 1

        if log_interval > 0 and global_step % log_interval == 0:
            lr = scheduler.get_last_lr()[0]
            logger.info(
                f"step {global_step} lr={lr:.2e} loss={float(total.item()):.4f} "
                f"ce={float(ce.item()):.4f} vel={float(vel.item()):.4f}"
            )
            writer.add_scalar("train/loss", float(total.item()), global_step)
            for key, value in components.items():
                writer.add_scalar(
                    f"train/components/{key}", float(value.item()), global_step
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
            writer.add_scalar("train/evidence_ce_codes", ce_codes, global_step)
    metrics = {key: value / max(n, 1) for key, value in sums.items()}
    metrics.update({key: value / max(n, 1) for key, value in evidence_sums.items()})
    return metrics, global_step


def evaluate(
    model: BlendshapeGenerator,
    val_dataset: TransformerSource,
    device: torch.device,
    cfg: DictConfig,
) -> dict[str, float]:
    """阶段 2 验证：按全局有效位置聚合 3 指标、码准确率与加权总 loss（T-3）。"""
    n = len(val_dataset)
    if n == 0:
        return {}
    model.eval()
    objective = _objective(val_dataset, cfg)
    objective_stats: dict[str, torch.Tensor] = {}
    tcfg = cfg.training.transformer
    batch_size = int(tcfg.batch_size)
    numerators: dict[str, float] = {
        "ce": 0.0,
        "mse": 0.0,
        "mae": 0.0,
        "velocity_consistency": 0.0,
        "velocity_mae": 0.0,
        "correct_codes": 0.0,
    }
    denominators: dict[str, float] = {
        "ce": 0.0,
        "mse": 0.0,
        "mae": 0.0,
        "velocity_consistency": 0.0,
        "velocity_mae": 0.0,
        "correct_codes": 0.0,
    }
    with torch.no_grad():
        for start in range(0, n, batch_size):
            idxs = list(range(start, min(start + batch_size, n)))
            batch = _move_batch(
                multimodal_collate([val_dataset[j] for j in idxs]), device
            )

            code_mask = (
                torch.arange(batch["codes"].shape[1], device=device)[None, :]
                < batch["valid_codes"].to(device)[:, None]
            )
            frame_mask = (
                torch.arange(batch["blendshape"].shape[1], device=device)[None, :]
                < batch["valid_frames"].to(device)[:, None]
            )
            pair_mask = frame_mask[:, 1:] & frame_mask[:, :-1]
            code_positions = int(code_mask.sum().item())
            frame_positions = int(frame_mask.sum().item())
            frame_pairs = int(pair_mask.sum().item())
            if code_positions == 0 and frame_positions == 0:
                continue

            out = model.forward(
                batch["audio_features"],
                batch["text"],
                batch["timestamps"],
                batch["codes"],
                batch["memory_mask"],
            )
            if objective is not None:
                _, stats = objective(
                    out["logits"], batch, model.vqvae, float(tcfg.softmax_temperature)
                )
                for key, value in stats.items():
                    objective_stats[key] = (
                        objective_stats.get(key, torch.zeros_like(value)) + value
                    )
            n_channels = N_ACTION_CHANNELS

            if code_positions > 0:
                ce = cross_entropy_loss(
                    out["logits"], batch["codes"], batch["valid_codes"]
                )["ce"]
                numerators["ce"] += float(ce.item()) * code_positions
                denominators["ce"] += code_positions
                acc = code_accuracy(out["logits"], batch["codes"], batch["valid_codes"])
                numerators["correct_codes"] += acc * code_positions
                denominators["correct_codes"] += code_positions

            endpoint_weights = batch["change_endpoint_weights"]
            pair_weights = torch.minimum(
                endpoint_weights[:, 1:], endpoint_weights[:, :-1]
            )
            weighted_pairs = float(pair_weights.sum().item())
            if weighted_pairs > 0 and objective is None:
                vel = velocity_consistency_loss(
                    out["logits"],
                    batch["blendshape"],
                    batch["valid_frames"],
                    model.vqvae,
                    float(tcfg.softmax_temperature),
                    change_endpoint_weights=batch["change_endpoint_weights"],
                )["velocity_consistency"]
                velocity_positions = weighted_pairs * n_channels
                numerators["velocity_consistency"] += (
                    float(vel.item()) * velocity_positions
                )
                denominators["velocity_consistency"] += velocity_positions

            if frame_positions > 0:
                pred = model.decode_codes(out["logits"].argmax(dim=-1))
                metrics = compute_blendshape_metrics(
                    pred, batch["blendshape"], batch["valid_frames"]
                )
                frame_values = frame_positions * n_channels
                for key in ("mse", "mae"):
                    numerators[key] += metrics[key] * frame_values
                    denominators[key] += frame_values
                if frame_pairs > 0:
                    velocity_positions = frame_pairs * n_channels
                    numerators["velocity_mae"] += (
                        metrics["velocity_mae"] * velocity_positions
                    )
                    denominators["velocity_mae"] += velocity_positions

    def _global_mean(name: str) -> float:
        denominator = denominators[name]
        return numerators[name] / denominator if denominator > 0 else 0.0

    ce = _global_mean("ce")
    velocity = _global_mean("velocity_consistency")
    loss = (
        float(tcfg.loss_weights.ce) * ce
        + float(tcfg.loss_weights.velocity_consistency) * velocity
    )
    result = {
        "loss": loss,
        "mse": _global_mean("mse"),
        "mae": _global_mean("mae"),
        "velocity_mae": _global_mean("velocity_mae"),
        "code_acc": _global_mean("correct_codes"),
    }
    if objective is not None and objective_stats:
        components = objective.reduce(objective_stats)
        result.update({key: float(value) for key, value in components.items()})
        result["loss"] = float(components["total"])
    return result


def generate_smoke(
    model: BlendshapeGenerator,
    val_dataset: TransformerSource,
    device: torch.device,
    cfg: DictConfig,
) -> dict[str, float]:
    """自回归冒烟（T-3）：取验证集前 N 个样本跑 generate，返回 3 项指标。"""
    n = len(val_dataset)
    if n == 0:
        return {}
    num = min(int(cfg.training.transformer.generate_smoke_samples), n)
    batch = _move_batch(
        multimodal_collate([val_dataset[j] for j in range(num)]), device
    )
    pred = model.generate(
        batch["audio_features"],
        batch["text"],
        batch["timestamps"],
        max_codes=int(cfg.data.seq_len) // 3,
        memory_mask=batch["memory_mask"],
    )
    return compute_blendshape_metrics(pred, batch["blendshape"], batch["valid_frames"])


def _run(cfg: DictConfig, provenance: dict[str, Any] | None) -> None:
    """阶段 2 训练主流程（§7.2）。"""
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    torch.backends.cudnn.benchmark = bool(cfg.training.cudnn_benchmark)

    tcfg = cfg.training.transformer
    output_dir = Path(str(cfg.training.output_dir))
    ckpt_dir = Path(str(cfg.training.checkpoint_dir)) / "transformer"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(output_dir / "train_transformer.log")

    device = resolve_device(str(cfg.training.device))
    # 在任何优化器创建前重算 VQ 准入；Context 门由 build_data 执行。
    cache = require_vq_admission(cfg) if not cfg.data.synthetic.enabled else None
    model = build_model(cfg).to(device)
    train_ds, val_ds, test_ds = build_data(cfg)
    if cache is not None:
        for source in (train_ds, val_ds, test_ds):
            if isinstance(source, MultimodalDataset):
                require_cache_binding(cache, source.data_dir, source.clip_ids)
    if _action_enabled(cfg):
        plans = {
            name: source.stage2_sources.plans
            for name, source in (
                ("train", train_ds),
                ("val", val_ds),
                ("test", test_ds),
            )
            if isinstance(source, MultimodalDataset)
            and source.stage2_sources is not None
        }
        (output_dir / "stage2_source_plans.json").write_text(
            json.dumps(plans, indent=2)
        )
    isolated = {
        record.clip_id: record
        for source in (train_ds, val_ds, test_ds)
        for record in _isolated_records(source)
    }
    report_path = output_dir / "missing_evidence_transformer.json"
    write_isolation_report(
        report_path,
        stage="stage2",
        records=sorted(isolated.values(), key=lambda record: record.clip_id),
        evidence_summary={"isolated_clips": len(isolated)},
    )
    if isolated:
        logger.warning(
            "缺失证据长缺失隔离: %d 个源片段，记录见 %s",
            len(isolated),
            report_path,
        )
    if len(train_ds) == 0:
        raise ValueError(
            f"阶段 2 训练集为空（可能全部被长缺失隔离）；记录见 {report_path}"
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tcfg.batch_size),
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        drop_last=False,
        collate_fn=multimodal_collate,
    )
    if provenance is not None and (
        len(val_ds) == 0 or int(cfg.training.eval_interval) != 1
    ):
        raise ValueError("紧凑实验要求每 epoch 有验证数据")
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, len(train_loader))
    writer = SummaryWriter(str(output_dir / "tb" / "transformer"))

    try:
        start_epoch = 1
        state: dict[str, Any] = {}
        if cfg.training.resume:
            resume_path = str(cfg.training.resume)
            if not Path(resume_path).is_file():
                raise ValueError(f"resume checkpoint 不存在: {resume_path}")
            state = torch.load(resume_path, weights_only=True)
            if provenance is not None:
                # 在恢复 RNG 前物化 BERT，避免遗漏 checkpoint 权重或改变续跑随机流。
                model._materialize_frozen_encoders()  # pyright: ignore[reportPrivateUsage]
            if cache is not None:
                require_resume_vq_binding(model.vqvae, state["model_state_dict"])
            model.load_state_dict(
                state["model_state_dict"], strict=provenance is not None
            )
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
        total_epochs = int(tcfg.epochs)
        smoke_interval = int(tcfg.generate_smoke_interval)
        logger.info(
            f"阶段 2 训练开始：epochs={total_epochs}, train={len(train_ds)}, "
            f"val={len(val_ds)}, test={len(test_ds)}, device={device}"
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
                val_metrics = evaluate(model, val_ds, device, cfg)
                if provenance is not None:
                    check_metrics(val_metrics, "val")
                for key, value in val_metrics.items():
                    writer.add_scalar(f"val/{key}", value, epoch)
                logger.info(
                    f"epoch {epoch} val: "
                    + ", ".join(f"{k}={v:.4f}" for k, v in val_metrics.items())
                )
                if smoke_interval > 0 and epoch % smoke_interval == 0:
                    smoke = generate_smoke(model, val_ds, device, cfg)
                    for key, value in smoke.items():
                        writer.add_scalar(f"val/generate_{key}", value, epoch)
                    logger.info(
                        f"epoch {epoch} generate 冒烟: "
                        + ", ".join(f"{k}={v:.4f}" for k, v in smoke.items())
                    )
            elif len(val_ds) == 0:
                logger.warning("验证集为空，跳过评估、冒烟与 best 选择（T-3）")

            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_metrics": val_metrics,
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

        _save_checkpoint(ckpt_dir / "generator_final.pt", model.state_dict())
        logger.info("阶段 2 训练完成，已导出 generator_final.pt")
    finally:
        writer.close()


def run(cfg: DictConfig) -> None:
    """运行训练；紧凑实验失败时保留恢复点并记录异常。"""
    provenance = None
    try:
        provenance = prepare(cfg, "transformer") if enabled(cfg) else None
        _run(cfg, provenance)
    except BaseException as exc:
        pending = (
            Path(str(cfg.training.checkpoint_dir))
            / "transformer"
            / "compact_preparing.json"
        )
        if provenance is not None or (enabled(cfg) and pending.is_file()):
            try:
                record_failure(cfg, "transformer", exc)
            except BaseException:
                logger.exception("无法写入紧凑实验失败记录")
        raise


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """CLI 入口（CodeStandards §十二 训练脚本模板）。"""
    run(cfg)


if __name__ == "__main__":
    main()
