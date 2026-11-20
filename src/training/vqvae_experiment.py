"""保留 10 Hz 的 VQ-VAE 对照训练；默认训练入口不启用实验正则。

训练/验证只消费明确 splits；补零不参与损失或 EMA。扰动分支只经过
编码器，不调用量化器，因此每 batch 的 EMA 更新始终只有一次。
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from src.blendshape import BLENDSHAPE_NAMES
from src.data.dataset import BlendshapeDataset
from src.models.vq_vae import VQVAE
from src.training.losses import vqvae_loss
from src.training.metrics import compute_blendshape_metrics
from src.training.train_vqvae import (
    _save_checkpoint,
    _setup_logging,
    build_optimizer,
    build_scheduler,
)

logger = logging.getLogger(__name__)
MOUTH_CHANNELS = [
    i for i, name in enumerate(BLENDSHAPE_NAMES) if name.startswith(("mouth", "jaw"))
]
MOUTH_CHANNEL_NAMES = tuple(BLENDSHAPE_NAMES[index] for index in MOUTH_CHANNELS)


def load_experiment_splits(path: Path) -> dict[str, list[str]]:
    """验证非空划分、重复与跨划分重叠，防止实验泄漏。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, list[str]] = {}
    seen: set[str] = set()
    for split in ("train", "val", "test"):
        ids = raw.get(split)
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(i, str) or not i or Path(i).name != i for i in ids)
        ):
            raise ValueError(f"{split} 必须包含有效 clip_id")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"{split} 含重复或跨划分 clip_id")
        result[split] = ids
        seen.update(ids)
    return result


class ExperimentBlendshapeDataset(Dataset[tuple[torch.Tensor, int]]):
    """在原窗口索引上附有效帧数，限制文件缓存以适应本机内存。"""

    def __init__(self, cfg: DictConfig, ids: list[str]) -> None:
        root = Path(str(cfg.training.data_dir))
        files = [str(root / i / f"{i}_blendshape.npy") for i in ids]
        self.dataset = BlendshapeDataset(
            str(root), int(cfg.data.seq_len), int(cfg.data.stride), files=files
        )
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_limit = int(cfg.training.vqvae_experiment.loader_cache_clips)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        file_idx, start = self.dataset.windows[idx]
        if file_idx not in self.cache:
            self.cache[file_idx] = np.load(self.dataset.files[file_idx])
        self.cache.move_to_end(file_idx)
        while len(self.cache) > self.cache_limit:
            self.cache.popitem(last=False)
        data = self.cache[file_idx]
        valid = min(self.dataset.seq_len, len(data) - start)
        window = np.zeros((self.dataset.seq_len, data.shape[1]), dtype=np.float32)
        window[:valid] = data[start : start + valid]
        return torch.from_numpy(window), valid


def normalized_latent_error(
    first: torch.Tensor,
    second: torch.Tensor,
    epsilon: float,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    """按有效潜变量方差归一化；缩放或公共偏移不能规避正则。"""
    values = first if reference is None else reference
    values = values.detach().reshape(-1, values.shape[-1])
    scale = values.var(dim=0, unbiased=False).mean()
    return (first - second).square().mean(-1) / scale.clamp(min=epsilon)


def temporal_consistency(
    latent: torch.Tensor,
    target: torch.Tensor,
    valid_frames: torch.Tensor,
    threshold: float,
    epsilon: float,
) -> torch.Tensor:
    """仅在平稳、完整有效的相邻码对上约束潜变量。"""
    activity = target.reshape(target.shape[0], -1, 3, target.shape[-1]).mean(2)
    activity = (activity[:, 1:] - activity[:, :-1]).abs().mean(-1)
    valid_codes = valid_frames.to(target.device) // 3
    pair_mask = (
        torch.arange(1, latent.shape[1], device=target.device)[None, :]
        < valid_codes[:, None]
    )
    mask = pair_mask & (activity <= threshold)
    if not bool(mask.any()):
        return latent.sum() * 0
    code_mask = (
        torch.arange(latent.shape[1], device=target.device)[None, :]
        < valid_codes[:, None]
    )
    error = normalized_latent_error(
        latent[:, 1:][mask], latent[:, :-1][mask], epsilon, reference=latent[code_mask]
    )
    return error.mean()


def calibrate_threshold(cfg: DictConfig, ids: list[str]) -> float:
    """阈值只取训练集，所有组读取相同校准产物。"""
    exp = cfg.training.vqvae_experiment
    rng = np.random.default_rng(int(cfg.seed))
    selected = rng.choice(
        ids, min(len(ids), int(exp.train_calibration_clips)), replace=False
    )
    activities: list[np.ndarray] = []
    root = Path(str(cfg.training.data_dir))
    for clip_id in selected:
        x = np.load(root / str(clip_id) / f"{clip_id}_blendshape.npy")
        x = x[: len(x) // 3 * 3].reshape(-1, 3, x.shape[-1]).mean(1)
        if len(x) > 1:
            activities.append(np.abs(np.diff(x, axis=0)).mean(-1))
    threshold = float(
        np.quantile(np.concatenate(activities), float(exp.stable_quantile))
    )
    return threshold


def _evaluate(
    model: VQVAE, loader: DataLoader, device: torch.device, cfg: DictConfig
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    count = 0
    with torch.no_grad():
        for x, valid in loader:
            x, valid = x.to(device), valid.to(device)
            out = model(x, valid_frames=valid)
            metrics = compute_blendshape_metrics(out["reconstructed"], x, valid)
            mouth = compute_blendshape_metrics(
                out["reconstructed"][:, :, MOUTH_CHANNELS],
                x[:, :, MOUTH_CHANNELS],
                valid,
                channel_names=MOUTH_CHANNEL_NAMES,
            )
            metrics.update({f"mouth_{k}": v for k, v in mouth.items()})
            losses = vqvae_loss(out, x, cfg.training.loss_weights, valid_frames=valid)
            metrics["loss"] = float(losses["total"])
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + value * len(x)
            count += len(x)
    return {k: v / count for k, v in sums.items()}


def train_experiment(cfg: DictConfig) -> None:
    """独立保存每组最佳权重、配置、逐 epoch 指标与训练状态。"""
    exp = cfg.training.vqvae_experiment
    splits = load_experiment_splits(Path(str(exp.splits_file)))
    group_dir = Path(str(exp.root)) / str(exp.group)
    group_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(group_dir / "train.log")
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    torch.set_num_threads(int(exp.cpu_threads))
    torch.backends.cudnn.benchmark = bool(cfg.training.cudnn_benchmark)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(str(cfg.training.device))
    threshold_path = Path(str(exp.root)) / "calibration.json"
    if threshold_path.exists():
        threshold = float(json.loads(threshold_path.read_text())["threshold"])
    else:
        threshold = calibrate_threshold(cfg, splits["train"])
        threshold_path.write_text(
            json.dumps(
                {
                    "threshold": threshold,
                    "seed": int(cfg.seed),
                    "stable_quantile": float(exp.stable_quantile),
                    "splits_file": str(exp.splits_file),
                },
                indent=2,
            )
        )
    OmegaConf.save(cfg, group_dir / "config.yaml", resolve=True)
    train_ds = ExperimentBlendshapeDataset(cfg, splits["train"])
    val_ds = ExperimentBlendshapeDataset(cfg, splits["val"])
    sampler = torch.Generator().manual_seed(int(cfg.seed))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        generator=sampler,
        persistent_workers=int(cfg.training.num_workers) > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.training.batch_size),
        shuffle=False,
        num_workers=int(cfg.training.num_workers),
        persistent_workers=int(cfg.training.num_workers) > 0,
    )
    model = VQVAE(cfg.model).to(device)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, len(train_loader))
    writer = SummaryWriter(str(group_dir / "tb"))
    best = float("inf")
    history: list[dict[str, Any]] = []
    checkpoint_dir = Path(str(cfg.training.checkpoint_dir)) / str(exp.group)
    logger.info(
        "group=%s train=%d val=%d threshold=%.6g",
        exp.group,
        len(train_ds),
        len(val_ds),
        threshold,
    )
    noise_generator = torch.Generator(device=device).manual_seed(int(cfg.seed) + 1)
    for epoch in range(1, int(cfg.training.epochs) + 1):
        started = time.monotonic()
        model.train()
        sums = {"total": 0.0, "temporal": 0.0, "robustness": 0.0}
        for step, (x, valid) in enumerate(train_loader):
            x, valid = x.to(device), valid.to(device)
            out = model(x, valid_frames=valid)
            losses = vqvae_loss(out, x, cfg.training.loss_weights, valid_frames=valid)
            temporal = x.new_zeros(())
            robustness = x.new_zeros(())
            if float(exp.temporal_weight) > 0:
                temporal = temporal_consistency(
                    out["latent"], x, valid, threshold, float(exp.epsilon)
                )
            if float(exp.robustness_weight) > 0:
                noise = torch.randn(
                    x.shape, device=device, generator=noise_generator
                ) * float(exp.noise_std)
                frame_mask = (
                    torch.arange(x.shape[1], device=device)[None, :] < valid[:, None]
                )
                noisy = (x + noise).clamp(0, 1) * frame_mask.unsqueeze(-1)
                perturbed = model.encoder(noisy)
                code_mask = (
                    torch.arange(perturbed.shape[1], device=device)[None, :]
                    < (valid // 3)[:, None]
                )
                if bool(code_mask.any()):
                    clean = out["latent"][code_mask].detach()
                    error = normalized_latent_error(
                        perturbed[code_mask], clean, float(exp.epsilon), reference=clean
                    )
                    robustness = error.mean()
            total = (
                losses["total"]
                + float(exp.temporal_weight) * temporal
                + float(exp.robustness_weight) * robustness
            )
            if not bool(torch.isfinite(total)):
                raise RuntimeError(f"{exp.group}: 非有限训练损失")
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(cfg.training.grad_clip_norm)
            )
            optimizer.step()
            scheduler.step()
            for key, value in (
                ("total", total),
                ("temporal", temporal),
                ("robustness", robustness),
            ):
                sums[key] += float(value.detach())
            if step % int(cfg.training.log_interval) == 0:
                logger.info(
                    "epoch=%d step=%d/%d total=%.5f",
                    epoch,
                    step,
                    len(train_loader),
                    float(total.detach()),
                )
        metrics = _evaluate(model, val_loader, device, cfg)
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_metrics": metrics,
        }
        # 所有组用同一重建 MAE 选最佳；不把实验正则混入选择指标。
        if metrics["mae"] < best:
            best = metrics["mae"]
            _save_checkpoint(checkpoint_dir / "best.pt", state)
            _save_checkpoint(checkpoint_dir / "vqvae_best.pt", model.state_dict())
        _save_checkpoint(checkpoint_dir / "last.pt", state)
        row = {
            "epoch": epoch,
            "seconds": time.monotonic() - started,
            "train": {k: v / len(train_loader) for k, v in sums.items()},
            "val": metrics,
        }
        history.append(row)
        (group_dir / "history.json").write_text(json.dumps(history, indent=2))
        for key, value in metrics.items():
            writer.add_scalar(f"val/{key}", value, epoch)
        logger.info("epoch=%d seconds=%.1f val=%s", epoch, row["seconds"], metrics)
    writer.close()
    (group_dir / "training_complete.json").write_text(
        json.dumps({"best_mae": best, "epochs": int(cfg.training.epochs)})
    )


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra 统一读取诊断与实验训练配置。"""
    if cfg.training.vqvae_experiment.action == "train":
        train_experiment(cfg)
    else:
        from src.training.vqvae_diagnostics import diagnose

        diagnose(cfg)


if __name__ == "__main__":
    main()
