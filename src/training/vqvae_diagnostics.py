"""10 Hz 离散表示诊断：固定验证样本、扰动、距离精度与编码上下文。"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig

from src.blendshape import ACTION_CHANNEL_INDICES
from src.inference.visualize import BLENDSHAPE_NAMES, KEY_CHANNELS, plot_comparison
from src.models.vq_vae import VQVAE
from src.training.metrics import compute_blendshape_metrics
from src.training.vqvae_experiment import (
    MOUTH_CHANNEL_NAMES,
    MOUTH_CHANNELS,
    calibrate_threshold,
    load_experiment_splits,
)

logger = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    """记录配置、划分与权重的完整指纹。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_of(clip_id: str) -> str:
    """沿用片段前缀判定三种来源。"""
    if clip_id.startswith("cs2_video_"):
        return "cs2_video"
    if clip_id.startswith("cncvs_"):
        return "cncvs"
    if clip_id.startswith("etk_"):
        return "etk"
    raise ValueError(f"未知来源: {clip_id}")


def select_validation_clips(cfg: DictConfig, ids: list[str]) -> list[str]:
    """按来源、时长分层；只在传入的验证划分内抽样。"""
    exp = cfg.training.vqvae_experiment
    rng = random.Random(int(cfg.seed))
    root = Path(str(cfg.training.data_dir))
    bounds = np.asarray(exp.strata_seconds, dtype=np.float64)
    buckets: dict[str, list[list[str]]] = {
        s: [[] for _ in range(len(bounds) + 1)] for s in ("cncvs", "cs2_video", "etk")
    }
    for clip_id in sorted(ids):
        frames = np.load(
            root / clip_id / f"{clip_id}_blendshape.npy", mmap_mode="r"
        ).shape[0]
        bucket = int(
            np.searchsorted(bounds, frames / float(cfg.data.fps), side="right")
        )
        buckets[source_of(clip_id)][bucket].append(clip_id)
    selected: list[str] = []
    for source, strata in buckets.items():
        for bucket in strata:
            rng.shuffle(bucket)
        count = min(int(exp.per_source), sum(map(len, strata)))
        chosen: list[str] = []
        while len(chosen) < count:
            for bucket in strata:
                if bucket and len(chosen) < count:
                    chosen.append(bucket.pop())
        if len(chosen) != int(exp.per_source):
            raise ValueError(f"{source} 验证样本不足")
        selected.extend(chosen)
    return selected


def reconstruction_metrics(
    target: np.ndarray,
    pred: np.ndarray,
    *,
    minimum_activity_span: float,
    dynamic_quantile: float,
) -> dict[str, float]:
    """报告总体、口部与动态区間；零动态时不伪造振幅指标。"""
    valid = torch.tensor([len(target)])
    metrics = compute_blendshape_metrics(
        torch.from_numpy(pred)[None], torch.from_numpy(target)[None], valid
    )
    mouth = compute_blendshape_metrics(
        torch.from_numpy(pred[:, MOUTH_CHANNELS])[None],
        torch.from_numpy(target[:, MOUTH_CHANNELS])[None],
        valid,
        channel_names=MOUTH_CHANNEL_NAMES,
    )
    metrics.update({f"mouth_{k}": v for k, v in mouth.items()})
    key_indices = [BLENDSHAPE_NAMES.index(k) for k in KEY_CHANNELS]
    ratios: list[float] = []
    for index in key_indices:
        span = float(np.ptp(target[:, index]))
        if span > minimum_activity_span:
            ratios.append(abs(float(np.ptp(pred[:, index])) / span - 1))
    metrics["amplitude_relative_error"] = float(np.mean(ratios)) if ratios else 0.0
    metrics["active_key_channels"] = float(len(ratios))
    changes = np.abs(np.diff(target[:, MOUTH_CHANNELS], axis=0)).mean(-1)
    if len(changes):
        dynamic = changes >= np.quantile(changes, dynamic_quantile)
        velocity_error = np.abs(
            np.diff(pred[:, MOUTH_CHANNELS], axis=0)
            - np.diff(target[:, MOUTH_CHANNELS], axis=0)
        ).mean(-1)
        metrics["dynamic_mouth_velocity_mae"] = float(velocity_error[dynamic].mean())
    return metrics


def diagnose(cfg: DictConfig) -> dict[str, Any]:
    """同一权重重复诊断不会更新 EMA；所有组复用固定抽样清单。"""
    exp = cfg.training.vqvae_experiment
    root = Path(str(exp.root))
    root.mkdir(parents=True, exist_ok=True)
    splits_path = Path(str(exp.splits_file))
    splits = load_experiment_splits(splits_path)
    sample_path = root / "diagnostic_sample.json"
    if sample_path.exists():
        sample = json.loads(sample_path.read_text())
        if sample["splits_sha256"] != file_sha256(splits_path):
            raise ValueError("划分指纹已改变，禁止复用旧抽样清单")
        selected = sample["clip_ids"]
    else:
        selected = select_validation_clips(cfg, splits["val"])
        sample_path.write_text(
            json.dumps(
                {
                    "seed": int(cfg.seed),
                    "split": "val",
                    "clip_ids": selected,
                    "splits_sha256": file_sha256(splits_path),
                },
                indent=2,
            )
        )
    if not set(selected).issubset(splits["val"]):
        raise ValueError("诊断清单含验证划分以外的样本")
    checkpoint = Path(str(exp.historical_checkpoint))
    model = VQVAE(cfg.model)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    device = torch.device(str(cfg.training.device))
    model = model.to(device).eval()
    torch.set_num_threads(int(exp.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    generator = torch.Generator(device=device).manual_seed(int(cfg.seed))
    threshold_path = root / "calibration.json"
    if not threshold_path.exists():
        threshold_path.write_text(
            json.dumps(
                {
                    "threshold": calibrate_threshold(cfg, splits["train"]),
                    "seed": int(cfg.seed),
                    "splits_sha256": file_sha256(splits_path),
                    "stable_quantile": float(exp.stable_quantile),
                },
                indent=2,
            )
        )
    threshold = float(json.loads(threshold_path.read_text())["threshold"])
    histogram = np.zeros(int(cfg.model.codebook_size), dtype=np.int64)
    rows: list[dict[str, Any]] = []
    figure_dir = root / str(exp.group) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for number, clip_id in enumerate(selected):
            target = np.load(
                Path(str(cfg.training.data_dir)) / clip_id / f"{clip_id}_blendshape.npy"
            )
            target = target[: len(target) // 3 * 3].astype(np.float32)
            x = torch.from_numpy(target).unsqueeze(0).to(device)
            out = model(x)
            codes = out["code_indices"][0]
            z = out["latent"][0]
            pred = out["reconstructed"][0].cpu().numpy()
            row: dict[str, Any] = {
                "clip_id": clip_id,
                "source": source_of(clip_id),
                "frames": len(target),
                **reconstruction_metrics(
                    target,
                    pred,
                    minimum_activity_span=float(exp.minimum_activity_span),
                    dynamic_quantile=float(exp.dynamic_quantile),
                ),
                "switch_rate": float((codes[1:] != codes[:-1]).float().mean())
                if len(codes) > 1
                else 0,
                "latent_rms": float(z.square().mean().sqrt()),
            }
            histogram += np.bincount(codes.cpu().numpy(), minlength=len(histogram))
            # 直接差分距离作为数值对照，不把它改成实验中的量化算法。
            direct = torch.cdist(
                z, model.quantizer.codebook, compute_mode="donot_use_mm_for_euclid_dist"
            ).square()
            nearest = direct.topk(2, largest=False, dim=-1)
            row["distance_assignment_disagreement"] = float(
                (nearest.indices[:, 0] != codes).float().mean()
            )
            row["relative_margin_median"] = float(
                (
                    (nearest.values[:, 1] - nearest.values[:, 0])
                    / nearest.values.sum(-1).clamp(min=float(exp.epsilon))
                ).median()
            )
            means = x.reshape(1, -1, 3, x.shape[-1]).mean(2)
            activity = (means[:, 1:] - means[:, :-1]).abs().mean(-1)[0]
            stable = activity <= threshold
            row["stable_switch_rate"] = (
                float((codes[1:] != codes[:-1])[stable].float().mean())
                if bool(stable.any())
                else None
            )
            vectors = model.quantizer.codebook[codes]
            row["adjacent_codebook_distance"] = (
                float((vectors[1:] - vectors[:-1]).norm(dim=-1).mean())
                if len(codes) > 1
                else 0
            )
            for sigma in exp.noise_scan:
                noisy = (
                    x
                    + torch.randn(x.shape, device=device, generator=generator)
                    * float(sigma)
                ).clamp(0, 1)
                perturbed = model(noisy)
                prefix = f"noise_{sigma}"
                row[f"{prefix}_switch_rate"] = float(
                    (perturbed["code_indices"][0] != codes).float().mean()
                )
                noisy_pred = perturbed["reconstructed"][0].cpu().numpy()
                row[f"{prefix}_reconstruction_change"] = float(
                    np.abs(
                        noisy_pred[:, ACTION_CHANNEL_INDICES]
                        - pred[:, ACTION_CHANNEL_INDICES]
                    ).mean()
                )
                row[f"{prefix}_input_change"] = float((noisy - x).abs().mean())
                row[f"{prefix}_mae"] = float(
                    np.abs(
                        noisy_pred[:, ACTION_CHANNEL_INDICES]
                        - target[:, ACTION_CHANNEL_INDICES]
                    ).mean()
                )
            seq_len, edge = int(cfg.data.seq_len), int(exp.edge_codes)
            if len(target) >= seq_len and seq_len // 3 > 2 * edge:
                start = ((len(target) - seq_len) // 2) // 3 * 3
                window_out = model(x[:, start : start + seq_len])
                window_codes = window_out["code_indices"][0, edge:-edge]
                full_codes = codes[start // 3 + edge : start // 3 + seq_len // 3 - edge]
                row["context_switch_rate"] = float(
                    (window_codes != full_codes).float().mean()
                )
                window_z = window_out["latent"][0, edge:-edge]
                full_z = z[start // 3 + edge : start // 3 + seq_len // 3 - edge]
                row["context_latent_max_error"] = float((window_z - full_z).abs().max())
            if number % int(exp.per_source) < int(exp.videos_per_source):
                plot_comparison(
                    target,
                    pred,
                    figure_dir / f"{clip_id}.png",
                    title=f"{exp.group}: {clip_id}",
                )
            rows.append(row)
            if number % 25 == 0:
                logger.warning("诊断 %s: %d/%d", exp.group, number + 1, len(selected))
    keys = {
        k for row in rows for k, value in row.items() if isinstance(value, (float, int))
    }
    aggregate = {
        key: float(
            np.mean(
                [row[key] for row in rows if isinstance(row.get(key), (float, int))]
            )
        )
        for key in sorted(keys)
    }
    probability = histogram / histogram.sum()
    positive = probability[probability > 0]
    aggregate.update(
        {
            "used_codes": int(np.count_nonzero(histogram)),
            "effective_codes": float(np.exp(-(positive * np.log(positive)).sum())),
            "top_code_fraction": float(probability.max()),
            "codebook_rms": float(model.quantizer.codebook.square().mean().sqrt()),
        }
    )
    result: dict[str, Any] = {
        "group": str(exp.group),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "splits_sha256": file_sha256(splits_path),
        "seed": int(cfg.seed),
        "device": str(device),
        "dtype": "float32",
        "matmul_tf32": False,
        "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
        "stable_threshold": threshold,
        "clips": rows,
        "aggregate": aggregate,
        "histogram": histogram.tolist(),
    }
    destination = root / str(exp.group) / "diagnostics.json"
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    )
    lines = [
        f"# VQ-VAE 10 Hz 诊断：{exp.group}",
        "",
        f"验证样本：{len(rows)}；设备：{device}；精度：float32；TF32：关闭。",
        "",
        "| 指标 | 跨片段均值 |",
        "|---|---:|",
    ]
    lines.extend(f"| {key} | {value:.6g} |" for key, value in aggregate.items())
    (destination.parent / "diagnostics.md").write_text("\n".join(lines) + "\n")
    logger.warning("诊断完成 %s: %s", exp.group, aggregate)
    return result
