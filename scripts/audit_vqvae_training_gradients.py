"""只读阶段 2 损失审计：真实权重、实际 Dataset、梯度与补零敏感性。"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.investigate_vqvae import dataset_for, first_samples, save
from src.blendshape import ACTION_CHANNEL_INDICES
from src.data.dataset import multimodal_collate
from src.training.losses import cross_entropy_loss, velocity_consistency_loss
from src.training.train_transformer import build_model
from src.training.vqvae_diagnostics import file_sha256, source_of


def gradient_statistics(ce: torch.Tensor, velocity: torch.Tensor) -> dict[str, float]:
    """比较同一坐标空间中的加权梯度范数、相对强度和方向。"""
    a, b = ce.detach().double().flatten(), velocity.detach().double().flatten()
    a_norm, b_norm = a.norm(), b.norm()
    return {
        "ce_norm": float(a_norm),
        "velocity_norm": float(b_norm),
        "ratio": float(b_norm / a_norm.clamp_min(torch.finfo(a.dtype).tiny)),
        "cosine": float(
            (a @ b) / (a_norm * b_norm).clamp_min(torch.finfo(a.dtype).tiny)
        ),
    }


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """无更新地回放真实前向和两条梯度；不把小损失数值等同于小梯度。"""
    exp = cfg.training.vqvae_predictability
    control = exp.latent_control
    root = Path(str(exp.root))
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(int(cfg.seed))
    device = torch.device(str(cfg.training.device))
    original = OmegaConf.load(
        Path(str(cfg.training.vqvae_controls.reference_root)) / "runner_config.yaml"
    )
    tcfg = original.training.transformer
    weights = {
        "ce": float(tcfg.loss_weights.ce),
        "velocity_consistency": float(tcfg.loss_weights.velocity_consistency),
        "temperature": float(tcfg.softmax_temperature),
    }
    records: list[dict[str, Any]] = []
    log_stats: dict[str, Any] = {}
    for group_value in exp.groups:
        group = str(group_value)
        features = torch.load(
            Path(str(control.feature_root)) / group / "features.pt", weights_only=True
        )
        ids = features["val"]["clip_ids"]
        samples = first_samples(dataset_for(cfg, group, ids))
        selected = []
        for source in dict.fromkeys(source_of(c) for c in ids):
            candidates = sorted(
                [s for s in samples if source_of(s["clip_id"]) == source],
                key=lambda s: (s["valid_codes"], s["clip_id"]),
            )
            indices = (
                np.linspace(
                    0, len(candidates) - 1, int(control.gradient_samples_per_source)
                )
                .round()
                .astype(int)
            )
            selected.extend(candidates[int(i)] for i in indices)
        log_path = (
            Path(str(cfg.training.vqvae_controls.reference_root))
            / group
            / "stage2/train_transformer.log"
        )
        logged = re.findall(
            r"loss=([\d.]+) ce=([\d.]+) vel=([\d.]+)", log_path.read_text()
        )
        ratios = [
            weights["velocity_consistency"] * float(v) / (weights["ce"] * float(c))
            for _, c, v in logged
        ]
        log_stats[group] = {
            "steps": len(logged),
            "median_weighted_velocity_loss_ratio": float(np.median(ratios)),
            "maximum_logged_total_residual": max(
                abs(
                    float(total)
                    - weights["ce"] * float(c)
                    - weights["velocity_consistency"] * float(v)
                )
                for total, c, v in logged
            ),
        }
        for snapshot_value in control.gradient_checkpoints:
            snapshot = str(snapshot_value)
            checkpoint = (
                Path(str(cfg.training.vqvae_controls.weights_root))
                / group
                / "stage2/transformer"
                / f"generator_{snapshot}.pt"
            )
            current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            assert isinstance(current, DictConfig)
            current.training.transformer.vqvae_checkpoint = str(
                Path(str(cfg.training.vqvae_controls.weights_root))
                / group
                / "vqvae_best.pt"
            )
            model = build_model(current)
            model.load_generator_checkpoint(str(checkpoint))
            model = model.to(device).eval()
            # eval 关闭 dropout，仍保留训练参数的梯度，不修改权重或 EMA。
            parameters = [
                (name, p) for name, p in model.named_parameters() if p.requires_grad
            ]
            codebook_before = model.vqvae.quantizer.codebook.clone()
            for sample in selected:
                batch = multimodal_collate([sample])
                audio = batch["audio_features"].to(device)
                logits = model(
                    audio,
                    batch["text"],
                    batch["timestamps"].to(device),
                    batch["codes"].to(device),
                    batch["memory_mask"].to(device),
                )["logits"]
                ce = cross_entropy_loss(
                    logits, batch["codes"].to(device), batch["valid_codes"].to(device)
                )["ce"]
                velocity = velocity_consistency_loss(
                    logits,
                    batch["blendshape"].to(device),
                    batch["valid_frames"].to(device),
                    model.vqvae,
                    weights["temperature"],
                )["velocity_consistency"]
                tensors = [logits, *[p for _, p in parameters]]
                ce_grads = torch.autograd.grad(
                    weights["ce"] * ce, tensors, retain_graph=True, allow_unused=True
                )
                vel_grads = torch.autograd.grad(
                    weights["velocity_consistency"] * velocity,
                    tensors,
                    allow_unused=True,
                )
                assert ce_grads[0] is not None and vel_grads[0] is not None
                gradient_rows = {
                    "logits": gradient_statistics(ce_grads[0], vel_grads[0])
                }
                for prefix in (
                    "code_head",
                    "fusion",
                    "audio_encoder.proj",
                    "text_encoder.proj",
                ):
                    paired = [
                        (a, b)
                        for (name, _), a, b in zip(
                            parameters, ce_grads[1:], vel_grads[1:], strict=True
                        )
                        if name.startswith(prefix) and a is not None and b is not None
                    ]
                    if paired:
                        gradient_rows[prefix] = gradient_statistics(
                            torch.cat([a.flatten() for a, _ in paired]),
                            torch.cat([b.flatten() for _, b in paired]),
                        )
                valid_codes = int(sample["valid_codes"])
                valid_frames = int(sample["valid_frames"])
                with torch.no_grad():
                    hard = model.decode_codes(logits.argmax(-1))
                    truth_tensor = batch["blendshape"].to(device)
                    hard_action = hard[..., ACTION_CHANNEL_INDICES]
                    truth_action = truth_tensor[..., ACTION_CHANNEL_INDICES]
                    diff = (
                        (hard_action[:, 1:] - hard_action[:, :-1])
                        - (truth_action[:, 1:] - truth_action[:, :-1])
                    ).abs()
                    manual = diff[:, : valid_frames - 1].mean()
                    detached = logits.detach()
                    altered = detached.clone()
                    if valid_codes < logits.shape[1]:
                        altered[:, valid_codes:] = torch.randn_like(
                            altered[:, valid_codes:]
                        ) * float(control.padding_logit_scale)
                    altered_ce = cross_entropy_loss(
                        altered,
                        batch["codes"].to(device),
                        batch["valid_codes"].to(device),
                    )["ce"]
                    altered_vel = velocity_consistency_loss(
                        altered,
                        batch["blendshape"].to(device),
                        batch["valid_frames"].to(device),
                        model.vqvae,
                        weights["temperature"],
                    )["velocity_consistency"]
                    cropped_vel = velocity_consistency_loss(
                        detached[:, :valid_codes],
                        batch["blendshape"].to(device)[:, : 3 * valid_codes],
                        torch.tensor([3 * valid_codes], device=device),
                        model.vqvae,
                        weights["temperature"],
                    )["velocity_consistency"]
                    aligned_padded_vel = velocity_consistency_loss(
                        detached,
                        batch["blendshape"].to(device),
                        torch.tensor([3 * valid_codes], device=device),
                        model.vqvae,
                        weights["temperature"],
                    )["velocity_consistency"]
                    probabilities = detached.softmax(-1)
                    entropy = -(
                        probabilities * probabilities.clamp_min(1e-30).log()
                    ).sum(-1)
                padding_grad = vel_grads[0][:, valid_codes:]
                row = {
                    "group": group,
                    "snapshot": snapshot,
                    "clip_id": sample["clip_id"],
                    "source": source_of(sample["clip_id"]),
                    "valid_codes": valid_codes,
                    "valid_frames": valid_frames,
                    "partial_frames": valid_frames - 3 * valid_codes,
                    "ce": float(ce.detach()),
                    "velocity": float(velocity.detach()),
                    "weighted_loss_ratio": float(
                        weights["velocity_consistency"]
                        * velocity.detach()
                        / (weights["ce"] * ce.detach())
                    ),
                    "gradients": gradient_rows,
                    "ste_forward_error": float((manual - velocity.detach()).abs()),
                    "padding_ce_delta": float(altered_ce - ce.detach()),
                    "padding_velocity_delta": float(altered_vel - velocity.detach()),
                    "cropped_velocity": float(cropped_vel),
                    "padding_velocity_gradient_fraction": float(
                        padding_grad.norm() / vel_grads[0].norm().clamp_min(1e-30)
                    ),
                    "mean_code_entropy": float(entropy[:, :valid_codes].mean()),
                    "vqvae_frozen": all(
                        not p.requires_grad for p in model.vqvae.parameters()
                    ),
                    "vqvae_eval": not model.vqvae.training,
                }
                records.append(row)
                row["aligned_padded_velocity"] = float(aligned_padded_vel)
                row["aligned_padding_minus_crop"] = float(
                    aligned_padded_vel - cropped_vel
                )
                save(
                    root / "gradient_audit.json",
                    {
                        "complete": False,
                        "weights": weights,
                        "runs": records,
                        "logs": log_stats,
                    },
                )
                print(
                    group,
                    snapshot,
                    sample["clip_id"],
                    gradient_rows["code_head"]["ratio"],
                    row["padding_velocity_delta"],
                    flush=True,
                )
                del ce_grads, vel_grads, tensors, logits, ce, velocity
            if not torch.equal(codebook_before, model.vqvae.quantizer.codebook):
                raise ValueError("诊断过程中码本发生更新")
            if any(p.grad is not None for p in model.vqvae.parameters()):
                raise ValueError("冻结 VQ-VAE 收到了参数梯度")
            del model
            torch.cuda.empty_cache()
    save(
        root / "gradient_audit.json",
        {
            "complete": True,
            "weights": weights,
            "runs": records,
            "logs": log_stats,
            "codebook_unchanged": True,
            "losses_sha256": file_sha256(Path("src/training/losses.py")),
            "trainer_sha256": file_sha256(Path("src/training/train_transformer.py")),
        },
    )


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    main()
