"""量化前潜变量、真值码本向量的配对回归与直接/最近码解码。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_vqvae_predictability import decode_blocks, input_fingerprint
from scripts.investigate_vqvae import save
from scripts.summarize_vqvae_predictability import paired_interval
from src.models.vq_vae import VQVAE
from src.training.train_transformer import build_model
from src.training.vqvae_predictability import (
    mismatched_rows,
    nearest_codes,
    physical_metrics,
    ridge_weights,
    temporal_context,
    training_normalization,
)


def decode_vectors(
    vqvae: VQVAE, vectors: torch.Tensor, lengths: list[int]
) -> torch.Tensor:
    """连续向量直接经过冻结 Decoder，每片段有效长度独立，禁止补零扩展。"""
    if sum(lengths) != len(vectors) or any(n < 1 for n in lengths):
        raise ValueError("向量与片段边界不一致")
    offsets = np.cumsum([0, *lengths]).tolist()
    output = torch.empty(len(vectors), 3 * 52, device=vectors.device)
    for n in sorted(set(lengths)):
        indices = [i for i, length in enumerate(lengths) if length == n]
        batch = torch.stack([vectors[offsets[i] : offsets[i + 1]] for i in indices])
        decoded = vqvae.decoder(batch).reshape(len(indices), n, -1)
        for j, i in enumerate(indices):
            output[offsets[i] : offsets[i + 1]] = decoded[j]
    return output


def collect_latents(
    cfg: DictConfig, vqvae: VQVAE, group: str, data: dict[str, Any]
) -> dict[str, Any]:
    """按正式离线提取契约整片段截尾编码，再取首窗口有效目标，保留数值差异。"""
    device = next(vqvae.parameters()).device
    vectors = []
    recomputed = []
    root = Path(str(cfg.training.vqvae_controls.codes_root)) / group
    with torch.no_grad():
        for clip_id, n in zip(data["clip_ids"], data["lengths"], strict=True):
            frames = np.load(root / clip_id / f"{clip_id}_blendshape.npy")
            valid = len(frames) - len(frames) % 3
            x = torch.from_numpy(frames[:valid]).float()[None].to(device)
            z = vqvae.encoder(x)[0, :n]
            vectors.append(z.cpu())
            recomputed.append(vqvae.quantizer(z[None])["code_indices"][0].cpu())
    latent = torch.cat(vectors)
    recomputed_codes = torch.cat(recomputed)
    return {
        "latent": latent,
        "codebook_vectors": vqvae.quantizer.decode_from_codes(
            data["codes"].to(device)
        ).cpu(),
        "recomputed_code_match": float(
            (recomputed_codes == data["codes"]).float().mean()
        ),
        "recomputed_codes": recomputed_codes,
    }


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """全部预设正则与目标秩均保留；不更改生产模型与缓存。"""
    exp = cfg.training.vqvae_predictability
    control = exp.latent_control
    root = Path(str(exp.root))
    root.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.to_container(cfg, resolve=True)
    path = root / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("已有产物配置不一致")
    save(path, config)
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(str(cfg.training.device))
    reference = Path(str(control.feature_root))
    comparison = json.loads(
        (Path(str(control.comparison_root)) / "results.json").read_text()
    )
    if not comparison["complete"]:
        raise ValueError("前序配对实验未完成")
    runs: list[dict[str, Any]] = []
    baselines: dict[str, Any] = {}
    for group_value in exp.groups:
        group = str(group_value)
        cache = torch.load(reference / group / "features.pt", weights_only=True)
        train, val = cache["train"], cache["val"]
        fingerprint = input_fingerprint(cfg, group, train["clip_ids"], val["clip_ids"])
        if cache["fingerprint"] != fingerprint:
            raise ValueError("前序输入或权重指纹变化")
        current = OmegaConf.create(config)
        assert isinstance(current, DictConfig)
        current.training.transformer.vqvae_checkpoint = str(
            Path(str(cfg.training.vqvae_controls.weights_root))
            / group
            / "vqvae_best.pt"
        )
        model = build_model(current).to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        group_root = root / group
        group_root.mkdir(exist_ok=True)
        target_path = group_root / "latent_targets.pt"
        if target_path.exists():
            targets = torch.load(target_path, weights_only=True)
            if targets["fingerprint"] != fingerprint:
                raise ValueError("潜变量缓存指纹不匹配")
        else:
            targets = {
                "fingerprint": fingerprint,
                "train": collect_latents(cfg, model.vqvae, group, train),
                "val": collect_latents(cfg, model.vqvae, group, val),
            }
            torch.save(targets, target_path)
        baseline = comparison["baselines"][group]["training_mean"]
        baselines[group] = {
            "training_mean": baseline,
            "recomputed_train_match": targets["train"]["recomputed_code_match"],
            "recomputed_val_match": targets["val"]["recomputed_code_match"],
        }
        with torch.no_grad():
            for target_name in control.target_names:
                values = targets["val"][str(target_name)].to(device)
                baselines[group][f"oracle_{target_name}"] = physical_metrics(
                    decode_vectors(model.vqvae, values, val["lengths"]).cpu(),
                    val["blendshape"],
                    val["clip_ids"],
                    val["lengths"],
                )
        bases: dict[tuple[str, int], Any] = {}
        for target_name_value in control.target_names:
            target_name = str(target_name_value)
            mean, std = training_normalization(
                targets["train"][target_name], float(control.normalization_floor)
            )
            standardized = ((targets["train"][target_name] - mean) / std).to(device)
            covariance = standardized.T @ standardized / len(standardized)
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            for rank_value in control.target_ranks:
                rank = int(rank_value)
                basis = (
                    torch.eye(standardized.shape[1], device=device)
                    if rank == standardized.shape[1]
                    else eigenvectors[:, -rank:].flip(1)
                )
                fraction = (
                    1.0
                    if rank == standardized.shape[1]
                    else float(eigenvalues[-rank:].sum() / eigenvalues.sum())
                )
                bases[(target_name, rank)] = (
                    mean,
                    std,
                    basis,
                    standardized @ basis,
                    fraction,
                )
                torch.save(
                    {
                        "mean": mean,
                        "std": std,
                        "basis": basis.cpu(),
                        "fraction": fraction,
                    },
                    group_root / f"target_basis_{target_name}_{rank}.pt",
                )
                with torch.no_grad():
                    z = (
                        ((targets["val"][target_name] - mean) / std).to(device)
                        @ basis
                        @ basis.T
                    )
                    z = z * std.to(device) + mean.to(device)
                    baselines[group][f"oracle_{target_name}_{rank}"] = physical_metrics(
                        decode_vectors(model.vqvae, z, val["lengths"]).cpu(),
                        val["blendshape"],
                        val["clip_ids"],
                        val["lengths"],
                    )
        for input_name_value in exp.inputs:
            input_name = str(input_name_value)
            spec = exp.input_specs[input_name]
            pca = torch.load(
                reference / group / f"ridge_pca_{spec.feature}.pt", weights_only=True
            )
            xs = [
                temporal_context(
                    ((data[str(spec.feature)] - pca["mean"]) / pca["std"])
                    @ pca["basis"],
                    data["lengths"],
                    int(spec.radius),
                )
                for data in (train, val)
            ]
            x_mean, x_std = training_normalization(xs[0], float(exp.epsilon))
            train_x, val_x = [((x - x_mean) / x_std).to(device) for x in xs]
            wrong = mismatched_rows(val["clip_ids"], val["lengths"]).to(device)
            for (target_name, rank), (
                mean,
                std,
                basis,
                labels,
                fraction,
            ) in bases.items():
                for strength_value in exp.ridge_control.strengths:
                    strength = float(strength_value)
                    weights = ridge_weights(train_x, labels, strength)
                    z = (val_x @ weights) @ basis.T * std.to(device) + mean.to(device)
                    wrong_z = (val_x[wrong] @ weights) @ basis.T * std.to(
                        device
                    ) + mean.to(device)
                    train_error = (
                        (
                            (train_x @ weights) @ basis.T
                            - (
                                targets["train"][target_name].to(device)
                                - mean.to(device)
                            )
                            / std.to(device)
                        )
                        .square()
                        .mean()
                    )
                    val_error = (
                        ((z - targets["val"][target_name].to(device)) / std.to(device))
                        .square()
                        .mean()
                    )
                    predictions: dict[str, torch.Tensor] = {}
                    branches: dict[str, Any] = {}
                    for branch in ("direct", "nearest"):
                        with torch.no_grad():
                            if branch == "direct":
                                physical = decode_vectors(
                                    model.vqvae, z, val["lengths"]
                                ).cpu()
                                wrong_physical = decode_vectors(
                                    model.vqvae, wrong_z, val["lengths"]
                                ).cpu()
                                accuracy = None
                            else:
                                selected = nearest_codes(
                                    z, model.vqvae.quantizer.codebook
                                )
                                physical = decode_blocks(
                                    model, selected, val["lengths"]
                                ).cpu()
                                wrong_physical = decode_blocks(
                                    model,
                                    nearest_codes(
                                        wrong_z, model.vqvae.quantizer.codebook
                                    ),
                                    val["lengths"],
                                ).cpu()
                                accuracy = float(
                                    (selected.cpu() == val["codes"]).float().mean()
                                )
                        metrics = physical_metrics(
                            physical, val["blendshape"], val["clip_ids"], val["lengths"]
                        )
                        wrong_metrics = physical_metrics(
                            wrong_physical,
                            val["blendshape"],
                            val["clip_ids"],
                            val["lengths"],
                        )
                        intervals = {}
                        for key in (
                            "mouth_mae",
                            "mouth_mse",
                            "mouth_centered_mse_10hz",
                        ):
                            delta = np.asarray(
                                [
                                    a[key] - b[key]
                                    for a, b in zip(
                                        metrics["clips"], baseline["clips"], strict=True
                                    )
                                ]
                            )
                            intervals[key] = paired_interval(
                                delta,
                                baseline["clips"],
                                int(exp.bootstrap_repetitions),
                                float(exp.bootstrap_confidence),
                                int(cfg.seed),
                            )
                        branches[branch] = {
                            "val": metrics,
                            "val_mismatched": wrong_metrics,
                            "code_accuracy": accuracy,
                            "paired_baseline": intervals,
                        }
                        predictions[branch] = physical
                    delta = np.asarray(
                        [
                            a["mouth_centered_mse_10hz"] - b["mouth_centered_mse_10hz"]
                            for a, b in zip(
                                branches["nearest"]["val"]["clips"],
                                branches["direct"]["val"]["clips"],
                                strict=True,
                            )
                        ]
                    )
                    nearest_difference = paired_interval(
                        delta,
                        baseline["clips"],
                        int(exp.bootstrap_repetitions),
                        float(exp.bootstrap_confidence),
                        int(cfg.seed),
                    )
                    run = {
                        "group": group,
                        "input": input_name,
                        "target": target_name,
                        "rank": rank,
                        "strength": strength,
                        "fingerprint": fingerprint,
                        "coefficients": weights.numel(),
                        "target_fraction": fraction,
                        "train_standardized_mse": float(train_error),
                        "val_standardized_mse": float(val_error),
                        "branches": branches,
                        "nearest_minus_direct": nearest_difference,
                    }
                    runs.append(run)
                    torch.save(
                        {
                            "weights": weights.cpu(),
                            "x_mean": x_mean,
                            "x_std": x_std,
                            "predicted_vectors": z.cpu(),
                            "val_predictions": predictions,
                            "fingerprint": fingerprint,
                        },
                        group_root / f"{input_name}_{target_name}_{rank}_{strength}.pt",
                    )
                    save(
                        root / "results.json",
                        {"complete": False, "runs": runs, "baselines": baselines},
                    )
                    print(
                        group,
                        input_name,
                        target_name,
                        rank,
                        strength,
                        branches["direct"]["val"]["aggregate"][
                            "mouth_centered_mse_10hz"
                        ],
                        flush=True,
                    )
        del bases, model
        torch.cuda.empty_cache()
    expected = (
        len(exp.groups)
        * len(exp.inputs)
        * len(control.target_names)
        * len(control.target_ranks)
        * len(exp.ridge_control.strengths)
    )
    if len(runs) != expected:
        raise ValueError("拟合数量不匹配")
    save(
        root / "results.json", {"complete": True, "runs": runs, "baselines": baselines}
    )


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    main()
