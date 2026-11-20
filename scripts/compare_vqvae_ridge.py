"""训练集 PCA 限定维数后，用固定岭回归强度控制容量和迭代优化混杂。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.investigate_vqvae import save
from scripts.summarize_vqvae_predictability import paired_interval
from src.training.vqvae_predictability import (
    mismatched_rows,
    physical_metrics,
    ridge_weights,
    temporal_context,
    training_normalization,
)


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """不看验证拟合 PCA/归一化/系数，不选择最优强度，保存所有对照。"""
    exp = cfg.training.vqvae_predictability
    root = Path(str(exp.root))
    output_name = str(exp.ridge_control.get("output_name", "ridge"))
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(str(cfg.training.device))
    results: list[dict[str, Any]] = []
    for group in exp.groups:
        cache = torch.load(root / str(group) / "features.pt", weights_only=True)
        train, val = cache["train"], cache["val"]
        previous = json.loads((root / str(group) / "results.json").read_text())
        if (
            not previous.get("complete")
            or previous["fingerprint"] != cache["fingerprint"]
        ):
            raise ValueError("正式对照未完成或缓存不一致")
        target_mean, target_std = training_normalization(
            train["blendshape"], float(exp.target_std_floor)
        )
        labels = ((train["blendshape"] - target_mean) / target_std).to(device)
        baseline = previous["baseline"]["val"]["training_mean"]
        bases: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for feature in ("audio", "raw_audio"):
            mean, std = training_normalization(train[feature], float(exp.epsilon))
            normalized = ((train[feature] - mean) / std).to(device)
            if int(exp.ridge_control.pca_dim) > 0:
                covariance = normalized.T @ normalized / len(normalized)
                eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
                basis = eigenvectors[:, -int(exp.ridge_control.pca_dim) :].flip(1)
                fraction = float(
                    eigenvalues[-int(exp.ridge_control.pca_dim) :].sum()
                    / eigenvalues.sum()
                )
            else:
                basis = torch.eye(normalized.shape[1], device=device)
                fraction = 1.0
            bases[feature] = (
                (normalized @ basis).cpu(),
                (((val[feature] - mean) / std).to(device) @ basis).cpu(),
            )
            torch.save(
                {
                    "mean": mean,
                    "std": std,
                    "basis": basis.cpu(),
                    "explained_variance_fraction": fraction,
                },
                root / str(group) / f"{output_name}_pca_{feature}.pt",
            )
        for input_name in exp.inputs:
            spec = exp.input_specs[input_name]
            train_x = temporal_context(
                bases[str(spec.feature)][0], train["lengths"], int(spec.radius)
            )
            val_x = temporal_context(
                bases[str(spec.feature)][1], val["lengths"], int(spec.radius)
            )
            x_mean, x_std = training_normalization(train_x, float(exp.epsilon))
            train_x, val_x = (
                ((train_x - x_mean) / x_std).to(device),
                ((val_x - x_mean) / x_std).to(device),
            )
            wrong = mismatched_rows(val["clip_ids"], val["lengths"]).to(device)
            for strength in exp.ridge_control.strengths:
                weights = ridge_weights(train_x, labels, float(strength))
                prediction = (val_x @ weights).cpu() * target_std + target_mean
                wrong_prediction = (
                    val_x[wrong] @ weights
                ).cpu() * target_std + target_mean
                training_prediction = (
                    train_x @ weights
                ).cpu() * target_std + target_mean
                metrics = physical_metrics(
                    prediction, val["blendshape"], val["clip_ids"], val["lengths"]
                )
                mismatch = physical_metrics(
                    wrong_prediction, val["blendshape"], val["clip_ids"], val["lengths"]
                )
                intervals = {}
                for key in ("mouth_mae", "mouth_mse", "mouth_centered_mse_10hz"):
                    differences = np.asarray(
                        [
                            a[key] - b[key]
                            for a, b in zip(
                                metrics["clips"], baseline["clips"], strict=True
                            )
                        ]
                    )
                    intervals[key] = paired_interval(
                        differences,
                        baseline["clips"],
                        int(exp.bootstrap_repetitions),
                        float(exp.bootstrap_confidence),
                        int(cfg.seed),
                    )
                record = {
                    "group": str(group),
                    "input": str(input_name),
                    "strength": float(strength),
                    "input_dim": train_x.shape[1],
                    "val": metrics,
                    "val_mismatched": mismatch,
                    "train": physical_metrics(
                        training_prediction,
                        train["blendshape"],
                        train["clip_ids"],
                        train["lengths"],
                    )["aggregate"],
                    "paired_intervals": intervals,
                }
                results.append(record)
                torch.save(
                    {
                        "weights": weights.cpu(),
                        "x_mean": x_mean,
                        "x_std": x_std,
                        "target_mean": target_mean,
                        "target_std": target_std,
                        "val_prediction": prediction,
                    },
                    root / str(group) / f"{output_name}_{input_name}_{strength}.pt",
                )
                save(
                    root / f"{output_name}_results.json",
                    {"complete": False, "runs": results},
                )
                print(
                    group,
                    input_name,
                    strength,
                    metrics["aggregate"]["mouth_mae"],
                    flush=True,
                )
            del train_x, val_x
        del labels, bases
        torch.cuda.empty_cache()
    save(
        root / f"{output_name}_results.json",
        {
            "complete": True,
            "runs": results,
            "pca_dim": int(exp.ridge_control.pca_dim),
            "selection": "所有预设强度均保留，不根据验证结果选强度",
        },
    )


if __name__ == "__main__":
    main()
