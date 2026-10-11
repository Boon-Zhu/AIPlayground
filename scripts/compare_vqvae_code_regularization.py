"""固定音频输入容量与收缩，比较连续 Blendshape 与离散码的条件泛化。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_vqvae_predictability import decode_blocks, input_fingerprint
from scripts.investigate_vqvae import save
from scripts.summarize_vqvae_predictability import paired_interval
from src.training.train_transformer import build_model
from src.training.vqvae_predictability import (
    mismatched_rows,
    physical_metrics,
    ridge_weights,
    temporal_context,
    training_normalization,
)


def categorical_basis(
    codes: torch.Tensor, classes: int, dimensions: int
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """仅用训练类别频率拟合中心化 one-hot PCA，不使用验证类别。"""
    if not 0 < dimensions < classes:
        raise ValueError("类别目标压缩维数须小于类别数")
    prior = torch.bincount(codes, minlength=classes).to(torch.float32) / len(codes)
    covariance = torch.diag(prior) - prior[:, None] * prior[None, :]
    values, vectors = torch.linalg.eigh(covariance)
    basis = vectors[:, -dimensions:].flip(1)
    return prior, basis, float(values[-dimensions:].sum() / values.sum())


def fit_ce(
    x: torch.Tensor,
    codes: torch.Tensor,
    prior: torch.Tensor,
    strength: float,
    settings: DictConfig,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """固定训练先验截距；全批凸 softmax 目标，报告最终梯度与优化预算。"""
    classes = len(prior)
    dtype = getattr(torch, str(settings.get("ce_dtype", "float32")))
    x, prior = x.to(dtype), prior.to(dtype)
    bias = prior.clamp_min(float(settings.prior_floor)).log()
    weights = torch.zeros(
        x.shape[1], classes, device=x.device, dtype=dtype, requires_grad=True
    )
    optimizer = torch.optim.LBFGS(
        [weights],
        max_iter=int(settings.ce_max_iter),
        history_size=int(settings.ce_history_size),
        tolerance_grad=float(settings.ce_tolerance_grad),
        tolerance_change=float(settings.ce_tolerance_change),
        line_search_fn="strong_wolfe",
    )
    trace: list[float] = []

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(x @ weights + bias, codes)
        loss = loss + strength * weights.square().sum() / classes
        loss.backward()
        trace.append(float(loss.detach()))
        return loss

    optimizer.step(closure)
    closure()
    assert weights.grad is not None
    gradient = float(weights.grad.abs().max())
    state = optimizer.state[weights]
    return weights.detach(), {
        "objective": "mean(CE) + alpha * sum(W^2) / K; fixed log training prior",
        "trace": trace,
        "iterations": int(state["n_iter"]),
        "gradient_max": gradient,
        "gradient_converged": gradient <= float(settings.ce_tolerance_grad),
    }


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """保留所有固定输入/目标/正则组合，不依据验证选择；恢复只复用匹配配置。"""
    exp = cfg.training.vqvae_predictability
    settings = exp.code_control
    reference = Path(str(settings.reference_root))
    root = Path(str(exp.root))
    root.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.to_container(cfg, resolve=True)
    # 旧 float32 首轮没有显式 dtype 键；该默认值不改变其计算。
    config_path = root / "config.json"
    if config_path.exists():
        stored = json.loads(config_path.read_text())
        stored["training"]["vqvae_predictability"]["code_control"].setdefault(
            "ce_dtype", "float32"
        )
        if stored != config:
            raise ValueError("产物目录已有不同配置")
    save(config_path, config)
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(str(cfg.training.device))
    results_path = root / "results.json"
    records = (
        json.loads(results_path.read_text())["runs"] if results_path.exists() else []
    )
    baselines: dict[str, Any] = {}
    for group_value in exp.groups:
        group = str(group_value)
        cache = torch.load(reference / group / "features.pt", weights_only=True)
        train, val = cache["train"], cache["val"]
        fingerprint = input_fingerprint(cfg, group, train["clip_ids"], val["clip_ids"])
        if fingerprint != cache["fingerprint"]:
            raise ValueError("输入文件或权重指纹不匹配前轮缓存")
        previous = json.loads((reference / group / "results.json").read_text())
        if not previous["complete"] or previous["fingerprint"] != fingerprint:
            raise ValueError("前轮缓存配对未完成")
        if any(r["fingerprint"] != fingerprint for r in records if r["group"] == group):
            raise ValueError("不能恢复不同指纹的结果")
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
        classes = model.vqvae.quantizer.K
        codes = train["codes"].to(device)
        prior, code_basis, fraction = categorical_basis(
            codes, classes, int(settings.output_dim)
        )
        one_hot = F.one_hot(codes, classes).float() - prior
        baseline = previous["baseline"]["val"]["training_mean"]
        with torch.no_grad():
            prior_prediction = decode_blocks(
                model, prior.argmax().expand(len(val["codes"])), val["lengths"]
            ).cpu()
        baselines[group] = {
            "training_mean": baseline,
            "prior_code": physical_metrics(
                prior_prediction, val["blendshape"], val["clip_ids"], val["lengths"]
            ),
            "oracle_codes": physical_metrics(
                val["reconstructed"], val["blendshape"], val["clip_ids"], val["lengths"]
            ),
            "prior_accuracy": float(
                (val["codes"] == int(prior.argmax())).float().mean()
            ),
            "prior_ce": float(
                F.cross_entropy(
                    prior.clamp_min(float(settings.prior_floor))
                    .log()[None]
                    .expand(len(val["codes"]), -1)
                    .cpu(),
                    val["codes"],
                )
            ),
            "code_pca_fraction": fraction,
            "train_clips": len(train["clip_ids"]),
            "val_clips": len(val["clip_ids"]),
            "train_rows": len(codes),
            "val_rows": len(val["codes"]),
        }
        group_root = root / group
        group_root.mkdir(exist_ok=True)
        torch.save(
            {
                "prior": prior.cpu(),
                "basis": code_basis.cpu(),
                "fingerprint": fingerprint,
            },
            group_root / "code_target_basis.pt",
        )
        for name_value in exp.inputs:
            name = str(name_value)
            spec = exp.input_specs[name]
            # 复用前轮训练集 PCA，避免重新拟合不同的输入基底。
            pca_path = reference / group / f"ridge_pca_{spec.feature}.pt"
            pca = torch.load(pca_path, weights_only=True)
            basis = pca["basis"]
            if basis.shape[1] != int(exp.ridge_control.pca_dim):
                raise ValueError("输入 PCA 维数不一致")
            xs = [
                temporal_context(
                    ((data[str(spec.feature)] - pca["mean"]) / pca["std"]) @ basis,
                    data["lengths"],
                    int(spec.radius),
                )
                for data in (train, val)
            ]
            mean, std = training_normalization(xs[0], float(exp.epsilon))
            train_x, val_x = [((x - mean) / std).to(device) for x in xs]
            wrong = mismatched_rows(val["clip_ids"], val["lengths"]).to(device)
            for strength_value in exp.ridge_control.strengths:
                strength = float(strength_value)
                for target_value in exp.code_control.targets:
                    target = str(target_value)
                    if any(
                        r["group"] == group
                        and r["input"] == name
                        and r["strength"] == strength
                        and r["target"] == target
                        for r in records
                    ):
                        continue
                    optimization: dict[str, Any] = {"solver": "analytic ridge"}
                    target_mean = target_std = None
                    if target in ("blendshape", "reconstructed"):
                        target_mean, target_std = training_normalization(
                            train[target], float(exp.target_std_floor)
                        )
                        labels = ((train[target] - target_mean) / target_std).to(device)
                        weights = ridge_weights(train_x, labels, strength)
                    elif target == "codes_ce":
                        weights, optimization = fit_ce(
                            train_x, codes, prior, strength, settings
                        )
                    else:
                        labels = (
                            one_hot @ code_basis
                            if target == "codes_matched"
                            else one_hot
                        )
                        weights = ridge_weights(train_x, labels, strength)

                    def score(x: torch.Tensor, data: dict[str, Any]) -> dict[str, Any]:
                        prediction = x.to(weights.dtype) @ weights
                        classification: dict[str, Any] = {}
                        if target.startswith("codes"):
                            if target == "codes_matched":
                                prediction = prediction @ code_basis.T
                            prediction = prediction + (
                                prior.clamp_min(float(settings.prior_floor)).log()
                                if target == "codes_ce"
                                else prior
                            )
                            selected = prediction.argmax(-1)
                            classification["accuracy"] = float(
                                (selected.cpu() == data["codes"]).float().mean()
                            )
                            if target == "codes_ce":
                                classification["ce"] = float(
                                    F.cross_entropy(
                                        prediction, data["codes"].to(device)
                                    )
                                )
                            with torch.no_grad():
                                physical = decode_blocks(
                                    model, selected, data["lengths"]
                                ).cpu()
                            classification["unique_codes"] = int(
                                selected.unique().numel()
                            )
                            offsets = np.cumsum([0, *data["lengths"]]).tolist()
                            classification["switch_rate"] = float(
                                np.mean(
                                    [
                                        float(
                                            (selected[a + 1 : b] != selected[a : b - 1])
                                            .float()
                                            .mean()
                                        )
                                        if b - a > 1
                                        else 0.0
                                        for a, b in zip(
                                            offsets[:-1], offsets[1:], strict=True
                                        )
                                    ]
                                )
                            )
                        else:
                            assert target_mean is not None and target_std is not None
                            physical = prediction.cpu() * target_std + target_mean
                        metrics = physical_metrics(
                            physical,
                            data["blendshape"],
                            data["clip_ids"],
                            data["lengths"],
                        )
                        metrics["classification"] = classification
                        return metrics

                    metrics = score(val_x, val)
                    train_metrics = score(train_x, train)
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
                        "group": group,
                        "input": name,
                        "strength": strength,
                        "target": target,
                        "fingerprint": fingerprint,
                        "input_dim": train_x.shape[1],
                        "coefficients": weights.numel(),
                        "val": metrics,
                        "val_mismatched": score(val_x[wrong], val),
                        "train": train_metrics["aggregate"],
                        "train_classification": train_metrics["classification"],
                        "paired_intervals": intervals,
                        "optimization": optimization,
                    }
                    records.append(record)
                    torch.save(
                        {
                            "weights": weights.cpu(),
                            "input_mean": mean,
                            "input_std": std,
                            "target_mean": target_mean,
                            "target_std": target_std,
                            "fingerprint": fingerprint,
                        },
                        group_root / f"{name}_{strength}_{target}.pt",
                    )
                    save(
                        results_path,
                        {"complete": False, "runs": records, "baselines": baselines},
                    )
                    print(
                        group,
                        name,
                        strength,
                        target,
                        metrics["aggregate"]["mouth_mae"],
                        optimization.get("gradient_max"),
                        flush=True,
                    )
            del train_x, val_x
        del codes, one_hot
        torch.cuda.empty_cache()
    expected = (
        len(exp.groups)
        * len(exp.inputs)
        * len(exp.ridge_control.strengths)
        * len(settings.targets)
    )
    if len(records) != expected:
        raise ValueError("预设对照数量不一致")
    save(results_path, {"complete": True, "runs": records, "baselines": baselines})
    rows = []
    comparison_records = records
    if settings.get("continuous_reference_root") is not None:
        comparison_records = json.loads(
            (Path(str(settings.continuous_reference_root)) / "results.json").read_text()
        )["runs"]
    for r in records:
        baseline = baselines[r["group"]]["training_mean"]["aggregate"]
        row = {
            key: r[key]
            for key in ("group", "input", "strength", "target", "coefficients")
        }
        row.update(r["val"]["aggregate"])
        row["dynamic_gain"] = (
            1 - row["mouth_centered_mse_10hz"] / baseline["mouth_centered_mse_10hz"]
        )
        continuous = next(
            c
            for c in comparison_records
            if all(c[k] == r[k] for k in ("group", "input", "strength"))
            and c["target"] == "blendshape"
        )
        if (
            continuous["fingerprint"] != r["fingerprint"]
            or continuous["input_dim"] != r["input_dim"]
        ):
            raise ValueError("连续目标参照不匹配")
        differences = np.asarray(
            [
                a["mouth_centered_mse_10hz"] - b["mouth_centered_mse_10hz"]
                for a, b in zip(
                    r["val"]["clips"], continuous["val"]["clips"], strict=True
                )
            ]
        )
        row["paired_continuous"] = paired_interval(
            differences,
            r["val"]["clips"],
            int(exp.bootstrap_repetitions),
            float(exp.bootstrap_confidence),
            int(cfg.seed),
        )
        if (
            r["target"] == "codes_matched"
            and r["coefficients"] != continuous["coefficients"]
        ):
            raise ValueError("严格容量匹配失败")
        rows.append(row)
    save(
        root / "summary.json",
        {"complete": True, "runs": len(records), "rows": rows, "baselines": baselines},
    )
    table = [
        "| 组 | 输入 | 正则 | 目标 | 系数数 | 口部 MAE | 10 Hz 动态改善 |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        table.append(
            f"| {r['group']} | {r['input']} | {r['strength']} | {r['target']} | {r['coefficients']} | {r['mouth_mae']:.6f} | {r['dynamic_gain']:.2%} |"
        )
    (root / "report.md").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    main()
