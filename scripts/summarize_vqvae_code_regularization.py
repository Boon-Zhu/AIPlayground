"""验证离散码容量对照、收敛复核与连续参照，并汇总全部预设强度。"""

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
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.investigate_vqvae import save
from scripts.summarize_vqvae_predictability import paired_interval
from src.training.vqvae_predictability import temporal_context


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """检查输入/目标/容量配对，补评分保存权重的训练准确率，不重新拟合。"""
    exp = cfg.training.vqvae_predictability
    root = Path(str(exp.root))
    refinement = Path(str(exp.code_control.refinement_root))
    reference = Path(str(exp.code_control.reference_root))
    original = json.loads((root / "results.json").read_text())
    refined = json.loads((refinement / "results.json").read_text())
    expected = len(exp.groups) * len(exp.inputs) * len(exp.ridge_control.strengths)
    if not original["complete"] or len(original["runs"]) != expected * len(
        exp.code_control.targets
    ):
        raise ValueError("主对照未完整结束")
    if not refined["complete"] or len(refined["runs"]) != expected:
        raise ValueError("高精度交叉熵复核未完整结束")
    settings = json.loads((refinement / "config.json").read_text())["training"][
        "vqvae_predictability"
    ]["code_control"]
    if settings["ce_dtype"] != "float64" or any(
        not r["optimization"]["gradient_converged"] for r in refined["runs"]
    ):
        raise ValueError("高精度交叉熵对照尚未达到梯度阈值")
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    device = torch.device(str(cfg.training.device))
    rows: list[dict[str, Any]] = []
    for group_value in exp.groups:
        group = str(group_value)
        cache = torch.load(reference / group / "features.pt", weights_only=True)
        train = cache["train"]
        target_basis = torch.load(
            root / group / "code_target_basis.pt", weights_only=True
        )
        old_ridge = json.loads((reference / "ridge_results.json").read_text())
        for input_value in exp.inputs:
            input_name = str(input_value)
            spec = exp.input_specs[input_name]
            pca = torch.load(
                reference / group / f"ridge_pca_{spec.feature}.pt", weights_only=True
            )
            train_x = temporal_context(
                ((train[str(spec.feature)] - pca["mean"]) / pca["std"]) @ pca["basis"],
                train["lengths"],
                int(spec.radius),
            )
            for strength_value in exp.ridge_control.strengths:
                strength = float(strength_value)
                paired = [
                    r
                    for r in original["runs"]
                    if r["group"] == group
                    and r["input"] == input_name
                    and r["strength"] == strength
                ]
                continuous = next(r for r in paired if r["target"] == "blendshape")
                old = next(
                    r
                    for r in old_ridge["runs"]
                    if r["group"] == group
                    and r["input"] == input_name
                    and r["strength"] == strength
                )
                if any(
                    abs(continuous["val"]["aggregate"][k] - old["val"]["aggregate"][k])
                    > float(cfg.training.vqvae_controls.atol)
                    for k in old["val"]["aggregate"]
                ):
                    raise ValueError("连续参照未复现前轮岭回归")
                replacement = next(
                    r
                    for r in refined["runs"]
                    if r["group"] == group
                    and r["input"] == input_name
                    and r["strength"] == strength
                )
                paired = [r for r in paired if r["target"] != "codes_ce"] + [
                    replacement
                ]
                for run in paired:
                    if run["fingerprint"] != cache["fingerprint"]:
                        raise ValueError("结果指纹不匹配缓存")
                    if (
                        run["target"] == "codes_matched"
                        and run["coefficients"] != continuous["coefficients"]
                    ):
                        raise ValueError("回归系数数量不匹配")
                    row = {
                        key: run[key]
                        for key in (
                            "group",
                            "input",
                            "strength",
                            "target",
                            "coefficients",
                        )
                    }
                    row.update(run["val"]["aggregate"])
                    baseline = original["baselines"][group]["training_mean"][
                        "aggregate"
                    ]
                    row["dynamic_gain"] = (
                        1
                        - row["mouth_centered_mse_10hz"]
                        / baseline["mouth_centered_mse_10hz"]
                    )
                    row["classification"] = run["val"]["classification"]
                    row["paired_mean_baseline"] = run["paired_intervals"]
                    differences = np.asarray(
                        [
                            a["mouth_centered_mse_10hz"] - b["mouth_centered_mse_10hz"]
                            for a, b in zip(
                                run["val"]["clips"],
                                continuous["val"]["clips"],
                                strict=True,
                            )
                        ]
                    )
                    row["paired_continuous"] = paired_interval(
                        differences,
                        continuous["val"]["clips"],
                        int(exp.bootstrap_repetitions),
                        float(exp.bootstrap_confidence),
                        int(cfg.seed),
                    )
                    row["wrong_dynamic_delta"] = (
                        run["val_mismatched"]["aggregate"]["mouth_centered_mse_10hz"]
                        - row["mouth_centered_mse_10hz"]
                    )
                    if run["target"].startswith("codes"):
                        directory = refinement if run["target"] == "codes_ce" else root
                        saved = torch.load(
                            directory
                            / group
                            / f"{input_name}_{strength}_{run['target']}.pt",
                            weights_only=True,
                        )
                        weights = saved["weights"].to(device)
                        x = ((train_x - saved["input_mean"]) / saved["input_std"]).to(
                            device=device, dtype=weights.dtype
                        )
                        scores = x @ weights
                        prior = target_basis["prior"].to(
                            device=device, dtype=weights.dtype
                        )
                        if run["target"] == "codes_matched":
                            scores = scores @ target_basis["basis"].to(device).T
                        scores += (
                            prior.clamp_min(float(exp.code_control.prior_floor)).log()
                            if run["target"] == "codes_ce"
                            else prior
                        )
                        row["train_accuracy"] = float(
                            (scores.argmax(-1).cpu() == train["codes"]).float().mean()
                        )
                        if run["target"] == "codes_ce":
                            row["train_ce"] = float(
                                F.cross_entropy(scores, train["codes"].to(device))
                            )
                        del x, weights, scores
                    rows.append(row)
    save(
        root / "code_regularization_summary.json",
        {
            "complete": True,
            "main_fits": len(original["runs"]),
            "ce_refinement_fits": len(refined["runs"]),
            "pairing_verified": True,
            "ce_gradient_verified": True,
            "baselines": original["baselines"],
            "rows": rows,
        },
    )
    table = [
        "| 组 | 输入 | 正则 | 目标 | 口部 MAE | 10 Hz 动态改善 | 训练/验证离散码准确率 |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        accuracy = (
            f"{row['train_accuracy']:.2%}/{row['classification']['accuracy']:.2%}"
            if "train_accuracy" in row
            else "—"
        )
        table.append(
            f"| {row['group']} | {row['input']} | {row['strength']} | {row['target']} | {row['mouth_mae']:.6f} | {row['dynamic_gain']:.2%} | {accuracy} |"
        )
    (root / "paired_report.md").write_text("\n".join(table) + "\n")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/vqvae-predictability-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(exp.groups), len(exp.inputs), figsize=(19, 8), squeeze=False
    )
    for i, group in enumerate(exp.groups):
        for j, input_name in enumerate(exp.inputs):
            ax = axes[i, j]
            for target in exp.code_control.targets:
                selected = [
                    r
                    for r in rows
                    if r["group"] == group
                    and r["input"] == input_name
                    and r["target"] == target
                ]
                ax.plot(
                    [r["strength"] for r in selected],
                    [100 * r["dynamic_gain"] for r in selected],
                    marker="o",
                    label=str(target),
                )
            ax.axhline(0, color="black", linestyle="--")
            ax.set_xscale("log")
            ax.set_title(f"{group}: {input_name}")
            ax.set_xlabel("fixed regularization strength (loss units differ)")
            ax.set_ylabel("10 Hz centered mouth MSE gain (%)")
            ax.legend(fontsize=7)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(root / f"paired_summary.{suffix}", dpi=160)
    plt.close(fig)
    print("全部容量配对、连续复现和交叉熵梯度复核通过", flush=True)


if __name__ == "__main__":
    main()
