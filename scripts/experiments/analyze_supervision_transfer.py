"""归纳隔离曲线优化产物，保留逐通道与逐初值的差异。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
import matplotlib
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.training.activity_supervision import functional_groups
from scripts.experiments.supervision_transfer import (
    initial_curves,
    load_sources,
    prepare,
    sha256,
)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(config: DictConfig) -> None:
    """对已完成矩阵做配对统计，输出原始曲线与表格。"""
    cfg = config.training.supervision_transfer
    torch.set_num_threads(cfg.threads)
    root = Path(cfg.output_dir)
    assert (root / "complete.json").exists()
    output = Path(str(root) + "_analysis")
    output.mkdir(exist_ok=False)
    manifest = json.loads((root / "manifest.json").read_text())
    # JSONL 的动态列 schema 在下游配对/完整性检查中验证。
    frame: Any = pd.read_json(root / "metrics.jsonl", lines=True)
    names = manifest["channels"]
    channel_groups = {
        index: group
        for group, indices in functional_groups(names, stage=1).items()
        for index in indices
    }
    frame["channel"] = frame.channel_index.map(dict(enumerate(names)))
    frame["group"] = frame.channel_index.map(channel_groups)
    keys = ["id", "variant", "channel_index"]
    initial = frame[frame.method == "initial"][keys + ["mse"]].rename(
        columns={"mse": "initial_mse"}
    )
    frame = frame.merge(initial, on=keys, validate="many_to_one")
    frame["damaged"] = frame.initial_mse > cfg.comparison_tolerance
    frame["mse_regressed"] = frame.mse > frame.initial_mse + cfg.comparison_tolerance
    metrics = [
        "mse",
        "mae",
        "max_error",
        "bias",
        "amplitude_error",
        "change_mae_1",
        "change_mae_8",
        "change_mae_32",
        "normalized_rmse",
        "mse_regressed",
    ]
    results = frame[(frame.method != "initial") & (frame.variant != "exact")]
    exact = frame[(frame.method != "initial") & (frame.variant == "exact")]
    assert exact.mse.max() == 0
    for label, group in {
        "overall": ["kind", "method", "lr", "step"],
        "by_variant": ["kind", "variant", "method", "lr", "step"],
        "by_group": ["kind", "group", "method", "lr", "step"],
        "by_source": ["kind", "source", "method", "lr", "step"],
        "by_channel": ["kind", "channel", "method", "lr", "step"],
    }.items():
        results.groupby(group)[metrics].mean().to_csv(output / f"{label}.csv")
    results[results.damaged].groupby(["kind", "method", "lr", "step"])[
        metrics
    ].mean().to_csv(output / "damaged_only.csv")
    pairs = []
    for a, b in [
        ("v3_dense", "ordinary"),
        ("v3_dense", "v3_ordinary"),
        ("ordinary_dense", "ordinary"),
        ("v3_event_oracle", "v3_ordinary"),
        ("v3_event_oracle", "v3_dense"),
    ]:
        key = keys + ["kind", "lr", "step"]
        pair = results[results.method == a].merge(
            results[results.method == b],
            on=key,
            suffixes=("_a", "_b"),
            validate="one_to_one",
        )
        for (kind, lr, step), subset in pair.groupby(["kind", "lr", "step"]):
            diff = subset.mse_a - subset.mse_b
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "kind": kind,
                    "lr": lr,
                    "step": step,
                    "n": len(subset),
                    "win": int((diff < -cfg.comparison_tolerance).sum()),
                    "tie": int((diff.abs() <= cfg.comparison_tolerance).sum()),
                    "lose": int((diff > cfg.comparison_tolerance).sum()),
                    "mean_mse_a": float(subset.mse_a.mean()),
                    "mean_mse_b": float(subset.mse_b.mean()),
                }
            )
    (output / "paired.json").write_text(json.dumps(pairs, indent=2))
    real = results[(results.kind == "real") & (results.lr == cfg.primary_learning_rate)]
    print(
        real.groupby(["step", "method"])[
            ["mse", "mae", "change_mae_1", "change_mae_32", "mse_regressed"]
        ]
        .mean()
        .to_string()
    )
    print(
        results[
            (results.kind == "synthetic") & (results.lr == cfg.primary_learning_rate)
        ]
        .groupby(["step", "method"])[["mse", "mae"]]
        .mean()
        .to_string()
    )
    sources = manifest["sources"]
    truth = np.load(root / "truth.npz")["truth"]
    panels = [
        (sources[0]["id"], "jawOpen", "missing"),
        (sources[3]["id"], "browInnerUp", "shifted"),
        (sources[6]["id"], "mouthPucker", "extra"),
        ("short", "jawOpen", "extra"),
        ("sustained", "browInnerUp", "missing"),
        ("repeated", "eyeLookDownLeft", "shifted"),
    ]
    for step in cfg.checkpoints:
        fig, axes = plt.subplots(3, 2, figsize=(16, 11), constrained_layout=True)
        for ax, (source_id, channel, variant) in zip(axes.flat, panels, strict=True):
            i = next(i for i, source in enumerate(sources) if source["id"] == source_id)
            channel_index = names.index(channel)
            length = int(np.load(root / "truth.npz")["valid"][i].sum())
            ax.plot(truth[i, :length, channel_index], color="black", lw=2, label="GT")
            initial_curve = np.load(root / f"initial_{variant}.npy")[
                i, :length, channel_index
            ]
            ax.plot(initial_curve, color="gray", ls="--", label="initial")
            methods = ["ordinary", "v3_ordinary", "v3_dense"]
            if sources[i]["kind"] == "synthetic":
                methods.append("v3_event_oracle")
            else:
                methods.append("ordinary_dense")
            for method, color in zip(
                methods,
                ["tab:blue", "tab:orange", "tab:purple", "tab:green"],
                strict=True,
            ):
                prediction = np.load(
                    root
                    / f"{method}_{variant}_lr{cfg.primary_learning_rate}_step{step}.npy"
                )
                ax.plot(
                    prediction[i, :length, channel_index],
                    color=color,
                    alpha=0.8,
                    lw=1,
                    label=method,
                )
            ax.set_title(f"{source_id} / {channel} / {variant}", fontsize=10)
            ax.set_xlabel("frame")
            ax.set_ylabel("Blendshape")
            ax.legend(fontsize=7)
        fig.savefig(output / f"curves_{step}.png", dpi=150)
        plt.close(fig)
    # 合成动作支持以外的误差，避免只看动作内收益而掩盖额外凸起。
    region_rows = []
    for step in cfg.checkpoints:
        for variant in cfg.perturbations:
            if variant == "exact":
                continue
            for method in cfg.methods:
                prediction = np.load(
                    root
                    / f"{method}_{variant}_lr{cfg.primary_learning_rate}_step{step}.npy"
                )
                for i, source in enumerate(sources):
                    if source["kind"] != "synthetic":
                        continue
                    length = cfg.synthetic.frames
                    mask = np.zeros(length, dtype=bool)
                    for start, end in source["supports"]:
                        mask[start:end] = True
                    error = prediction[i, :length] - truth[i, :length]
                    for region, included in [("inside", mask), ("outside", ~mask)]:
                        if included.any():
                            region_rows.append(
                                {
                                    "id": source["id"],
                                    "variant": variant,
                                    "method": method,
                                    "step": step,
                                    "region": region,
                                    "mse": float(np.mean(error[included] ** 2)),
                                }
                            )
    pd.DataFrame(region_rows).to_csv(output / "synthetic_regions.csv", index=False)
    summary = {
        "rows": len(frame),
        "real_cells_per_method": len(real[real.step == cfg.checkpoints[0]]) // 4,
        "exact_max_mse": float(exact.mse.max()),
        "real_channel_extents": frame[
            (frame.method == "initial")
            & (frame.variant == "exact")
            & (frame.kind == "real")
        ]
        .groupby("channel")
        .gt_extent.mean()
        .to_dict(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    # 梯度分配仅作解释，不能据此修改已完成的超参数矩阵。
    loaded, _ = load_sources(cfg)
    tensor_truth, weights, _ = prepare(cfg, loaded)
    gradient_rows = []
    for variant in ("missing", "extra"):
        pred = initial_curves(tensor_truth, loaded, variant, cfg).requires_grad_()
        residual = pred - tensor_truth
        for method in ("ordinary", "ordinary_dense", "v3_ordinary", "v3_dense"):
            positions = (
                weights["dense"] if method.endswith("dense") else weights["anchor"]
            )
            if method.startswith("v3"):
                settings = weights["v3"]
                position = (
                    settings.value_weight
                    * (
                        (
                            (residual.abs() - settings.residual_epsilon).relu()
                            / settings.amplitude_scale
                        ).square()
                        * positions
                    ).sum()
                )
                changes = residual[:, 1:] - residual[:, :-1]
                change = (
                    settings.velocity_weight
                    * (
                        (
                            (changes.abs() - settings.residual_epsilon).relu()
                            / settings.amplitude_scale
                        ).square()
                        * weights["adjacent"]
                    ).sum()
                )
            else:
                position = (
                    weights["ordinary"].loss_weights.anchors
                    * (residual.abs() * positions).sum()
                )
                change = (
                    sum(
                        (
                            (residual[:, span:] - residual[:, :-span]).abs() * weight
                        ).sum()
                        for span, weight in weights["multi"].items()
                    )
                    * weights["ordinary"].loss_weights.multi_span_change
                )
            gp = torch.autograd.grad(position, pred, retain_graph=True)[0]
            gd = torch.autograd.grad(change, pred, retain_graph=True)[0]
            for i, source in enumerate(loaded):
                if source["kind"] != "real":
                    continue
                length = len(source["truth"])
                gradient_rows.append(
                    {
                        "id": source["id"],
                        "variant": variant,
                        "method": method,
                        "position_l2": float(gp[i, :length].norm()),
                        "change_l2": float(gd[i, :length].norm()),
                        "position_nonzero": int((gp[i, :length] != 0).sum()),
                        "change_nonzero": int((gd[i, :length] != 0).sum()),
                    }
                )
    (output / "gradient_balance.json").write_text(json.dumps(gradient_rows, indent=2))
    (output / "analysis_manifest.json").write_text(
        json.dumps(
            {
                "script_sha256": sha256(__file__),
                "metrics_sha256": sha256(root / "metrics.jsonl"),
                "manifest_sha256": sha256(root / "manifest.json"),
                "complete_sha256": sha256(root / "complete.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
