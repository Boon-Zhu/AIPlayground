"""验证配对完整性，汇总连续与离散目标的同真值误差、条件收益和动态。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.investigate_vqvae import save


def paired_interval(
    differences: np.ndarray,
    clips: list[dict[str, Any]],
    repetitions: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """按来源分层重采样片段；先对种子取均值，避免把种子当成新片段。"""
    rng = np.random.default_rng(seed)
    sampled = []
    for source in dict.fromkeys(row["source"] for row in clips):
        indices = np.asarray(
            [i for i, row in enumerate(clips) if row["source"] == source]
        )
        sampled.append(
            rng.choice(indices, size=(repetitions, len(indices)), replace=True)
        )
    values = differences[np.concatenate(sampled, axis=1)].mean(1)
    tail = (1 - confidence) / 2
    return {
        "mean_difference": float(differences.mean()),
        "interval": np.quantile(values, [tail, 1 - tail]).tolist(),
        "confidence": confidence,
    }


def summarize(group: dict[str, Any], cfg: DictConfig) -> list[dict[str, Any]]:
    """同架构/输入/目标对三个固定种子取均值，不选最优种子。"""
    rows = []
    combinations = list(
        dict.fromkeys(
            (r["input"], r["architecture"], r["target"]) for r in group["runs"]
        )
    )
    baseline = group["baseline"]["val"]["training_mean"]["aggregate"]
    source_baseline = group["baseline"]["val"]["training_source_mean"]["aggregate"]
    for input_name, architecture, target in combinations:
        runs = [
            r
            for r in group["runs"]
            if (r["input"], r["architecture"], r["target"])
            == (input_name, architecture, target)
        ]
        row: dict[str, Any] = {
            "group": group["group"],
            "input": input_name,
            "architecture": architecture,
            "target": target,
            "seeds": [r["seed"] for r in runs],
            "parameters": runs[0]["parameters"],
            "input_dim": runs[0].get("input_dim"),
            "metrics": {},
            "by_source": {},
        }
        keys = list(runs[0]["val"]["aggregate"])
        for key in keys:
            values = np.asarray([r["val"]["aggregate"][key] for r in runs])
            wrong = np.asarray([r["val_mismatched"]["aggregate"][key] for r in runs])
            row["metrics"][key] = {
                "mean": float(values.mean()),
                "seed_std": float(values.std()),
                "train_mean": float(
                    np.mean([r["train"]["aggregate"][key] for r in runs])
                ),
                "mismatched_mean": float(wrong.mean()),
                "mismatched_minus_correct": float((wrong - values).mean()),
                "baseline": baseline[key],
                "source_baseline": source_baseline[key],
                "improvement_over_mean": float(1 - values.mean() / baseline[key])
                if baseline[key]
                else None,
                "improvement_over_source_mean": float(
                    1 - values.mean() / source_baseline[key]
                )
                if source_baseline[key]
                else None,
                "per_seed": values.tolist(),
            }
        if target == "codes":
            row["classification"] = {
                key: float(np.mean([r["val"]["classification"][key] for r in runs]))
                for key in ("ce", "accuracy")
            }
            row["classification"]["prior"] = group["baseline"]["val"]["prior"][
                "classification"
            ]
        for source in runs[0]["val"]["by_source"]:
            row["by_source"][source] = {
                key: float(np.mean([r["val"]["by_source"][source][key] for r in runs]))
                for key in keys
            }
        # 片段配对结果保留各种子，而非把种子当成独立验证片段计算置信区间。
        row["paired_mouth_mae"] = {
            str(r["seed"]): {
                "better_than_mean": sum(
                    a["mouth_mae"] < b["mouth_mae"]
                    for a, b in zip(
                        r["val"]["clips"],
                        group["baseline"]["val"]["training_mean"]["clips"],
                        strict=True,
                    )
                ),
                "wrong_input_worse": sum(
                    a["mouth_mae"] < b["mouth_mae"]
                    for a, b in zip(
                        r["val"]["clips"], r["val_mismatched"]["clips"], strict=True
                    )
                ),
            }
            for r in runs
        }
        row["paired_intervals"] = {}
        exp = cfg.training.vqvae_predictability
        baseline_clips = group["baseline"]["val"]["training_mean"]["clips"]
        for metric in ("mouth_mae", "mouth_mse", "mouth_centered_mse_10hz"):
            values = np.mean(
                [[c[metric] for c in r["val"]["clips"]] for r in runs], axis=0
            )
            base = np.asarray([c[metric] for c in baseline_clips])
            row["paired_intervals"][f"{metric}_minus_mean"] = paired_interval(
                values - base,
                baseline_clips,
                int(exp.bootstrap_repetitions),
                float(exp.bootstrap_confidence),
                int(cfg.seed),
            )
        wrong_values = np.mean(
            [[c["mouth_mae"] for c in r["val_mismatched"]["clips"]] for r in runs],
            axis=0,
        )
        correct_values = np.mean(
            [[c["mouth_mae"] for c in r["val"]["clips"]] for r in runs], axis=0
        )
        row["paired_intervals"]["mismatched_minus_correct_mouth_mae"] = paired_interval(
            wrong_values - correct_values,
            baseline_clips,
            int(exp.bootstrap_repetitions),
            float(exp.bootstrap_confidence),
            int(cfg.seed),
        )
        rows.append(row)
    return rows


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """结果校验后生成独立 JSON、Markdown、PNG/SVG；无需 GPU。"""
    exp = cfg.training.vqvae_predictability
    root = Path(str(exp.root))
    status = json.loads((root / "status.json").read_text())
    if status["state"] != "complete":
        raise ValueError("训练未完整结束")
    expected = (
        len(exp.inputs) * len(exp.architectures) * len(exp.seeds) * len(exp.targets)
    )
    groups = [
        json.loads((root / str(group) / "results.json").read_text())
        for group in exp.groups
    ]
    caches = [
        torch.load(root / str(group) / "features.pt", weights_only=True)
        for group in exp.groups
    ]
    for group, cache in zip(groups, caches, strict=True):
        if not group.get("complete") or len(group["runs"]) != expected:
            raise ValueError("预测器数量不完整")
        seen = set()
        sampling: dict[tuple[str, str, int], str] = {}
        by_seed: dict[int, str] = {}
        for run in group["runs"]:
            key = (run["input"], run["architecture"], run["seed"], run["target"])
            if key in seen:
                raise ValueError("出现重复实验")
            seen.add(key)
            paired = key[:3]
            if (
                sampling.setdefault(paired, run["sampling_sha256"])
                != run["sampling_sha256"]
            ):
                raise ValueError("目标之间 mini-batch 采样不同")
            if (
                by_seed.setdefault(run["seed"], run["sampling_sha256"])
                != run["sampling_sha256"]
            ):
                raise ValueError("输入/架构之间 mini-batch 采样不同")
            if len(run["trace"]) != int(exp.steps) // int(exp.log_interval):
                raise ValueError("训练预算不完整")
        for split in ("train", "val"):
            if (
                cache[split]["clip_ids"] != caches[0][split]["clip_ids"]
                or cache[split]["lengths"] != caches[0][split]["lengths"]
                or not torch.equal(
                    cache[split]["blendshape"], caches[0][split]["blendshape"]
                )
            ):
                raise ValueError("组之间原始 Blendshape 目标或片段边界不同")
            if "raw_audio" in cache[split] and not torch.equal(
                cache[split]["raw_audio"], caches[0][split]["raw_audio"]
            ):
                raise ValueError("组之间投影前音频不同")
        reference_root = exp.get("baseline_reference_root")
        if reference_root is not None:
            previous_cache = torch.load(
                Path(str(reference_root)) / group["group"] / "features.pt",
                weights_only=True,
            )
            for split in ("train", "val"):
                for key in ("audio", "blendshape", "codes"):
                    if not torch.equal(cache[split][key], previous_cache[split][key]):
                        raise ValueError("与前轮基准特征或目标不同")
            previous = json.loads(
                (
                    Path(str(reference_root)) / group["group"] / "results.json"
                ).read_text()
            )
            for run in group["runs"]:
                if run["input"] == "audio":
                    old = next(r for r in previous["runs"] if r["name"] == run["name"])
                    for metric in run["val"]["aggregate"]:
                        if abs(
                            run["val"]["aggregate"][metric]
                            - old["val"]["aggregate"][metric]
                        ) > float(exp.epsilon):
                            raise ValueError("基准预测未复现前轮结果")
    rows = [row for group in groups for row in summarize(group, cfg)]
    support = {}
    for group, cache in zip(groups, caches, strict=True):
        counts = torch.bincount(
            cache["train"]["codes"], minlength=int(cfg.model.codebook_size)
        )
        support[group["group"]] = {
            "training_classes": int((counts > 0).sum()),
            "validation_classes": len(cache["val"]["codes"].unique()),
            "unseen_validation_fraction": float(
                (counts[cache["val"]["codes"]] == 0).float().mean()
            ),
        }
    save(
        root / "summary.json",
        {
            "pairing_verified": True,
            "groups": [g["group"] for g in groups],
            "runs": sum(len(g["runs"]) for g in groups),
            "rows": rows,
            "target_support": support,
            "baseline_reference_verified": exp.get("baseline_reference_root")
            is not None,
        },
    )
    table = [
        "# 连续 Blendshape 与离散码可预测性配对实验",
        "",
        "固定种子取均值；误差均对原始 30 FPS Blendshape 计分。",
        "",
        "| 组 | 输入 | 架构 | 目标 | 口部 MAE | 相对训练均值改善 | 口部 10 Hz 中心化 MSE 改善 | 错配口部 MAE 增量 |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        mouth = row["metrics"]["mouth_mae"]
        centered = row["metrics"]["mouth_centered_mse_10hz"]
        table.append(
            f"| {row['group']} | {row['input']} | {row['architecture']} | {row['target']} | {mouth['mean']:.6f} | {mouth['improvement_over_mean']:.2%} | {centered['improvement_over_mean']:.2%} | {mouth['mismatched_minus_correct']:.6f} |"
        )
    (root / "report.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/vqvae-predictability-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(groups), 2, figsize=(14, 5 * len(groups)), squeeze=False
    )
    colors = {"blendshape": "#2874a6", "reconstructed": "#17a589", "codes": "#c0392b"}
    for index, group in enumerate(groups):
        selected = [r for r in rows if r["group"] == group["group"]]
        specs = exp.get("input_specs")
        labels = list(
            dict.fromkeys(
                (
                    f"{'raw' if specs[r['input']].feature == 'raw_audio' else 'proj'} ±{specs[r['input']].radius}\n{r['architecture']}"
                    if specs is not None
                    else f"{r['input']}\n{r['architecture']}"
                )
                for r in selected
            )
        )
        for column, metric in enumerate(("mouth_mae", "mouth_centered_mse_10hz")):
            ax = axes[index, column]
            for offset, target in enumerate(exp.targets):
                subset = [r for r in selected if r["target"] == target]
                ax.bar(
                    np.arange(len(labels))
                    + (offset - (len(exp.targets) - 1) / 2) * 0.25,
                    [r["metrics"][metric]["mean"] for r in subset],
                    0.25,
                    yerr=[r["metrics"][metric]["seed_std"] for r in subset],
                    color=colors[str(target)],
                    label=str(target),
                )
            baseline = group["baseline"]["val"]["training_mean"]["aggregate"][metric]
            ax.axhline(baseline, color="black", linestyle="--", label="training mean")
            ax.set_xticks(np.arange(len(labels)), labels)
            ax.set_title(f"{group['group']} {metric}")
            ax.legend(fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(root / f"summary.{suffix}", dpi=160)
    plt.close(fig)
    save(
        root / "complete.json",
        {
            "complete": True,
            "pairing_verified": True,
            "runs": sum(len(g["runs"]) for g in groups),
        },
    )
    print(root / "report.md")


if __name__ == "__main__":
    main()
