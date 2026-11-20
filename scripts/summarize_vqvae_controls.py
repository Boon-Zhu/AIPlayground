"""汇总冻结权重对照，按片段等权计算并导出可分享图表。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import hydra
import matplotlib
import numpy as np
from omegaconf import DictConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """所有配对比较只使用两种模式都存在的同一批片段。"""
    names = list(dict.fromkeys(name for row in rows for name in row["metrics"]))
    metrics = {}
    for name in names:
        subset = [row for row in rows if name in row["metrics"]]
        metrics[name] = {
            "clips": len(subset),
            **{
                key: float(np.mean([row["metrics"][name][key] for row in subset]))
                for key in subset[0]["metrics"][name]
            },
        }
    paired = {}
    for baseline, intervention in [
        ("full_free", "full_position_anchor"),
        ("fixed_free", "fixed_audio_mask"),
        ("short_crop", "short_crop_anchor"),
        ("fixed_free", "short_crop_anchor"),
        ("fixed_audio_mask", "short_crop_anchor"),
        ("fixed_free", "free_wrong_audio"),
        ("fixed_free", "free_wrong_text"),
    ]:
        subset = [
            r for r in rows if baseline in r["metrics"] and intervention in r["metrics"]
        ]
        if not subset:
            continue
        delta = np.array(
            [
                r["metrics"][intervention]["mae"] - r["metrics"][baseline]["mae"]
                for r in subset
            ]
        )
        base = float(np.mean([r["metrics"][baseline]["mae"] for r in subset]))
        paired[f"{baseline}->{intervention}"] = {
            "clips": len(subset),
            "baseline_mae": base,
            "intervention_mae": base + float(delta.mean()),
            "relative_change": float(delta.mean()) / base,
            "improved": int((delta < -1e-8).sum()),
            "worse": int((delta > 1e-8).sum()),
            "median_delta": float(np.median(delta)),
        }
    conditional = {
        name: {
            key: float(np.mean([r["conditional"][name][key] for r in rows]))
            for key in rows[0]["conditional"][name]
        }
        for name in rows[0]["conditional"]
    }
    clocks = [r["window_clock"] for r in rows if "window_clock" in r]
    return {
        "clips": len(rows),
        "metrics": metrics,
        "paired": paired,
        "conditional": conditional,
        "parity": {
            "first_code_equal": sum(r["parity"]["first_code_equal"] for r in rows),
            "prefix_argmax_disagreements": sum(
                r["parity"]["prefix_argmax_disagreements"] for r in rows
            ),
            "prefix_max_logit_error": max(
                r["parity"]["prefix_max_logit_error"] for r in rows
            ),
            "max_reference_mae_error": max(
                max(r["reference_mae_error"].values()) for r in rows
            ),
            "masked_padding_invariant": sum(
                r["parity"].get("masked_padding_invariant", False) for r in rows
            ),
        },
        "window_clock": {
            "clips": len(clocks),
            **(
                {
                    name: {
                        key: float(np.mean([c[name][key] for c in clocks]))
                        for key in ["ce", "accuracy"]
                    }
                    for name in ["absolute", "relative"]
                }
                if clocks
                else {}
            ),
        },
    }


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """完成标记与样本清单一致后才汇总，拒绝混入未完成结果。"""
    root = Path(str(cfg.training.vqvae_controls.root))
    if not json.loads((root / "complete.json").read_text())["complete"]:
        raise ValueError("对照未完成")
    summary: dict[str, Any] = {}
    clip_ids = None
    bounds = list(cfg.training.vqvae_experiment.strata_seconds)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for group in cfg.training.vqvae_controls.groups:
        payload = json.loads((root / str(group) / "results.json").read_text())
        if not payload["complete"]:
            raise ValueError(f"{group} 未完成")
        rows = payload["clips"]
        current_ids = [r["clip_id"] for r in rows]
        if clip_ids is not None and current_ids != clip_ids:
            raise ValueError("组间样本不一致")
        clip_ids = current_ids
        result = summarize(rows)
        result["by_source"] = {
            source: summarize([r for r in rows if r["source"] == source])
            for source in dict.fromkeys(r["source"] for r in rows)
        }
        result["by_duration"] = {
            str(bucket): summarize(subset)
            for bucket in range(len(bounds) + 1)
            if (
                subset := [
                    r
                    for r in rows
                    if np.searchsorted(bounds, r["duration_seconds"], side="right")
                    == bucket
                ]
            )
        }
        summary[str(group)] = result
        axes[0].scatter(
            [r["metrics"]["full_free"]["mae"] for r in rows],
            [r["metrics"]["full_position_anchor"]["mae"] for r in rows],
            label=str(group),
            alpha=0.7,
        )
        axes[1].plot(
            ["True inputs", "Wrong audio", "Wrong text", "Wrong history"],
            [
                result["conditional"][n]["ce"]
                for n in [
                    "teacher",
                    "teacher_wrong_audio",
                    "teacher_wrong_text",
                    "teacher_wrong_history",
                ]
            ],
            marker="o",
            label=str(group),
        )
        axes[2].plot(
            ["Fixed", "Audio mask", "Crop", "Crop + anchor"],
            [
                result["metrics"][n]["mae"]
                if n.startswith("short")
                else float(
                    np.mean(
                        [
                            r["metrics"][n]["mae"]
                            for r in rows
                            if "short_crop" in r["metrics"]
                        ]
                    )
                )
                for n in [
                    "fixed_free",
                    "fixed_audio_mask",
                    "short_crop",
                    "short_crop_anchor",
                ]
            ],
            marker="o",
            label=str(group),
        )
    axes[0].plot([0, 0.2], [0, 0.2], color="gray", linestyle="--")
    axes[0].set(
        xlabel="Original full-clip MAE",
        ylabel="Position-anchor MAE",
        title="Full-clip paired control (45 clips)",
    )
    axes[1].set(
        ylabel="Teacher-forced cross entropy", title="One input replaced at a time"
    )
    axes[2].set(
        ylabel="Blendshape MAE", title="Short clips: identical projected prefix"
    )
    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.2)
        axis.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    fig.savefig(root / "summary.png", dpi=180)
    fig.savefig(root / "summary.svg")
    plt.close(fig)
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    )
    print(
        json.dumps(
            {
                g: {
                    "full_position": s["paired"]["full_free->full_position_anchor"],
                    "conditional": s["conditional"],
                    "parity": s["parity"],
                }
                for g, s in summary.items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
