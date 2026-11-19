"""汇总顺序诊断的证据与边界，导出静态独立图表。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vqvae_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """检查各阶段完成标记，按原统计口径汇总，不混合片段与码的权重。"""
    root = Path(str(cfg.training.vqvae_investigation.root))
    phases = ["history", "training", "snapshots", "context", "data", "extraction"]
    for phase in phases:
        if not json.loads((root / f"{phase}_complete.json").read_text())["complete"]:
            raise ValueError(f"{phase} 未完成")
    training = json.loads((root / "training_turning_points.json").read_text())
    snapshots = json.loads((root / "checkpoint_conditions.json").read_text())
    data = json.loads((root / "data_contracts.json").read_text())
    extraction = json.loads((root / "extraction_repeat.json").read_text())
    summary: dict[str, Any] = {
        "groups": {},
        "data": {},
        "extraction": extraction,
        "training": training,
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for group_index, group in enumerate(cfg.training.vqvae_controls.groups):
        history = json.loads((root / str(group) / "history_controls.json").read_text())
        probe = json.loads((root / str(group) / "linear_probes.json").read_text())
        context = json.loads((root / str(group) / "encoding_context.json").read_text())
        numerical = {
            r["clip_id"]: r["whole_clip_numerical"] for r in context["windows"]
        }
        summary["groups"][str(group)] = {
            "history": history["aggregate"],
            "probe_train_clips": len(probe["train_clip_ids"]),
            "probe_train_codes": probe["train_codes"],
            "probe_val_codes": probe["val_codes"],
            "probes": {
                name: {split: mode[split] for split in ["train", "val"]}
                for name, mode in probe["modes"].items()
            },
            "context": context["aggregate"],
            "numerical": {
                key: {
                    "mean": float(np.mean([r[key] for r in numerical.values()])),
                    "affected_clips": sum(r[key] > 0 for r in numerical.values()),
                }
                for key in [
                    "gpu_switch_rate",
                    "gpu_quantizer_same_latent_switch_rate",
                    "float64_distance_switch_rate",
                ]
            },
            "snapshots": {
                ck: {
                    split: snapshots[str(group)][ck][split]["aggregate"]
                    for split in ["train", "val"]
                }
                for ck in ["best", "final"]
            },
        }
        x = np.arange(3)
        axes[0, 0].bar(
            x + (group_index - 0.5) * 0.3,
            [
                history["aggregate"]["sequence"][name]["switch_rate"]
                for name in ["truth", "teacher", "fixed_free"]
            ],
            width=0.3,
            label=str(group),
        )
        epochs = training[str(group)]["epochs"]
        axes[0, 1].plot(
            [r["step"] for r in epochs],
            [r["val_loss"] for r in epochs],
            label=str(group),
        )
        modes = [
            "history",
            "audio",
            "audio_text",
            "audio_history",
            "audio_shuffled_target",
        ]
        axes[1, 0].plot(
            np.arange(len(modes)),
            [probe["modes"][name]["train"]["accuracy"] for name in modes],
            marker="o",
            linestyle="--",
            label=f"{group} train",
        )
        axes[1, 0].plot(
            np.arange(len(modes)),
            [probe["modes"][name]["val"]["accuracy"] for name in modes],
            marker="o",
            label=f"{group} val",
        )
        axes[1, 1].bar(
            x + (group_index - 0.5) * 0.3,
            [
                context["aggregate"][name]
                for name in [
                    "local_switch_rate",
                    "interior_switch_rate",
                    "context_switch_rate",
                ]
            ],
            width=0.3,
            label=str(group),
        )
    axes[0, 0].set(
        xticks=np.arange(3),
        xticklabels=["Truth", "Teacher", "Free generation"],
        ylabel="Adjacent discrete-code change fraction",
        title="Free generation repeats a few discrete codes",
    )
    axes[0, 1].axvline(
        int(cfg.training.transformer.lr_scheduler.warmup_steps),
        color="gray",
        linestyle="--",
        label="Warmup end",
    )
    axes[0, 1].set(
        xlabel="Optimizer step",
        ylabel="Validation total loss",
        title="Same 1,807 steps per epoch",
    )
    axes[1, 0].set(
        xticks=np.arange(5),
        xticklabels=[
            "History",
            "Audio",
            "Audio + text",
            "Audio + history",
            "Shuffled target",
        ],
        ylabel="Discrete-code accuracy",
        title="Independent linear probes (900 train / 45 val clips)",
    )
    axes[1, 1].set(
        xticks=np.arange(3),
        xticklabels=["Local window", "Interior", "Extra context"],
        ylabel="Disagreement with whole-clip encoding",
        title="Window differences concentrate at boundaries",
    )
    for axis in axes.ravel():
        axis.legend(fontsize=8)
        axis.grid(axis="y", alpha=0.2)
        axis.tick_params(axis="x", labelrotation=12)
    fig.tight_layout()
    fig.savefig(root / "summary.png", dpi=180)
    fig.savefig(root / "summary.svg")
    plt.close(fig)
    for source in dict.fromkeys(r["source"] for r in data["clips"]):
        rows = [r for r in data["clips"] if r["source"] == source]
        summary["data"][source] = {
            "clips": len(rows),
            "max_audio_blendshape_duration_difference": max(
                abs(r["audio_blendshape_duration_difference"]) for r in rows
            ),
            "source_vs_vocals_nonzero_lag_clips": sum(
                r["source_vs_vocals"]["best_lag_frames"] != 0 for r in rows
            ),
            "zero_duration_or_invalid_words": sum(
                r["invalid_word_ranges"] for r in rows
            ),
            "words_out_of_audio": sum(r["words_out_of_audio"] for r in rows),
            "quality": {
                split: data["quality"][split][source] for split in ["train", "val"]
            },
        }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    )
    (root / "complete.json").write_text(
        json.dumps({"complete": True, "phases": phases})
    )
    print(
        json.dumps(
            {
                group: {"history": values["history"], "context": values["context"]}
                for group, values in summary["groups"].items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
