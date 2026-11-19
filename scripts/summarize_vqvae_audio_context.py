"""音频投影与上下文：汇总容量控制、全维度补充及文本摘要覆盖证据。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.investigate_vqvae import save


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """不挑强度，完整报告固定对照并验证所有阶段产物。"""
    exp = cfg.training.vqvae_predictability
    root = Path(str(exp.root))
    main_summary = json.loads((root / "summary.json").read_text())
    audit = json.loads((root / "metadata_audit.json").read_text())
    rows: list[dict[str, Any]] = []
    for name, expected in (
        ("ridge", len(exp.groups) * len(exp.inputs) * len(exp.ridge_control.strengths)),
        ("fullrank_ridge", len(exp.groups) * 2 * len(exp.ridge_control.strengths)),
    ):
        result = json.loads((root / f"{name}_results.json").read_text())
        if not result["complete"] or len(result["runs"]) != expected:
            raise ValueError(f"{name} 未完整结束")
        for run in result["runs"]:
            baseline = json.loads((root / run["group"] / "results.json").read_text())[
                "baseline"
            ]["val"]["training_mean"]["aggregate"]
            metrics = run["val"]["aggregate"]
            row = {
                "control": name,
                "group": run["group"],
                "input": run["input"],
                "strength": run["strength"],
                "input_dim": run["input_dim"],
                "mouth_mae": metrics["mouth_mae"],
                "mouth_mse_gain": 1 - metrics["mouth_mse"] / baseline["mouth_mse"],
                "mouth_10hz_gain": 1
                - metrics["mouth_centered_mse_10hz"]
                / baseline["mouth_centered_mse_10hz"],
                "paired_intervals": run["paired_intervals"],
                "mismatched_mae_delta": run["val_mismatched"]["aggregate"]["mouth_mae"]
                - metrics["mouth_mae"],
            }
            rows.append(row)
    if (
        not main_summary["pairing_verified"]
        or not main_summary["baseline_reference_verified"]
    ):
        raise ValueError("主要实验配对尚未验证")
    save(
        root / "audio_context_summary.json",
        {
            "main_runs": main_summary["runs"],
            "capacity_control_runs": len(rows),
            "rows": rows,
            "metadata": audit,
        },
    )
    table = [
        "# 容量与正则控制：全部固定强度",
        "",
        "| 对照 | 组 | 输入 | 正则 | 口部 MAE | 口部 MSE 改善 | 10 Hz 动态 MSE 改善 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        table.append(
            f"| {r['control']} | {r['group']} | {r['input']} | {r['strength']} | {r['mouth_mae']:.6f} | {r['mouth_mse_gain']:.2%} | {r['mouth_10hz_gain']:.2%} |"
        )
    (root / "ridge_report.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/vqvae-predictability-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(exp.groups), 2, figsize=(13, 5 * len(exp.groups)), squeeze=False
    )
    for index, group in enumerate(exp.groups):
        for column, control in enumerate(("ridge", "fullrank_ridge")):
            ax = axes[index, column]
            selected = [
                r for r in rows if r["group"] == group and r["control"] == control
            ]
            for input_name in dict.fromkeys(r["input"] for r in selected):
                values = [r for r in selected if r["input"] == input_name]
                ax.plot(
                    [r["strength"] for r in values],
                    [100 * r["mouth_10hz_gain"] for r in values],
                    marker="o",
                    label=input_name,
                )
            ax.axhline(0, color="black", linestyle="--")
            ax.set_xscale("log")
            ax.set_xlabel("fixed ridge strength")
            ax.set_ylabel("10 Hz centered mouth MSE gain (%)")
            ax.set_title(f"{group}: {control}")
            ax.legend(fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(root / f"ridge_summary.{suffix}", dpi=160)
    plt.close(fig)
    save(
        root / "audio_context_complete.json",
        {
            "complete": True,
            "main_runs": main_summary["runs"],
            "capacity_control_runs": len(rows),
            "metadata_audit": True,
        },
    )
    print(root / "ridge_report.md")


if __name__ == "__main__":
    main()
