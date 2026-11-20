"""逐帧展示同输入的 v3/v4 冻结曲线；不平滑、不隐藏额外片段。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
from typing import Any, Sequence

import numpy as np

from src.blendshape import BLENDSHAPE_NAMES


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_case(directory: Path, name: str) -> dict[str, np.ndarray]:
    path = directory / f"{name}.npz"
    row = json.loads((directory / f"{name}.json").read_text())
    if row["status"] != "completed" or row["arrays_sha256"] != _sha(path):
        raise ValueError(f"invalid frozen case: {directory}/{name}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    if set(arrays) != {"gt", "initial", "final", "statuses"}:
        raise ValueError(f"missing frozen arrays: {name}")
    shape = arrays["gt"].shape
    if len(shape) != 2 or shape[1] != len(BLENDSHAPE_NAMES):
        raise ValueError(f"invalid frozen shape: {name}")
    if any(
        arrays[key].shape != shape or not np.isfinite(arrays[key]).all()
        for key in ("gt", "initial", "final")
    ):
        raise ValueError(f"invalid frozen curve: {name}")
    return arrays


def _plot_page(
    cases: Sequence[str],
    arrays: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    threshold: float,
    target: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eyes = ("eyeBlinkLeft", "eyeBlinkRight")
    figure, axes = plt.subplots(
        len(cases), 2, figsize=(14, 3 * len(cases)), sharey=True, squeeze=False
    )
    for row, name in enumerate(cases):
        old, current = arrays[name]
        frames = np.arange(len(current["gt"]))
        for column, eye in enumerate(eyes):
            index = BLENDSHAPE_NAMES.index(eye)
            axis = axes[row, column]
            for values, label, color, style, marker, width in (
                (current["gt"], "GT", "#222222", "-", None, 2.0),
                (current["initial"], "Initial", "#0072B2", "--", None, 1.2),
                (old["final"], "v3 final", "#D55E00", "-", ".", 1.1),
                (current["final"], "v4 final", "#7A3E9D", "-", ".", 1.3),
            ):
                axis.plot(
                    frames,
                    values[:, index],
                    label=label,
                    color=color,
                    linestyle=style,
                    marker=marker,
                    markersize=3,
                    linewidth=width,
                )
            axis.axhline(
                threshold,
                color="#009E73",
                linestyle=":",
                linewidth=1,
                label=f"Threshold {threshold:g}",
            )
            axis.set_title(f"{name} | {eye}", loc="left", fontsize=10)
            axis.set_xlim(0, len(frames) - 1)
            axis.set_ylim(-0.04, 1.04)
            axis.grid(alpha=0.18)
            axis.set_xlabel("Source frame")
            if column == 0:
                axis.set_ylabel("Blendshape value")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.967),
        ncol=5,
        frameon=False,
    )
    figure.suptitle("Frozen blink curves: GT / initial / v3 final / v4 final", y=0.99)
    figure.text(
        0.5,
        0.01,
        "Every source frame is shown. No smoothing, filtering, resampling or fragment removal.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.025, 1, 0.935), h_pad=1.5)
    figure.savefig(target, dpi=160)
    plt.close(figure)


def plot_comparison(v4_dir: Path, output_dir: Path) -> dict[str, Any]:
    """验证冻结文件链并生成全部 25 例及历史四例焦点图。"""
    frozen_path = v4_dir / "frozen.json"
    frozen = json.loads(frozen_path.read_text())
    decision_path = v4_dir / "decision.json"
    decision = json.loads(decision_path.read_text())
    if frozen["mode"] != "frozen" or decision["frozen_sha256"] != _sha(frozen_path):
        raise ValueError("plotting requires a bound frozen v4 run")
    reference = frozen["comparison_reference"]
    for name, fingerprint in reference["file_sha256"].items():
        if _sha(Path(name)) != fingerprint:
            raise ValueError(f"v3 reference changed after v4 run: {name}")
    v3_dir = Path(reference["reference_dir"])
    mapping = Path(__file__).resolve().parents[3] / "src/blendshape.py"
    if frozen["source_sha256"][str(mapping)] != _sha(mapping):
        raise ValueError("channel mapping changed after the experiment")
    cases = list(frozen["config"]["fixtures"]["variants"])
    if (
        len(cases) != 25
        or len(set(cases)) != 25
        or decision["registered_fixture_count"] != 25
    ):
        raise ValueError("plotting requires the complete registered fixture list")
    arrays = {}
    inputs = [frozen_path, decision_path]
    for name in cases:
        old = _load_case(v3_dir, name)
        current = _load_case(v4_dir, name)
        for key in ("gt", "initial", "statuses"):
            if not np.array_equal(old[key], current[key]):
                raise ValueError(f"comparison input mismatch: {name}/{key}")
        arrays[name] = (old, current)
        inputs.extend(
            directory / f"{name}{suffix}"
            for directory in (v3_dir, v4_dir)
            for suffix in (".json", ".npz")
        )
    before = {str(path.resolve()): _sha(path) for path in inputs}
    threshold = float(frozen["config"]["candidate"]["close_threshold"])
    output_dir.mkdir(parents=True, exist_ok=False)
    groups = [
        (f"all_cases_{index // 5 + 1:02d}.png", cases[index : index + 5])
        for index in range(0, len(cases), 5)
    ]
    groups.append(
        ("focus.png", ["exact", "missing_eye", "all_closed", "merged_events"])
    )
    plots = []
    for filename, group in groups:
        path = output_dir / filename
        _plot_page(group, arrays, threshold, path)
        plots.append({"path": filename, "cases": group, "sha256": _sha(path)})
    if any(_sha(Path(path)) != fingerprint for path, fingerprint in before.items()):
        raise RuntimeError("frozen input changed during visualization")
    manifest = {
        "scope": "visualization_only_of_existing_frozen_arrays",
        "transformations": "none; every raw source frame is plotted",
        "cases": cases,
        "input_sha256": before,
        "input_sha256_unchanged_after_plotting": True,
        "plots": plots,
        "plot_script_sha256": _sha(Path(__file__)),
        "frozen_record_sha256": _sha(frozen_path),
        "close_threshold": threshold,
        "reproduce": shlex.join(
            [
                ".venv/bin/python",
                "-m",
                "scripts.experiments.blink_candidate_v4.plot_comparison",
                "--v4-dir",
                str(v4_dir),
                "--output-dir",
                str(output_dir),
            ]
        ),
        "reproduce_note": "Use a new output directory; existing directories are refused.",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = plot_comparison(args.v4_dir, args.output_dir)
    print(json.dumps({"plots": manifest["plots"], "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
