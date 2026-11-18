"""冻结旧曲线的方案 B 重评、独立反例和保留逐步数组的自由曲线实验。"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import time
from typing import Any, Mapping, Sequence

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch

from scripts.experiments.blink_candidate_v2.fixtures import FIXTURE_SPECS
from scripts.experiments.blink_candidate_v4.candidate import (
    BlinkDenseOriginalTimeCandidate,
)
from scripts.experiments.blink_penalty_b.evaluator import evaluate_blink_penalty
from scripts.experiments.blink_penalty_b.fixtures import probes
from src.blendshape import BLENDSHAPE_NAMES


def sha256(path: Path) -> str:
    """绑定实际文件字节。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """禁止 NaN/Infinity 伪装有效记录。"""
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )


def changed_files(expected: Mapping[str, str]) -> list[str]:
    """检查存在性及指纹；不写入被保护文件。"""
    return [
        name
        for name, digest in expected.items()
        if not Path(name).is_file() or sha256(Path(name)) != digest
    ]


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    """只读可信数值数组，禁止 pickle。"""
    with np.load(path, allow_pickle=False) as archive:
        required = {"gt", "initial", "final", "statuses"}
        if not required.issubset(archive.files):
            raise ValueError(f"missing reference arrays: {path}")
        return {key: archive[key].copy() for key in required}


def collect_reference(
    config: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, Any]]:
    """核对 v4 冻结与历史绑定链，返回本轮受保护文件全集。"""
    directory = Path(config["reference_dir"])
    frozen_path = directory / "frozen.json"
    if sha256(frozen_path) != config["reference_frozen_sha256"]:
        raise ValueError("v4 frozen fingerprint mismatch")
    frozen = json.loads(frozen_path.read_text())
    historical = dict(frozen["source_sha256"])
    historical.update(frozen["comparison_reference"]["file_sha256"])
    changed = changed_files(historical)
    if changed:
        raise ValueError(f"historical files changed: {changed}")
    for spec in FIXTURE_SPECS:
        record = json.loads((directory / f"{spec.name}.json").read_text())
        if record["arrays_sha256"] != sha256(directory / f"{spec.name}.npz"):
            raise ValueError(f"v4 array fingerprint mismatch: {spec.name}")
    protected = dict(historical)
    for path in directory.iterdir():
        if path.is_file():
            protected[str(path.resolve())] = sha256(path)
    return protected, {
        "historical_bound_file_count": len(historical),
        "protected_file_count": len(protected),
        "frozen_sha256": sha256(frozen_path),
        "reference_fps": frozen["config"]["fixtures"]["fps"],
    }


def compact_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """敏感性记录保留结论与连续量，完整分项在主评价中保存。"""
    structure = result["structure"]
    return {
        "quality": result["quality"]["total"],
        "adjacent_change_mse": result["diagnostics"]["adjacent_change_mse"],
        "structure_status": structure["status"],
        "gt_count": structure["gt_count"],
        "pred_count": structure["pred_count"],
        "count_status": structure["count"]["status"],
        "failures": structure["failures"],
        "pending": structure["pending"],
        "unknown": structure["unknown"],
    }


def summarize_rates(results: list[Mapping[str, Any]]) -> dict[str, Any]:
    """明确每个分母；结构通过不代表质量或生产验收通过。"""
    denominator = len(results)
    states = Counter(str(row["structure"]["status"]) for row in results)
    count_states = Counter(str(row["structure"]["count"]["status"]) for row in results)
    equal = sum(
        row["structure"]["gt_count"] == row["structure"]["pred_count"]
        for row in results
    )
    count_evaluable = [
        row
        for row in results
        if row["structure"]["count"].get("reason") == "equal_count_skip_shift"
        or row["structure"]["count"]["checked"]
    ]
    evaluable_equal = sum(
        row["structure"]["gt_count"] == row["structure"]["pred_count"]
        for row in count_evaluable
    )
    groups: dict[str, list[Mapping[str, Any]]] = {
        "equal_count_skip_shift": [],
        "different_count_shift_checked": [],
        "not_checked_other": [],
    }
    for row in results:
        count = row["structure"]["count"]
        if count.get("reason") == "equal_count_skip_shift":
            groups["equal_count_skip_shift"].append(row)
        elif count["checked"]:
            groups["different_count_shift_checked"].append(row)
        else:
            groups["not_checked_other"].append(row)
    group_counts = {
        name: {
            "numerator": len(rows),
            "sample_denominator": denominator,
            "group_denominator": len(rows),
            "count_status_counts": dict(
                Counter(str(row["structure"]["count"]["status"]) for row in rows)
            ),
            "structure_status_counts": dict(
                Counter(str(row["structure"]["status"]) for row in rows)
            ),
        }
        for name, rows in groups.items()
    }
    return {
        "sample_denominator": denominator,
        "raw_equal_count": {"numerator": equal, "denominator": denominator},
        "raw_equal_count_note": "descriptive_only_includes_unknown_domains",
        "evaluable_equal_count": {
            "numerator": evaluable_equal,
            "denominator": len(count_evaluable),
        },
        "structure_status_counts": dict(states),
        "count_status_counts": dict(count_states),
        "count_review_groups": group_counts,
        "structure_pass_rate": states.get("pass", 0) / denominator
        if denominator
        else None,
        "production_acceptance": "not_evaluated_uncalibrated_quality_gate",
    }


def change_direction(
    before: Mapping[str, Any], after: Mapping[str, Any], tolerance: float
) -> str:
    """位置质量和变化诊断的方向关系；数值容差在协议配置中固定。"""
    values = (
        before["quality"]["total"],
        after["quality"]["total"],
        before["diagnostics"]["adjacent_change_mse"],
        after["diagnostics"]["adjacent_change_mse"],
    )
    if any(value is None for value in values):
        return "unavailable"
    q0, q1, c0, c1 = (float(value) for value in values)
    dq, dc = q1 - q0, c1 - c0
    sq = 0 if abs(dq) <= tolerance else (1 if dq > 0 else -1)
    sc = 0 if abs(dc) <= tolerance else (1 if dc > 0 else -1)
    if sq == sc == 0:
        return "both_unchanged"
    if sq == 0 or sc == 0:
        return "one_unchanged"
    if sq != sc:
        return "opposite"
    return "both_improved" if sq < 0 else "both_worsened"


def evaluate_pair(
    arrays: Mapping[str, np.ndarray], config: Mapping[str, Any]
) -> dict[str, Any]:
    statuses = arrays["statuses"].tolist()
    return {
        phase: evaluate_blink_penalty(
            arrays["gt"],
            arrays[phase],
            statuses,
            int(config["fps"]),
            config["settings"],
        )
        for phase in ("initial", "final")
    }


def run_sensitivity(
    cases: Mapping[str, Mapping[str, np.ndarray]], config: Mapping[str, Any]
) -> dict[str, Any]:
    """预声明网格全报告，禁止按结果倒选主参数。"""
    duration_rows: list[dict[str, Any]] = []
    huber_rows: list[dict[str, Any]] = []
    for absolute in config["sensitivity"]["duration_absolute_frames"]:
        for relative in config["sensitivity"]["duration_relative"]:
            settings = dict(
                config["settings"],
                duration_absolute_frames=float(absolute),
                duration_relative=float(relative),
            )
            results: list[dict[str, Any]] = []
            for name, arrays in cases.items():
                for phase in ("initial", "final"):
                    result = evaluate_blink_penalty(
                        arrays["gt"],
                        arrays[phase],
                        arrays["statuses"].tolist(),
                        int(config["fps"]),
                        settings,
                    )
                    results.append(
                        {"name": name, "phase": phase, **compact_result(result)}
                    )
            duration_rows.append(
                {"absolute_frames": absolute, "relative": relative, "results": results}
            )
    for delta in config["sensitivity"]["huber_delta"]:
        settings = dict(config["settings"], huber_delta=float(delta))
        results = []
        for name, arrays in cases.items():
            for phase in ("initial", "final"):
                result = evaluate_blink_penalty(
                    arrays["gt"],
                    arrays[phase],
                    arrays["statuses"].tolist(),
                    int(config["fps"]),
                    settings,
                )
                results.append(
                    {
                        "name": name,
                        "phase": phase,
                        "quality": result["quality"]["total"],
                    }
                )
        huber_rows.append({"huber_delta": delta, "results": results})
    return {
        "duration": duration_rows,
        "huber": huber_rows,
        "selection": "fixed_primary_not_selected_from_results",
    }


def verify_probe(
    expectation: str,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    tolerance: float,
) -> list[str]:
    """检查独立反例的语义性质，不以旧 penalty 为真值。"""
    failures = []
    qb, qa = before["quality"]["total"], after["quality"]["total"]
    status = after["structure"]["status"]
    if expectation in {"strict_improvement", "opposite_change"} and not (
        qa is not None and qb is not None and qa < qb
    ):
        failures.append("quality_not_strictly_improved")
    if (
        expectation == "opposite_change"
        and not after["diagnostics"]["adjacent_change_mse"]
        > before["diagnostics"]["adjacent_change_mse"]
    ):
        failures.append("expected_change_conflict_missing")
    if expectation == "small_quality" and not (
        qb == 0 and qa is not None and 0 < qa <= tolerance
    ):
        failures.append("microperturbation_not_small")
    if expectation == "exact" and not (qa == 0 and status == "pass"):
        failures.append("exact_not_zero_and_structurally_passed")
    if expectation == "duration_pass" and status != "pass":
        failures.append("duration_boundary_not_passed")
    if (
        expectation
        in {"duration_fail", "structure_fail", "duration_fail_small_quality"}
        and status != "fail"
    ):
        failures.append("expected_structural_failure_missing")
    if expectation == "duration_fail_small_quality" and not (
        qa is not None and 0 < qa < 0.0001
    ):
        failures.append("threshold_tail_quality_not_small")
    if (
        expectation == "count_pending"
        and after["structure"]["count"]["status"] != "pending_review"
    ):
        failures.append("count_not_pending")
    if expectation == "unknown_structure" and status != "insufficient_evidence":
        failures.append("gap_not_insufficient")
    if expectation == "unknown_quality" and qa is not None:
        failures.append("unknown_quality_scored")
    return failures


def run_probes(
    output: Path, config: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    rows: list[dict[str, Any]] = []
    sensitivity_cases: dict[str, dict[str, np.ndarray]] = {}
    for probe in probes():
        arrays = {
            "gt": probe.ground_truth,
            "initial": probe.before,
            "final": probe.after,
            "statuses": np.asarray(probe.statuses),
        }
        array_path = output / f"probe_{probe.name}.npz"
        np.savez_compressed(
            array_path,
            gt=arrays["gt"],
            initial=arrays["initial"],
            final=arrays["final"],
            statuses=arrays["statuses"],
        )
        pair = evaluate_pair(arrays, config)
        row = {
            "name": probe.name,
            "expectation": probe.expectation,
            "arrays_sha256": sha256(array_path),
            **pair,
        }
        row["verification_failures"] = verify_probe(
            probe.expectation,
            pair["initial"],
            pair["final"],
            float(config["verification"]["absolute_tolerance"]),
        )
        write_json(output / f"probe_{probe.name}.json", row)
        rows.append(row)
        sensitivity_cases[f"probe_{probe.name}"] = arrays
    # 尾块追加正确背景不得改变已有局部错误的分母。
    short_gt = np.full((7, 2), 0.1)
    short_pred = short_gt.copy()
    short_pred[2] = 0.25
    long_gt = np.concatenate((short_gt, np.full((40, 2), 0.1)))
    long_pred = np.concatenate((short_pred, np.full((40, 2), 0.1)))
    short = evaluate_blink_penalty(
        short_gt, short_pred, ["reliable"] * 7, int(config["fps"]), config["settings"]
    )
    long = evaluate_blink_penalty(
        long_gt, long_pred, ["reliable"] * 47, int(config["fps"]), config["settings"]
    )
    errors = (
        []
        if math.isclose(
            short["quality"]["total"],
            long["quality"]["total"],
            abs_tol=float(config["verification"]["absolute_tolerance"]),
            rel_tol=0,
        )
        else ["background_dilution"]
    )
    row = {
        "name": "background_append",
        "initial": short,
        "final": long,
        "verification_failures": errors,
    }
    write_json(output / "probe_background_append.json", row)
    np.savez_compressed(
        output / "probe_background_append.npz",
        short_gt=short_gt,
        short_pred=short_pred,
        long_gt=long_gt,
        long_pred=long_pred,
    )
    rows.append(row)
    return rows, sensitivity_cases


def run_trajectory(
    name: str,
    arrays: Mapping[str, np.ndarray],
    output: Path,
    config: Mapping[str, Any],
    candidate_settings: Mapping[str, Any],
) -> dict[str, Any]:
    """仅复用既有 v4 监督；新评价不进入 backward。"""
    candidate = BlinkDenseOriginalTimeCandidate(
        arrays["gt"], arrays["statuses"].tolist(), candidate_settings
    )
    value = torch.tensor(arrays["initial"], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam(
        [value], lr=float(config["trajectories"]["learning_rate"])
    )
    snapshots: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for step in range(int(config["trajectories"]["steps"]) + 1):
        optimizer.zero_grad()
        loss = candidate(value)
        loss["total"].backward()
        if value.grad is None or not bool(torch.isfinite(value.grad).all()):
            raise ValueError("absent or nonfinite v4 gradient")
        prediction = value.detach().numpy().copy()
        snapshots.append(prediction)
        evaluation = evaluate_blink_penalty(
            arrays["gt"],
            prediction,
            arrays["statuses"].tolist(),
            int(config["fps"]),
            config["settings"],
        )
        residual = value.detach() - torch.tensor(arrays["gt"], dtype=torch.float64)
        rows.append(
            {
                "step": step,
                "losses": {key: float(term.detach()) for key, term in loss.items()},
                "gradient_norm": float(value.grad.norm()),
                "gradient_residual_inner_product": float((value.grad * residual).sum()),
                "evaluation": evaluation,
            }
        )
        if step < int(config["trajectories"]["steps"]):
            optimizer.step()
            with torch.no_grad():
                value.clamp_(0, 1)
    path = output / f"trajectory_{name}.npz"
    np.savez_compressed(
        path,
        gt=arrays["gt"],
        statuses=arrays["statuses"],
        predictions=np.stack(snapshots),
    )
    record = {
        "name": name,
        "scope": "free_curve_v4_supervision_not_model_training",
        "arrays_sha256": sha256(path),
        "steps": rows,
    }
    write_json(output / f"trajectory_{name}.json", record)
    return record


def plot_focus(
    output: Path,
    trajectories: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
) -> None:
    """可审阅的原始曲线，不平滑、不重新对齐。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    focus = (
        "amplitude_change_conflict",
        "threshold_tail_duration",
        "missing_to_closed",
        "duration_over",
    )
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    eye = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    for axis, name in zip(axes.flat, focus):
        with np.load(output / f"probe_{name}.npz", allow_pickle=False) as arrays:
            for field, label in (
                ("gt", "GT"),
                ("initial", "Before"),
                ("final", "After"),
            ):
                axis.plot(arrays[field][:, eye], marker=".", label=label)
            if name == "threshold_tail_duration":
                inset = axis.inset_axes([0.43, 0.44, 0.54, 0.5])
                for field, color in (("gt", "tab:blue"), ("final", "tab:green")):
                    inset.plot(arrays[field][:, eye], marker=".", color=color)
                threshold = float(settings["close_threshold"])
                inset.axhline(threshold, color="gray", linestyle=":")
                inset.set_ylim(threshold - 0.005, threshold + 0.005)
                inset.set_xlim(6, 19)
                inset.tick_params(labelsize=7)
        axis.axhline(
            float(settings["close_threshold"]),
            color="gray",
            linestyle=":",
            label="Detection threshold",
        )
        axis.set_title(name)
        axis.set_xlabel("Original frame")
        axis.set_ylabel("eyeBlinkLeft")
        axis.legend(fontsize=7, loc="upper left")
    figure.savefig(output / "focus_curves.png", dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for trajectory in trajectories:
        for axis, field in zip(axes, ("total", "adjacent_change_mse")):
            values = [
                row["evaluation"]["quality"][field]
                if field == "total"
                else row["evaluation"]["diagnostics"][field]
                for row in trajectory["steps"]
            ]
            axis.plot(values, label=trajectory["name"])
            axis.set_title(field)
            axis.set_xlabel("Optimization step")
            axis.legend()
    figure.savefig(output / "trajectories.png", dpi=150)
    plt.close(figure)


def run_experiment(config: Mapping[str, Any]) -> dict[str, Any]:
    """只写全新目录，先冻结输入与代码再执行，最后复核全部指纹。"""
    config = deepcopy(dict(config))
    output = Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"refusing to reuse output directory: {output}")
    if config["mode"] not in {"development", "frozen"}:
        raise ValueError("mode must be development or frozen")
    canonical = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_penalty_b.yaml"), resolve=True
    )
    assert isinstance(canonical, dict)
    canonical_config = canonical["blink_penalty_b"]
    if config["mode"] == "frozen":
        excluded = {"mode", "output_dir"}
        if {key: value for key, value in config.items() if key not in excluded} != {
            key: value for key, value in canonical_config.items() if key not in excluded
        }:
            raise ValueError("frozen configuration differs from canonical parameters")
    if int(config["threads"]) != 1:
        raise ValueError("one CPU thread required")
    torch.set_num_threads(1)
    torch.manual_seed(int(config["trajectories"]["seed"]))
    protected, reference = collect_reference(config)
    if int(config["fps"]) != reference["reference_fps"]:
        raise ValueError("reference FPS mismatch")
    protocol = Path(config["protocol_path"])
    source_paths = [
        *Path(__file__).parent.glob("*.py"),
        *Path("tests").glob("test_blink_penalty_b*.py"),
        Path("configs/training/blink_penalty_b.yaml"),
        protocol,
        Path("docs/plans/blink-penalty-b-design.md"),
    ]
    source_hashes = {str(path.resolve()): sha256(path) for path in source_paths}
    reference_directory = Path(config["reference_dir"])
    cases = {
        spec.name: read_arrays(reference_directory / f"{spec.name}.npz")
        for spec in FIXTURE_SPECS
    }
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "frozen.json",
        {
            "config": config,
            "reference": reference,
            "protected_sha256": protected,
            "source_sha256": source_hashes,
            "scope": "evaluation_experiment_not_production_acceptance",
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": str(torch.__version__),
                "hydra": hydra.__version__,
                "device": "cpu",
                "torch_threads": torch.get_num_threads(),
            },
        },
    )
    rows: list[dict[str, Any]] = []
    for name, arrays in cases.items():
        row = {
            "name": name,
            "input_sha256": sha256(reference_directory / f"{name}.npz"),
            **evaluate_pair(arrays, config),
        }
        write_json(output / f"reference_{name}.json", row)
        rows.append(row)
    probe_rows, probe_cases = run_probes(output, config)
    sensitivity = run_sensitivity({**cases, **probe_cases}, config)
    write_json(output / "sensitivity.json", sensitivity)
    old_config = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_candidate_v4.yaml"), resolve=True
    )
    assert isinstance(old_config, dict)
    candidate_settings = old_config["blink_candidate_v4"]["candidate"]
    trajectories = [
        run_trajectory(name, cases[name], output, config, candidate_settings)
        for name in config["trajectories"]["cases"]
    ]
    plot_focus(output, trajectories, config["settings"])
    contradictions = []
    reference_directions: Counter[str] = Counter()
    tolerance = float(config["verification"]["absolute_tolerance"])
    for row in rows:
        before, after = row["initial"], row["final"]
        direction = change_direction(before, after, tolerance)
        reference_directions[direction] += 1
        if direction == "opposite":
            contradictions.append(row["name"])
    trajectory_conflicts = []
    trajectory_directions: Counter[str] = Counter()
    per_trajectory_directions: dict[str, dict[str, int]] = {}
    for trajectory in trajectories:
        directions: Counter[str] = Counter()
        for before, after in zip(trajectory["steps"], trajectory["steps"][1:]):
            b, a = before["evaluation"], after["evaluation"]
            direction = change_direction(b, a, tolerance)
            directions[direction] += 1
            trajectory_directions[direction] += 1
            dq = a["quality"]["total"] - b["quality"]["total"]
            dc = (
                a["diagnostics"]["adjacent_change_mse"]
                - b["diagnostics"]["adjacent_change_mse"]
            )
            if direction == "opposite":
                trajectory_conflicts.append(
                    {
                        "name": trajectory["name"],
                        "step": after["step"],
                        "quality_delta": dq,
                        "change_delta": dc,
                    }
                )
        per_trajectory_directions[trajectory["name"]] = dict(directions)
    changes = changed_files({**protected, **source_hashes})
    failures = [
        {"name": row["name"], "failures": row["verification_failures"]}
        for row in probe_rows
        if row["verification_failures"]
    ]
    bytes_used = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    summary = {
        "status": "completed"
        if not changes and not failures
        else "verification_failed",
        "mode": config["mode"],
        "reference": reference,
        "reference_case_count": len(rows),
        "probe_count": len(probe_rows),
        "rates": {
            phase: summarize_rates([row[phase] for row in rows])
            for phase in ("initial", "final")
        },
        "quality_change_opposite_reference_cases": contradictions,
        "quality_change_opposite_trajectory_steps": trajectory_conflicts,
        "quality_change_directions": {
            "reference_pair_denominator": len(rows),
            "reference": dict(reference_directions),
            "trajectory_step_denominator": sum(trajectory_directions.values()),
            "trajectories": dict(trajectory_directions),
            "per_trajectory": per_trajectory_directions,
            "absolute_tolerance": tolerance,
        },
        "probe_failures": failures,
        "changed_files": changes,
        "frozen_sha256": sha256(output / "frozen.json"),
        "wall_seconds": time.monotonic() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "output_bytes_before_summary": bytes_used,
        "quality_acceptance": "not_calibrated",
        "production_admission": False,
    }
    if bytes_used > int(config["verification"]["maximum_output_bytes"]):
        summary["status"] = "resource_budget_exceeded"
    write_json(output / "summary.json", summary)
    return summary


@hydra.main(config_path="../../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    resolved = OmegaConf.to_container(cfg.training.blink_penalty_b, resolve=True)
    if not isinstance(resolved, dict):
        raise ValueError("expected blink_penalty_b config mapping")
    result = run_experiment({str(key): value for key, value in resolved.items()})
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "reference_case_count",
                    "probe_count",
                    "wall_seconds",
                    "changed_files",
                    "probe_failures",
                )
            },
            ensure_ascii=False,
        )
    )
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
