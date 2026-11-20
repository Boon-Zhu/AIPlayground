"""真正重跑全部候选优化，再按方案 B 预冻结规则检查；不自动宣告采用。"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import platform
import resource
import subprocess
import time
from typing import Any, Mapping, Sequence

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch

from scripts.experiments.blink_candidate_v2.fixtures import (
    FIXTURE_SPECS,
    fixture,
    fixture_spec,
)
from scripts.experiments.blink_candidate_v3.runner import (
    _gradient_record,
    _jsonable,
    _numbers,
    _ordinary_error,
    _window_record,
)
from scripts.experiments.blink_candidate_v4.candidate import (
    BlinkDenseOriginalTimeCandidate,
)
from scripts.experiments.blink_penalty_b.evaluator import evaluate_blink_penalty
from scripts.experiments.blink_penalty_b.runner import (
    change_direction,
    changed_files,
    read_arrays,
    sha256,
    summarize_rates,
    write_json,
)
from src.blendshape import BLENDSHAPE_NAMES
from src.data.blink_references import (
    BlinkDetectionSettings,
    build_blink_source_reference,
)
from src.inference.blink_evaluation import (
    BlinkEvaluationProtocol,
    evaluate_blink_source,
)


def load_mapping(path: str, key: str) -> dict[str, Any]:
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(raw, dict) or not isinstance(raw.get(key), dict):
        raise ValueError(f"missing configuration mapping: {key}")
    return {str(name): value for name, value in raw[key].items()}


def protected_reference(
    config: Mapping[str, Any],
) -> tuple[dict[str, str], dict[str, Any]]:
    """绑定已提交的 v4 与方案 B 历史链，不涉及无关未跟踪报告。"""
    v4_dir = Path(config["candidate_reference_dir"])
    b_dir = Path(config["evaluation_reference_dir"])
    v4_frozen, b_frozen = v4_dir / "frozen.json", b_dir / "frozen.json"
    if sha256(v4_frozen) != config["candidate_reference_sha256"]:
        raise ValueError("v4 frozen reference mismatch")
    if sha256(b_frozen) != config["evaluation_reference_sha256"]:
        raise ValueError("scheme B frozen reference mismatch")
    v4 = json.loads(v4_frozen.read_text())
    scheme_b = json.loads(b_frozen.read_text())
    protected = {
        **v4["source_sha256"],
        **v4["comparison_reference"]["file_sha256"],
        **scheme_b["protected_sha256"],
        **scheme_b["source_sha256"],
    }
    changes = changed_files(protected)
    if changes:
        raise ValueError(f"bound historical files changed: {changes}")
    for directory in (v4_dir, b_dir):
        for path in directory.iterdir():
            if path.is_file():
                protected[str(path.resolve())] = sha256(path)
    return protected, {
        "protected_file_count": len(protected),
        "v4_frozen_sha256": sha256(v4_frozen),
        "scheme_b_frozen_sha256": sha256(b_frozen),
    }


def check_resources(config: Mapping[str, Any]) -> dict[str, Any]:
    """宿主空间为执行前只读实测；运行时再核对可用内存。"""
    limits = config["resources"]
    evidence = json.loads(Path(config["resource_evidence_path"]).read_text())
    if evidence["windows_host_query"]["Free"] != limits["host_free_bytes"]:
        raise ValueError("D12 host observation and configured budget differ")
    if int(limits["host_free_bytes"]) < int(limits["disk_budget_bytes"]):
        raise ValueError("D12 Windows host disk budget unavailable")
    memory = {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
    }
    if memory["MemAvailable"] < int(limits["minimum_mem_available_bytes"]):
        raise ValueError("D12 available memory below predeclared minimum")
    return {
        **dict(limits),
        "runtime_mem_available_bytes": memory["MemAvailable"],
        "disk_margin_bytes": int(limits["host_free_bytes"])
        - int(limits["disk_budget_bytes"]),
        "memory_margin_bytes": memory["MemAvailable"]
        - int(limits["memory_budget_bytes"]),
        "parallelism": "one CPU worker; tests and optimization sequential; no model/GPU/checkpoint",
        "host_observation": evidence["windows_host_query"],
    }


def audit_snapshots(
    snapshots: np.ndarray, initial: np.ndarray, statuses: Sequence[str]
) -> dict[str, Any]:
    eyes = [BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]
    other = [index for index in range(initial.shape[1]) if index not in eyes]
    unreliable = np.asarray([status != "reliable" for status in statuses], dtype=bool)
    return {
        "count": len(snapshots),
        "initial_matches": bool(np.array_equal(snapshots[0], initial)),
        "finite": bool(np.isfinite(snapshots).all()),
        "in_range": bool(np.all((snapshots >= 0) & (snapshots <= 1))),
        "non_eye_unchanged": bool(
            np.all(snapshots[:, :, other] == initial[None, :, other])
        ),
        "unreliable_unchanged": bool(
            np.all(snapshots[:, unreliable] == initial[None, unreliable])
        ),
        "any_state_changed": bool(np.any(snapshots != initial[None])),
    }


def clean_structure_pass(result: Mapping[str, Any]) -> bool:
    structure = result["structure"]
    return structure["status"] == "pass" and not any(
        structure[key] for key in ("failures", "pending", "unknown")
    )


def optimize_case(
    name: str,
    gt: np.ndarray,
    initial_prediction: np.ndarray,
    statuses: list[str],
    legacy: Mapping[str, Any],
    evaluation_settings: Mapping[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    """直接执行120步的既有v4目标，并保存121个真实预测状态。"""
    spec = fixture_spec(name)
    torch.manual_seed(int(legacy["optimization"]["seed"]))
    candidate = BlinkDenseOriginalTimeCandidate(gt, statuses, legacy["candidate"])
    fps = int(legacy["fixtures"]["fps"])
    source = build_blink_source_reference(
        clip_id=name,
        sequence=gt,
        evidence_statuses=statuses,
        fps=fps,
        settings=BlinkDetectionSettings(**legacy["detection"]),
        rule_version=str(legacy["version"]),
    )
    old_protocol = BlinkEvaluationProtocol(**legacy["evaluation"])
    initial_hard = evaluate_blink_source(
        gt,
        initial_prediction,
        source=source,
        evidence_statuses=statuses,
        protocol=old_protocol,
    )
    value = torch.tensor(initial_prediction, dtype=torch.float64, requires_grad=True)
    initial_losses = candidate(value)
    initial_numbers = _numbers(initial_losses)
    initial_diagnostics = _jsonable(candidate.last_diagnostics)
    initial_gradient = _gradient_record(
        torch.autograd.grad(initial_losses["total"], value)[0], statuses
    )
    exact_float32 = None
    perturbation_total = None
    if spec.check == "stable":
        value32 = torch.tensor(
            initial_prediction, dtype=torch.float32, requires_grad=True
        )
        loss32 = candidate(value32)
        gradient32 = torch.autograd.grad(loss32["total"], value32)[0]
        exact_float32 = {
            "total": float(loss32["total"].detach()),
            "gradient_maximum": float(gradient32.abs().max()),
        }
        perturbation = torch.zeros_like(value)
        for eye in ("eyeBlinkLeft", "eyeBlinkRight"):
            perturbation[:, BLENDSHAPE_NAMES.index(eye)] = torch.randn(
                len(value), dtype=value.dtype
            )
        reliable = torch.tensor([status == "reliable" for status in statuses])
        perturbation[~reliable] = 0
        changed = (
            value.detach()
            + float(legacy["fixtures"]["perturbation_scale"]) * perturbation
        ).clamp(0, 1)
        perturbation_total = float(candidate(changed)["total"].detach())
    optimizer = torch.optim.Adam(
        [value], lr=float(legacy["optimization"]["learning_rate"])
    )
    history: list[dict[str, Any]] = []
    snapshots: list[np.ndarray] = []
    steps = int(legacy["optimization"]["steps"])
    started = time.monotonic()
    for step in range(steps + 1):
        optimizer.zero_grad()
        losses = candidate(value)
        losses["total"].backward()
        if value.grad is None:
            raise ValueError("missing gradient")
        gradient = _gradient_record(value.grad, statuses)
        if (
            not gradient["finite"]
            or gradient["unknown_maximum"] != 0
            or gradient["other_channel_maximum"] != 0
        ):
            raise ValueError(f"invalid gradient at step {step}")
        prediction = value.detach().numpy().copy()
        snapshots.append(prediction)
        evaluation = evaluate_blink_penalty(
            gt, prediction, statuses, fps, evaluation_settings
        )
        history.append(
            {
                "step": step,
                "losses": _numbers(losses),
                "gradient": gradient,
                "evaluation": evaluation,
            }
        )
        if step < steps:
            optimizer.step()
            with torch.no_grad():
                value.clamp_(0, 1)
    final_prediction = snapshots[-1]
    final_hard = evaluate_blink_source(
        gt,
        final_prediction,
        source=source,
        evidence_statuses=statuses,
        protocol=old_protocol,
    )
    final_diagnostics = _jsonable(candidate.last_diagnostics)
    windows = _window_record(candidate, final_prediction, legacy)
    return {
        "name": name,
        "status": "completed",
        "check": spec.check,
        "elapsed_seconds": time.monotonic() - started,
        "updates": steps,
        "snapshot_count": len(snapshots),
        "initial_losses": initial_numbers,
        "final_losses": history[-1]["losses"],
        "initial_gradient": initial_gradient,
        "final_gradient": history[-1]["gradient"],
        "initial_diagnostics": initial_diagnostics,
        "final_diagnostics": final_diagnostics,
        "exact_float32": exact_float32,
        "perturbation_total": perturbation_total,
        "initial_legacy_hard": initial_hard,
        "final_legacy_hard": final_hard,
        "initial_ordinary_error": _ordinary_error(gt, initial_prediction, statuses),
        "final_ordinary_error": _ordinary_error(gt, final_prediction, statuses),
        "initial": history[0]["evaluation"],
        "final": history[-1]["evaluation"],
        "history": history,
        "windows": windows,
    }, np.stack(snapshots)


def case_failures(
    row: Mapping[str, Any], config: Mapping[str, Any], legacy: Mapping[str, Any]
) -> list[str]:
    """按固定分组检查新B质量/结构，不由旧混合hard罚控制新决定。"""
    name = str(row["name"])
    spec = fixture_spec(name)
    if row["status"] != "completed":
        return [f"{name}: execution_error"]
    failures: list[str] = []
    if row["check"] != spec.check:
        failures.append(f"{name}: fixture_group_changed")
    required_numbers = [
        row["initial_losses"]["total"],
        row["final_losses"]["total"],
        row["initial_ordinary_error"],
        row["final_ordinary_error"],
    ]
    if row["exact_float32"] is not None:
        required_numbers.extend(row["exact_float32"].values())
    if row["perturbation_total"] is not None:
        required_numbers.append(row["perturbation_total"])
    if any(not math.isfinite(float(value)) for value in required_numbers):
        failures.append(f"{name}: nonfinite_candidate_diagnostic")
    tolerance = float(config["acceptance"]["quality_numerical_tolerance"])
    initial, final = row["initial"], row["final"]
    qi, qf = initial["quality"]["total"], final["quality"]["total"]
    if any(value is not None and not math.isfinite(float(value)) for value in (qi, qf)):
        failures.append(f"{name}: nonfinite_quality")
    if (
        row["updates"] != int(legacy["optimization"]["steps"])
        or row["snapshot_count"] != int(legacy["optimization"]["steps"]) + 1
    ):
        failures.append(f"{name}: optimization_budget_mismatch")
    audit = row["snapshot_audit"]
    if audit["count"] != int(legacy["optimization"]["steps"]) + 1 or not all(
        audit[key]
        for key in (
            "initial_matches",
            "finite",
            "in_range",
            "non_eye_unchanged",
            "unreliable_unchanged",
        )
    ):
        failures.append(f"{name}: snapshot_contract")
    if (
        row["history_steps"] != list(range(int(legacy["optimization"]["steps"]) + 1))
        or not row["all_step_gradients_valid"]
    ):
        failures.append(f"{name}: per_step_contract")
    for key in ("initial_gradient", "final_gradient"):
        gradient = row[key]
        if (
            not gradient["finite"]
            or any(
                not math.isfinite(float(gradient[key]))
                for key in (
                    "norm",
                    "maximum",
                    "unknown_maximum",
                    "other_channel_maximum",
                )
            )
            or gradient["unknown_maximum"] != 0
            or gradient["other_channel_maximum"] != 0
        ):
            failures.append(f"{name}: {key}_contract")
    planned_windows = row["windows"]["plan"]["windows"]
    window_outputs = row["windows"]["independent_window_outputs"]
    expected_bounds = [
        (item["start_frame"], item["end_frame"]) for item in planned_windows
    ]
    actual_bounds = [
        (item["start_frame"], item["end_frame"]) for item in window_outputs
    ]
    if (
        not row["windows"]["plan"]["coverage_complete"]
        or not planned_windows
        or actual_bounds != expected_bounds
        or any(
            not item["gradient_finite"]
            or "total" not in item["losses"]
            or any(not math.isfinite(float(value)) for value in item["losses"].values())
            for item in window_outputs
        )
    ):
        failures.append(f"{name}: window_contract")
    if qi is not None and qf is not None and qf > qi + tolerance:
        failures.append(f"{name}: quality_regression")
    if spec.check in {"hard_improvement", "ordinary_improvement"}:
        if qi is None or qf is None or qi - qf <= tolerance:
            failures.append(f"{name}: quality_not_improved")
        if not clean_structure_pass(final):
            failures.append(f"{name}: final_structure_not_pass")
        if row["initial_gradient"]["norm"] <= 0:
            failures.append(f"{name}: absent_initial_correction_gradient")
        if not audit["any_state_changed"]:
            failures.append(f"{name}: no_actual_update")
    if spec.check == "stable":
        exact_tolerance = float(legacy["acceptance"]["exact_float64_tolerance"])
        for key, gradient_key in (
            ("initial_losses", "initial_gradient"),
            ("final_losses", "final_gradient"),
        ):
            if (
                abs(row[key]["total"]) > exact_tolerance
                or row[gradient_key]["maximum"] > exact_tolerance
            ):
                failures.append(f"{name}: exact_fixed_point")
        check32 = row["exact_float32"]
        if check32 is None or max(
            abs(check32["total"]), check32["gradient_maximum"]
        ) > float(legacy["acceptance"]["exact_float32_tolerance"]):
            failures.append(f"{name}: float32_fixed_point")
        if (
            row["perturbation_total"] is None
            or row["perturbation_total"] + exact_tolerance
            < row["initial_losses"]["total"]
        ):
            failures.append(f"{name}: perturbation_below_exact")
        if qi is None or qf is None or not clean_structure_pass(final):
            failures.append(f"{name}: exact_evaluation_contract")
    if name == "unknown_boundary":
        if any(
            item["structure"]["status"] != "insufficient_evidence"
            for item in (initial, final)
        ):
            failures.append(f"{name}: unknown_boundary_not_unknown")
        if qi is None or qf is None or final["structure"]["failures"]:
            failures.append(f"{name}: reliable_local_contract")
    if spec.check == "ordinary_improvement":
        if row["initial_ordinary_error"] - row["final_ordinary_error"] <= float(
            legacy["acceptance"]["numerical_tolerance"]
        ):
            failures.append(f"{name}: ordinary_error_not_improved")
        if row["initial_losses"]["extra"] != 0 or row["final_losses"]["extra"] != 0:
            failures.append(f"{name}: subthreshold_event_penalty")
    if spec.check == "unknown":
        if any(
            row[key]["total"] != 0 for key in ("initial_losses", "final_losses")
        ) or any(
            row[key]["maximum"] != 0 for key in ("initial_gradient", "final_gradient")
        ):
            failures.append(f"{name}: unknown_loss_or_gradient")
        if (
            qi is not None
            or qf is not None
            or any(
                item["structure"]["status"] != "insufficient_evidence"
                for item in (initial, final)
            )
        ):
            failures.append(f"{name}: unknown_evaluation_contract")
        if audit["any_state_changed"]:
            failures.append(f"{name}: unknown_prediction_updated")
    return failures


def aggregate_failures(
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    legacy: Mapping[str, Any],
) -> list[str]:
    names = [str(row["name"]) for row in rows]
    if names != [spec.name for spec in FIXTURE_SPECS]:
        return ["complete_ordered_25_fixture_registry_required"]
    failures = [
        failure for row in rows for failure in case_failures(row, config, legacy)
    ]
    by_name = {str(row["name"]): row for row in rows}
    ranking_names = ("extra_one", "missing", "extra_two")
    if all(by_name[name]["status"] == "completed" for name in ranking_names):
        candidate_ranking = [
            by_name[name]["initial_losses"]["rank_score"] for name in ranking_names
        ]
        structure_ranking = [
            by_name[name]["initial"]["structure"]["severity"] for name in ranking_names
        ]
        if not candidate_ranking[0] < candidate_ranking[1] < candidate_ranking[2]:
            failures.append("candidate_count_ordering")
        if (
            any(value is None for value in structure_ranking)
            or not structure_ranking[0] < structure_ranking[1] < structure_ranking[2]
        ):
            failures.append("structure_count_ordering")
    else:
        failures.append("count_ordering_unavailable")
    return failures


def plot_cases(
    output: Path, names: Sequence[str], threshold: float, prefix: str
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    left, right = (
        BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")
    )
    for page in range((len(names) + 4) // 5):
        subset = names[page * 5 : (page + 1) * 5]
        fig, axes = plt.subplots(
            len(subset),
            2,
            figsize=(12, 2.3 * len(subset)),
            squeeze=False,
            constrained_layout=True,
        )
        for row, name in enumerate(subset):
            with np.load(output / f"{name}.npz", allow_pickle=False) as arrays:
                for column, eye in enumerate((left, right)):
                    axis = axes[row, column]
                    axis.plot(arrays["gt"][:, eye], color="black", label="GT")
                    axis.plot(
                        arrays["initial"][:, eye], color="tab:orange", label="Initial"
                    )
                    axis.plot(
                        arrays["final"][:, eye], color="tab:green", label="Fresh final"
                    )
                    axis.axhline(threshold, color="gray", linestyle=":")
                    axis.set_title(f"{name}: {'L' if column == 0 else 'R'}")
                    axis.legend(fontsize=7)
        fig.savefig(output / f"{prefix}_{page + 1:02d}.png", dpi=130)
        plt.close(fig)


def run_experiment(config: Mapping[str, Any]) -> dict[str, Any]:
    output = Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"refusing to overwrite output: {output}")
    if config["mode"] not in {"development", "frozen"}:
        raise ValueError("invalid run mode")
    canonical = load_mapping(
        "configs/training/blink_candidate_v4_penalty_b.yaml",
        "blink_candidate_v4_penalty_b",
    )
    if config["mode"] == "frozen":
        excluded = {"mode", "output_dir"}
        if {k: v for k, v in config.items() if k not in excluded} != {
            k: v for k, v in canonical.items() if k not in excluded
        }:
            raise ValueError("frozen parameters differ from canonical configuration")
    if list(config["fixture_names"]) != [spec.name for spec in FIXTURE_SPECS]:
        raise ValueError("complete ordered 25-fixture registry required")
    if int(config["threads"]) != 1:
        raise ValueError("one CPU thread required")
    d12 = check_resources(config)
    protected, reference = protected_reference(config)
    legacy = load_mapping(str(config["candidate_config_path"]), "blink_candidate_v4")
    scheme_b = load_mapping(str(config["evaluation_config_path"]), "blink_penalty_b")
    names = list(config["fixture_names"])
    prepared: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    inputs: dict[str, Any] = {}
    for name in names:
        gt, prediction, statuses = fixture(name, legacy)
        path = Path(config["candidate_reference_dir"]) / f"{name}.npz"
        old = read_arrays(path)
        if (
            not np.array_equal(gt, old["gt"])
            or not np.array_equal(prediction, old["initial"])
            or statuses != old["statuses"].tolist()
        ):
            raise ValueError(f"fresh fixture differs from frozen inputs: {name}")
        prepared[name] = (gt, prediction, statuses)
        inputs[name] = {
            "reference_arrays_sha256": sha256(path),
            "group": fixture_spec(name).check,
        }
    paths = [
        *Path(__file__).parent.glob("*.py"),
        *Path("tests").glob("test_blink_candidate_v4_penalty_b*.py"),
        Path("configs/training/blink_candidate_v4_penalty_b.yaml"),
        Path(config["protocol_path"]),
        Path(config["resource_evidence_path"]),
    ]
    source_hashes = {str(path.resolve()): sha256(path) for path in paths}
    torch.set_num_threads(1)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "frozen.json",
        {
            "config": dict(config),
            "candidate_config": legacy,
            "evaluation_settings": scheme_b["settings"],
            "inputs": inputs,
            "reference": reference,
            "protected_sha256": protected,
            "source_sha256": source_hashes,
            "git_head": commit,
            "D12": d12,
            "environment": {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "threads": torch.get_num_threads(),
            },
            "scope": "fresh_25_fixture_v4_optimization_with_scheme_b_evaluation_not_unseen_validation",
        },
    )
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    directions: Counter[str] = Counter()
    for name in names:
        gt, prediction, statuses = prepared[name]
        array_path = output / f"{name}.npz"
        np.savez_compressed(
            array_path, gt=gt, initial=prediction, statuses=np.asarray(statuses)
        )
        try:
            row, snapshots = optimize_case(
                name, gt, prediction, statuses, legacy, scheme_b["settings"]
            )
            row["snapshot_audit"] = audit_snapshots(snapshots, prediction, statuses)
            row["history_steps"] = [item["step"] for item in row["history"]]
            row["all_step_gradients_valid"] = all(
                item["gradient"]["finite"]
                and item["gradient"]["unknown_maximum"] == 0
                and item["gradient"]["other_channel_maximum"] == 0
                for item in row["history"]
            )
            np.savez_compressed(
                array_path,
                gt=gt,
                initial=prediction,
                final=snapshots[-1],
                predictions=snapshots,
                statuses=np.asarray(statuses),
            )
            old = read_arrays(Path(config["candidate_reference_dir"]) / f"{name}.npz")
            row["final_vs_prior_v4_maximum_difference"] = float(
                np.max(np.abs(snapshots[-1] - old["final"]))
            )
            row["quality_change_conflicts"] = []
            for before, after in zip(row["history"], row["history"][1:]):
                direction = change_direction(
                    before["evaluation"],
                    after["evaluation"],
                    float(config["acceptance"]["quality_numerical_tolerance"]),
                )
                directions[direction] += 1
                if direction == "opposite":
                    row["quality_change_conflicts"].append(
                        {
                            "step": after["step"],
                            "quality_delta": after["evaluation"]["quality"]["total"]
                            - before["evaluation"]["quality"]["total"],
                            "adjacent_change_mse_delta": after["evaluation"][
                                "diagnostics"
                            ]["adjacent_change_mse"]
                            - before["evaluation"]["diagnostics"][
                                "adjacent_change_mse"
                            ],
                        }
                    )
            del snapshots
        except Exception as error:
            row = {
                "name": name,
                "status": "execution_error",
                "exception_type": type(error).__name__,
                "message": str(error),
            }
        row["arrays_sha256"] = sha256(array_path)
        write_json(output / f"{name}.json", row)
        rows.append({key: value for key, value in row.items() if key != "history"})
        print(json.dumps({"fixture": name, "status": row["status"]}), flush=True)
    if all(row["status"] == "completed" for row in rows):
        plot_cases(
            output, names, float(scheme_b["settings"]["close_threshold"]), "all_cases"
        )
        plot_cases(
            output,
            ("shifted", "missing_eye", "bilateral_offset_missing", "all_closed"),
            float(scheme_b["settings"]["close_threshold"]),
            "focus",
        )
    failures = aggregate_failures(rows, config, legacy)
    changes = changed_files({**protected, **source_hashes})
    output_bytes = sum(
        path.stat().st_size for path in output.iterdir() if path.is_file()
    )
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    execution_errors = [row["name"] for row in rows if row["status"] != "completed"]
    integrity_failures = ["bound_files_changed"] if changes else []
    if output_bytes > int(config["resources"]["disk_budget_bytes"]):
        integrity_failures.append("disk_budget_exceeded")
    if peak_rss * 1024 > int(config["resources"]["memory_budget_bytes"]):
        integrity_failures.append("memory_budget_exceeded")
    valid_rows = [row for row in rows if row["status"] == "completed"]
    summary = {
        "status": "implementation_error"
        if execution_errors or integrity_failures
        else (
            "frozen_fixture_checks_pass"
            if not failures and config["mode"] == "frozen"
            else "fixture_checks_failed"
            if failures
            else "development_checks_pass"
        ),
        "mode": config["mode"],
        "candidate": legacy["version"],
        "evaluation": scheme_b["version"],
        "fixture_count": len(rows),
        "completed_fixture_count": len(valid_rows),
        "updates_per_case": int(legacy["optimization"]["steps"]),
        "snapshot_count_per_case": int(legacy["optimization"]["steps"]) + 1,
        "failures": failures,
        "execution_errors": execution_errors,
        "integrity_failures": integrity_failures,
        "changed_files": changes,
        "rates": {
            phase: summarize_rates([row[phase] for row in valid_rows])
            for phase in ("initial", "final")
        },
        "quality_change_directions": dict(directions),
        "trajectory_update_denominator": sum(directions.values()),
        "frozen_sha256": sha256(output / "frozen.json"),
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": peak_rss,
        "output_bytes_before_summary": output_bytes,
        "independent_acceptance_required": True,
        "production_admission": False,
        "scope": "synthetic_candidate_admissibility_not_model_or_production_acceptance",
    }
    write_json(output / "summary.json", summary)
    return summary


@hydra.main(config_path="../../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    raw = OmegaConf.to_container(
        cfg.training.blink_candidate_v4_penalty_b, resolve=True
    )
    if not isinstance(raw, dict):
        raise ValueError("expected configuration mapping")
    result = run_experiment({str(key): value for key, value in raw.items()})
    print(json.dumps(result, ensure_ascii=False))
    if result["status"] == "implementation_error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
