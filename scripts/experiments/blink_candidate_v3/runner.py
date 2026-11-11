"""先绑定协议与输入指纹，再单进程运行 v3 合成曲线优化验证。"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any, Mapping, Protocol, Sequence

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch

from scripts.experiments.blink_candidate_v2.fixtures import (
    FIXTURE_SPECS,
    fixture,
    fixture_spec,
)
from scripts.experiments.blink_candidate_v2.windows import EventSupport
from scripts.experiments.blink_candidate_v3.windows import plan_blink_windows
from src.blendshape import BLENDSHAPE_NAMES
from src.data.blink_references import (
    BlinkDetectionSettings,
    build_blink_source_reference,
)
from src.inference.blink_evaluation import (
    BlinkEvaluationProtocol,
    evaluate_blink_source,
)


class Candidate(Protocol):
    """运行器消费候选的显式源片段及独立窗口接口。"""

    last_diagnostics: dict[str, Any]

    def __call__(self, prediction: torch.Tensor) -> dict[str, torch.Tensor]: ...

    def event_supports(self) -> tuple[EventSupport, ...]: ...

    def evaluate_window(
        self,
        prediction: torch.Tensor,
        start_frame: int,
        *,
        event_weights: Mapping[str, float],
        frame_weights: Sequence[float],
        pair_weights: Sequence[float],
    ) -> dict[str, torch.Tensor]: ...


def _build_candidate(
    gt: np.ndarray, statuses: list[str], settings: Mapping[str, Any]
) -> Candidate:
    module = importlib.import_module("scripts.experiments.blink_candidate_v3.candidate")
    return module.BlinkOriginalTimeCandidate(gt, statuses, settings)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        _jsonable(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ).encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(_json_bytes(value))


def _numbers(losses: Mapping[str, torch.Tensor]) -> dict[str, float]:
    numbers = {key: float(value.detach()) for key, value in losses.items()}
    if not all(math.isfinite(value) for value in numbers.values()):
        raise ValueError("nonfinite loss component")
    return numbers


def _array_record(values: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(values)
    return {
        "shape": list(contiguous.shape),
        "dtype": str(contiguous.dtype),
        "sha256": _sha(contiguous.tobytes()),
    }


def _source_paths(protocol: Path) -> list[Path]:
    root = Path(__file__).resolve().parents[3]
    paths = list(Path(__file__).parent.glob("*.py"))
    paths.extend(
        root / relative
        for relative in (
            "configs/training/blink_candidate_v3.yaml",
            "scripts/experiments/blink_candidate/run.py",
            "scripts/experiments/blink_candidate_v2/fixtures.py",
            "scripts/experiments/blink_candidate_v2/geometry.py",
            "scripts/experiments/blink_candidate_v2/windows.py",
            "scripts/experiments/blink_candidate/candidate.py",
            "src/blendshape.py",
            "src/data/blink_references.py",
            "src/data/missing_evidence.py",
            "src/data/fingerprints.py",
            "src/data/key_state_anchors.py",
            "src/inference/blink_evaluation.py",
            "docs/plans/blink-candidate-v3-design.md",
        )
    )
    # Review prose may be finalized after execution; bind executable tests here,
    # and let the final acceptance report bind the separately finished review.
    paths.extend((root / "tests").glob("test_blink_candidate_v3*.py"))
    paths.append(protocol)
    return sorted(set(path.resolve() for path in paths))


def _reference_record(
    config: Mapping[str, Any],
    prepared: Mapping[str, tuple[np.ndarray, np.ndarray, list[str]]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """核实原 v2 冻结输入、源码与输出链；不重跑、不改写历史结果。"""
    settings = config["comparison"]
    directory = Path(str(settings["reference_dir"]))
    frozen_path = directory / "frozen.json"
    frozen_sha = _sha(frozen_path.read_bytes())
    if frozen_sha != settings["reference_frozen_sha256"]:
        raise ValueError("v2 reference frozen fingerprint mismatch")
    frozen = json.loads(frozen_path.read_text())
    if frozen.get("mode") != "frozen":
        raise ValueError("v2 reference must be a frozen experiment")
    decision_path = directory / "decision.json"
    decision = json.loads(decision_path.read_text())
    if decision.get("frozen_sha256") != frozen_sha or decision.get("changed_files"):
        raise ValueError(
            "v2 reference decision is not bound to unchanged frozen inputs"
        )
    for source, fingerprint in frozen["source_sha256"].items():
        if _sha(Path(source).read_bytes()) != fingerprint:
            raise ValueError(f"v2 frozen source changed: {source}")
    for section in ("detection", "evaluation", "fixtures"):
        actual = dict(config[section])
        expected = dict(frozen["config"][section])
        if section == "fixtures":
            actual.pop("variants", None)
            expected.pop("variants", None)
        if _json_bytes(actual) != _json_bytes(expected):
            raise ValueError(f"v2 reference {section} configuration mismatch")
    files = [frozen_path, decision_path]
    files.extend(Path(source) for source in frozen["source_sha256"])
    rows: dict[str, dict[str, Any]] = {}
    for spec in FIXTURE_SPECS:
        name = spec.name
        record_path = directory / f"{name}.json"
        array_path = directory / f"{name}.npz"
        row = json.loads(record_path.read_text())
        if row.get("name") != name or row.get("status") != "completed":
            raise ValueError(f"v2 reference case incomplete: {name}")
        if row.get("arrays_sha256") != _sha(array_path.read_bytes()):
            raise ValueError(f"v2 reference arrays fingerprint mismatch: {name}")
        with np.load(array_path, allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        if set(arrays) != {"gt", "initial", "final", "statuses"}:
            raise ValueError(f"v2 reference arrays incomplete: {name}")
        inputs = frozen["inputs"][name]
        for key in ("gt", "initial"):
            if _array_record(arrays[key]) != inputs[key]:
                raise ValueError(f"v2 reference input changed: {name}/{key}")
        statuses = arrays["statuses"].tolist()
        if _sha(_json_bytes(statuses)) != inputs["statuses_sha256"]:
            raise ValueError(f"v2 reference statuses changed: {name}")
        if (
            arrays["final"].shape != arrays["gt"].shape
            or not np.isfinite(arrays["final"]).all()
            or np.any((arrays["final"] < 0) | (arrays["final"] > 1))
        ):
            raise ValueError(f"v2 reference final arrays invalid: {name}")
        if name in prepared:
            gt, initial, current_statuses = prepared[name]
            if (
                _array_record(gt) != inputs["gt"]
                or _array_record(initial) != inputs["initial"]
                or _sha(_json_bytes(current_statuses)) != inputs["statuses_sha256"]
            ):
                raise ValueError(f"v3 inputs differ from frozen v2: {name}")
        rows[name] = row
        files.extend((record_path, array_path))
    return {
        "reference_dir": str(directory.resolve()),
        "frozen_sha256": frozen_sha,
        "input_fingerprints_match": True,
        "source_fingerprints_match": True,
        "file_sha256": {str(path.resolve()): _sha(path.read_bytes()) for path in files},
    }, rows


def _comparison_record(
    rows: Sequence[Mapping[str, Any]],
    reference_rows: Mapping[str, Mapping[str, Any]],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    """只比较定义相同的独立指标，不横比两个公式的 soft total。"""
    compared = []
    for row in rows:
        name = str(row["name"])
        old = reference_rows[name]
        record: dict[str, Any] = {"name": name, "status": row["status"]}
        for label, result in (("v2", old), ("v3", row)):
            hard = result.get("final_legacy_hard", {})
            stage = hard.get("stage2", {})
            record[label] = {
                "hard_status": hard.get("status"),
                "penalty": stage.get("penalty"),
                "truth_count": stage.get("truth_count"),
                "prediction_count": stage.get("prediction_count"),
                "miss_count": stage.get("miss_count"),
                "extra_count": stage.get("extra_count"),
                "ordinary_mse": result.get("final_ordinary_error"),
            }
        compared.append(record)
    return {
        "scope": "same_inputs_and_hard_protocol_not_soft_loss_comparison",
        "reference": reference,
        "cases": compared,
    }


def _environment_record() -> dict[str, Any]:
    versions = {"python": sys.version}
    for package in ("torch", "numpy", "scipy", "omegaconf", "hydra-core"):
        versions[package] = importlib.metadata.version(package)
    root = Path(__file__).resolve().parents[3]
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if head.returncode or status.returncode:
        raise ValueError("git provenance could not be recorded")
    return {
        "versions": versions,
        "git_head": head.stdout.strip(),
        "git_dirty_status_sha256": _sha(status.stdout.encode()),
        "git_dirty_entries": status.stdout.splitlines(),
        "note": "git HEAD is metadata, source_sha256 binds actual working-tree code",
    }


def _gradient_record(gradient: torch.Tensor, statuses: Sequence[str]) -> dict[str, Any]:
    eyes = [
        BLENDSHAPE_NAMES.index("eyeBlinkLeft"),
        BLENDSHAPE_NAMES.index("eyeBlinkRight"),
    ]
    other = [index for index in range(len(BLENDSHAPE_NAMES)) if index not in eyes]
    unknown = torch.tensor([status != "reliable" for status in statuses])
    return {
        "finite": bool(torch.isfinite(gradient).all()),
        "norm": float(gradient.norm()),
        "maximum": float(gradient.abs().max()),
        "unknown_maximum": float(gradient[unknown].abs().max())
        if bool(unknown.any())
        else 0.0,
        "other_channel_maximum": float(gradient[:, other].abs().max()),
    }


def _ordinary_error(gt: np.ndarray, pred: np.ndarray, statuses: list[str]) -> float:
    eyes = [
        BLENDSHAPE_NAMES.index("eyeBlinkLeft"),
        BLENDSHAPE_NAMES.index("eyeBlinkRight"),
    ]
    reliable = np.array([status == "reliable" for status in statuses])
    if not reliable.any():
        return 0.0
    return float(np.mean((pred[reliable][:, eyes] - gt[reliable][:, eyes]) ** 2))


def _window_record(
    candidate: Candidate, prediction: np.ndarray, config: Mapping[str, Any]
) -> dict[str, Any]:
    settings = config["windows"]
    plan = plan_blink_windows(
        len(prediction),
        candidate.event_supports(),
        int(settings["window_length"]),
        int(settings["stride"]),
        int(settings["alignment"]),
    )
    outputs: list[dict[str, Any]] = []
    for window in plan.windows:
        # Each tensor is a separate prediction; never concatenate their outputs.
        value = torch.tensor(
            prediction[window.start_frame : window.end_frame],
            dtype=torch.float64,
            requires_grad=True,
        )
        losses = candidate.evaluate_window(
            value,
            window.start_frame,
            event_weights=dict(window.event_weights),
            frame_weights=window.frame_weights,
            pair_weights=window.pair_weights,
        )
        gradient = torch.autograd.grad(losses["total"], value)[0]
        outputs.append(
            {
                "start_frame": window.start_frame,
                "end_frame": window.end_frame,
                "losses": _numbers(losses),
                "gradient_finite": bool(torch.isfinite(gradient).all()),
            }
        )
    return {"plan": plan.to_dict(), "independent_window_outputs": outputs}


def evaluate_one(
    name: str,
    config: Mapping[str, Any],
    gt: np.ndarray,
    prediction: np.ndarray,
    statuses: list[str],
) -> tuple[dict[str, Any], np.ndarray]:
    """执行一例；异常由外层记录，不静默跳过或改验收分组。"""
    spec = fixture_spec(name)
    torch.manual_seed(int(config["optimization"]["seed"]))
    started = time.monotonic()
    candidate = _build_candidate(gt, statuses, config["candidate"])
    source = build_blink_source_reference(
        clip_id=name,
        sequence=gt,
        evidence_statuses=statuses,
        fps=int(config["fixtures"]["fps"]),
        settings=BlinkDetectionSettings(**config["detection"]),
        rule_version=str(config["version"]),
    )
    protocol = BlinkEvaluationProtocol(**config["evaluation"])
    initial_hard = evaluate_blink_source(
        gt, prediction, source=source, evidence_statuses=statuses, protocol=protocol
    )
    value = torch.tensor(prediction, dtype=torch.float64, requires_grad=True)
    initial = candidate(value)
    initial_numbers = _numbers(initial)
    initial_diagnostics = _jsonable(candidate.last_diagnostics)
    gradient = torch.autograd.grad(initial["total"], value)[0]
    initial_gradient = _gradient_record(gradient, statuses)
    exact_float32: dict[str, Any] | None = None
    perturbation_loss: float | None = None
    if spec.check == "stable":
        float32_value = torch.tensor(
            prediction, dtype=torch.float32, requires_grad=True
        )
        float32_losses = candidate(float32_value)
        float32_gradient = torch.autograd.grad(float32_losses["total"], float32_value)[
            0
        ]
        exact_float32 = {
            "total": float(float32_losses["total"].detach()),
            "gradient_maximum": float(float32_gradient.abs().max()),
        }
        perturbation = torch.zeros_like(value)
        for eye in ("eyeBlinkLeft", "eyeBlinkRight"):
            index = BLENDSHAPE_NAMES.index(eye)
            perturbation[:, index] = torch.randn(len(value), dtype=value.dtype)
        reliable = torch.tensor([status == "reliable" for status in statuses])
        perturbation[~reliable] = 0
        changed = (
            value.detach()
            + float(config["fixtures"]["perturbation_scale"]) * perturbation
        ).clamp(0.0, 1.0)
        perturbation_loss = float(candidate(changed)["total"].detach())

    optimizer = torch.optim.Adam(
        [value], lr=float(config["optimization"]["learning_rate"])
    )
    history: list[dict[str, Any]] = []
    for step in range(int(config["optimization"]["steps"])):
        optimizer.zero_grad()
        losses = candidate(value)
        numbers = _numbers(losses)
        losses["total"].backward()
        if value.grad is None or not torch.isfinite(value.grad).all():
            raise ValueError(f"nonfinite or absent gradient at step {step}")
        record = _gradient_record(value.grad, statuses)
        if record["unknown_maximum"] != 0 or record["other_channel_maximum"] != 0:
            raise ValueError(f"masked gradient leakage at step {step}")
        optimizer.step()
        with torch.no_grad():
            value.clamp_(0.0, 1.0)
        history.append({"step": step, "losses_before_update": numbers})
    final = candidate(value)
    final_numbers = _numbers(final)
    final_diagnostics = _jsonable(candidate.last_diagnostics)
    final_gradient = _gradient_record(
        torch.autograd.grad(final["total"], value)[0], statuses
    )
    final_prediction = value.detach().numpy().copy()
    final_hard = evaluate_blink_source(
        gt,
        final_prediction,
        source=source,
        evidence_statuses=statuses,
        protocol=protocol,
    )
    windows = _window_record(candidate, final_prediction, config)
    return {
        "name": name,
        "status": "completed",
        "check": spec.check,
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "initial_losses": initial_numbers,
        "final_losses": final_numbers,
        "initial_gradient": initial_gradient,
        "final_gradient": final_gradient,
        "exact_float32": exact_float32,
        "perturbation_total": perturbation_loss,
        "initial_diagnostics": initial_diagnostics,
        "final_diagnostics": final_diagnostics,
        "initial_legacy_hard": initial_hard,
        "final_legacy_hard": final_hard,
        "initial_ordinary_error": _ordinary_error(gt, prediction, statuses),
        "final_ordinary_error": _ordinary_error(gt, final_prediction, statuses),
        "history": history,
        "windows": windows,
    }, final_prediction


def _case_failures(row: Mapping[str, Any], config: Mapping[str, Any]) -> list[str]:
    name = str(row["name"])
    if row["status"] != "completed":
        return [f"{name}: execution_error"]
    spec = fixture_spec(name)
    acceptance = config["acceptance"]
    hard_tolerance = float(acceptance["numerical_tolerance"])
    exact_tolerance = float(acceptance["exact_float64_tolerance"])
    failures: list[str] = []
    for key in ("initial_gradient", "final_gradient"):
        gradient = row[key]
        if (
            not gradient["finite"]
            or gradient["unknown_maximum"] != 0
            or gradient["other_channel_maximum"] != 0
        ):
            failures.append(f"{name}: {key}_contract")
    initial_hard = row["initial_legacy_hard"].get("stage2", {}).get("penalty")
    final_hard = row["final_legacy_hard"].get("stage2", {}).get("penalty")
    if initial_hard is None or final_hard is None:
        if spec.legacy_hard_required:
            failures.append(f"{name}: legacy_hard_unavailable")
    elif final_hard > initial_hard + hard_tolerance:
        failures.append(f"{name}: legacy_hard_regression")
    if (
        spec.check == "hard_improvement"
        and initial_hard is not None
        and final_hard is not None
    ):
        if initial_hard - final_hard <= hard_tolerance:
            failures.append(f"{name}: legacy_hard_not_improved")
    if spec.check == "stable":
        for key, gradient_key in (
            ("initial_losses", "initial_gradient"),
            ("final_losses", "final_gradient"),
        ):
            if (
                abs(row[key]["total"]) > exact_tolerance
                or row[gradient_key]["maximum"] > exact_tolerance
            ):
                failures.append(f"{name}: {key}_exact_not_stationary")
        float32 = row["exact_float32"]
        tolerance32 = float(acceptance["exact_float32_tolerance"])
        if (
            float32 is None
            or max(abs(float32["total"]), float32["gradient_maximum"]) > tolerance32
        ):
            failures.append(f"{name}: float32_exact_not_stationary")
        if row["perturbation_total"] + exact_tolerance < row["initial_losses"]["total"]:
            failures.append(f"{name}: perturbation_below_exact")
    if spec.check == "ordinary_improvement":
        if (
            row["initial_ordinary_error"] - row["final_ordinary_error"]
            <= hard_tolerance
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
            failures.append(f"{name}: unknown_not_zero")
        if any(
            row[key].get("status") != "insufficient_evidence"
            for key in ("initial_legacy_hard", "final_legacy_hard")
        ):
            failures.append(f"{name}: unknown_hard_not_insufficient")
    if not row["windows"]["plan"]["coverage_complete"]:
        failures.append(f"{name}: incomplete_window_coverage")
    if any(
        not output["gradient_finite"]
        for output in row["windows"]["independent_window_outputs"]
    ):
        failures.append(f"{name}: nonfinite_window_gradient")
    return failures


def _assert_canonical_frozen_config(config: Mapping[str, Any]) -> None:
    """正式比较只允许改运行模式和新输出目录，不允许隐式修改登记方案。"""
    root = Path(__file__).resolve().parents[3]
    raw = OmegaConf.to_container(
        OmegaConf.load(root / "configs/training/blink_candidate_v3.yaml"),
        resolve=True,
    )
    if not isinstance(raw, dict) or not isinstance(raw.get("blink_candidate_v3"), dict):
        raise ValueError("canonical blink_candidate_v3 configuration is invalid")
    canonical = raw["blink_candidate_v3"]
    excluded = {"mode", "output_dir"}
    expected = {
        str(key): value for key, value in canonical.items() if key not in excluded
    }
    actual = {str(key): value for key, value in config.items() if key not in excluded}
    if _json_bytes(actual) != _json_bytes(expected):
        raise ValueError(
            "frozen configuration must match canonical YAML except mode and output_dir"
        )


def run_experiment(config: Mapping[str, Any]) -> dict[str, Any]:
    """运行显式注册组；development 永不返回可采用结论。"""
    mode = str(config["mode"])
    if mode not in {"development", "frozen"}:
        raise ValueError("mode must be development or frozen")
    names = list(config["fixtures"]["variants"])
    registered = [spec.name for spec in FIXTURE_SPECS]
    if len(names) != len(set(names)) or not names:
        raise ValueError("fixtures must be nonempty and unique")
    for name in names:
        fixture_spec(name)
    if mode == "frozen" and names != registered:
        raise ValueError("frozen mode requires the complete ordered fixture registry")
    if int(config["threads_per_worker"]) != 1:
        raise ValueError("candidate runner requires one CPU thread")
    if (
        config["candidate"]["max_event_support_frames"]
        != config["windows"]["window_length"]
    ):
        raise ValueError("max_event_support_frames must equal window_length")
    steps = config["optimization"]["steps"]
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("optimization steps must be a positive integer")
    rate = float(config["optimization"]["learning_rate"])
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if mode == "frozen" and (
        steps != 120
        or rate != 0.01
        or config["optimization"]["seed"] != 42
        or config["acceptance"]["numerical_tolerance"] != 1e-5
        or config["acceptance"]["exact_float64_tolerance"] != 1e-9
        or config["acceptance"]["exact_float32_tolerance"] != 1e-6
        or config["candidate"]["close_threshold"] != 0.35
        or config["detection"]["close_threshold"] != 0.35
    ):
        raise ValueError("frozen protocol execution parameters must not be overridden")
    if mode == "frozen":
        _assert_canonical_frozen_config(config)
    protocol = Path(str(config["protocol_path"]))
    paths = _source_paths(protocol)
    prepared = {name: fixture(name, config) for name in names}
    reference, reference_rows = _reference_record(config, prepared)
    fingerprints = {str(path): _sha(path.read_bytes()) for path in paths}
    inputs = {
        name: {
            "gt": _array_record(gt),
            "initial": _array_record(prediction),
            "statuses_sha256": _sha(_json_bytes(statuses)),
            "check": fixture_spec(name).check,
            "legacy_hard_required": fixture_spec(name).legacy_hard_required,
        }
        for name, (gt, prediction, statuses) in prepared.items()
    }
    output = Path(str(config["output_dir"]))
    output.mkdir(parents=True, exist_ok=False)
    frozen = {
        "mode": mode,
        "config": config,
        "config_sha256": _sha(_json_bytes(config)),
        "source_sha256": fingerprints,
        "protocol_sha256": _sha(protocol.read_bytes()),
        "inputs": inputs,
        "started_unix": time.time(),
        "pid": os.getpid(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "scope": "synthetic_direct_curve_optimization_not_model_training",
        "environment": _environment_record(),
        "comparison_reference": reference,
    }
    _write_json(output / "frozen.json", frozen)
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    rows: list[dict[str, Any]] = []
    for name in names:
        gt, prediction, statuses = prepared[name]
        array_path = output / f"{name}.npz"
        np.savez_compressed(
            array_path, gt=gt, initial=prediction, statuses=np.array(statuses)
        )
        try:
            row, final = evaluate_one(name, config, gt, prediction, statuses)
            np.savez_compressed(
                array_path,
                gt=gt,
                initial=prediction,
                final=final,
                statuses=np.array(statuses),
            )
            row["arrays_sha256"] = _sha(array_path.read_bytes())
        except Exception as error:
            row = {
                "name": name,
                "status": "execution_error",
                "exception_type": type(error).__name__,
                "message": str(error),
                "final_available": False,
                "arrays_sha256": _sha(array_path.read_bytes()),
            }
        rows.append(row)
        _write_json(output / f"{name}.json", row)
        print(json.dumps({"fixture": name, "status": row["status"]}), flush=True)
    failures = [failure for row in rows for failure in _case_failures(row, config)]
    by_name = {row["name"]: row for row in rows}
    ranking_names = ("extra_one", "missing", "extra_two")
    ranking: list[float] | None = None
    if all(
        name in by_name and by_name[name]["status"] == "completed"
        for name in ranking_names
    ):
        ranking = [
            by_name[name]["initial_losses"]["rank_score"] for name in ranking_names
        ]
        if not ranking[0] < ranking[1] < ranking[2]:
            failures.append("rank_score_count_ordering")
    elif mode == "frozen":
        failures.append("rank_score_unavailable")
    changed_files = [
        path
        for path, fingerprint in {
            **fingerprints,
            **reference["file_sha256"],
        }.items()
        if not Path(path).is_file() or _sha(Path(path).read_bytes()) != fingerprint
    ]
    if changed_files:
        failures.append("source_changed_during_run")
    decision = {
        "candidate": config["version"],
        "mode": mode,
        "status": "no_adoptable_candidate"
        if failures
        else (
            "frozen_fixtures_pass_requires_independent_review"
            if mode == "frozen"
            else "development_pass_not_adopted"
        ),
        "failures": failures,
        "count_ordering_rank_scores": ranking,
        "changed_files": changed_files,
        "fixture_count": len(rows),
        "registered_fixture_count": len(FIXTURE_SPECS),
        "frozen_sha256": _sha((output / "frozen.json").read_bytes()),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "scope": frozen["scope"],
    }
    _write_json(output / "decision.json", decision)
    _write_json(
        output / "comparison.json",
        _comparison_record(rows, reference_rows, reference),
    )
    return decision


@hydra.main(config_path="../../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra 入口：training=blink_candidate_v3，所有覆盖写入冻结配置。"""
    raw = OmegaConf.to_container(cfg.training.blink_candidate_v3, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError("training.blink_candidate_v3 must be an object")
    decision = run_experiment({str(key): value for key, value in raw.items()})
    print(json.dumps(decision, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
