"""绑定新协议及 v3 对照后执行 v4；不改写历史依赖或验收门槛。"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import resource
import time
from typing import Any, Mapping

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch

from scripts.experiments.blink_candidate_v2.fixtures import (
    FIXTURE_SPECS,
    fixture,
    fixture_spec,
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


from scripts.experiments.blink_candidate_v3 import runner as previous
from scripts.experiments.blink_candidate_v3.runner import (
    _array_record,
    _case_failures,
    _environment_record,
    _gradient_record,
    _json_bytes,
    _jsonable,
    _numbers,
    _ordinary_error,
    _sha,
    _window_record,
    _write_json,
)
from scripts.experiments.blink_candidate_v4.candidate import (
    BlinkDenseOriginalTimeCandidate,
)


def _source_paths(protocol: Path) -> list[Path]:
    root = Path(__file__).resolve().parents[3]
    paths = previous._source_paths(
        Path(".scratch/loss-design/PROTOCOL-12-v3-2026-11-08.md")
    )
    paths.extend(Path(__file__).parent.glob("*.py"))
    paths.extend((root / "tests").glob("test_blink_candidate_v4*.py"))
    paths.extend((protocol, root / "configs/training/blink_candidate_v4.yaml"))
    return sorted({path.resolve() for path in paths})


def _reference_record(
    config: Mapping[str, Any], prepared: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    reference, rows = previous._reference_record(config, prepared)
    frozen = json.loads((Path(reference["reference_dir"]) / "frozen.json").read_text())
    # v3 引用 v2；将完整历史依赖链并入本次运行前后检查。
    for name, digest in frozen["comparison_reference"]["file_sha256"].items():
        if _sha(Path(name).read_bytes()) != digest:
            raise ValueError(f"historical reference changed: {name}")
        reference["file_sha256"][name] = digest
    return reference, rows


def _comparison_record(
    rows: list[dict[str, Any]],
    reference_rows: Mapping[str, Mapping[str, Any]],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    result = previous._comparison_record(rows, reference_rows, reference)
    for case in result["cases"]:
        case["v4"] = case.pop("v3")
        case["v3"] = case.pop("v2")
    return result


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
    candidate = BlinkDenseOriginalTimeCandidate(gt, statuses, config["candidate"])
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


def _assert_canonical_frozen_config(config: Mapping[str, Any]) -> None:
    """正式比较只允许改运行模式和新输出目录，不允许隐式修改登记方案。"""
    root = Path(__file__).resolve().parents[3]
    raw = OmegaConf.to_container(
        OmegaConf.load(root / "configs/training/blink_candidate_v4.yaml"),
        resolve=True,
    )
    if not isinstance(raw, dict) or not isinstance(raw.get("blink_candidate_v4"), dict):
        raise ValueError("canonical blink_candidate_v4 configuration is invalid")
    canonical = raw["blink_candidate_v4"]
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
    """Hydra 入口：training=blink_candidate_v4，所有覆盖写入冻结配置。"""
    raw = OmegaConf.to_container(cfg.training.blink_candidate_v4, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError("training.blink_candidate_v4 must be an object")
    decision = run_experiment({str(key): value for key, value in raw.items()})
    print(json.dumps(decision, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
