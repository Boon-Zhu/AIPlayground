"""v2 运行器的预登记、证据绑定、失败保留与采用边界。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from omegaconf import OmegaConf
import pytest

from scripts.experiments.blink_candidate_v2.fixtures import (
    FIXTURE_SPECS,
    fixture,
    fixture_spec,
)
from scripts.experiments.blink_candidate_v2 import runner
from src.blendshape import BLENDSHAPE_NAMES


def _config(tmp_path: Path, names: list[str]) -> dict[str, Any]:
    raw = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_candidate_v2.yaml"), resolve=True
    )
    assert isinstance(raw, dict)
    config = raw["blink_candidate_v2"]
    assert isinstance(config, dict)
    config = {str(key): value for key, value in config.items()}
    config["output_dir"] = str(tmp_path / "new_run")
    config["fixtures"]["variants"] = names
    config["optimization"]["steps"] = 1
    return config


def _completed(name: str) -> dict[str, Any]:
    spec = fixture_spec(name)
    unknown = spec.check == "unknown"
    gradient = {
        "finite": True,
        "norm": 0.0,
        "maximum": 0.0,
        "unknown_maximum": 0.0,
        "other_channel_maximum": 0.0,
    }
    return {
        "name": name,
        "status": "completed",
        "initial_losses": {"total": 0.0, "rank_score": 0.0, "extra": 0.0},
        "final_losses": {"total": 0.0, "rank_score": 0.0, "extra": 0.0},
        "initial_gradient": gradient.copy(),
        "final_gradient": gradient.copy(),
        "exact_float32": {"total": 0.0, "gradient_maximum": 0.0},
        "perturbation_total": 0.01,
        "initial_legacy_hard": {"status": "insufficient_evidence"}
        if unknown
        else {"stage2": {"penalty": 10.0}},
        "final_legacy_hard": {"status": "insufficient_evidence"}
        if unknown
        else {"stage2": {"penalty": 1.0}},
        "initial_ordinary_error": 0.1,
        "final_ordinary_error": 0.0,
        "windows": {
            "plan": {"coverage_complete": True},
            "independent_window_outputs": [],
        },
    }


def test_registered_fixtures_have_fixed_semantic_groups(tmp_path: Path) -> None:
    names = [spec.name for spec in FIXTURE_SPECS]
    config = _config(tmp_path, names)
    assert len(names) == len(set(names)) == 25
    assert fixture_spec("subthreshold_truth").check == "stable"
    assert fixture_spec("subthreshold_extra").check == "ordinary_improvement"
    assert not fixture_spec("all_unknown").legacy_hard_required
    for name in names:
        gt, prediction, statuses = fixture(name, config)
        assert gt.shape == prediction.shape == (72, 52)
        assert len(statuses) == 72
        assert np.isfinite(gt).all() and np.isfinite(prediction).all()
    with pytest.raises(ValueError, match="unregistered"):
        fixture("unregistered", config)


def test_new_fixtures_exercise_distinct_missing_and_ordinary_semantics(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, [])
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    gt, prediction, _ = fixture("subthreshold_truth", config)
    assert np.array_equal(gt, prediction)
    assert float(gt[:, left].max()) == pytest.approx(0.25)
    gt, prediction, _ = fixture("subthreshold_extra", config)
    assert np.ptp(gt[:, left]) == 0
    assert float(prediction[:, left].max()) == pytest.approx(0.25)
    gt, prediction, _ = fixture("combined_low_incomplete", config)
    assert prediction[-1, left] > gt[-1, left]
    assert prediction[:, left].max() < gt[:, left].max()
    assert prediction[:, left].max() < config["candidate"]["close_threshold"]
    assert np.ptp(prediction[:, left]) > config["candidate"]["candidate_prominence"]
    _, low_prediction, _ = fixture("low_amplitude", config)
    assert low_prediction[:, left].max() < config["candidate"]["close_threshold"]
    assert np.ptp(low_prediction[:, left]) > config["candidate"]["candidate_prominence"]
    gt, prediction, _ = fixture("bilateral_offset_missing", config)
    assert np.argmax(gt[:, right]) - np.argmax(gt[:, left]) == 1
    assert np.argmax(prediction[:, left]) - np.argmax(gt[:, left]) == 3
    assert np.ptp(prediction[:, right]) == 0
    gt, prediction, _ = fixture("changed_baseline_exact", config)
    assert np.array_equal(gt, prediction)
    assert gt[-1, left] > gt[0, left]


def test_freezes_dependencies_and_actual_inputs_before_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, ["exact", "all_unknown"])
    output = Path(config["output_dir"])
    called: list[str] = []

    def evaluate(
        name: str,
        settings: Mapping[str, Any],
        gt: np.ndarray,
        prediction: np.ndarray,
        statuses: list[str],
    ) -> tuple[dict[str, Any], np.ndarray]:
        frozen = json.loads((output / "frozen.json").read_text())
        assert (
            frozen["inputs"][name]["gt"]["sha256"]
            == hashlib.sha256(gt.tobytes()).hexdigest()
        )
        assert frozen["config"]["optimization"]["steps"] == 1
        assert settings["mode"] == "development"
        assert len(statuses) == len(gt)
        called.append(name)
        return _completed(name), prediction.copy()

    monkeypatch.setattr(runner, "evaluate_one", evaluate)
    decision = runner.run_experiment(config)
    assert called == ["exact", "all_unknown"]
    assert decision["status"] == "development_pass_not_adopted"
    frozen = json.loads((output / "frozen.json").read_text())
    dependencies = frozen["source_sha256"]
    assert any(path.endswith("blink_candidate/run.py") for path in dependencies)
    assert any(
        path.endswith("src/inference/blink_evaluation.py") for path in dependencies
    )
    assert any(path.endswith("src/data/fingerprints.py") for path in dependencies)
    assert frozen["environment"]["versions"]["torch"]
    assert frozen["environment"]["git_head"]
    with np.load(output / "exact.npz", allow_pickle=False) as arrays:
        assert set(arrays.files) == {"gt", "initial", "final", "statuses"}
        assert np.array_equal(arrays["initial"], arrays["final"])


def test_case_exception_is_retained_and_next_case_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, ["exact", "missing"])
    called: list[str] = []

    def evaluate(
        name: str,
        settings: Mapping[str, Any],
        gt: np.ndarray,
        prediction: np.ndarray,
        statuses: list[str],
    ) -> tuple[dict[str, Any], np.ndarray]:
        called.append(name)
        if name == "exact":
            raise RuntimeError("intentional fixture failure")
        return _completed(name), prediction.copy()

    monkeypatch.setattr(runner, "evaluate_one", evaluate)
    decision = runner.run_experiment(config)
    assert called == ["exact", "missing"]
    assert decision["status"] == "no_adoptable_candidate"
    assert "exact: execution_error" in decision["failures"]
    output = Path(config["output_dir"])
    failure = json.loads((output / "exact.json").read_text())
    assert failure["exception_type"] == "RuntimeError"
    assert failure["final_available"] is False
    assert (output / "exact.npz").exists()
    assert (output / "missing.npz").exists()


def test_count_ordering_uses_rank_score_not_optimization_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["extra_one", "missing", "extra_two"]
    config = _config(tmp_path, names)

    def evaluate(
        name: str,
        settings: Mapping[str, Any],
        gt: np.ndarray,
        prediction: np.ndarray,
        statuses: list[str],
    ) -> tuple[dict[str, Any], np.ndarray]:
        row = _completed(name)
        rank = float(names.index(name) + 1)
        row["initial_losses"].update(rank_score=rank, total=1.0 / rank)
        return row, prediction.copy()

    monkeypatch.setattr(runner, "evaluate_one", evaluate)
    decision = runner.run_experiment(config)
    assert decision["count_ordering_rank_scores"] == [1.0, 2.0, 3.0]
    assert decision["status"] == "development_pass_not_adopted"


def test_changed_protocol_during_execution_fails_without_overwriting_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol = tmp_path / "protocol.md"
    protocol.write_text("before")
    config = _config(tmp_path, ["exact"])
    config["protocol_path"] = str(protocol)

    def evaluate(
        name: str,
        settings: Mapping[str, Any],
        gt: np.ndarray,
        prediction: np.ndarray,
        statuses: list[str],
    ) -> tuple[dict[str, Any], np.ndarray]:
        protocol.write_text("after")
        return _completed(name), prediction.copy()

    monkeypatch.setattr(runner, "evaluate_one", evaluate)
    decision = runner.run_experiment(config)
    assert "source_changed_during_run" in decision["failures"]
    assert str(protocol) in decision["changed_files"]
    frozen = json.loads((Path(config["output_dir"]) / "frozen.json").read_text())
    assert frozen["protocol_sha256"] == hashlib.sha256(b"before").hexdigest()


def test_nonempty_output_is_never_reused(tmp_path: Path) -> None:
    config = _config(tmp_path, ["exact"])
    output = Path(config["output_dir"])
    output.mkdir()
    original = output / "keep.txt"
    original.write_text("preserve")
    with pytest.raises(FileExistsError):
        runner.run_experiment(config)
    assert original.read_text() == "preserve"
    assert not (output / "frozen.json").exists()


def test_frozen_mode_rejects_subset_and_parameter_relaxation(tmp_path: Path) -> None:
    config = _config(tmp_path, ["exact"])
    config["mode"] = "frozen"
    with pytest.raises(ValueError, match="complete ordered fixture registry"):
        runner.run_experiment(config)
    config["fixtures"]["variants"] = [spec.name for spec in FIXTURE_SPECS]
    with pytest.raises(ValueError, match="must not be overridden"):
        runner.run_experiment(config)
    assert not Path(config["output_dir"]).exists()


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("candidate", "duration_weight", 0.0),
        ("candidate", "timing_tolerance_frames", 3.0),
        ("fixtures", "amplitude_scale", 0.4),
        ("fixtures", "centers", [16, 46]),
        ("windows", "stride", 36),
        ("evaluation", "quality_weight", 0.5),
        (None, "protocol_path", "different-protocol.md"),
        (None, "version", "different-version"),
        (None, "unregistered_option", True),
    ],
)
def test_frozen_mode_rejects_all_noncanonical_design_overrides(
    tmp_path: Path, section: str | None, key: str, value: Any
) -> None:
    config = _config(tmp_path, [spec.name for spec in FIXTURE_SPECS])
    config["mode"] = "frozen"
    config["optimization"]["steps"] = 120
    target = config if section is None else config[section]
    target[key] = value

    with pytest.raises(ValueError, match="must match canonical YAML"):
        runner.run_experiment(config)
    assert not Path(config["output_dir"]).exists()


def test_canonical_freeze_check_allows_only_mode_and_output_path(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, [spec.name for spec in FIXTURE_SPECS])
    config["mode"] = "frozen"
    config["optimization"]["steps"] = 120
    runner._assert_canonical_frozen_config(config)
    config["output_dir"] = str(tmp_path / "different-new-output")
    runner._assert_canonical_frozen_config(config)
    del config["candidate"]["duration_weight"]
    with pytest.raises(ValueError, match="must match canonical YAML"):
        runner._assert_canonical_frozen_config(config)


def test_acceptance_cannot_be_satisfied_by_soft_improvement(tmp_path: Path) -> None:
    config = _config(tmp_path, ["missing"])
    row = _completed("missing")
    row["initial_losses"]["total"] = 10.0
    row["final_losses"]["total"] = 0.0
    row["initial_legacy_hard"] = {"stage2": {"penalty": 1.0}}
    row["final_legacy_hard"] = {"stage2": {"penalty": 2.0}}
    failures = runner._case_failures(row, config)
    assert "missing: legacy_hard_regression" in failures
    assert "missing: legacy_hard_not_improved" in failures


def test_unknown_requires_zero_gradient_and_insufficient_hard_evidence(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, ["all_unknown"])
    row = _completed("all_unknown")
    assert runner._case_failures(row, config) == []
    row["final_gradient"]["unknown_maximum"] = 1e-12
    row["final_legacy_hard"] = {"stage2": {"penalty": 0.0}}
    failures = runner._case_failures(row, config)
    assert "all_unknown: final_gradient_contract" in failures
    assert "all_unknown: unknown_hard_not_insufficient" in failures


def test_real_candidate_runner_preserves_exact_and_unknown_arrays(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, ["exact", "all_unknown"])
    decision = runner.run_experiment(config)

    assert decision["status"] == "development_pass_not_adopted"
    output = Path(config["output_dir"])
    for name in ("exact", "all_unknown"):
        with np.load(output / f"{name}.npz", allow_pickle=False) as arrays:
            assert np.array_equal(arrays["initial"], arrays["final"])
        row = json.loads((output / f"{name}.json").read_text())
        assert len(row["history"]) == 1
        assert row["initial_gradient"]["maximum"] == 0.0
        assert row["windows"]["independent_window_outputs"]
        assert row["windows"]["independent_window_outputs"][0]["gradient_finite"]
