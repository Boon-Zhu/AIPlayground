"""Ticket 12 新运行器：真实优化与判定链不能被空集合或伪通过绕过。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from scripts.experiments.blink_candidate_v2.fixtures import FIXTURE_SPECS, fixture
from scripts.experiments.blink_candidate_v4_penalty_b.runner import (
    aggregate_failures,
    audit_snapshots,
    case_failures,
    load_mapping,
    optimize_case,
    run_experiment,
)
from src.blendshape import BLENDSHAPE_NAMES


@pytest.fixture(scope="module")
def recipe() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    torch.set_num_threads(1)
    return (
        load_mapping(
            "configs/training/blink_candidate_v4_penalty_b.yaml",
            "blink_candidate_v4_penalty_b",
        ),
        load_mapping("configs/training/blink_candidate_v4.yaml", "blink_candidate_v4"),
        load_mapping("configs/training/blink_penalty_b.yaml", "blink_penalty_b"),
    )


@pytest.fixture(scope="module")
def optimized_missing(
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    _, legacy, scheme_b = recipe
    gt, initial, statuses = fixture("missing", legacy)
    row, snapshots = optimize_case(
        "missing", gt, initial, statuses, legacy, scheme_b["settings"]
    )
    row["snapshot_audit"] = audit_snapshots(snapshots, initial, statuses)
    row["history_steps"] = [item["step"] for item in row["history"]]
    row["all_step_gradients_valid"] = all(
        item["gradient"]["finite"]
        and item["gradient"]["unknown_maximum"] == 0
        and item["gradient"]["other_channel_maximum"] == 0
        for item in row["history"]
    )
    return row, snapshots, initial


def test_actual_updates_from_original_initial(
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row, snapshots, initial = optimized_missing
    assert len(snapshots) == 121
    np.testing.assert_array_equal(snapshots[0], initial)
    assert np.any(snapshots[1] != snapshots[0])
    assert np.any(snapshots[-1] != initial)
    assert row["final"]["quality"]["total"] < row["initial"]["quality"]["total"]
    assert row["final"]["structure"]["status"] == "pass"
    assert case_failures(row, recipe[0], recipe[1]) == []


@pytest.mark.parametrize("state", ["fail", "pending_review", "insufficient_evidence"])
def test_quality_gain_cannot_override_structure(
    state: str,
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row = deepcopy(optimized_missing[0])
    row["final"]["structure"]["status"] = state
    assert "missing: final_structure_not_pass" in case_failures(
        row, recipe[0], recipe[1]
    )


@pytest.mark.parametrize("field", ["failures", "pending", "unknown"])
def test_pass_string_cannot_hide_reasons(
    field: str,
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row = deepcopy(optimized_missing[0])
    row["final"]["structure"][field] = [{"kind": "injected_reason"}]
    assert "missing: final_structure_not_pass" in case_failures(
        row, recipe[0], recipe[1]
    )


@pytest.mark.parametrize("quality", [None, float("nan"), float("inf")])
def test_unavailable_or_nonfinite_quality_cannot_pass(
    quality: float | None,
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row = deepcopy(optimized_missing[0])
    row["final"]["quality"]["total"] = quality
    assert case_failures(row, recipe[0], recipe[1])


def test_equal_quality_is_not_improvement(
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row = deepcopy(optimized_missing[0])
    row["final"]["quality"]["total"] = row["initial"]["quality"]["total"]
    assert "missing: quality_not_improved" in case_failures(row, recipe[0], recipe[1])


def test_nonfinite_float32_diagnostic_cannot_pass(
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row = deepcopy(optimized_missing[0])
    row["exact_float32"] = {"total": float("nan"), "gradient_maximum": 0.0}
    assert "missing: nonfinite_candidate_diagnostic" in case_failures(
        row, recipe[0], recipe[1]
    )


@pytest.mark.parametrize(
    "damage",
    ["first_snapshot", "no_updates", "invalid_gradient", "missing_step", "window"],
)
def test_trajectory_and_window_contracts_are_consumed(
    damage: str,
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row = deepcopy(optimized_missing[0])
    if damage == "first_snapshot":
        row["snapshot_audit"]["initial_matches"] = False
    elif damage == "no_updates":
        row["snapshot_audit"]["any_state_changed"] = False
    elif damage == "invalid_gradient":
        row["all_step_gradients_valid"] = False
    elif damage == "missing_step":
        row["history_steps"].pop()
    else:
        row["windows"]["plan"]["coverage_complete"] = False
    assert case_failures(row, recipe[0], recipe[1])


def test_old_hard_is_diagnostic_not_new_gate(
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row = deepcopy(optimized_missing[0])
    row["initial_legacy_hard"] = {"stage2": {"penalty": 0}}
    row["final_legacy_hard"] = {"stage2": {"penalty": 1e20}}
    assert case_failures(row, recipe[0], recipe[1]) == []


@pytest.mark.parametrize("damage", ["empty", "boundary", "nonfinite_loss"])
def test_independent_window_outputs_cannot_be_missing_or_misbound(
    damage: str,
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row = deepcopy(optimized_missing[0])
    outputs = row["windows"]["independent_window_outputs"]
    if damage == "empty":
        outputs.clear()
    elif damage == "boundary":
        outputs[0]["start_frame"] += 1
    else:
        outputs[0]["losses"]["total"] = float("nan")
    assert "missing: window_contract" in case_failures(row, recipe[0], recipe[1])


@pytest.mark.parametrize(
    "names",
    [
        [],
        ["all_unknown"],
        [spec.name for spec in FIXTURE_SPECS[:-1]],
        ["all_unknown"] * 25,
    ],
)
def test_incomplete_or_replaced_cohort_cannot_pass(
    names: list[str], recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]
) -> None:
    assert aggregate_failures(
        [{"name": name} for name in names], recipe[0], recipe[1]
    ) == ["complete_ordered_25_fixture_registry_required"]


def test_unknown_predictions_cannot_change(
    optimized_missing: tuple[dict[str, Any], np.ndarray, np.ndarray],
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    row = deepcopy(optimized_missing[0])
    row.update(name="all_unknown", check="unknown")
    for key in ("initial_losses", "final_losses"):
        row[key] = {name: 0 for name in row[key]}
    for key in ("initial_gradient", "final_gradient"):
        row[key] = {
            "finite": True,
            "norm": 0,
            "maximum": 0,
            "unknown_maximum": 0,
            "other_channel_maximum": 0,
        }
    for phase in ("initial", "final"):
        row[phase]["quality"]["total"] = None
        row[phase]["structure"]["status"] = "insufficient_evidence"
    assert "all_unknown: unknown_prediction_updated" in case_failures(
        row, recipe[0], recipe[1]
    )


def test_snapshot_audit_detects_non_eye_and_unknown_updates() -> None:
    initial = np.zeros((3, 52))
    snapshots = np.stack([initial.copy(), initial.copy()])
    snapshots[1, 0, BLENDSHAPE_NAMES.index("jawOpen")] = 0.1
    snapshots[1, 1, BLENDSHAPE_NAMES.index("eyeBlinkLeft")] = 0.1
    audit = audit_snapshots(snapshots, initial, ["reliable", "unknown", "reliable"])
    assert not audit["non_eye_unchanged"]
    assert not audit["unreliable_unchanged"]


def test_existing_output_is_preserved(tmp_path: Path) -> None:
    marker = tmp_path / "valuable"
    marker.write_text("preserve")
    with pytest.raises(FileExistsError):
        run_experiment({"output_dir": str(tmp_path)})
    assert marker.read_text() == "preserve"


def test_frozen_run_rejects_parameter_override(
    recipe: tuple[dict[str, Any], dict[str, Any], dict[str, Any]], tmp_path: Path
) -> None:
    config = deepcopy(recipe[0])
    config.update(mode="frozen", output_dir=str(tmp_path / "new"))
    config["acceptance"]["quality_numerical_tolerance"] = 1.0
    with pytest.raises(ValueError, match="frozen parameters"):
        run_experiment(config)
