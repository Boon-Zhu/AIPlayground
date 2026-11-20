"""验证新评价实验的证据保存、失败闭锁及独立反例。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
import pytest

from scripts.experiments.blink_penalty_b.fixtures import probes
from scripts.experiments.blink_penalty_b.runner import (
    change_direction,
    changed_files,
    collect_reference,
    evaluate_pair,
    read_arrays,
    run_experiment,
    run_probes,
    sha256,
    summarize_rates,
    write_json,
)


@pytest.fixture
def config() -> dict[str, Any]:
    raw = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_penalty_b.yaml"), resolve=True
    )
    assert isinstance(raw, dict)
    return deepcopy(raw["blink_penalty_b"])


def test_output_directory_cannot_be_reused(tmp_path: Path) -> None:
    marker = tmp_path / "valuable.txt"
    marker.write_text("preserve")
    with pytest.raises(FileExistsError):
        run_experiment({"output_dir": str(tmp_path)})
    assert marker.read_text() == "preserve"


def test_reference_fingerprint_rejected_before_evaluation(tmp_path: Path) -> None:
    (tmp_path / "frozen.json").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        collect_reference(
            {"reference_dir": str(tmp_path), "reference_frozen_sha256": "incorrect"}
        )


def test_manifest_detects_changed_and_missing_files(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_text("original")
    second.write_text("also original")
    expected = {str(path): sha256(path) for path in (first, second)}
    assert changed_files(expected) == []
    first.write_text("changed")
    second.unlink()
    assert set(changed_files(expected)) == {str(first), str(second)}


def test_nonfinite_json_not_written_as_valid_evidence(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_json(tmp_path / "invalid.json", {"quality": float("nan")})


def test_missing_array_rejected(tmp_path: Path) -> None:
    path = tmp_path / "partial.npz"
    np.savez(path, gt=np.zeros((3, 2)))
    with pytest.raises(ValueError, match="missing reference arrays"):
        read_arrays(path)


def test_reference_arrays_remain_unchanged_by_evaluation(
    config: dict[str, Any],
) -> None:
    probe = probes()[1]
    arrays = {
        "gt": probe.ground_truth,
        "initial": probe.before,
        "final": probe.after,
        "statuses": np.asarray(probe.statuses),
    }
    copies = {key: value.copy() for key, value in arrays.items()}
    result = evaluate_pair(arrays, config)
    assert result["initial"]["quality"]["total"] > result["final"]["quality"]["total"]
    for key, expected in copies.items():
        np.testing.assert_array_equal(arrays[key], expected)


def test_independent_probes_and_saved_arrays(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    rows, _ = run_probes(tmp_path, config)
    failures = {
        row["name"]: row["verification_failures"]
        for row in rows
        if row["verification_failures"]
    }
    assert failures == {}
    for probe in probes():
        saved = read_arrays(tmp_path / f"probe_{probe.name}.npz")
        np.testing.assert_array_equal(saved["gt"], probe.ground_truth)
        np.testing.assert_array_equal(saved["initial"], probe.before)
        np.testing.assert_array_equal(saved["final"], probe.after)


def test_rates_keep_unknown_in_explicit_denominator(config: dict[str, Any]) -> None:
    rows = []
    for name in ("long_gt_exact", "all_unknown"):
        probe = next(item for item in probes() if item.name == name)
        arrays = {
            "gt": probe.ground_truth,
            "initial": probe.before,
            "final": probe.after,
            "statuses": np.asarray(probe.statuses),
        }
        rows.append(evaluate_pair(arrays, config)["final"])
    rates = summarize_rates(rows)
    assert rates["sample_denominator"] == 2
    assert rates["structure_status_counts"] == {"pass": 1, "insufficient_evidence": 1}
    assert rates["structure_pass_rate"] == 0.5
    assert rates["production_acceptance"] == "not_evaluated_uncalibrated_quality_gate"
    assert rates["evaluable_equal_count"] == {"numerator": 1, "denominator": 1}
    groups = rates["count_review_groups"]
    assert groups["equal_count_skip_shift"]["numerator"] == 1
    assert groups["not_checked_other"]["count_status_counts"] == {
        "insufficient_evidence": 1
    }


@pytest.mark.parametrize(
    ("quality", "change", "expected"),
    [
        (0.5, 0.5, "both_improved"),
        (1.5, 1.5, "both_worsened"),
        (0.5, 1.5, "opposite"),
        (1.0, 0.5, "one_unchanged"),
        (1.0, 1.0, "both_unchanged"),
        (None, 0.5, "unavailable"),
    ],
)
def test_direction_categories(
    quality: float | None, change: float, expected: str
) -> None:
    before = {"quality": {"total": 1.0}, "diagnostics": {"adjacent_change_mse": 1.0}}
    after = {
        "quality": {"total": quality},
        "diagnostics": {"adjacent_change_mse": change},
    }
    assert change_direction(before, after, 1e-12) == expected
