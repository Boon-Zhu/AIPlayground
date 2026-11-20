"""方案 B 固定域、结构证据与完整平移判别的独立语义反例。"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from omegaconf import OmegaConf

from scripts.experiments.blink_penalty_b import evaluate_blink_penalty
from scripts.experiments.blink_penalty_b.geometry import (
    detect_events,
    eye_closures,
    pair_eyes,
)
from src.blendshape import BLENDSHAPE_NAMES, N_BLENDSHAPE
from src.data.blink_references import (
    BlinkDetectionSettings,
    build_blink_source_reference,
)


@pytest.fixture
def settings() -> dict[str, Any]:
    config = OmegaConf.load(Path("configs/training/blink_penalty_b.yaml"))
    result = OmegaConf.to_container(config.blink_penalty_b.settings, resolve=True)
    assert isinstance(result, dict)
    return {str(key): value for key, value in result.items()}


def curve(length: int = 30) -> np.ndarray:
    return np.full((length, 2), 0.1)


def score(
    gt: np.ndarray,
    pred: np.ndarray,
    settings: dict[str, Any],
    statuses: list[str] | None = None,
) -> dict[str, Any]:
    return evaluate_blink_penalty(
        gt, pred, statuses or ["reliable"] * len(gt), 30, settings
    )


def test_exact_quality_and_structure(settings: dict[str, Any]) -> None:
    gt = curve()
    gt[5:10] = 0.8
    result = score(gt, gt.copy(), settings)
    assert result["quality"]["total"] == 0
    assert result["structure"]["status"] == "pass"
    assert result["structure"]["count"]["checked"] is False
    assert result["diagnostics"]["adjacent_change_mse"] == 0
    json.dumps(result, allow_nan=False)


def test_peak_change_has_only_small_continuous_quality_cost(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[5:10] = 0.8
    pred = gt.copy()
    pred[5] += 2e-6
    result = score(gt, pred, settings)
    assert 0 < result["quality"]["total"] < 1e-11
    assert result["structure"]["status"] == "pass"
    assert result["quality"]["events"][0]["valid_points"] == 10


def test_every_reliable_point_improvement_strictly_decreases_quality(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[8:12] = 0.8
    pred = np.full_like(gt, 0.4)
    original = score(gt, pred, settings)["quality"]["total"]
    for frame in range(len(gt)):
        for eye in range(2):
            improved = pred.copy()
            improved[frame, eye] = gt[frame, eye]
            assert score(gt, improved, settings)["quality"]["total"] < original


def test_missing_eye_threshold_crossing_does_not_add_quality_terms(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[5:10] = 0.8
    before = gt.copy()
    before[5:10, 1] = 0.34
    after = before.copy()
    after[5:10, 1] = 0.36
    a, b = score(gt, before, settings), score(gt, after, settings)
    assert b["quality"]["total"] < a["quality"]["total"]
    assert (
        a["quality"]["events"][0]["valid_points"]
        == b["quality"]["events"][0]["valid_points"]
    )
    assert any(item["kind"] == "missing_eye" for item in a["structure"]["failures"])


def test_adjacent_change_is_diagnostic_only(settings: dict[str, Any]) -> None:
    gt = np.full((2, 2), 0.5)
    before = np.asarray([[0.7, 0.5], [0.52, 0.5]])
    after = np.asarray([[0.7, 0.5], [0.5, 0.5]])
    a, b = score(gt, before, settings), score(gt, after, settings)
    assert b["quality"]["total"] < a["quality"]["total"]
    assert (
        b["diagnostics"]["adjacent_change_mse"]
        > a["diagnostics"]["adjacent_change_mse"]
    )


def test_background_extension_does_not_dilute_error(settings: dict[str, Any]) -> None:
    gt = curve(17)
    pred = gt.copy()
    pred[16] += 0.1
    baseline = score(gt, pred, settings)["quality"]["total"]
    for extra_length in (1, 13, 14, 100):
        longer_gt = np.concatenate([gt, curve(extra_length)])
        longer_pred = np.concatenate([pred, curve(extra_length)])
        assert score(longer_gt, longer_pred, settings)["quality"]["total"] == baseline


def test_event_average_does_not_punish_legal_longer_truth(
    settings: dict[str, Any],
) -> None:
    totals = []
    for length in (3, 9, 18):
        gt = curve(30)
        gt[5 : 5 + length] = 0.8
        pred = gt.copy()
        pred[5 : 5 + length] -= 0.1
        totals.append(score(gt, pred, settings)["quality"]["event_total"])
    assert np.allclose(totals, totals[0], rtol=0, atol=1e-16)


def test_nonzero_background_and_no_event_remain_scored(
    settings: dict[str, Any],
) -> None:
    gt = np.full((30, 2), 0.2)
    pred = gt.copy()
    pred[8:12] = 0.3
    result = score(gt, pred, settings)
    assert result["structure"]["gt_count"] == 0
    assert result["quality"]["event_mean"] is None
    assert result["quality"]["background_total"] > 0
    assert result["structure"]["status"] == "pass"


def test_only_original_time_comparison(settings: dict[str, Any]) -> None:
    gt = curve()
    gt[8:12] = 0.8
    pred = curve()
    pred[9:13] = 0.8
    result = score(gt, pred, settings)
    assert result["quality"]["total"] > 0
    assert result["structure"]["matches"][0]["eyes"][0]["duration_error_frames"] == 0


def test_count_looks_inside_interval_and_preserves_original_quality(
    settings: dict[str, Any],
) -> None:
    gt = curve(20)
    gt[3:5] = gt[9:11] = 0.8
    pred = curve(20)
    pred[3:5] = 0.34
    pred[5:9] = 0.32
    pred[9:11] = 0.38
    original = pred.copy()
    result = score(gt, pred, settings)
    count = result["structure"]["count"]
    assert count["status"] == "pending_review"
    assert count["certified"] is True
    assert count["raw_difference"] == -1
    assert not any(
        item["kind"] == "missing_event" for item in result["structure"]["failures"]
    )
    assert np.array_equal(pred, original)
    for offset in (-0.05, 0.05):
        events, _ = detect_events(pred + offset, np.ones(20, dtype=bool), settings)
        assert len(events) != 2
    witness = count["witness"]
    closures = []
    for eye, key in enumerate(("left_offset_exact", "right_offset_exact")):
        offset = Fraction(witness[key])
        mask = np.asarray(
            [
                Fraction(float(value)) + offset
                >= Fraction(float(np.float32(settings["close_threshold"])))
                for value in pred[:, eye].astype(np.float32)
            ],
            dtype=bool,
        )
        closures.append(
            eye_closures(
                pred[:, eye].astype(np.float32),
                np.ones(20, dtype=bool),
                eye,
                settings,
                closed=mask,
            )
        )
    events, ambiguous = pair_eyes(
        closures[0], closures[1], settings["pair_tolerance_frames"]
    )
    assert len(events) == 2 and not ambiguous


def test_count_impossible_is_certified_failure(settings: dict[str, Any]) -> None:
    gt = curve()
    gt[5:10] = 0.8
    result = score(gt, curve(), settings)
    count = result["structure"]["count"]
    assert count["status"] == "fail" and count["certified"]
    assert count["states_examined"] == count["total_joint_states"]
    assert result["structure"]["status"] == "fail"


def test_search_budget_is_pending_not_proof_of_failure(
    settings: dict[str, Any],
) -> None:
    settings["max_joint_states"] = 1
    gt = curve()
    gt[5:10] = 0.8
    pred = curve()
    pred[5:10] = 0.34
    result = score(gt, pred, settings)
    assert result["structure"]["count"]["status"] == "pending_review"
    assert not result["structure"]["count"]["certified"]
    assert result["structure"]["status"] == "pending_review"
    assert result["coverage"]["reliable_frames"] == len(gt)


def test_unknown_gap_cannot_create_certified_event_count(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[5:15] = 0.8
    pred = gt.copy()
    statuses = ["reliable"] * len(gt)
    statuses[10] = "unknown"
    gt[10] = np.nan
    pred[10] = np.inf
    result = score(gt, pred, settings, statuses)
    assert result["structure"]["count"]["status"] == "insufficient_evidence"
    assert result["structure"]["automatic_pass"] is False
    assert result["quality"]["total"] == 0
    assert len(result["diagnostics"]["gt_events"]) == 2
    assert all(not event["complete"] for event in result["diagnostics"]["gt_events"])
    json.dumps(result, allow_nan=False)


def test_all_unknown_has_no_zero_quality_claim(settings: dict[str, Any]) -> None:
    result = score(curve(), curve(), settings, ["unknown"] * 30)
    assert result["quality"]["total"] is None
    assert result["quality"]["status"] == "insufficient_evidence"
    assert result["structure"]["status"] == "insufficient_evidence"


def test_single_threshold_and_equality(settings: dict[str, Any]) -> None:
    gt = curve()
    gt[5:8] = gt[9:12] = 0.8
    gt[8] = settings["close_threshold"]
    assert score(gt, gt, settings)["structure"]["gt_count"] == 1
    gt[8] = np.nextafter(np.float32(settings["close_threshold"]), np.float32(0.0))
    assert score(gt, gt, settings)["structure"]["gt_count"] == 2


def test_recovery_crossing_does_not_require_gt_baseline(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[5:10] = 0.8
    pred = gt.copy()
    pred[10:] = 0.3
    result = score(gt, pred, settings)
    assert result["structure"]["status"] == "pass"
    assert result["quality"]["background_total"] > 0


@pytest.mark.parametrize(
    "difference,expected", [(2, "pass"), (3, "fail"), (-2, "pass"), (-3, "fail")]
)
def test_duration_boundary_is_strict_and_symmetric(
    settings: dict[str, Any], difference: int, expected: str
) -> None:
    gt = curve()
    gt[5:11] = 0.8
    pred = curve()
    pred[5 : 11 + difference] = 0.8
    result = score(gt, pred, settings)
    assert result["structure"]["matches"][0]["eyes"][0]["duration_status"] == expected


def test_true_long_closure_and_relative_tolerance(settings: dict[str, Any]) -> None:
    gt = curve(100)
    gt[10:50] = 0.8
    pred = curve(100)
    pred[10:60] = 0.8
    result = score(gt, pred, settings)
    assert result["structure"]["status"] == "pass"
    pred[60] = 0.8
    assert score(gt, pred, settings)["structure"]["status"] == "fail"


def test_observed_failure_is_not_hidden_as_unknown_duration(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[5:10] = 0.8
    pred = gt.copy()
    pred[10:] = 0.8
    result = score(gt, pred, settings)
    kinds = {item["kind"] for item in result["structure"]["failures"]}
    assert "unrecovered_at_known_source_end" in kinds
    assert "duration_lower_bound" in kinds
    assert result["structure"]["matches"][0]["eyes"][0]["pred_duration_frames"] is None


def test_pairing_tie_is_pending_not_silent_choice(settings: dict[str, Any]) -> None:
    gt = curve()
    gt[10, 0] = 0.8
    gt[8, 1] = gt[12, 1] = 0.8
    result = score(gt, gt, settings)
    assert result["structure"]["status"] == "pending_review"
    assert result["structure"]["automatic_pass"] is False


def test_conditional_extra_missing_severity_order(settings: dict[str, Any]) -> None:
    gt = curve(50)
    gt[5:10] = 0.8
    extra_one = gt.copy()
    extra_one[20:25] = 0.8
    extra_two = extra_one.copy()
    extra_two[35:40] = 0.8
    values = [
        score(gt, pred, settings)["structure"]["severity"]
        for pred in (extra_one, curve(50), extra_two)
    ]
    assert values[0] < values[1] < values[2]


def test_full_blendshape_interface_and_input_preservation(
    settings: dict[str, Any],
) -> None:
    gt = np.zeros((10, N_BLENDSHAPE))
    indices = [
        BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")
    ]
    gt[3:6, indices] = 0.8
    pred = gt.copy()
    pred[:, 0] = 0.5
    original = pred.copy()
    assert score(gt, pred, settings)["quality"]["total"] == 0
    assert np.array_equal(original, pred)


def test_quality_lipschitz_bound(settings: dict[str, Any]) -> None:
    gt = curve()
    gt[5:10] = 0.8
    before = curve()
    before[5:10] = 0.6
    after = before + 0.003
    a, b = score(gt, before, settings), score(gt, after, settings)
    bound = a["quality"]["lipschitz_constant_linf"] * 0.003
    assert abs(b["quality"]["total"] - a["quality"]["total"]) <= bound


def test_remote_unknown_does_not_hide_certified_local_miss(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[3:7] = gt[20:24] = 0.8
    pred = gt.copy()
    pred[3:7] = 0.1
    statuses = ["reliable"] * len(gt)
    statuses[27] = "unknown"
    result = score(gt, pred, settings, statuses)
    assert result["structure"]["count"]["status"] == "insufficient_evidence"
    assert any(
        item["kind"] == "missing_event" and item["gt_event"] == 0
        for item in result["structure"]["failures"]
    )
    assert result["structure"]["local_count_checks"][0]["certified"]
    assert result["structure"]["status"] == "fail"


def test_changes_are_available_per_event_eye_and_background(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[5:10] = 0.8
    pred = gt.copy()
    pred[6, 0] = 0.7
    pred[20, 1] = 0.2
    result = score(gt, pred, settings)
    event = result["quality"]["events"][0]
    assert event["adjacent_change_mse"] > 0
    assert event["per_eye_changes"][0]["adjacent_change_mse"] > 0
    assert event["per_eye_changes"][1]["adjacent_change_mse"] == 0
    assert (
        result["quality"]["background_blocks"][1]["per_eye_changes"][1][
            "adjacent_change_mse"
        ]
        > 0
    )


def test_remote_unknown_does_not_hide_certified_local_extra(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[3:7] = gt[20:24] = 0.8
    pred = gt.copy()
    pred[9:11] = 0.8
    statuses = ["reliable"] * len(gt)
    statuses[27] = "unknown"
    result = score(gt, pred, settings, statuses)
    assert result["structure"]["count"]["status"] == "insufficient_evidence"
    assert any(
        item["kind"] == "extra_event" for item in result["structure"]["failures"]
    )
    assert result["structure"]["status"] == "fail"


def test_extra_eye_is_reported_and_quality_scored_without_new_gate(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[5:10, 0] = 0.8
    pred = gt.copy()
    pred[5:10, 1] = 0.8
    result = score(gt, pred, settings)
    assert result["quality"]["total"] > 0
    assert result["structure"]["status"] == "pass"
    assert result["structure"]["extra_eye_gate_enabled"] is False
    extra = result["structure"]["composition_differences"][0]
    assert extra["eye"] == 1 and extra["required"] is False and extra["diagnostic_only"]


def test_global_count_pending_does_not_hide_independent_local_miss(
    settings: dict[str, Any],
) -> None:
    gt = curve(40)
    gt[5:10] = gt[23:29] = 0.8
    pred = curve(40)
    pred[23:25] = pred[27:29] = 0.8
    pred[25:27] = 0.36
    result = score(gt, pred, settings)
    assert result["structure"]["count"]["status"] == "pending_review"
    assert any(
        item["kind"] == "missing_event" and item["gt_event"] == 0
        for item in result["structure"]["failures"]
    )
    assert result["structure"]["status"] == "fail"


def test_structural_float32_compatibility_and_quality_original_precision(
    settings: dict[str, Any],
) -> None:
    gt = curve()
    gt[5:10] = 0.8
    pred = gt.copy()
    pred[7] = np.nextafter(0.8, 1.0)
    result = score(gt, pred, settings)
    assert result["quality"]["total"] > 0
    assert result["diagnostics"]["pred_events"][0]["representative_frame"] == 7
    gt[15] = float(np.float32(settings["close_threshold"]))
    pred = gt.copy()
    pred[15] = np.nextafter(pred[15], 0.0)
    result = score(gt, pred, settings)
    assert result["structure"]["gt_count"] == result["structure"]["pred_count"]
    assert result["quality"]["total"] > 0


def test_frozen_detector_compatibility_bilateral_case(settings: dict[str, Any]) -> None:
    path = Path(
        "outputs/blink_candidate_v4_frozen_20261115/bilateral_offset_missing.npz"
    )
    if not path.exists():
        pytest.skip("optional frozen source artifact unavailable")
    with np.load(path, allow_pickle=False) as archive:
        gt, pred, statuses = archive["gt"], archive["final"], archive["statuses"]
    old = build_blink_source_reference(
        clip_id="compatibility",
        sequence=pred,
        evidence_statuses=statuses.tolist(),
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=settings["close_threshold"],
            pair_tolerance_frames=settings["pair_tolerance_frames"],
            plateau_atol=settings["plateau_atol"],
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST-ONLY-compatibility",
    )
    new = score(gt, pred, settings, statuses.tolist())
    assert len(old.events) == new["structure"]["pred_count"] == 1
    assert (
        old.events[0].representative_frame
        == new["diagnostics"]["pred_events"][0]["representative_frame"]
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("huber_delta", 0),
        ("event_weight", 0),
        ("count_shift_radius", -0.1),
        ("max_joint_states", 0),
        ("source_end_known", 1),
        ("miss_severity", 3),
    ],
)
def test_invalid_settings_fail_closed(
    settings: dict[str, Any], key: str, value: Any
) -> None:
    settings[key] = value
    with pytest.raises(ValueError):
        score(curve(), curve(), settings)
