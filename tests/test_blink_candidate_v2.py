"""眨眼过程原型的源证据、归属和梯度契约；训练收益由独立协议判断。"""

from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from scripts.experiments.blink_candidate.run import fixture
from scripts.experiments.blink_candidate_v2.candidate import BlinkProcessCandidate
from scripts.experiments.blink_candidate_v2.geometry import detect_events, match_events
from scripts.experiments.blink_candidate_v2.windows import plan_blink_windows
from src.blendshape import BLENDSHAPE_NAMES


def _config() -> dict[str, Any]:
    raw = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_candidate_v2.yaml"), resolve=True
    )
    assert isinstance(raw, dict)
    return dict(raw["blink_candidate_v2"])


def _case(name: str) -> tuple[BlinkProcessCandidate, np.ndarray, np.ndarray, list[str]]:
    cfg = _config()
    gt, pred, statuses = fixture(name, cfg)
    return BlinkProcessCandidate(gt, statuses, cfg["candidate"]), gt, pred, statuses


@pytest.mark.parametrize("name", ["exact", "wavy", "explicit_none"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_fixed_point(name: str, dtype: torch.dtype) -> None:
    candidate, _, pred, _ = _case(name)
    value = torch.tensor(pred, dtype=dtype, requires_grad=True)
    terms = candidate(value)
    terms["total"].backward()
    assert terms["total"].item() == 0
    assert value.grad is not None and torch.count_nonzero(value.grad) == 0


@pytest.mark.parametrize(
    "name", ["missing", "missing_eye", "low_amplitude", "no_recovery"]
)
def test_impaired_has_finite_eye_gradient_only(name: str) -> None:
    candidate, _, pred, _ = _case(name)
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    candidate(value)["total"].backward()
    assert value.grad is not None and torch.isfinite(value.grad).all()
    assert value.grad[:, candidate.indices].abs().sum() > 0
    other = [i for i in range(pred.shape[1]) if i not in candidate.indices]
    assert torch.count_nonzero(value.grad[:, other]) == 0


def test_all_unknown_has_connected_zero_gradient() -> None:
    _, gt, pred, _ = _case("missing")
    candidate = BlinkProcessCandidate(gt, ["unknown"] * len(gt), _config()["candidate"])
    value = torch.tensor(pred, requires_grad=True)
    terms = candidate(value)
    terms["total"].backward()
    assert terms["total"].item() == terms["discrete_count"].item() == 0
    assert value.grad is not None and torch.count_nonzero(value.grad) == 0


def test_unknown_values_do_not_receive_gradient() -> None:
    candidate, _, pred, statuses = _case("unknown_boundary")
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    candidate(value)["total"].backward()
    assert value.grad is not None
    assert torch.count_nonzero(value.grad[[s != "reliable" for s in statuses]]) == 0


def test_source_is_copied_and_fingerprinted() -> None:
    candidate, gt, pred, _ = _case("exact")
    before = candidate(torch.tensor(pred))["total"].item()
    fingerprint = candidate.source_fingerprint
    gt[:] = 0
    assert candidate(torch.tensor(pred))["total"].item() == before
    assert candidate.source_fingerprint == fingerprint


@pytest.mark.parametrize("kind", ["shape", "nan", "range", "status"])
def test_invalid_source_fails_closed(kind: str) -> None:
    _, gt, _, statuses = _case("exact")
    if kind == "shape":
        gt = gt[:, :-1]
    elif kind == "nan":
        gt[0, 0] = np.nan
    elif kind == "range":
        gt[0, 0] = 1.1
    else:
        statuses[0] = "unrecognized"
    with pytest.raises(ValueError):
        BlinkProcessCandidate(gt, statuses, _config()["candidate"])


def test_missing_recovery_anchors_to_existing_closing_start() -> None:
    candidate, _, pred, _ = _case("no_recovery")
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    terms = candidate(value)
    terms["total"].backward()
    assert candidate.last_diagnostics["matches"][0]["shift"] == 0
    assert value.grad is not None
    assert value.grad[40:60, candidate.indices].mean() > 0
    assert candidate.last_diagnostics["matches"][0]["phases"][1]["duration_lower_bound"]


def test_combined_defect_strengthens_closing_and_releases_tail() -> None:
    candidate, _, pred, _ = _case("no_recovery")
    pred[:, candidate.indices] = 0.05 + 0.25 * (pred[:, candidate.indices] - 0.05)
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    candidate(value)["total"].backward()
    assert value.grad is not None
    assert value.grad[15:18, candidate.indices].mean() < 0
    assert value.grad[40:60, candidate.indices].mean() > 0


def test_subthreshold_truth_and_extra_use_only_general_supervision() -> None:
    candidate, gt, pred, statuses = _case("low_amplitude")
    gt = pred.copy()
    candidate = BlinkProcessCandidate(gt, statuses, _config()["candidate"])
    assert not candidate.events
    value = torch.tensor(gt * 0.8, dtype=torch.float64, requires_grad=True)
    terms = candidate(value)
    assert terms["background"] > 0
    assert terms["action"].item() == terms["extra"].item() == 0
    assert terms["discrete_count"].item() == 0
    assert (
        candidate.last_diagnostics["background_anchor_positions"]
        <= 2 * _config()["candidate"]["anchor_max_per_channel"]
    )


def test_nearest_correspondence_ignores_action_quality() -> None:
    settings = _config()["candidate"]
    frames = np.arange(80)

    def pulse(center: int, peak: float) -> np.ndarray:
        return np.interp(frames, [center - 4, center, center + 4], [0.05, peak, 0.05])

    truth_values = np.column_stack((pulse(40, 0.9), pulse(40, 0.9)))
    prediction = np.maximum(pulse(35, 0.15), pulse(50, 0.9))
    truth = detect_events(
        truth_values, np.ones(80, dtype=bool), settings, hard_only=True, prefix="gt"
    )
    predicted = detect_events(
        np.column_stack((prediction, prediction)),
        np.ones(80, dtype=bool),
        settings,
        hard_only=False,
        prefix="pred",
    )
    matched = match_events(truth, predicted)
    assert matched["gt_0"].representative == 35


def test_general_window_weights_sum_to_source_loss() -> None:
    cfg = _config()["candidate"]
    n = 180
    gt = np.zeros((n, len(BLENDSHAPE_NAMES)))
    eyes = [BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]
    gt[:, eyes] = 0.1
    candidate = BlinkProcessCandidate(gt, ["reliable"] * n, cfg)
    pred = gt.copy()
    pred[:, eyes] += np.linspace(0, 0.05, n)[:, None]
    full = candidate(torch.tensor(pred))["total"]
    plan = plan_blink_windows(n, (), 90, 45, 3)
    pieces = []
    for window in plan.windows:
        pieces.append(
            candidate.evaluate_window(
                torch.tensor(pred[window.start_frame : window.end_frame]),
                window.start_frame,
                event_weights=dict(window.event_weights),
                frame_weights=window.frame_weights,
                pair_weights=window.pair_weights,
            )["total"]
        )
    assert torch.allclose(torch.stack(pieces).sum(), full, atol=1e-12)


def test_partial_window_keeps_source_identity_without_false_extra() -> None:
    candidate, gt, _, _ = _case("exact")
    value = torch.tensor(gt[18:40], dtype=torch.float64, requires_grad=True)
    terms = candidate.evaluate_window(
        value, 18, event_weights={}, frame_weights=[1.0] * 22, pair_weights=[1.0] * 21
    )
    assert (
        terms["total"].item()
        == terms["extra"].item()
        == terms["discrete_count"].item()
        == 0
    )
    assert candidate.events[0].event_id == "gt_0"


def test_merged_process_fill_does_not_erase_the_other_truth_action() -> None:
    candidate, _, pred, _ = _case("merged_events")
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    terms = candidate(value)
    terms["fill"].backward()
    assert candidate.last_diagnostics["matches"][0]["prediction_id"] is None
    assert candidate.last_diagnostics["matches"][0]["shift"] == 0
    assert value.grad is not None
    # GT1 的过程原已正确，属于 GT2 的补全不得把它当作背景压低。
    assert torch.count_nonzero(value.grad[11:20, candidate.indices]) == 0
    assert torch.all(value.grad[20, candidate.indices] <= 0)


def test_phase_interpolation_roundoff_does_not_activate_shape_gradient() -> None:
    cfg = _config()
    gt, pred, statuses = fixture("closing_short", cfg)
    settings = dict(cfg["candidate"])
    settings.update(duration_weight=0.0, timing_weight=0.0, interaction_weight=0.0)
    candidate = BlinkProcessCandidate(gt, statuses, settings)
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    terms = candidate(value)
    terms["total"].backward()
    assert terms["action"].item() == 0
    assert value.grad is not None and torch.count_nonzero(value.grad) == 0


def test_collision_timing_keeps_interaction_action_multiplier_bounded() -> None:
    frames = np.arange(72)
    first = np.interp(frames, [10, 18, 22, 30], [0.05, 0.85, 0.85, 0.05])
    second = np.interp(frames, [34, 42, 46, 54], [0.05, 0.85, 0.85, 0.05])
    eyes = [BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]
    truth = np.zeros((72, len(BLENDSHAPE_NAMES)))
    truth[:, eyes] = np.maximum(first, second)[:, None]
    prediction = truth.copy()
    prediction[:, eyes] = (
        0.05
        + 0.8
        * np.maximum(1 - np.abs(frames[:, None] - np.array([29, 35])) / 2, 0).max(
            axis=1
        )
    )[:, None]
    candidate = BlinkProcessCandidate(truth, ["reliable"] * 72, _config()["candidate"])
    terms = candidate(torch.tensor(prediction, dtype=torch.float64, requires_grad=True))
    assert candidate.last_diagnostics["conflicts"]
    assert 0 <= terms["timing"].item() < 1
    assert 0 <= terms["interaction"].item() <= terms["action"].item()
