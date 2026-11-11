"""独立反例检查；不复用候选实现自己的 fixture 或几何结果作预期。"""

from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from scripts.experiments.blink_candidate_v2.candidate import BlinkProcessCandidate
from scripts.experiments.blink_candidate_v2.geometry import detect_events

from scripts.experiments.blink_candidate_v2.windows import (
    EventSupport,
    plan_blink_windows,
)
from src.blendshape import BLENDSHAPE_NAMES


_EYES = tuple(
    BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")
)


def _wave(center: float, amplitude: float = 0.8) -> np.ndarray:
    return np.interp(
        np.arange(72),
        [center - 8, center - 2, center + 2, center + 8],
        [0.05, 0.05 + amplitude, 0.05 + amplitude, 0.05],
    )


def _sequence(left: np.ndarray, right: np.ndarray | None = None) -> np.ndarray:
    sequence = np.zeros((len(left), len(BLENDSHAPE_NAMES)), dtype=np.float64)
    sequence[:, _EYES[0]] = left
    sequence[:, _EYES[1]] = left if right is None else right
    return sequence


def _candidate_settings() -> dict[str, Any]:
    config = OmegaConf.load("configs/training/blink_candidate_v2.yaml")
    return dict(config.blink_candidate_v2.candidate)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("wavy", [False, True])
def test_review_exact_curve_and_local_wave_have_zero_self_gradient(
    dtype: torch.dtype, wavy: bool
) -> None:
    curve = _wave(24)
    if wavy:
        curve[23:26] -= 0.08
    truth = _sequence(curve)
    candidate = BlinkProcessCandidate(truth, ["reliable"] * 72, _candidate_settings())
    prediction = torch.tensor(truth, dtype=dtype, requires_grad=True)
    terms = candidate(prediction)
    terms["total"].backward()
    assert prediction.grad is not None
    tolerance = 1e-6 if dtype == torch.float32 else 1e-9
    assert abs(float(terms["total"].detach())) <= tolerance
    assert float(prediction.grad.abs().max()) <= tolerance


def test_review_missing_eye_preserves_truth_intereye_offset() -> None:
    truth = _sequence(_wave(20), _wave(22))
    prediction = _sequence(_wave(30), np.full(72, 0.05))
    candidate = BlinkProcessCandidate(truth, ["reliable"] * 72, _candidate_settings())
    candidate(torch.tensor(prediction))
    matches = candidate.last_diagnostics["matches"]
    assert len(matches) == 1
    assert matches[0]["shift"] == 10.0


@pytest.mark.parametrize("shift", [-4.3, 4.3])
def test_review_timing_gradient_moves_a_translated_action_towards_truth(
    shift: float,
) -> None:
    candidate = BlinkProcessCandidate(
        _sequence(_wave(24)), ["reliable"] * 72, _candidate_settings()
    )
    displacement = torch.tensor(shift, dtype=torch.float64, requires_grad=True)
    time = torch.arange(72, dtype=torch.float64)
    rise = (time - (16 + displacement)) / 6
    fall = ((32 + displacement) - time) / 6
    curve = 0.05 + 0.8 * torch.minimum(rise, fall).clamp(0, 1)
    prediction = torch.zeros((72, len(BLENDSHAPE_NAMES)), dtype=torch.float64)
    prediction[:, list(_EYES)] = curve[:, None]
    terms = candidate(prediction)
    derivative = torch.autograd.grad(terms["timing"], displacement)[0]
    assert torch.isfinite(derivative)
    assert float(derivative.detach()) * shift > 0


def test_review_duration_gradient_shortens_overlong_closing_stage() -> None:
    candidate = BlinkProcessCandidate(
        _sequence(_wave(24)), ["reliable"] * 72, _candidate_settings()
    )
    closing = torch.tensor(10.3, dtype=torch.float64, requires_grad=True)
    time = torch.arange(72, dtype=torch.float64)
    rise = (time - (22 - closing)) / closing
    fall = (32 - time) / 6
    curve = 0.05 + 0.8 * torch.minimum(rise, fall).clamp(0, 1)
    prediction = torch.zeros((72, len(BLENDSHAPE_NAMES)), dtype=torch.float64)
    prediction[:, list(_EYES)] = curve[:, None]
    terms = candidate(prediction)
    derivative = torch.autograd.grad(terms["duration"], closing)[0]
    assert torch.isfinite(derivative)
    assert float(derivative.detach()) > 0


def test_review_signal_gate_does_not_jump_to_a_different_formation_target() -> None:
    candidate = BlinkProcessCandidate(
        _sequence(_wave(20)), ["reliable"] * 72, _candidate_settings()
    )
    losses = []
    for amplitude in (0.02 - 1e-7, 0.02 + 1e-7):
        terms = candidate(torch.tensor(_sequence(_wave(35, amplitude))))
        losses.append(float(terms["total"].detach()))
    assert abs(losses[1] - losses[0]) < 1e-3


def test_review_recovery_evidence_boundary_does_not_erase_observed_error() -> None:
    candidate = BlinkProcessCandidate(
        _sequence(_wave(20)), ["reliable"] * 72, _candidate_settings()
    )
    losses = []
    for epsilon in (-1e-7, 1e-7):
        curve = np.interp(np.arange(72), [12, 18, 22, 69], [0.05, 0.85, 0.85, 0.05])
        curve[70] = 0.055
        curve[71] = 0.06 + epsilon
        terms = candidate(torch.tensor(_sequence(curve)))
        losses.append(float(terms["total"].detach()))
    assert abs(losses[1] - losses[0]) < 1e-3


def test_review_conflicting_events_keep_identity_and_move_apart() -> None:
    time = np.arange(72)
    first = np.interp(time, [10, 18, 22, 30], [0.05, 0.85, 0.85, 0.05])
    second = np.interp(time, [34, 42, 46, 54], [0.05, 0.85, 0.85, 0.05])
    candidate = BlinkProcessCandidate(
        _sequence(np.maximum(first, second)),
        ["reliable"] * 72,
        _candidate_settings(),
    )
    centers = torch.tensor([29.0, 35.0], dtype=torch.float64, requires_grad=True)
    frames = torch.arange(72, dtype=torch.float64)[:, None]
    curve = 0.05 + 0.8 * (1 - (frames - centers).abs() / 2).clamp(0, 1).amax(dim=1)
    prediction = torch.zeros((72, len(BLENDSHAPE_NAMES)), dtype=torch.float64)
    prediction[:, list(_EYES)] = curve[:, None]
    terms = candidate(prediction)
    diagnostics = candidate.last_diagnostics
    matches = diagnostics["matches"]
    assert len(candidate.events) == len(matches) == 2
    assert len({match["prediction_id"] for match in matches}) == 2
    assert diagnostics["conflicts"]
    for event, match in zip(candidate.events, matches, strict=True):
        representative = event.representative + match["shift"]
        assert event.match_start <= representative < event.match_end
    assert (
        candidate.events[0].end + matches[0]["shift"]
        <= candidate.events[1].start + matches[1]["shift"]
    )
    derivative = torch.autograd.grad(terms["timing"], centers)[0]
    assert derivative[0] > 0
    assert derivative[1] < 0


def test_review_recovery_across_matching_boundary_remains_supervised() -> None:
    frames = np.arange(72)
    first = np.interp(frames, [6, 12, 16, 36], [0.05, 0.85, 0.85, 0.05])
    second = np.interp(frames, [40, 44, 46, 50], [0.05, 0.85, 0.85, 0.05])
    truth = _sequence(np.maximum(first, second))
    candidate = BlinkProcessCandidate(truth, ["reliable"] * 72, _candidate_settings())
    assert len(candidate.events) == 2
    boundary = candidate.events[0].match_end
    assert boundary < 36
    exact = candidate(torch.tensor(truth))["total"]
    assert float(exact.detach()) < 1e-9
    changed = truth.copy()
    changed[30:36, list(_EYES)] += 0.05
    prediction = torch.tensor(changed, requires_grad=True)
    terms = candidate(prediction)
    terms["total"].backward()
    assert prediction.grad is not None
    assert float(terms["total"].detach()) > 0
    assert float(prediction.grad[30:36, list(_EYES)].abs().sum()) > 0


def test_review_disconnected_equal_maxima_are_not_one_platform() -> None:
    values = np.array([0.05] * 3 + [0.5, 0.9, 0.5, 0.9, 0.5] + [0.05] * 3)
    events = detect_events(
        np.column_stack((values, values)),
        np.ones(len(values), dtype=bool),
        _candidate_settings(),
        hard_only=True,
        prefix="truth",
    )
    assert len(events) == 1
    assert events[0].representative == 4
    assert all(eye.peak_start == eye.peak_end == 4 for eye in events[0].eyes)


def test_review_distinct_pre_and_post_open_states_remain_complete() -> None:
    values = np.interp(np.arange(40), [10, 16, 18, 24], [0.1, 0.8, 0.8, 0.2])
    events = detect_events(
        np.column_stack((values, values)),
        np.ones(len(values), dtype=bool),
        _candidate_settings(),
        hard_only=True,
        prefix="truth",
    )
    assert len(events) == 1
    assert events[0].complete
    assert events[0].start <= 10
    assert events[0].end >= 24


def test_review_low_amplitude_undulation_retains_one_process() -> None:
    values = np.array([0.05] * 3 + [0.15, 0.25, 0.15, 0.25, 0.15] + [0.05] * 3)
    events = detect_events(
        np.column_stack((values, values)),
        np.ones(len(values), dtype=bool),
        _candidate_settings(),
        hard_only=False,
        prefix="prediction",
    )
    assert len(events) == 1
    assert not events[0].hard


def test_review_window_coverage_against_existence_oracle() -> None:
    """支持可完整装入某个合法窗口才算有完整监督，不能用 padding 补证据。"""
    for frame_count in (11, 19, 26):
        for start in range(frame_count):
            for end in range(start + 1, min(frame_count, start + 12) + 1):
                plan = plan_blink_windows(
                    frame_count, [EventSupport("one", start, end)], 12, 6, 3
                )
                possible = any(
                    window_start <= start and end <= min(frame_count, window_start + 12)
                    for window_start in range(0, frame_count, 3)
                )
                weight = sum(
                    dict(window.event_weights).get("one", 0.0)
                    for window in plan.windows
                )
                assert np.isclose(weight, float(possible))
                assert bool(plan.uncovered_events) is not possible


def test_review_isolation_keeps_independent_windows_without_splicing() -> None:
    plan = plan_blink_windows(
        183,
        [
            EventSupport("early", 3, 18),
            EventSupport("long", 60, 125),
            EventSupport("late", 150, 172),
        ],
        60,
        30,
        3,
    )
    assert [event.event_id for event in plan.isolated_events] == ["long"]
    assert plan.coverage_complete
    for event_id in ("early", "late"):
        assert np.isclose(
            sum(dict(w.event_weights).get(event_id, 0.0) for w in plan.windows), 1.0
        )
    frames = np.zeros(183)
    pairs = np.zeros(182)
    for window in plan.windows:
        assert window.end_frame <= 60 or window.start_frame >= 125
        assert window.start_frame % 3 == 0
        frames[window.start_frame : window.end_frame] += window.frame_weights
        pairs[window.start_frame : window.end_frame - 1] += window.pair_weights
    assert np.count_nonzero(frames[60:125]) == 0
    assert np.count_nonzero(pairs[59:125]) == 0
    assert np.all(np.isclose(frames, 0) | np.isclose(frames, 1))
    assert np.all(np.isclose(pairs, 0) | np.isclose(pairs, 1))


def test_review_neighbouring_isolation_does_not_fake_coverage() -> None:
    plan = plan_blink_windows(
        120,
        [EventSupport("long", 0, 61), EventSupport("short", 61, 65)],
        60,
        30,
        3,
    )
    assert not plan.coverage_complete
    assert [(event.event_id, event.reason) for event in plan.uncovered_events] == [
        ("short", "isolation_conflict")
    ]
    assert all(window.start_frame >= 63 for window in plan.windows)
