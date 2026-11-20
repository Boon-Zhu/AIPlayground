"""v4 复用历史独立语义反例，核对真实梯度与窗口消费。"""

from __future__ import annotations

from typing import Any

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from scripts.experiments.blink_candidate_v4.candidate import (
    BlinkDenseOriginalTimeCandidate,
)
from scripts.experiments.blink_candidate_v3.windows import plan_blink_windows
from src.blendshape import BLENDSHAPE_NAMES


EYES = [BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]


def _settings() -> dict[str, Any]:
    config = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_candidate_v4.yaml"), resolve=True
    )
    assert isinstance(config, dict)
    section = config["blink_candidate_v4"]
    assert isinstance(section, dict)
    settings = section["candidate"]
    assert isinstance(settings, dict)
    return {str(key): value for key, value in settings.items()}


def _truth(
    frame_count: int = 72,
    centers: tuple[int, ...] = (20,),
    *,
    unilateral: bool = False,
) -> np.ndarray:
    result = np.zeros((frame_count, 52), dtype=np.float64)
    result[:, EYES] = 0.05
    for center in centers:
        blink = np.interp(
            np.arange(frame_count),
            [center - 8, center - 2, center + 2, center + 8],
            [0.05, 0.95, 0.95, 0.05],
        )
        for eye in EYES[:1] if unilateral else EYES:
            result[:, eye] = np.maximum(result[:, eye], blink)
    return result


def _loss_gradient(
    candidate: BlinkDenseOriginalTimeCandidate, values: np.ndarray
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    prediction = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    losses = candidate(prediction)
    return losses, torch.autograd.grad(losses["total"], prediction)[0]


def test_prediction_threshold_crossing_does_not_switch_loss_or_gradient() -> None:
    """同一个额外尖峰跨过 .35，诊断可变而优化量仍连续。"""
    truth = _truth(centers=())
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), _settings()
    )
    below, above = truth.copy(), truth.copy()
    delta = 1e-7
    below[40, EYES] = 0.35 - delta
    above[40, EYES] = 0.35 + delta
    low, low_gradient = _loss_gradient(candidate, below)
    high, high_gradient = _loss_gradient(candidate, above)
    predicted_change = float(low_gradient[40, EYES].sum()) * 2 * delta
    actual_change = float((high["total"] - low["total"]).detach())
    assert actual_change == pytest.approx(predicted_change, abs=1e-12)
    assert float((high_gradient - low_gradient).abs().max()) < 1e-6
    assert float(low["extra"].detach()) == float(high["extra"].detach()) == 0.0


def test_gradient_matches_actual_original_time_directional_derivative() -> None:
    """数值方向导数检查排除仅前向原时间、反向仍用直通代理的实现。"""
    truth = _truth()
    prediction = truth.copy()
    prediction[:, EYES] = 0.2 + 0.5 * truth[:, EYES]
    direction = np.zeros_like(prediction)
    time = np.arange(len(truth), dtype=float)
    direction[:, EYES[0]] = np.sin(0.31 * time)
    direction[:, EYES[1]] = np.cos(0.23 * time)
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), _settings()
    )
    _, gradient = _loss_gradient(candidate, prediction)
    step = 1e-6
    high = candidate(torch.tensor(prediction + step * direction))["total"]
    low = candidate(torch.tensor(prediction - step * direction))["total"]
    numerical = float((high - low) / (2 * step))
    actual = float((gradient * torch.tensor(direction)).sum())
    assert actual == pytest.approx(numerical, abs=1e-8, rel=1e-6)


def test_complete_event_action_is_not_diluted_by_extra_background() -> None:
    action = []
    for length in (72, 240):
        truth = _truth(length)
        prediction = truth.copy()
        prediction[:, EYES] = 0.05 + 0.6 * (truth[:, EYES] - 0.05)
        candidate = BlinkDenseOriginalTimeCandidate(
            truth, ["reliable"] * length, _settings()
        )
        losses, _ = _loss_gradient(candidate, prediction)
        action.append(float(losses["event"].detach()))
    assert action[0] > 0
    assert action[0] == pytest.approx(action[1], abs=1e-12)


def test_missing_and_support_external_extra_receive_opposite_corrections() -> None:
    truth = _truth()
    prediction = truth.copy()
    prediction[:, EYES] = 0.05
    prediction[52, EYES] = 0.9
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), _settings()
    )
    _, gradient = _loss_gradient(candidate, prediction)
    assert torch.all(gradient[20, EYES] < 0)
    assert torch.all(gradient[52, EYES] > 0)
    assert all(
        not (support.start_frame <= 52 < support.end_frame)
        for support in candidate.event_supports()
    )


def test_unilateral_truth_does_not_request_second_eye_blink() -> None:
    truth = _truth(unilateral=True)
    prediction = truth.copy()
    prediction[:, EYES[0]] = 0.05
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), _settings()
    )
    _, gradient = _loss_gradient(candidate, prediction)
    assert torch.count_nonzero(gradient[:, EYES[0]]) > 0
    assert torch.count_nonzero(gradient[:, EYES[1]]) == 0


def test_pair_across_event_support_boundary_remains_supervised() -> None:
    truth = _truth()
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), _settings()
    )
    support = candidate.event_supports()[0]
    outside = support.end_frame
    prediction = truth.copy()
    prediction[outside, EYES] += 0.1
    _, gradient = _loss_gradient(candidate, prediction)
    # 前一帧的位置已精确，无跨边界 pair 则不会得到此修正。
    assert torch.all(gradient[outside - 1, EYES] < 0)
    assert torch.all(gradient[outside, EYES] > 0)


def test_unknown_values_cannot_change_known_loss_or_gradient() -> None:
    truth = _truth()
    statuses = ["reliable"] * len(truth)
    statuses[34:40] = ["unknown"] * 6
    candidate = BlinkDenseOriginalTimeCandidate(truth, statuses, _settings())
    prediction = truth.copy()
    prediction[:, EYES] = 0.1 + 0.7 * truth[:, EYES]
    alternate = prediction.copy()
    alternate[34:40] = 0.99
    first, first_gradient = _loss_gradient(candidate, prediction)
    second, second_gradient = _loss_gradient(candidate, alternate)
    assert float(first["total"].detach()) == pytest.approx(
        float(second["total"].detach()), abs=1e-12
    )
    torch.testing.assert_close(first_gradient, second_gradient, atol=0, rtol=0)
    assert torch.count_nonzero(first_gradient[34:40]) == 0
    other = [index for index in range(52) if index not in EYES]
    assert torch.count_nonzero(first_gradient[:, other]) == 0


def test_incomplete_truth_keeps_known_fact_without_complete_event() -> None:
    truth = _truth()
    truth[20:, EYES] = 0.95
    settings = _settings()
    settings["source_end_known"] = False
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), settings
    )
    assert candidate.event_supports()
    assert all(not support.complete for support in candidate.event_supports())
    prediction = truth.copy()
    prediction[:, EYES] = 0.05
    losses, gradient = _loss_gradient(candidate, prediction)
    assert float(losses["event"].detach()) == 0.0
    assert float(losses["total"].detach()) > 0
    assert torch.count_nonzero(gradient[20:, EYES]) > 0


@pytest.mark.parametrize("partial", [False, True])
def test_independent_windows_reduce_to_source_loss_and_scattered_gradient(
    partial: bool,
) -> None:
    truth = _truth(180, centers=(87 if partial else 60, 135))
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), _settings()
    )
    plan = plan_blink_windows(len(truth), candidate.event_supports(), 90, 45, 3)
    assert plan.coverage_complete
    if partial:
        assert any(window.partial_event_ids for window in plan.windows)
    prediction = truth.copy()
    prediction[:, EYES] = 0.08 + 0.75 * truth[:, EYES]
    source_value = torch.tensor(prediction, requires_grad=True)
    source_losses = candidate(source_value)
    source_gradient = torch.autograd.grad(source_losses["total"], source_value)[0]
    total = 0.0
    action = 0.0
    scattered = torch.zeros_like(source_gradient)
    for window in plan.windows:
        local = torch.tensor(
            prediction[window.start_frame : window.end_frame], requires_grad=True
        )
        losses = candidate.evaluate_window(
            local,
            window.start_frame,
            event_weights=dict(window.event_weights),
            frame_weights=window.frame_weights,
            pair_weights=window.pair_weights,
        )
        total += float(losses["total"].detach())
        action += float(losses["event"].detach())
        scattered[window.start_frame : window.end_frame] += torch.autograd.grad(
            losses["total"], local
        )[0]
    assert total == pytest.approx(float(source_losses["total"].detach()), abs=1e-12)
    assert action == pytest.approx(float(source_losses["event"].detach()), abs=1e-12)
    torch.testing.assert_close(scattered, source_gradient, atol=1e-12, rtol=1e-10)


def test_partial_window_cannot_claim_complete_event() -> None:
    truth = _truth(180, centers=(87,))
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), _settings()
    )
    support = candidate.event_supports()[0]
    assert support.end_frame > 90
    with pytest.raises(ValueError):
        candidate.evaluate_window(
            torch.tensor(truth[:90]),
            0,
            event_weights={support.event_id: 1.0},
            frame_weights=[1.0] * 90,
            pair_weights=[1.0] * 89,
        )


def test_long_truth_isolated_but_independent_window_remains_trainable() -> None:
    truth = _truth(300, centers=(250,))
    long_curve = np.interp(np.arange(300), [20, 30, 135, 145], [0.05, 0.95, 0.95, 0.05])
    truth[:, EYES] = np.maximum(truth[:, EYES], long_curve[:, None])
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), _settings()
    )
    plan = plan_blink_windows(len(truth), candidate.event_supports(), 90, 45, 3)
    assert len(plan.isolated_events) == 1
    assert plan.windows
    prediction = truth.copy()
    prediction[:, EYES] = 0.05
    _, gradient = _loss_gradient(candidate, prediction)
    support = plan.isolated_events[0]
    assert torch.count_nonzero(gradient[support.start_frame : support.end_frame]) == 0
    assert torch.all(gradient[250, EYES] < 0)
    assert any(window.event_weights for window in plan.windows)


def test_complete_prediction_shift_is_not_shape_invariant() -> None:
    truth = _truth()
    prediction = truth.copy()
    prediction[:, EYES] = 0.05
    prediction[3:, EYES] = truth[:-3, EYES]
    candidate = BlinkDenseOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), _settings()
    )
    losses, gradient = _loss_gradient(candidate, prediction)
    assert float(losses["event"].detach()) > 0
    assert torch.count_nonzero(gradient) > 0
    assert "timing" not in losses
    assert "interaction" not in losses


def test_unknown_endpoint_cannot_exempt_observably_overlong_truth() -> None:
    truth = _truth(300, centers=(250,))
    long_curve = np.interp(np.arange(300), [20, 30, 149, 150], [0.05, 0.95, 0.95, 0.05])
    truth[:, EYES] = np.maximum(truth[:, EYES], long_curve[:, None])
    statuses = ["reliable"] * len(truth)
    statuses[150:165] = ["unknown"] * 15
    candidate = BlinkDenseOriginalTimeCandidate(truth, statuses, _settings())
    incomplete = [
        support for support in candidate.event_supports() if not support.complete
    ]
    assert len(incomplete) == 1
    support = incomplete[0]
    assert support.end_frame - support.start_frame > 90
    plan = plan_blink_windows(len(truth), candidate.event_supports(), 90, 45, 3)
    assert support in plan.isolated_events
    assert not plan.isolated_events[0].complete
    assert plan.windows
    prediction = truth.copy()
    prediction[:, EYES] = 0.05
    _, gradient = _loss_gradient(candidate, prediction)
    assert torch.count_nonzero(gradient[support.start_frame : support.end_frame]) == 0
    assert torch.all(gradient[250, EYES] < 0)
