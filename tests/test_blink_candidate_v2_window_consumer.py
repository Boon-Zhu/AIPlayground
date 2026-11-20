"""独立于 loss 作者核对窗口计划的真实消费、归约和边界行为。"""

from __future__ import annotations

from typing import Any

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from scripts.experiments.blink_candidate_v2.candidate import BlinkProcessCandidate
from scripts.experiments.blink_candidate_v2.fixtures import fixture
from scripts.experiments.blink_candidate_v2.windows import (
    PlannedWindow,
    plan_blink_windows,
)
from src.blendshape import BLENDSHAPE_NAMES


def _config() -> dict[str, Any]:
    raw = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_candidate_v2.yaml"), resolve=True
    )
    assert isinstance(raw, dict)
    config = raw["blink_candidate_v2"]
    assert isinstance(config, dict)
    return {str(key): value for key, value in config.items()}


def _evaluate_window(
    candidate: BlinkProcessCandidate,
    prediction: torch.Tensor,
    window: PlannedWindow,
) -> dict[str, torch.Tensor]:
    return candidate.evaluate_window(
        prediction[window.start_frame : window.end_frame],
        window.start_frame,
        event_weights=dict(window.event_weights),
        frame_weights=window.frame_weights,
        pair_weights=window.pair_weights,
    )


@pytest.mark.parametrize("subthreshold", [False, True])
@pytest.mark.parametrize("interior_unknown", [False, True])
def test_ordinary_window_sum_and_scattered_gradient_equal_source(
    subthreshold: bool, interior_unknown: bool
) -> None:
    """重叠窗的实际一般监督及梯度归约等于一次源监督，不仅检查权重和。"""
    config = _config()
    frame_count = 180
    eyes = [BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]
    gt = np.zeros((frame_count, 52), dtype=np.float64)
    gt[:, eyes] = 0.1
    time = np.arange(frame_count, dtype=float)
    if subthreshold:
        gt[:, eyes] += (0.08 * np.sin(time * np.pi / 40) ** 2)[:, None]
    prediction = gt.copy()
    prediction[:, eyes] += (0.025 + 0.015 * np.cos(time * np.pi / 30))[:, None]
    statuses = ["reliable"] * frame_count
    if interior_unknown:
        statuses[65:70] = ["unknown"] * 5
        prediction[65:70, eyes] = 0.9
    candidate = BlinkProcessCandidate(gt, statuses, config["candidate"])
    assert candidate.event_supports() == ()
    plan = plan_blink_windows(frame_count, (), 90, 45, 3)
    value = torch.tensor(prediction, dtype=torch.float64, requires_grad=True)
    whole = candidate(value)
    whole_gradient = torch.autograd.grad(whole["total"], value)[0]
    components = [_evaluate_window(candidate, value, window) for window in plan.windows]
    for name in ("background", "total", "action", "timing", "interaction", "extra"):
        total = torch.stack([row[name] for row in components]).sum()
        assert float(total.detach()) == pytest.approx(
            float(whole[name].detach()), abs=1e-12
        )
    window_gradient = torch.autograd.grad(
        torch.stack([row["total"] for row in components]).sum(), value
    )[0]
    torch.testing.assert_close(window_gradient, whole_gradient, atol=1e-12, rtol=1e-10)
    if interior_unknown:
        assert torch.count_nonzero(window_gradient[65:70]) == 0


def test_complete_event_window_components_share_source_event_identity_and_weight() -> (
    None
):
    config = _config()
    config["fixtures"].update(frame_count=180, centers=[60, 120])
    gt, prediction, statuses = fixture("shifted", config)
    candidate = BlinkProcessCandidate(gt, statuses, config["candidate"])
    plan = plan_blink_windows(180, candidate.event_supports(), 90, 45, 3)
    value = torch.tensor(prediction, dtype=torch.float64, requires_grad=True)
    whole = candidate(value)
    source_ids = {support.event_id for support in candidate.event_supports()}
    results = []
    observed = []
    for window in plan.windows:
        results.append(_evaluate_window(candidate, value, window))
        diagnostics = candidate.last_diagnostics
        observed.append(diagnostics["observed_frames"])
        assert all(
            record["truth_id"] in source_ids for record in diagnostics["matches"]
        )
        assert {record["truth_id"] for record in diagnostics["matches"]} == set(
            dict(window.event_weights)
        )
    assert observed == [90, 90, 90]
    assert sum(bool(window.event_weights) for window in plan.windows) == 2
    for name in ("action", "timing", "interaction", "duration"):
        total = torch.stack([result[name] for result in results]).sum()
        assert float(total.detach()) == pytest.approx(
            float(whole[name].detach()), abs=1e-12
        )


def test_partial_exact_window_keeps_visible_supervision_without_extra_event() -> None:
    config = _config()
    config["fixtures"].update(frame_count=180, centers=[87, 135])
    gt, prediction, statuses = fixture("exact", config)
    candidate = BlinkProcessCandidate(gt, statuses, config["candidate"])
    plan = plan_blink_windows(180, candidate.event_supports(), 90, 45, 3)
    assert any(window.partial_event_ids for window in plan.windows)
    for window in plan.windows:
        value = torch.tensor(
            prediction[window.start_frame : window.end_frame],
            dtype=torch.float64,
            requires_grad=True,
        )
        result = candidate.evaluate_window(
            value,
            window.start_frame,
            event_weights=dict(window.event_weights),
            frame_weights=window.frame_weights,
            pair_weights=window.pair_weights,
        )
        assert float(result["total"].detach()) == pytest.approx(0.0, abs=1e-12)
        assert float(result["extra"].detach()) == 0.0
        assert float(result["discrete_count"].detach()) == 0.0
        gradient = torch.autograd.grad(result["total"], value)[0]
        assert torch.count_nonzero(gradient) == 0
        if window.partial_event_ids:
            assert float(result["action"].detach()) == 0.0
            assert candidate.last_diagnostics["matches"] == []


def test_partial_wrong_curve_gets_visible_gradient_without_fabricating_full_event() -> (
    None
):
    config = _config()
    config["fixtures"].update(frame_count=180, centers=[87, 135])
    gt, prediction, statuses = fixture("exact", config)
    candidate = BlinkProcessCandidate(gt, statuses, config["candidate"])
    plan = plan_blink_windows(180, candidate.event_supports(), 90, 45, 3)
    window = next(window for window in plan.windows if window.partial_event_ids)
    indices = [
        BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")
    ]
    prediction[80:85, indices] *= 0.5
    value = torch.tensor(prediction, dtype=torch.float64, requires_grad=True)
    result = _evaluate_window(candidate, value, window)
    gradient = torch.autograd.grad(result["total"], value)[0]

    assert float(result["background"].detach()) > 0
    assert float(result["action"].detach()) == 0.0
    assert float(result["extra"].detach()) == 0.0
    assert torch.count_nonzero(gradient[80:85]) > 0
    assert torch.count_nonzero(gradient[: window.start_frame]) == 0
    assert torch.count_nonzero(gradient[window.end_frame :]) == 0


def test_partial_window_cannot_claim_complete_event_weight() -> None:
    config = _config()
    config["fixtures"].update(frame_count=180, centers=[87, 135])
    gt, prediction, statuses = fixture("exact", config)
    candidate = BlinkProcessCandidate(gt, statuses, config["candidate"])
    support = candidate.event_supports()[0]
    value = torch.tensor(prediction[:90], dtype=torch.float64, requires_grad=True)

    with pytest.raises(ValueError, match="full source support coverage"):
        candidate.evaluate_window(
            value,
            0,
            event_weights={support.event_id: 1.0},
            frame_weights=[1.0] * 90,
            pair_weights=[1.0] * 89,
        )


def test_constant_offset_anchor_loss_is_not_diluted_by_source_length() -> None:
    """平坦 GT 只在首尾锚定时，位置误差应按锚点数而非源全帧数归约。"""
    config = _config()
    eyes = [BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]
    gt = np.zeros((180, 52), dtype=np.float64)
    gt[:, eyes] = 0.1
    prediction = gt.copy()
    offset = 0.08
    prediction[:, eyes] += offset
    candidate = BlinkProcessCandidate(gt, ["reliable"] * 180, config["candidate"])
    assert candidate.event_supports() == ()
    plan = plan_blink_windows(180, (), 90, 45, 3)
    value = torch.tensor(prediction, dtype=torch.float64, requires_grad=True)
    whole = candidate(value)
    expected = (
        config["candidate"]["value_weight"]
        * (
            (offset - config["candidate"]["residual_epsilon"])
            / config["candidate"]["amplitude_scale"]
        )
        ** 2
    )
    assert float(whole["background"].detach()) == pytest.approx(expected, abs=1e-12)
    assert float(whole["total"].detach()) == pytest.approx(expected, abs=1e-12)
    outputs = [_evaluate_window(candidate, value, window) for window in plan.windows]
    combined = torch.stack([output["background"] for output in outputs]).sum()
    assert float(combined.detach()) == pytest.approx(expected, abs=1e-12)
