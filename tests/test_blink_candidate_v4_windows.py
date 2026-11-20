"""独立窗口消费的归约、隔离与原时间监督衔接。"""

from __future__ import annotations

from typing import Any

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from scripts.experiments.blink_candidate_v2.fixtures import fixture
from scripts.experiments.blink_candidate_v2.windows import PlannedWindow
from scripts.experiments.blink_candidate_v4.candidate import (
    BlinkDenseOriginalTimeCandidate,
)
from scripts.experiments.blink_candidate_v3.windows import plan_blink_windows
from src.blendshape import BLENDSHAPE_NAMES


def _config() -> dict[str, Any]:
    raw = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_candidate_v4.yaml"), resolve=True
    )
    assert isinstance(raw, dict) and isinstance(raw["blink_candidate_v4"], dict)
    return raw["blink_candidate_v4"]


def _window(
    candidate: BlinkDenseOriginalTimeCandidate,
    value: torch.Tensor,
    window: PlannedWindow,
) -> dict[str, torch.Tensor]:
    return candidate.evaluate_window(
        value[window.start_frame : window.end_frame],
        window.start_frame,
        event_weights=dict(window.event_weights),
        frame_weights=window.frame_weights,
        pair_weights=window.pair_weights,
    )


@pytest.mark.parametrize("variant", ["ordinary", "subthreshold", "shifted", "missing"])
@pytest.mark.parametrize("interior_unknown", [False, True])
def test_window_sum_and_scattered_gradient_equal_source(
    variant: str, interior_unknown: bool
) -> None:
    """全支持覆盖时，实际 loss 和散射梯度均等价，包含跨事件边界 pair。"""
    config = _config()
    config["fixtures"].update(frame_count=180, centers=[60, 120])
    gt, prediction, statuses = fixture(
        "exact" if variant in {"ordinary", "subthreshold"} else variant, config
    )
    eyes = [BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]
    time = np.arange(180, dtype=np.float64)
    if variant in {"ordinary", "subthreshold"}:
        gt[:, eyes] = 0.1
        if variant == "subthreshold":
            gt[:, eyes] += (0.08 * np.sin(time * np.pi / 40) ** 2)[:, None]
        prediction = gt.copy()
    prediction[:, eyes] += (0.015 + 0.01 * np.cos(time * np.pi / 30))[:, None]
    if interior_unknown:
        statuses[100:105] = ["unknown"] * 5
        prediction[100:105, eyes] = 0.9
    candidate = BlinkDenseOriginalTimeCandidate(gt, statuses, config["candidate"])
    plan = plan_blink_windows(180, candidate.event_supports(), 90, 45, 3)
    assert plan.coverage_complete
    value = torch.tensor(prediction, dtype=torch.float64, requires_grad=True)
    source = candidate(value)
    source_gradient = torch.autograd.grad(source["total"], value)[0]
    outputs = [_window(candidate, value, item) for item in plan.windows]
    for key in (
        "total",
        "event",
        "ordinary",
        "event_value",
        "event_velocity",
        "ordinary_value",
        "ordinary_velocity",
    ):
        actual = torch.stack([result[key] for result in outputs]).sum()
        torch.testing.assert_close(actual, source[key], atol=1e-12, rtol=1e-10)
    gradient = torch.autograd.grad(
        torch.stack([result["total"] for result in outputs]).sum(), value
    )[0]
    torch.testing.assert_close(gradient, source_gradient, atol=1e-12, rtol=1e-10)
    if interior_unknown:
        assert torch.count_nonzero(gradient[100:105]) == 0


def test_partial_window_keeps_local_facts_without_complete_event_loss() -> None:
    config = _config()
    config["fixtures"].update(frame_count=180, centers=[87, 135])
    gt, prediction, statuses = fixture("exact", config)
    candidate = BlinkDenseOriginalTimeCandidate(gt, statuses, config["candidate"])
    plan = plan_blink_windows(180, candidate.event_supports(), 90, 45, 3)
    window = next(item for item in plan.windows if item.partial_event_ids)
    eyes = [BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]
    prediction[80:85, eyes] *= 0.5
    value = torch.tensor(prediction, dtype=torch.float64, requires_grad=True)
    result = _window(candidate, value, window)
    gradient = torch.autograd.grad(result["total"], value)[0]
    assert float(result["event"].detach()) == 0
    assert float(result["ordinary"].detach()) > 0
    assert torch.count_nonzero(gradient[80:85]) > 0
    assert torch.count_nonzero(gradient[: window.start_frame]) == 0
    assert torch.count_nonzero(gradient[window.end_frame :]) == 0
    assert (
        candidate.last_diagnostics["observed_frames"]
        == window.end_frame - window.start_frame
    )


def test_partial_window_cannot_claim_complete_event_weight() -> None:
    config = _config()
    config["fixtures"].update(frame_count=180, centers=[87, 135])
    gt, prediction, statuses = fixture("exact", config)
    candidate = BlinkDenseOriginalTimeCandidate(gt, statuses, config["candidate"])
    support = candidate.event_supports()[0]
    with pytest.raises(ValueError, match="support|complete|coverage"):
        candidate.evaluate_window(
            torch.tensor(prediction[:90], dtype=torch.float64, requires_grad=True),
            0,
            event_weights={support.event_id: 1.0},
            frame_weights=[1.0] * 90,
            pair_weights=[1.0] * 89,
        )


def test_independent_windows_do_not_share_predictions() -> None:
    config = _config()
    config["fixtures"].update(frame_count=180, centers=[60, 120])
    gt, _, statuses = fixture("exact", config)
    candidate = BlinkDenseOriginalTimeCandidate(gt, statuses, config["candidate"])
    plan = plan_blink_windows(180, candidate.event_supports(), 90, 45, 3)
    windows = [item for item in plan.windows if item.event_weights]
    assert len(windows) >= 2
    first, second = windows[:2]
    accurate = torch.tensor(gt[first.start_frame : first.end_frame], requires_grad=True)
    wrong = torch.tensor(gt[second.start_frame : second.end_frame], requires_grad=True)
    with torch.no_grad():
        wrong[:, BLENDSHAPE_NAMES.index("eyeBlinkLeft")] = 0.05
    one = candidate.evaluate_window(
        accurate,
        first.start_frame,
        event_weights=dict(first.event_weights),
        frame_weights=first.frame_weights,
        pair_weights=first.pair_weights,
    )
    two = candidate.evaluate_window(
        wrong,
        second.start_frame,
        event_weights=dict(second.event_weights),
        frame_weights=second.frame_weights,
        pair_weights=second.pair_weights,
    )
    assert float(one["total"].detach()) == 0
    assert float(two["event"].detach()) > 0
    first_gradient, second_gradient = torch.autograd.grad(
        one["total"] + two["total"], (accurate, wrong)
    )
    assert torch.count_nonzero(first_gradient) == 0
    assert torch.count_nonzero(second_gradient) > 0


def test_constant_offset_is_normalized_by_reliable_position_count() -> None:
    config = _config()
    gt = np.full((180, 52), 0.1, dtype=np.float64)
    prediction = gt.copy()
    eyes = [BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")]
    prediction[:, eyes] += 0.08
    candidate = BlinkDenseOriginalTimeCandidate(
        gt, ["reliable"] * 180, config["candidate"]
    )
    result = candidate(torch.tensor(prediction, requires_grad=True))
    epsilon = config["candidate"]["residual_epsilon"]
    assert float(result["ordinary"].detach()) == pytest.approx(
        (0.08 - epsilon) ** 2, abs=1e-12
    )
    assert float(result["event"].detach()) == 0
