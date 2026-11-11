"""原时间候选的固定目标、连续梯度与证据契约；不代替冻结优化验收。"""

from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from scripts.experiments.blink_candidate_v2.fixtures import fixture
from scripts.experiments.blink_candidate_v3.candidate import BlinkOriginalTimeCandidate
from src.blendshape import BLENDSHAPE_NAMES, N_BLENDSHAPE


def config() -> dict[str, Any]:
    raw = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_candidate_v3.yaml"), resolve=True
    )
    assert isinstance(raw, dict)
    return dict(raw["blink_candidate_v3"])


def case(
    name: str,
) -> tuple[BlinkOriginalTimeCandidate, np.ndarray, np.ndarray, list[str]]:
    settings = config()
    truth, pred, statuses = fixture(name, settings)
    return (
        BlinkOriginalTimeCandidate(truth, statuses, settings["candidate"]),
        truth,
        pred,
        statuses,
    )


@pytest.mark.parametrize(
    "name",
    ["exact", "wavy", "explicit_none", "subthreshold_truth", "changed_baseline_exact"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_is_fixed_point(name: str, dtype: torch.dtype) -> None:
    candidate, _, pred, _ = case(name)
    value = torch.tensor(pred, dtype=dtype, requires_grad=True)
    terms = candidate(value)
    terms["total"].backward()
    assert terms["total"].item() == 0
    assert value.grad is not None and torch.count_nonzero(value.grad) == 0


@pytest.mark.parametrize(
    "name",
    [
        "missing",
        "missing_eye",
        "low_amplitude",
        "no_recovery",
        "combined_low_incomplete",
        "shifted",
        "all_closed",
        "merged_events",
        "bilateral_offset_missing",
    ],
)
def test_impaired_gradient_descends_toward_fixed_truth(name: str) -> None:
    candidate, truth, pred, _ = case(name)
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    terms = candidate(value)
    terms["total"].backward()
    gradient = value.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    residual = value.detach() - torch.tensor(truth, dtype=value.dtype)
    assert float((gradient * residual).sum()) > 0
    moved = (value.detach() - 0.01 * gradient).clamp(0, 1)
    assert float(candidate(moved)["total"]) < float(terms["total"].detach())
    other = [i for i in range(N_BLENDSHAPE) if i not in candidate.indices]
    assert torch.count_nonzero(gradient[:, other]) == 0


def test_unknown_and_interpolated_are_not_silently_reliable() -> None:
    _, truth, pred, statuses = case("missing")
    statuses[14:18] = ["unknown"] * 4
    statuses[23:26] = ["interpolated"] * 3
    candidate = BlinkOriginalTimeCandidate(truth, statuses, config()["candidate"])
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    candidate(value)["total"].backward()
    assert value.grad is not None
    assert torch.count_nonzero(value.grad[[x != "reliable" for x in statuses]]) == 0


def test_all_unknown_zero_retains_autograd_connection() -> None:
    candidate, _, pred, _ = case("all_unknown")
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    terms = candidate(value)
    assert all(term.item() == 0 for term in terms.values())
    terms["total"].backward()
    assert value.grad is not None and torch.count_nonzero(value.grad) == 0


def test_truth_and_settings_are_snapshot_copies() -> None:
    settings = config()["candidate"]
    _, truth, pred, statuses = case("missing")
    candidate = BlinkOriginalTimeCandidate(truth, statuses, settings)
    before = candidate(torch.tensor(pred))["total"].item()
    fingerprint = candidate.source_fingerprint
    truth[:] = 0
    statuses[:] = ["unknown"] * len(statuses)
    settings["value_weight"] = 50
    assert candidate(torch.tensor(pred))["total"].item() == before
    assert candidate.source_fingerprint == fingerprint


def test_no_training_loss_switch_at_prediction_hard_threshold() -> None:
    candidate, _, pred, _ = case("explicit_none")
    losses: list[float] = []
    gradients: list[torch.Tensor] = []
    hard_counts: list[int] = []
    for peak in (0.35 - 1e-7, 0.35 + 1e-7):
        current = pred.astype(np.float64)
        current[20:24, candidate.indices] = peak
        value = torch.tensor(current, requires_grad=True)
        terms = candidate(value)
        terms["total"].backward()
        assert value.grad is not None
        losses.append(terms["total"].item())
        gradients.append(value.grad)
        hard_counts.append(candidate.last_diagnostics["hard_count"])
        assert terms["extra"].item() == terms["event"].item() == 0
    assert hard_counts == [0, 1]
    assert abs(losses[1] - losses[0]) < 1e-7
    assert torch.max(torch.abs(gradients[1] - gradients[0])).item() < 1e-7


def test_discrete_count_settings_do_not_change_total_or_gradient() -> None:
    _, truth, pred, statuses = case("extra_two")
    first_settings = config()["candidate"]
    second_settings = dict(first_settings, count_base=3.0, miss_penalty=4.0)
    results: list[tuple[float, float, torch.Tensor]] = []
    for settings in (first_settings, second_settings):
        candidate = BlinkOriginalTimeCandidate(truth, statuses, settings)
        value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
        terms = candidate(value)
        terms["total"].backward()
        assert value.grad is not None
        results.append(
            (terms["total"].item(), terms["discrete_count"].item(), value.grad)
        )
    assert results[0][0] == results[1][0]
    assert results[0][1] != results[1][1]
    assert torch.equal(results[0][2], results[1][2])


def test_ordinary_position_supervision_is_finite_anchors() -> None:
    truth = np.full((240, N_BLENDSHAPE), 0.05, dtype=np.float64)
    candidate = BlinkOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), config()["candidate"]
    )
    side = 0
    channel = candidate.indices[side]
    nonanchor = int(torch.nonzero(~candidate.anchor_mask[:, side])[0, 0])
    pred = truth.copy()
    pred[nonanchor, channel] += 0.1
    terms = candidate(torch.tensor(pred))
    assert int(candidate.anchor_mask[:, side].sum()) <= 32
    assert terms["ordinary_value"].item() == 0
    assert terms["ordinary_velocity"].item() > 0
    assert terms["event"].item() == 0


def test_event_mean_not_diluted_by_long_reliable_background() -> None:
    _, truth, pred, statuses = case("missing")
    expanded_truth = np.concatenate([truth, np.repeat(truth[-1:], 400, axis=0)])
    expanded_pred = np.concatenate([pred, np.repeat(pred[-1:], 400, axis=0)])
    first = BlinkOriginalTimeCandidate(truth, statuses, config()["candidate"])
    second = BlinkOriginalTimeCandidate(
        expanded_truth, statuses + ["reliable"] * 400, config()["candidate"]
    )
    assert first(torch.tensor(pred))["event"].item() == pytest.approx(
        second(torch.tensor(expanded_pred))["event"].item(), abs=1e-12
    )


def test_fixed_objective_is_convex_in_prediction_values() -> None:
    candidate, truth, pred, _ = case("all_closed")
    a = torch.tensor(pred, dtype=torch.float64)
    b = torch.tensor(truth, dtype=torch.float64)
    midpoint = candidate((a + b) / 2)["total"]
    endpoints = (candidate(a)["total"] + candidate(b)["total"]) / 2
    assert midpoint.item() <= endpoints.item()


@pytest.mark.parametrize("failure", ["shape", "nan", "range", "status", "length"])
def test_invalid_gt_rejected(failure: str) -> None:
    _, truth, _, statuses = case("exact")
    if failure == "shape":
        truth = truth[:, :-1]
    elif failure == "nan":
        truth[0, 0] = np.nan
    elif failure == "range":
        truth[0, 0] = 1.1
    elif failure == "status":
        statuses[0] = "invalid"
    else:
        statuses.pop()
    with pytest.raises(ValueError):
        BlinkOriginalTimeCandidate(truth, statuses, config()["candidate"])


@pytest.mark.parametrize("failure", ["shape", "nan", "range", "dtype"])
def test_invalid_prediction_rejected(failure: str) -> None:
    candidate, _, pred, _ = case("exact")
    value = torch.tensor(pred, dtype=torch.float64)
    if failure == "shape":
        value = value[:, :-1]
    elif failure == "nan":
        value[0, 0] = float("nan")
    elif failure == "range":
        value[0, 0] = 1.1
    else:
        value = value.half()
    with pytest.raises(ValueError):
        candidate(value)


def test_missing_recovery_receives_downward_tail_gradient() -> None:
    candidate, truth, pred, _ = case("no_recovery")
    value = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    candidate(value)["total"].backward()
    assert value.grad is not None
    tail = candidate.events[0].end + 3
    eye = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    assert pred[tail, eye] > truth[tail, eye]
    assert value.grad[tail:, eye].sum().item() > 0


def test_observed_overlong_incomplete_gt_is_also_isolated() -> None:
    truth = np.full((150, N_BLENDSHAPE), 0.05, dtype=np.float64)
    indices = [BLENDSHAPE_NAMES.index(x) for x in ("eyeBlinkLeft", "eyeBlinkRight")]
    truth[15:25, indices] = np.linspace(0.05, 0.95, 10)[:, None]
    truth[25:, indices] = 0.95
    candidate = BlinkOriginalTimeCandidate(
        truth, ["reliable"] * len(truth), config()["candidate"]
    )
    assert candidate.isolated_supports
    support = candidate.isolated_supports[0]
    assert not support.complete and support.end_frame - support.start_frame > 90
    prediction = torch.full(truth.shape, 0.2, dtype=torch.float64, requires_grad=True)
    terms = candidate(prediction)
    terms["total"].backward()
    assert prediction.grad is not None
    assert (
        torch.count_nonzero(prediction.grad[support.start_frame : support.end_frame])
        == 0
    )
    assert terms["event"].item() == 0
    assert prediction.grad[: support.start_frame, indices].abs().sum().item() > 0
    assert candidate.last_diagnostics["original_reliable_frames"] == len(truth)
    assert candidate.last_diagnostics["reliable_frames"] < len(truth)
