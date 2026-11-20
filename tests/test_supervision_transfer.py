"""跨通道实验的目标复用、固定点和边界梯度契约。"""

import pytest
import torch
from omegaconf import OmegaConf

from scripts.experiments.blink_candidate_v3.candidate import BlinkOriginalTimeCandidate
from scripts.experiments.supervision_transfer import objective


@pytest.mark.parametrize("method", ["v3_ordinary", "v3_dense", "v3_event_oracle"])
def test_v3_kernel_matches_frozen_curve_terms(method: str) -> None:
    settings = OmegaConf.load(
        "configs/training/blink_candidate_v3.yaml"
    ).blink_candidate_v3.candidate
    source = object.__new__(BlinkOriginalTimeCandidate)
    source.settings = settings
    truth = torch.zeros((1, 9, 2), dtype=torch.float64)
    pred = (
        torch.linspace(0.03, 0.7, 18, dtype=torch.float64)
        .reshape(1, 9, 2)
        .requires_grad_()
    )
    observed = torch.tensor([True] * 7 + [False] * 2)
    anchors = torch.tensor([True, False, False, True, False, False, True, False, False])
    event = torch.tensor([False, True, True, True, True, False, False, False, False])
    pair = observed[1:] & observed[:-1]

    def expand(mask: torch.Tensor) -> torch.Tensor:
        return (mask.to(torch.float64) / mask.sum())[None, :, None].expand(1, -1, 2) / 2

    weights = {
        "v3": settings,
        "anchor": expand(anchors),
        "dense": expand(observed),
        "adjacent": expand(pair),
        "event": expand(event),
        "event_pairs": expand(event[1:] & event[:-1]),
    }
    value = objective(pred, truth, weights, method)
    expected = pred.sum() * 0
    for side in range(2):
        positions = observed if method == "v3_dense" else anchors
        v, d = source._curve_terms(
            pred[0, :, side], positions, pair, observed, torch.ones(9), torch.ones(8)
        )
        expected = (
            expected + (settings.value_weight * v + settings.velocity_weight * d) / 2
        )
        if method == "v3_event_oracle":
            v, d = source._curve_terms(
                pred[0, :, side],
                event,
                event[1:] & event[:-1],
                observed,
                torch.ones(9),
                torch.ones(8),
            )
            expected = (
                expected
                + (settings.value_weight * v + settings.velocity_weight * d) / 2
            )
    g1 = torch.autograd.grad(value, pred, retain_graph=True)[0]
    g2 = torch.autograd.grad(expected, pred)[0]
    torch.testing.assert_close(value, expected, rtol=0, atol=1e-15)
    torch.testing.assert_close(g1, g2, rtol=0, atol=1e-15)
    assert not bool(g1[:, 7:].any())
    exact = truth.clone().requires_grad_()
    zero = objective(exact, truth, weights, method)
    assert zero.item() == 0
    assert not bool(torch.autograd.grad(zero, exact)[0].any())
