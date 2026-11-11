"""隔离12候选的输入/梯度契约；不作为采用判据。"""

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from scripts.experiments.blink_candidate.candidate import BlinkTemplateCandidate
from scripts.experiments.blink_candidate.run import fixture
from src.data.blink_references import (
    BlinkDetectionSettings,
    build_blink_source_reference,
)


def _case(name: str):
    raw = OmegaConf.to_container(
        OmegaConf.load(Path("configs/training/blink_candidate.yaml")), resolve=True
    )
    assert isinstance(raw, dict)
    cfg = raw["blink_candidate"]
    assert isinstance(cfg, dict)
    cfg = {str(k): v for k, v in cfg.items()}
    gt, pred, statuses = fixture(name, cfg)
    source = build_blink_source_reference(
        clip_id=name,
        sequence=gt,
        evidence_statuses=statuses,
        fps=cfg["fixtures"]["fps"],
        settings=BlinkDetectionSettings(**cfg["detection"]),
        rule_version=cfg["version"],
    )
    return (
        BlinkTemplateCandidate(gt, source, statuses, cfg["candidate"]),
        gt,
        pred,
        statuses,
    )


@pytest.mark.parametrize(
    "name", ["missing", "missing_eye", "explicit_none", "unknown_boundary"]
)
def test_finite_gradient_and_unknown_mask(name: str) -> None:
    candidate, _, pred, statuses = _case(name)
    value = torch.tensor(pred, requires_grad=True)
    candidate(value)["total"].backward()
    assert value.grad is not None and torch.isfinite(value.grad).all()
    mask = torch.tensor([s == "unknown" for s in statuses])
    assert torch.count_nonzero(value.grad[mask]) == 0
    other = [i for i in range(pred.shape[1]) if i not in candidate.indices]
    assert torch.count_nonzero(value.grad[:, other]) == 0
    if name in {"missing", "missing_eye"}:
        assert value.grad.norm() > 0


def test_actual_amplitude_not_peak_normalized() -> None:
    candidate, gt, _, _ = _case("exact")
    exact = candidate(torch.tensor(gt))["curve"]
    lower = gt.copy()
    lower[:, candidate.indices] *= 0.4
    assert candidate(torch.tensor(lower))["curve"] > exact


def test_partial_window_rejected() -> None:
    candidate, _, pred, _ = _case("exact")
    with pytest.raises(ValueError, match="full source"):
        candidate(torch.tensor(pred[:-1]))


def test_candidates_stay_in_matching_window_and_preserve_holding() -> None:
    candidate, gt, _, _ = _case("exact")
    assert np.isfinite(gt).all()
    assert candidate.templates
    assert all(
        len(item.values) == len(item.duration_cost) for item in candidate.templates
    )
    assert any(
        torch.count_nonzero(item.duration_cost) > 0 for item in candidate.templates
    )
