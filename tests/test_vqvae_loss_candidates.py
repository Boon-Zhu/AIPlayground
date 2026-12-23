"""冻结权重试验的附加监督契约。"""

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from scripts.experiments.vqvae.loss_candidates import candidates, extras
from src.blendshape import ACTION_CHANNEL_INDICES
from src.training.dense_original_time import DenseOriginalTimeSettings


@pytest.fixture
def opt():
    cfg = OmegaConf.load(
        Path(__file__).parents[1] / "configs/training/vqvae_loss_candidates.yaml"
    )
    cfg.small_range = 0.05
    return cfg


SETTINGS = DenseOriginalTimeSettings(0, 1, 1, 0.25, 0.25)


@pytest.mark.parametrize("span", [0.0, 0.003, 0.2])
def test_untouched_ranges(opt, span):
    x = torch.linspace(0, span, 9)[None]
    y = torch.ones_like(x, requires_grad=True)
    a, b = extras(y, x, torch.ones_like(x, dtype=torch.bool), SETTINGS, opt)
    (a + b).sum().backward()
    assert (a + b).item() == 0 and y.grad.count_nonzero() == 0


def test_gap_never_creates_change(opt):
    x = torch.tensor([[0.0, 0.0, float("nan"), 0.02, 0.02, 0.02, 0.02, 0.02]])
    y = torch.zeros_like(x, requires_grad=True)
    p, d = extras(y, x, x.isfinite(), SETTINGS, opt)
    assert p.item() > 0 and d.item() == 0
    (p + d).sum().backward()
    assert y.grad.isfinite().all() and y.grad[0, 2] == 0


def test_empty_support(opt):
    x = torch.full((2, 9), float("nan"))
    y = torch.zeros_like(x, requires_grad=True)
    p, d = extras(y, x, x.isfinite(), SETTINGS, opt)
    assert torch.equal(p + d, torch.zeros_like(p))


def test_scale_and_differences(opt):
    x = torch.linspace(0, 0.02, 9, dtype=torch.float64)[None]
    p, d = extras(torch.zeros_like(x), x, x.isfinite(), SETTINGS, opt)
    assert p.item() == pytest.approx(
        5 * x.square().mean().item() / len(ACTION_CHANNEL_INDICES)
    )
    assert d.item() == pytest.approx(
        5 * (0.02 / 8) ** 2 * (1 + 9 + 36) / 3 / len(ACTION_CHANNEL_INDICES)
    )
    _, d = extras(x + 0.2, x, x.isfinite(), SETTINGS, opt)
    assert d.item() < 1e-20


def test_cap_and_isolation(opt):
    x = torch.zeros(2, 9, 52)
    x[0, :, 25] = torch.linspace(0, 0.02, 9)
    y = torch.zeros_like(x, requires_grad=True)
    base = (y - x).square().sum() / (18 * 51)
    losses, ratio = candidates(base, y, x, x[:, :, 0].isfinite(), 25, SETTINGS, opt)
    assert 0 < ratio["bounded"][0] < 1 and not ratio["bounded"].requires_grad
    extra = torch.autograd.grad(losses["bounded"] - base, y, retain_graph=True)[0]
    grad = torch.autograd.grad(base, y)[0]
    assert extra.norm().item() == pytest.approx(
        grad.norm().item() * opt.study.gradient_cap
    )
    assert extra[1].count_nonzero() == 0
    extra[:, :, 25] = 0
    assert extra.count_nonzero() == 0


def test_reject_unbounded_weight(opt):
    opt.study.floor = 0
    x = torch.zeros(1, 9)
    with pytest.raises(ValueError):
        extras(x, x, x.isfinite(), SETTINGS, opt)


def test_center_removes_offset_but_keeps_shape_error(opt):
    x = torch.linspace(0, 0.02, 9, dtype=torch.float64)[None]
    y = (x + 0.04).requires_grad_()
    m = x.isfinite()
    p, d = extras(y, x, m, SETTINGS, opt, center=True)
    assert (p + d).item() < 1e-20
    p, d = extras(y.flip(1), x, m, SETTINGS, opt, center=True)
    assert p.item() > 0 and d.item() > 0
    (p + d).sum().backward()
    assert abs(y.grad.sum().item()) < 1e-12
