"""无更新回放用硬码解码、证据、梯度与排序检查。"""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from scripts.experiments.stage2_probe import components, gram
from src.blendshape import BLENDSHAPE_NAMES
from src.data.missing_evidence import EvidenceStatusCode
from src.training.dense_original_time import DenseOriginalTimeSettings


def test_probe_blinks_and_hard_codes():
    book = torch.zeros(2, 52)
    book[1, BLENDSHAPE_NAMES.index("eyeBlinkLeft")] = 1
    book[0, BLENDSHAPE_NAMES.index("eyeBlinkRight")] = 1
    book[:, BLENDSHAPE_NAMES.index("_neutral")] = 1
    vq = SimpleNamespace(
        quantizer=SimpleNamespace(codebook=book),
        decoder=lambda x: x.repeat_interleave(3, dim=1),
    )
    model = SimpleNamespace(vqvae=vq)
    b = dict(
        valid_frames=torch.tensor([6]),
        valid_codes=torch.tensor([2]),
        codes=torch.tensor([[1, 1]]),
        blendshape=torch.zeros(1, 6, 52),
        direct_frame_mask=torch.ones(1, 6, dtype=torch.bool),
        evidence_status=torch.full((1, 6), int(EvidenceStatusCode.RELIABLE)),
    )
    logits = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], requires_grad=True)
    settings = DenseOriginalTimeSettings(0, 1, 1, 1, 0)
    p, v, c = components(model, b, logits, 1.0, settings)
    assert p.item() == pytest.approx(1 / 51)
    assert v.item() == pytest.approx(2 / (5 * 51))
    assert torch.equal(c, F.cross_entropy(logits.transpose(1, 2), b["codes"]))
    g = torch.tensor(gram((p, v, c), [logits]))
    w = torch.tensor([1.0, 3.0, 0.001])
    loss = p + 3 * v + 0.001 * c
    grad = torch.autograd.grad(loss, logits)[0]
    assert g.diagonal().min() > 0
    torch.testing.assert_close(w @ g @ w, grad.square().sum())
    b["valid_frames"][0] = 5
    with pytest.raises(ValueError, match="填充"):
        components(model, b, logits, 1.0, settings)
