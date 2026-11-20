"""阶段 1 有效长度：卷积边界隔离、整批 EMA 和监督范围回归。"""

import copy
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from src.data.dataset import blendshape_collate
from src.data.key_state_anchors import AnchorWindowReference
from src.models.vq_vae import VQVAE
from src.training.train_vqvae import _move_blendshape_batch


def make_model() -> VQVAE:
    """使用真实卷积结构构造测试模型。"""
    torch.manual_seed(42)
    return VQVAE(
        OmegaConf.create(
            {
                "n_blendshape": 52,
                "latent_dim": 16,
                "codebook_size": 32,
                "commitment_cost": 0.25,
                "ema_decay": 0.99,
                "ema_epsilon": 1e-5,
                "activation": "gelu",
            }
        )
    )


def test_cropped_forward_ignores_tail_and_matches_standalone_gradients():
    """无效尾部即使极大，也不能影响真实区间的输出或梯度。"""
    model = make_model().eval()
    x = torch.rand(3, 18, 52, requires_grad=True)
    lengths = torch.tensor([9, 11, 18])
    corrupted = x.detach().clone()
    corrupted[0, 9:] = 1e6
    corrupted[1, 9:] = -1e6
    out = model(corrupted, valid_frames=lengths)
    clean = model(x, valid_frames=lengths)
    for key in out:
        torch.testing.assert_close(out[key], clean[key])
    clean["reconstructed"].sum().backward()
    assert x.grad is not None
    assert torch.count_nonzero(x.grad[0, 9:]) == 0
    assert torch.count_nonzero(x.grad[1, 9:]) == 0
    for row, length in enumerate((9, 9, 18)):
        alone = x.detach()[row : row + 1, :length].clone().requires_grad_()
        single = model(alone)
        torch.testing.assert_close(
            clean["reconstructed"][row, :length], single["reconstructed"][0]
        )
        single["reconstructed"].sum().backward()
        assert alone.grad is not None
        torch.testing.assert_close(
            x.grad[row, :length], alone.grad[0], atol=2e-6, rtol=2e-4
        )


def test_mixed_lengths_update_ema_once_with_all_valid_latents():
    """按长度分组不得增加 EMA 次数，也不得改变 commitment 的有效码权重。"""
    model = make_model().train()
    expected = copy.deepcopy(model)
    x = torch.rand(3, 18, 52)
    lengths = torch.tensor([9, 18, 12])
    packed = torch.cat(
        [
            expected.encoder(x[i : i + 1, :n]).reshape(-1, 16)
            for i, n in enumerate(lengths.tolist())
        ]
    )[None]
    reference = expected.quantizer(packed)
    with patch.object(
        model.quantizer, "_ema_update", wraps=model.quantizer._ema_update
    ) as update:
        out = model(x, valid_frames=lengths)
    assert update.call_count == 1
    torch.testing.assert_close(out["commitment_loss"], reference["commitment_loss"])
    for key, value in expected.quantizer.state_dict().items():
        torch.testing.assert_close(model.quantizer.state_dict()[key], value)
    out["reconstructed"].sum().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


def test_rounding_updates_anchor_identity_and_supervision_without_mutating_source():
    """取整丢弃的真实尾帧不能继续作为锚点或变化端点。"""
    batch = blendshape_collate([torch.rand(12, 52)])
    batch["valid_frames"] = torch.tensor([11])
    batch["direct_frame_mask"][:] = True
    batch["change_endpoint_weights"][:] = 1
    source = torch.zeros(11, 52, dtype=torch.bool)
    source[2, 1] = True
    source[10, 1] = True
    batch["anchor_mask"] = torch.nn.functional.pad(source, (0, 0, 0, 1))[None]
    batch["anchor_reference"] = [
        AnchorWindowReference(batch["clip_id"][0], 0, 11, source)
    ]
    moved = _move_blendshape_batch(batch, torch.device("cpu"))
    assert "anchor_reference" in moved and "anchor_mask" in moved
    assert moved["valid_frames"].tolist() == [9]
    assert moved["anchor_reference"][0].end_frame == 9
    assert moved["anchor_mask"].sum() == 1
    assert not moved["direct_frame_mask"][0, 9:].any()
    assert not moved["change_endpoint_weights"][0, 9:].any()
    assert batch["anchor_mask"].sum() == 2
    assert batch["valid_frames"].tolist() == [11]


def test_rounding_does_not_hide_invalid_anchor_reference():
    batch = blendshape_collate([torch.rand(12, 52)])
    batch["valid_frames"] = torch.tensor([11])
    source = torch.ones(11, 52, dtype=torch.bool)
    batch["anchor_mask"] = torch.zeros(1, 12, 52, dtype=torch.bool)
    batch["anchor_reference"] = [
        AnchorWindowReference(batch["clip_id"][0], 0, 11, source)
    ]
    with pytest.raises(ValueError, match="锚点掩码"):
        _move_blendshape_batch(batch, torch.device("cpu"))


def test_rejects_less_than_one_complete_code():
    with pytest.raises(ValueError, match="至少包含 3 帧"):
        make_model()(torch.rand(1, 9, 52), valid_frames=torch.tensor([2]))
