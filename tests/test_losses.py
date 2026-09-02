"""训练损失测试（第四批）：数值 / 掩码 / STE 语义 / 梯度。

覆盖：vqvae_loss 权重与数值（T-4）、cross_entropy_loss 掩码（B3-31）、
velocity_consistency_loss 直通估计（T-2/ADR 0004）。
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from src.models.vq_vae import VQVAE
from src.training.losses import (
    cross_entropy_loss,
    velocity_consistency_loss,
    vqvae_loss,
)


BATCH = 2
SEQ_LEN = 90
T_CODE = SEQ_LEN // 3
K = 512

VQ_CFG: DictConfig = OmegaConf.create(
    {
        "n_blendshape": 52,
        "latent_dim": 256,
        "codebook_size": K,
        "commitment_cost": 0.25,
        "ema_decay": 0.99,
        "ema_epsilon": 1e-5,
        "activation": "gelu",
    }
)
WEIGHTS: DictConfig = OmegaConf.create(
    {"l1": 1.0, "velocity": 10.0, "commitment": 0.25}
)


def _make_vqvae() -> VQVAE:
    torch.manual_seed(0)
    model = VQVAE(VQ_CFG)
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()
    return model


class TestVqvaeLoss:
    def test_values_and_total(self) -> None:
        """已知常数输入：l1=0.2、velocity=0、commitment=0.25 → 加权后 total。"""
        out = {
            "reconstructed": torch.full((BATCH, 6, 52), 0.7),
            "commitment_loss": torch.tensor(0.25),
        }
        target = torch.full((BATCH, 6, 52), 0.5)
        loss = vqvae_loss(out, target, WEIGHTS)  # type: ignore[arg-type]
        assert loss["l1"] == pytest.approx(0.2)
        assert loss["velocity"] == pytest.approx(0.0)
        assert loss["commitment"] == pytest.approx(0.25 * 0.25)
        assert loss["total"] == pytest.approx(0.2 + 0.0 + 0.0625)

    def test_velocity_uses_frame_diff_l1(self) -> None:
        """斜坡重建 vs 常数目标：velocity = 帧间差分 L1 = 0.1（T-4）。"""
        t = torch.arange(6, dtype=torch.float32)
        recon = (t[None, :, None] * 0.1).expand(BATCH, 6, 52).clone()
        target = torch.full((BATCH, 6, 52), 0.5)
        out = {
            "reconstructed": recon,
            "commitment_loss": torch.tensor(0.0),
        }
        loss = vqvae_loss(out, target, WEIGHTS)  # type: ignore[arg-type]
        assert loss["velocity"] == pytest.approx(10.0 * 0.1)


class TestCrossEntropyLoss:
    def test_masked_mean(self) -> None:
        """valid_codes 截尾：无效码位不计入均值（B3-31）。"""
        logits = torch.randn(BATCH, 4, 5)
        codes = torch.randint(0, 5, (BATCH, 4))
        valid = torch.tensor([3, 4])
        loss = cross_entropy_loss(logits, codes, valid)["ce"]
        ce = F.cross_entropy(logits.permute(0, 2, 1), codes, reduction="none")
        expected = (ce[0, :3].sum() + ce[1, :4].sum()) / 7
        assert loss == pytest.approx(expected)

    def test_zero_valid_guard(self) -> None:
        """valid_codes 全 0 时 clamp 防除零，loss 有限。"""
        logits = torch.randn(1, 3, 5)
        codes = torch.zeros(1, 3, dtype=torch.long)
        loss = cross_entropy_loss(logits, codes, torch.zeros(1, dtype=torch.long))["ce"]
        assert torch.isfinite(loss)


class TestVelocityConsistencyLoss:
    def test_ste_forward_uses_hard_codes(self) -> None:
        """STE 前向（ADR 0004）：目标=argmax 硬解码结果时 loss≈0。"""
        vqvae = _make_vqvae()
        logits = torch.randn(BATCH, T_CODE, K, requires_grad=True)
        with torch.no_grad():
            target = vqvae.decode_from_codes(logits.argmax(dim=-1))
        valid_frames = torch.full((BATCH,), 3 * T_CODE, dtype=torch.long)
        loss = velocity_consistency_loss(logits, target, valid_frames, vqvae)[
            "velocity_consistency"
        ]
        assert loss.item() < 1e-6

    def test_ste_gradient_flows_to_logits(self) -> None:
        """STE 反向（ADR 0004）：目标加扰动后梯度经软权重路径回传 logits。"""
        vqvae = _make_vqvae()
        logits = torch.randn(BATCH, T_CODE, K, requires_grad=True)
        with torch.no_grad():
            target = vqvae.decode_from_codes(logits.argmax(dim=-1)) + 0.05
        valid_frames = torch.full((BATCH,), 3 * T_CODE, dtype=torch.long)
        loss = velocity_consistency_loss(logits, target, valid_frames, vqvae)[
            "velocity_consistency"
        ]
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0

    def test_valid_frames_mask(self) -> None:
        """帧级掩码：仅帧 i 与 i-1 均有效的位置计入（T-11 同规则）。"""
        vqvae = _make_vqvae()
        t_code = 4
        logits = torch.randn(1, t_code, K, requires_grad=True)
        blendshape = torch.zeros(1, 3 * t_code, 52)
        valid = torch.tensor([9])  # 12 帧中后 3 帧无效
        loss = velocity_consistency_loss(logits, blendshape, valid, vqvae)[
            "velocity_consistency"
        ]

        # 手动按掩码重算（前向 = argmax 硬解码）
        with torch.no_grad():
            hard = logits.argmax(-1)
            z_hard = vqvae.quantizer.decode_from_codes(hard)
            soft = torch.softmax(logits, -1)
            z_soft = soft @ vqvae.quantizer.codebook
            z = z_soft + (z_hard - z_soft).detach()  # 与损失实现同款 STE
            pred = vqvae.decoder(z)
            diff = (pred[:, 1:] - pred[:, :-1]).abs()  # target 恒 0
            mask = torch.arange(12)[None, :] < 9
            mask_v = mask[:, 1:] & mask[:, :-1]
            expected = (diff * mask_v.unsqueeze(-1)).sum() / (
                mask_v.sum() * pred.shape[2]
            )
        assert loss.detach().item() == pytest.approx(float(expected))

    def test_temperature_affects_gradient(self) -> None:
        """不同温度下软权重梯度不同。"""
        vqvae = _make_vqvae()
        blendshape = torch.rand(BATCH, 3 * T_CODE, 52)
        valid = torch.full((BATCH,), 3 * T_CODE, dtype=torch.long)

        def grad_at(temperature: float) -> float:
            logits = torch.randn(BATCH, T_CODE, K, requires_grad=True)
            loss = velocity_consistency_loss(
                logits, blendshape, valid, vqvae, temperature=temperature
            )["velocity_consistency"]
            loss.backward()
            assert logits.grad is not None
            return float(logits.grad.abs().sum())

        assert grad_at(0.1) != pytest.approx(grad_at(5.0))

    def test_frozen_decoder_no_grad(self) -> None:
        """冻结解码器与码本无梯度（B3-21）。"""
        vqvae = _make_vqvae()
        assert all(not p.requires_grad for p in vqvae.decoder.parameters())
        assert not vqvae.quantizer.codebook.requires_grad
