"""Fusion Transformer 测试（纯 torch，无外部依赖/mock）。

覆盖：平均池化 30→10Hz、长度契约、块掩码（码因果 + 音频双向）、位置编码、
max_input_len、空对齐 memory、确定性、梯度流、dtype 跟随。
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from src.models.fusion import FusionTransformer


BATCH = 2
T30 = 90
T = T30 // 3  # 30
D = 512


def _cfg(
    max_input_len: int = 64, dropout: float = 0.0, n_layers: int = 2
) -> DictConfig:
    """构造 fusion 测试配置（OmegaConf.create 手写，决议 #19 惯例）。"""
    return OmegaConf.create(
        {
            "d_model": D,
            "n_layers": n_layers,
            "n_heads": 8,
            "dim_ff": 256,
            "dropout": dropout,
            "activation": "relu",
            "max_input_len": max_input_len,
        }
    )


def _make_model(max_input_len: int = 64) -> FusionTransformer:
    """构造并切换到 eval 的 FusionTransformer。"""
    model = FusionTransformer(_cfg(max_input_len=max_input_len))
    model.eval()
    return model


def _make_inputs(code_len: int = T) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造随机输入：audio (B, T30, D)、code_input (B, code_len, D)、memory (B, 1, D)。"""
    audio = torch.randn(BATCH, T30, D)
    code_input = torch.randn(BATCH, code_len, D)
    memory = torch.randn(BATCH, 1, D)  # [文本嵌入; 空对齐] → 长度 1
    return audio, code_input, memory


class TestPooling:
    def test_downsample_numeric(self) -> None:
        """平均池化数值 = 每 3 帧均值（B3-16）。"""
        model = _make_model()
        groups = torch.arange(T, dtype=torch.float32).view(1, T, 1)
        audio = groups.repeat_interleave(3, dim=1).repeat(1, 1, D)  # (1, 90, D)
        pooled = model._downsample_audio(audio)
        assert pooled.shape == (1, T, D)
        assert torch.allclose(pooled, groups.repeat(1, 1, D), atol=1e-5)

    def test_t30_not_divisible_raises(self) -> None:
        """T30 非 3 整数倍 → ValueError（B3-16 契约）。"""
        model = _make_model()
        audio, code_input, memory = _make_inputs()
        with pytest.raises(ValueError, match="必须能被 3 整除"):
            model(audio[:, : T30 - 1, :], code_input, memory)


class TestLengthContract:
    def test_code_len_exceeds_audio_raises(self) -> None:
        """码长度超过音频码长度 → ValueError（B3-16/B3-24）。"""
        model = _make_model()
        audio, _, memory = _make_inputs()
        code_input = torch.randn(BATCH, T + 1, D)
        with pytest.raises(ValueError, match="超过音频码长度"):
            model(audio, code_input, memory)

    def test_code_len_shorter_allowed(self) -> None:
        """generate 语义：码长度小于音频码长度允许（B3-24）。"""
        model = _make_model()
        audio, _, memory = _make_inputs()
        code_input = torch.randn(BATCH, 10, D)
        out = model(audio, code_input, memory)
        assert out.shape == (BATCH, T + 10, D)

    def test_output_shape(self) -> None:
        """训练路径输出 (B, 2T, D)。"""
        model = _make_model()
        out = model(*_make_inputs())
        assert out.shape == (BATCH, 2 * T, D)

    def test_max_input_len_exceeded_raises(self) -> None:
        """拼接长度超 max_input_len → ValueError（B3-17）。"""
        model = _make_model(max_input_len=32)  # T=30 + T_code=30 → 60 > 32
        with pytest.raises(ValueError, match="max_input_len"):
            model(*_make_inputs())


class TestBlockMask:
    def test_code_causal_last_code_does_not_affect_previous(self) -> None:
        """码块因果：改最后一个码嵌入不影响前 T-1 个码位置输出（B3-15）。"""
        model = _make_model()
        audio, code_input, memory = _make_inputs()
        code_modified = code_input.clone()
        code_modified[:, -1] += 1.0
        out1 = model(audio, code_input, memory)
        out2 = model(audio, code_modified, memory)
        assert torch.equal(out1[:, T : 2 * T - 1], out2[:, T : 2 * T - 1])

    def test_audio_bidirectional_all_code_positions_affected(self) -> None:
        """音频块双向：改音频帧 0 影响所有码位置输出（B3-15）。"""
        model = _make_model()
        audio, code_input, memory = _make_inputs()
        audio_modified = audio.clone()
        audio_modified[:, 0] += 1.0
        out1 = model(audio, code_input, memory)
        out2 = model(audio_modified, code_input, memory)
        diff = (out1[:, T:, :] - out2[:, T:, :]).abs().max(dim=-1).values  # (B, T)
        assert (diff > 1e-6).all()


class TestPositionEncoding:
    def test_buffer_shape_no_grad_and_distinct_rows(self) -> None:
        """pos_enc：形状 (max_input_len, D)、无梯度、不同位置编码不同（B3-17）。"""
        model = _make_model()
        pe = model.pos_enc
        assert pe.shape == (64, D)
        assert not pe.requires_grad
        assert pe.dtype == torch.float32
        assert not torch.equal(pe[0], pe[1])

    def test_position_information_affects_output(self) -> None:
        """清零 pos_enc 后输出变化 → 位置信息确实进入前向（B3-17）。"""
        model1 = _make_model()
        model2 = _make_model()
        model2.pos_enc.zero_()
        inputs = _make_inputs()
        out1 = model1(*inputs)
        out2 = model2(*inputs)
        assert not torch.allclose(out1, out2)

    def test_pos_enc_follows_input_dtype(self) -> None:
        """bf16 输入下输出保持 bf16，无 float32 提升（B3-17）。"""
        model = _make_model().to(torch.bfloat16)
        audio, code_input, memory = _make_inputs()
        out = model(audio.bfloat16(), code_input.bfloat16(), memory.bfloat16())
        assert out.dtype == torch.bfloat16


class TestMemoryAndDeterminism:
    def test_empty_alignment_memory_and_mask(self) -> None:
        """空对齐 memory (B,1,D) 与较长 memory + padding mask 均正常。"""
        model = _make_model()
        audio, code_input, _ = _make_inputs()
        memory = torch.randn(BATCH, 1, D)
        mask = torch.zeros(BATCH, 1, dtype=torch.bool)
        out = model(audio, code_input, memory, memory_key_padding_mask=mask)
        assert out.shape == (BATCH, 2 * T, D)

        memory2 = torch.randn(BATCH, 5, D)
        mask2 = torch.zeros(BATCH, 5, dtype=torch.bool)
        out2 = model(audio, code_input, memory2, memory_key_padding_mask=mask2)
        assert out2.shape == (BATCH, 2 * T, D)

    def test_deterministic(self) -> None:
        """eval + dropout=0：同输入同输出。"""
        model = _make_model()
        inputs = _make_inputs()
        assert torch.equal(model(*inputs), model(*inputs))

    def test_gradient_flow(self) -> None:
        """音频/码嵌入/memory 梯度流正常。"""
        model = _make_model()
        audio, code_input, memory = _make_inputs()
        audio.requires_grad_(True)
        code_input.requires_grad_(True)
        memory.requires_grad_(True)
        out = model(audio, code_input, memory)
        out.sum().backward()
        assert audio.grad is not None
        assert code_input.grad is not None
        assert memory.grad is not None
