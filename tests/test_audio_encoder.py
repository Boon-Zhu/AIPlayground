"""Whisper 音频编码器测试（Mock WhisperModel / WhisperFeatureExtractor）。

测试策略（B3-6）：Mock 外部预训练模型 + OmegaConf.create()，避免真实下载。
覆盖：extract/forward 输出形状、冻结策略、懒加载、梯度流、device/dtype 传递。
"""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from src.models.audio_encoder import WhisperAudioEncoder


CFG = OmegaConf.create(
    {
        "model_name": "openai/whisper-large-v3",
        "sample_rate": 16000,
        "d_model": 512,
        "freeze": True,
        "device": "cpu",
        "dtype": "float32",
        "max_audio_duration": 30.0,
    }
)

FEATURE_DIM = 1280


class _FakeEncoder(nn.Module):
    """假 Whisper encoder：输入 mel (B, 80, frames) → (B, frames, 1280)。"""

    def __init__(self) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.randn(FEATURE_DIM))

    def forward(self, input_features):
        B = input_features.shape[0]
        frames = input_features.shape[2]
        return SimpleNamespace(last_hidden_state=torch.randn(B, frames, FEATURE_DIM))


class _FakeWhisper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _FakeEncoder()


class _FakeFeatureExtractor:
    """假 FeatureExtractor：16kHz → 20ms 帧（~50Hz）log-mel。"""

    def __call__(self, audio, sampling_rate=None, return_tensors=None):
        if isinstance(audio, (list, tuple)):
            arrs = [np.asarray(a) for a in audio]
        else:
            arr = np.asarray(audio)
            arrs = [arr] if arr.ndim == 1 else list(arr)
        B = len(arrs)
        frames = max(arrs[0].shape[0] // 320, 1)
        return SimpleNamespace(
            input_features=torch.randn(B, 80, frames, dtype=torch.float32)
        )


@pytest.fixture
def fake_whisper() -> _FakeWhisper:
    return _FakeWhisper()


@pytest.fixture
def fake_feature_extractor() -> _FakeFeatureExtractor:
    return _FakeFeatureExtractor()


def _patch_pretrained(fake_whisper, fake_feature_extractor):
    """Mock transformers.WhisperModel / WhisperFeatureExtractor.from_pretrained。"""
    stack = ExitStack()
    stack.enter_context(
        mock.patch(
            "transformers.WhisperModel.from_pretrained",
            return_value=fake_whisper,
        )
    )
    stack.enter_context(
        mock.patch(
            "transformers.WhisperFeatureExtractor.from_pretrained",
            return_value=fake_feature_extractor,
        )
    )
    return stack


class TestWhisperAudioEncoder:
    def test_lazy_loading(self, fake_whisper, fake_feature_extractor):
        """懒加载：构造与 forward 不加载 Whisper，extract 才触发加载。"""
        enc = WhisperAudioEncoder(CFG)
        assert enc._whisper is None

        features = torch.randn(2, 50, FEATURE_DIM)
        enc(features)
        assert enc._whisper is None, "forward 不应加载 Whisper"

        with _patch_pretrained(fake_whisper, fake_feature_extractor):
            enc.extract(torch.randn(2, 16000))
        assert enc._whisper is not None, "extract 应触发加载"

    def test_extract_output_shape(self, fake_whisper, fake_feature_extractor):
        """extract 输出应为 (B, T_feat, 1280)。"""
        enc = WhisperAudioEncoder(CFG)
        audio = torch.randn(2, 16000)  # 1s → 50 帧
        with _patch_pretrained(fake_whisper, fake_feature_extractor):
            out = enc.extract(audio)
        assert out.shape == (2, 50, FEATURE_DIM), (
            f"期望 (2,50,{FEATURE_DIM})，实际 {out.shape}"
        )

    def test_extract_no_grad(self, fake_whisper, fake_feature_extractor):
        """离线提取应无梯度（ADR 0001）。"""
        enc = WhisperAudioEncoder(CFG)
        audio = torch.randn(1, 16000)
        with _patch_pretrained(fake_whisper, fake_feature_extractor):
            out = enc.extract(audio)
        assert out.requires_grad is False

    def test_extract_duration_validation(self, fake_whisper, fake_feature_extractor):
        """音频时长超过 max_audio_duration 应抛 ValueError（B3-8）。"""
        enc = WhisperAudioEncoder(CFG)
        audio = torch.randn(1, 16000 * 31)  # 31s > 30s
        with _patch_pretrained(fake_whisper, fake_feature_extractor):
            with pytest.raises(ValueError, match="超过上限"):
                enc.extract(audio)

    def test_forward_output_shape(self):
        """forward 输出应为 (B, T_30fps, d_model)。"""
        enc = WhisperAudioEncoder(CFG)
        features = torch.randn(2, 50, FEATURE_DIM)  # 50 帧 @50Hz → 30 帧 @30FPS
        out = enc(features)
        assert out.shape == (2, 30, CFG.d_model), (
            f"期望 (2,30,{CFG.d_model})，实际 {out.shape}"
        )

    def test_forward_bf16_features_cast_to_param_dtype(self):
        """离线 .pt 特征为 bfloat16（B3-28）时，forward 应转换到参数 dtype。"""
        enc = WhisperAudioEncoder(CFG)
        features = torch.randn(2, 50, FEATURE_DIM, dtype=torch.bfloat16)
        out = enc(features)
        assert out.dtype == enc.proj.weight.dtype
        assert out.shape == (2, 30, CFG.d_model)

    def test_forward_rejects_wrong_dim(self):
        """输入特征维度不是 1280 应抛 ValueError。"""
        enc = WhisperAudioEncoder(CFG)
        with pytest.raises(ValueError, match="输入特征维度"):
            enc(torch.randn(2, 50, 256))

    def test_freeze_and_proj_trainable(self, fake_whisper, fake_feature_extractor):
        """freeze=True 时 whisper encoder 参数冻结，proj 可训练（B3-3/B3-11）。"""
        enc = WhisperAudioEncoder(CFG)
        with _patch_pretrained(fake_whisper, fake_feature_extractor):
            enc.extract(torch.randn(1, 16000))
        assert enc._whisper is not None
        for p in enc._whisper.encoder.parameters():
            assert p.requires_grad is False, "Whisper encoder 应冻结"
        assert enc.proj.weight.requires_grad is True, "proj 应可训练"

    def test_proj_gradient_flow(self):
        """投影层梯度流：proj.weight 应获得梯度（B3-11）。"""
        enc = WhisperAudioEncoder(CFG)
        enc.train()
        features = torch.randn(2, 50, FEATURE_DIM)
        out = enc(features)
        out.sum().backward()
        assert enc.proj.weight.grad is not None, "proj.weight 无梯度"
        assert enc.proj.weight.grad.abs().sum() > 0, "proj.weight 梯度全零"

    def test_device_dtype_passed_to_pretrained(self):
        """device/dtype 字符串经 resolve 后传给 WhisperModel.from_pretrained。"""
        with mock.patch(
            "transformers.WhisperModel.from_pretrained",
            return_value=_FakeWhisper(),
        ) as m:
            with mock.patch(
                "transformers.WhisperFeatureExtractor.from_pretrained",
                return_value=_FakeFeatureExtractor(),
            ):
                WhisperAudioEncoder(CFG).extract(torch.randn(1, 16000))
        m.assert_called_once_with(
            "openai/whisper-large-v3",
            dtype=torch.float32,
            device_map="cpu",
        )

    def test_load_failure_wraps_runtime_error(self):
        """加载失败应包装为中文 RuntimeError（沿用 asr_align 模式）。"""
        enc = WhisperAudioEncoder(CFG)
        with mock.patch(
            "transformers.WhisperModel.from_pretrained",
            side_effect=OSError("network down"),
        ):
            with pytest.raises(RuntimeError, match="无法加载 Whisper 模型"):
                enc._ensure_model_loaded()
