"""主模型 BlendshapeGenerator 测试。

策略（B3-6）：Mock transformers.AutoModel / AutoTokenizer（沿用
test_text_encoder.py 模式），audio_encoder / alignment / fusion / VQVAE
均为真实子模块（audio_encoder.forward 不加载 Whisper，B3-10）。
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE


BATCH = 2
T_FEAT = 150  # Whisper 特征 ~50Hz × 3.0s
T30 = 90  # 插值到 30 FPS
T = T30 // 3  # 30 码
D = 512
K = 512


VQ_CFG = OmegaConf.create(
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

MODEL_CFG = OmegaConf.create(
    {
        "d_model": D,
        "audio_encoder": {
            "model_name": "openai/whisper-large-v3",
            "sample_rate": 16000,
            "d_model": D,
            "freeze": True,
            "device": "cpu",
            "dtype": "float32",
            "max_audio_duration": 30.0,
        },
        "text_encoder": {
            "model_name": "bert-base-chinese",
            "d_model": D,
            "max_length": 512,
            "freeze": True,
            "device": "cpu",
            "dtype": "float32",
        },
        "alignment": {"d_model": D},
        "fusion": {
            "d_model": D,
            "n_layers": 2,
            "n_heads": 8,
            "dim_ff": 256,
            "dropout": 0.0,
            "activation": "relu",
            "max_input_len": 128,
        },
    }
)


class _FakeBert(nn.Module):
    """假 BERT：last_hidden_state (B, seq, 768)，[CLS] 位置固定为 1.0。"""

    def __init__(self) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.randn(768))

    def forward(self, **kwargs: object) -> SimpleNamespace:
        input_ids = kwargs["input_ids"]
        assert isinstance(input_ids, torch.Tensor)
        B, seq = input_ids.shape
        last_hidden_state = torch.zeros(B, seq, 768)
        last_hidden_state[:, 0] = 1.0  # [CLS] 可辨识值
        return SimpleNamespace(last_hidden_state=last_hidden_state)


class _FakeTokenizer:
    """假 tokenizer：返回全零 input_ids / attention_mask。"""

    def __call__(
        self, text: str | list[str], **kwargs: object
    ) -> dict[str, torch.Tensor]:
        texts = [text] if isinstance(text, str) else list(text)
        B = len(texts)
        seq = 5
        return {
            "input_ids": torch.zeros(B, seq, dtype=torch.long),
            "attention_mask": torch.ones(B, seq, dtype=torch.long),
        }


def _patch_pretrained(
    fake_bert: _FakeBert, fake_tokenizer: _FakeTokenizer
) -> ExitStack:
    """Mock transformers.AutoModel / AutoTokenizer.from_pretrained。"""
    stack = ExitStack()
    stack.enter_context(
        mock.patch("transformers.AutoModel.from_pretrained", return_value=fake_bert)
    )
    stack.enter_context(
        mock.patch(
            "transformers.AutoTokenizer.from_pretrained", return_value=fake_tokenizer
        )
    )
    return stack


@pytest.fixture
def generator() -> Iterator[BlendshapeGenerator]:
    """构造主模型，并在整个测试生命周期内 mock BERT（不触发下载），全程 eval。"""
    with _patch_pretrained(_FakeBert(), _FakeTokenizer()):
        gen = _make_generator()
        gen.eval()
        yield gen


def _make_vqvae(seed: int = 0) -> VQVAE:
    """构造随机初始化的 VQVAE（seed 可配置，保证权重差异）。"""
    torch.manual_seed(seed)
    return VQVAE(VQ_CFG)


def _make_generator(seed: int = 0) -> BlendshapeGenerator:
    """构造 BlendshapeGenerator（不触发任何预训练模型加载）。"""
    return BlendshapeGenerator(MODEL_CFG, _make_vqvae(seed))


def _make_inputs(
    code_len: int = T, t_feat: int = T_FEAT
) -> tuple[torch.Tensor, list[str], torch.Tensor, torch.Tensor]:
    """构造随机输入：audio_features (B, t_feat, 1280)、text 批量、timestamps、codes。"""
    audio_features = torch.randn(BATCH, t_feat, 1280)
    text = ["情感：平静。性格：沉稳。语境：日常对话。"] * BATCH
    timestamps = torch.tensor(
        [[[0.0, 0.4], [0.4, 0.9]], [[0.1, 0.6], [0.6, 1.1]]], dtype=torch.float32
    )
    codes = torch.randint(0, K, (BATCH, code_len))
    return audio_features, text, timestamps, codes


class TestForward:
    def test_logits_shape(self, generator: BlendshapeGenerator) -> None:
        """forward 返回 logits (B, T, K)。"""
        out = generator(*_make_inputs())
        assert out["logits"].shape == (BATCH, T, K)

    def test_teacher_forcing_causal(self, generator: BlendshapeGenerator) -> None:
        """教师强制右移：改最后一个输入码，前 T-1 位置 logits 不变（B3-15）。"""
        audio, text, timestamps, codes = _make_inputs()
        codes_modified = codes.clone()
        codes_modified[:, -1] = (codes_modified[:, -1] + 1) % K
        out1 = generator(audio, text, timestamps, codes)
        out2 = generator(audio, text, timestamps, codes_modified)
        assert torch.equal(out1["logits"][:, :-1], out2["logits"][:, :-1])

    def test_code_length_mismatch_raises(self, generator: BlendshapeGenerator) -> None:
        """训练等长契约：码长度 ≠ 音频码长度 → ValueError（B3-16）。"""
        audio, text, timestamps, _ = _make_inputs()
        codes = torch.randint(0, K, (BATCH, T + 1))
        with pytest.raises(ValueError, match="不一致"):
            generator(audio, text, timestamps, codes)


class TestFrozenVQVAE:
    def test_parameters_frozen_and_eval(self, generator: BlendshapeGenerator) -> None:
        """VQ-VAE 全冻结且 eval（B3-21）。"""
        assert all(not p.requires_grad for p in generator.vqvae.parameters())
        assert generator.vqvae.training is False

    def test_train_keeps_vqvae_eval(self, generator: BlendshapeGenerator) -> None:
        """train(mode) 后 VQ-VAE 仍 eval，防止 EMA 缓冲漂移（B3-21）。"""
        generator.train()
        assert generator.training is True
        assert generator.vqvae.training is False


class TestCheckpoint:
    def test_load_vqvae_checkpoint(
        self, generator: BlendshapeGenerator, tmp_path: Path
    ) -> None:
        """load_vqvae_checkpoint：权重一致、保持冻结 + eval（B3-21）。"""
        vqvae_source = _make_vqvae(seed=1)
        path = tmp_path / "vqvae.pt"
        torch.save(vqvae_source.state_dict(), path)

        generator.load_vqvae_checkpoint(str(path))
        source_state = vqvae_source.state_dict()
        for key, tensor in generator.vqvae.state_dict().items():
            assert torch.equal(tensor, source_state[key])
        assert all(not p.requires_grad for p in generator.vqvae.parameters())
        assert generator.vqvae.training is False


class TestGenerate:
    def test_generate_shape_range_determinism(
        self, generator: BlendshapeGenerator
    ) -> None:
        """generate：形状 (B, 9, 52)、值域 [0,1]、两次调用确定性一致（B3-20）。"""
        audio, text, timestamps, _ = _make_inputs()
        out1 = generator.generate(audio, text, timestamps, max_codes=3)
        out2 = generator.generate(audio, text, timestamps, max_codes=3)
        assert out1.shape == (BATCH, 9, 52)
        assert out1.min() >= 0.0 and out1.max() <= 1.0
        assert torch.equal(out1, out2)

    def test_generate_truncates_remainder(
        self, generator: BlendshapeGenerator, caplog: pytest.LogCaptureFixture
    ) -> None:
        """余帧处理：T30 非 3 整数倍时截断 + WARNING（B3-24）。"""
        # T_feat=152 → T30 = round(152*0.6) = 91 → 截断 1 帧 → T=30
        audio, text, timestamps, _ = _make_inputs(t_feat=152)
        with caplog.at_level("WARNING"):
            out = generator.generate(audio, text, timestamps, max_codes=3)
        assert out.shape == (BATCH, 9, 52)
        assert "截断" in caplog.text

    def test_generate_max_codes_exceeds_raises(
        self, generator: BlendshapeGenerator
    ) -> None:
        """max_codes > T → ValueError（B3-24）。"""
        audio, text, timestamps, _ = _make_inputs()
        with pytest.raises(ValueError, match="max_codes"):
            generator.generate(audio, text, timestamps, max_codes=T + 1)

    def test_decode_codes_shape(self, generator: BlendshapeGenerator) -> None:
        """decode_codes：离散码 → (B, 15, 52) Blendshape，值域 [0,1]（B3-20）。"""
        codes = torch.randint(0, K, (BATCH, 5))
        out = generator.decode_codes(codes)
        assert out.shape == (BATCH, 15, 52)
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_generate_codes_matches_generate(
        self, generator: BlendshapeGenerator
    ) -> None:
        """generate_codes 返回离散码，generate = decode_codes(generate_codes)（第五批）。"""
        audio, text, timestamps, _ = _make_inputs()
        codes = generator.generate_codes(audio, text, timestamps, max_codes=3)
        assert codes.shape == (BATCH, 3)
        assert codes.dtype == torch.long
        assert codes.min() >= 0 and codes.max() < K
        assert torch.equal(
            generator.decode_codes(codes),
            generator.generate(audio, text, timestamps, max_codes=3),
        )


class TestLoadGeneratorCheckpoint:
    """主模型裸 state_dict 加载契约（第五批 I-9）。"""

    def test_missing_file_raises(self, generator: BlendshapeGenerator) -> None:
        with pytest.raises(ValueError, match="不存在"):
            generator.load_generator_checkpoint("checkpoints/does-not-exist.pt")

    def test_materializes_bert_then_strict_loads(
        self,
        generator: BlendshapeGenerator,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """先物化冻结编码器再严格加载（BERT 未物化时会报 199 个 unexpected）。"""
        calls: list[str] = []
        monkeypatch.setattr(
            BlendshapeGenerator,
            "_materialize_frozen_encoders",
            lambda self: calls.append("materialize"),
        )
        path = tmp_path / "generator.pt"
        torch.save(generator.state_dict(), path)

        generator.load_generator_checkpoint(str(path))

        assert calls == ["materialize"]
        assert all(not p.requires_grad for p in generator.vqvae.parameters())
        assert not generator.vqvae.training

    def test_strict_load_rejects_mismatch(
        self,
        generator: BlendshapeGenerator,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            BlendshapeGenerator, "_materialize_frozen_encoders", lambda self: None
        )
        state = generator.state_dict()
        state.pop("start")
        path = tmp_path / "broken.pt"
        torch.save(state, path)
        with pytest.raises(RuntimeError):
            generator.load_generator_checkpoint(str(path))


class TestMemoryMask:
    def _spy_fusion(
        self, generator: BlendshapeGenerator
    ) -> tuple[Any, dict[str, object]]:
        """包装 fusion.forward 捕获 memory_key_padding_mask 实参。"""
        captured: dict[str, object] = {}
        real_forward = generator.fusion.forward

        def spy(*args: Any, **kwargs: Any) -> torch.Tensor:
            captured["mask"] = kwargs.get("memory_key_padding_mask")
            return real_forward(*args, **kwargs)

        return mock.patch.object(generator.fusion, "forward", side_effect=spy), captured

    def test_forward_passes_mask_to_fusion(
        self, generator: BlendshapeGenerator
    ) -> None:
        """forward 将 memory_mask 透传给 fusion（B3-32）。"""
        audio, text, timestamps, codes = _make_inputs()
        memory_mask = torch.zeros(BATCH, 3, dtype=torch.bool)
        patch, captured = self._spy_fusion(generator)
        with patch:
            generator(audio, text, timestamps, codes, memory_mask=memory_mask)
        assert captured["mask"] is memory_mask

    def test_generate_passes_mask_to_fusion(
        self, generator: BlendshapeGenerator
    ) -> None:
        """generate 将 memory_mask 透传给 fusion（B3-32）。"""
        audio, text, timestamps, _ = _make_inputs()
        memory_mask = torch.zeros(BATCH, 3, dtype=torch.bool)
        patch, captured = self._spy_fusion(generator)
        with patch:
            generator.generate(
                audio, text, timestamps, max_codes=2, memory_mask=memory_mask
            )
        assert captured["mask"] is memory_mask

    def test_default_none_backward_compat(self, generator: BlendshapeGenerator) -> None:
        """不传 memory_mask → fusion 收到 None，行为与原来一致。"""
        audio, text, timestamps, codes = _make_inputs()
        patch, captured = self._spy_fusion(generator)
        with patch:
            generator(audio, text, timestamps, codes)
        assert captured["mask"] is None


class TestConfig:
    def test_d_model_interpolation(self) -> None:
        """四节 d_model 经 ${..d_model} 插值后均等于共享键（B3-22）。"""
        from pathlib import Path

        from hydra import compose, initialize_config_dir

        config_dir = str(Path(__file__).resolve().parents[1] / "configs")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="config")
        model_cfg = cfg.model
        assert model_cfg.audio_encoder.d_model == model_cfg.d_model
        assert model_cfg.text_encoder.d_model == model_cfg.d_model
        assert model_cfg.alignment.d_model == model_cfg.d_model
        assert model_cfg.fusion.d_model == model_cfg.d_model
        assert model_cfg.d_model == 512

    def test_construction_does_not_load_pretrained(self) -> None:
        """构造不触发预训练模型加载（懒加载，B3-6）。"""
        with mock.patch(
            "transformers.AutoModel.from_pretrained",
            side_effect=AssertionError("构造不应加载 BERT"),
        ) as load_mock:
            gen = _make_generator()
        assert isinstance(gen, BlendshapeGenerator)
        load_mock.assert_not_called()


def test_free_generation_keeps_predicted_history_beyond_training_window(
    generator: BlendshapeGenerator,
) -> None:
    """TEST ONLY: 31 码超过 90 帧训练窗，逐次输入包含全部自身生成码。"""
    audio, text, timestamps, _ = _make_inputs(t_feat=155)
    histories: list[torch.Tensor] = []

    def record(_module: nn.Module, args: tuple[Any, ...]) -> None:
        histories.append(args[1].detach().clone())

    handle = generator.fusion.register_forward_pre_hook(record)
    try:
        codes = generator.generate_codes(audio, text, timestamps, max_codes=31)
    finally:
        handle.remove()
    assert codes.shape == (BATCH, 31)
    assert [history.shape[1] for history in histories] == list(range(1, 32))
    for step, history in enumerate(histories):
        if step:
            expected = generator.code_proj(
                generator.vqvae.quantizer.decode_from_codes(codes[:, :step])
            )
            torch.testing.assert_close(history[:, 1:], expected)


def test_free_generation_rejects_unsupported_fusion_length(
    generator: BlendshapeGenerator,
) -> None:
    """TEST ONLY: 位置上限以错误结束，不截断或重置历史。"""
    audio, text, timestamps, _ = _make_inputs(t_feat=325)
    with pytest.raises(ValueError, match="max_input_len"):
        generator.generate_codes(audio, text, timestamps, max_codes=65)
