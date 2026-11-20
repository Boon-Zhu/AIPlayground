"""BERT-zh 文本编码器测试（Mock AutoModel / AutoTokenizer）。

测试策略（B3-6）：Mock 外部预训练模型 + OmegaConf.create()，避免真实下载。
"""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from src.models.text_encoder import BertTextEncoder, summary_to_text


CFG = OmegaConf.create(
    {
        "model_name": "bert-base-chinese",
        "d_model": 512,
        "max_length": 512,
        "freeze": True,
        "device": "cpu",
        "dtype": "float32",
    }
)


class _FakeBert(nn.Module):
    """假 BERT：last_hidden_state (B, seq, 768)，[CLS] 位置固定为 1.0。"""

    def __init__(self) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.randn(768))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> SimpleNamespace:
        B, seq = input_ids.shape
        last_hidden_state = torch.zeros(B, seq, 768)
        last_hidden_state[:, 0] = 1.0  # [CLS] 可辨识值
        return SimpleNamespace(last_hidden_state=last_hidden_state)


class _FakeTokenizer:
    """假 tokenizer：返回全零 input_ids / attention_mask。"""

    def __call__(self, text, **kwargs):
        texts = [text] if isinstance(text, str) else list(text)
        B = len(texts)
        seq = 5
        return {
            "input_ids": torch.zeros(B, seq, dtype=torch.long),
            "attention_mask": torch.ones(B, seq, dtype=torch.long),
        }


def _patch_pretrained(fake_bert, fake_tokenizer):
    """Mock transformers.AutoModel / AutoTokenizer.from_pretrained。"""
    stack = ExitStack()
    stack.enter_context(
        mock.patch(
            "transformers.AutoModel.from_pretrained",
            return_value=fake_bert,
        )
    )
    stack.enter_context(
        mock.patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=fake_tokenizer,
        )
    )
    return stack


@pytest.fixture
def fake_bert() -> _FakeBert:
    return _FakeBert()


@pytest.fixture
def fake_tokenizer() -> _FakeTokenizer:
    return _FakeTokenizer()


class TestSummaryToText:
    def test_template(self):
        """B3-13: 摘要 JSON → 固定模板文本。"""
        summary = {"emotion": "愤怒", "traits": ["冲动", "直率"], "context": "对峙"}
        assert summary_to_text(summary) == "情感：愤怒。性格：冲动、直率。语境：对峙"

    def test_empty_traits(self):
        """traits 为空时输出空性格段。"""
        summary = {"emotion": "平静", "traits": [], "context": "日常"}
        assert summary_to_text(summary) == "情感：平静。性格：。语境：日常"


class TestBertTextEncoder:
    @pytest.fixture
    def encoder(self, fake_bert, fake_tokenizer) -> BertTextEncoder:
        enc = BertTextEncoder(CFG)
        with _patch_pretrained(fake_bert, fake_tokenizer):
            enc._ensure_model_loaded()
        return enc

    def test_output_shape_single(self, encoder):
        """单条文本输出应为 (1, 1, d_model)。"""
        out = encoder("情感：平静。性格：沉稳。语境：谈判")
        assert out.shape == (1, 1, CFG.d_model), (
            f"期望 (1,1,{CFG.d_model})，实际 {out.shape}"
        )

    def test_output_shape_batch(self, encoder):
        """批量 list[str] 输入输出应为 (B, 1, d_model)。"""
        out = encoder(
            ["情感：愤怒。性格：冲动。语境：争执", "情感：平静。性格：沉稳。语境：谈判"]
        )
        assert out.shape == (2, 1, CFG.d_model)

    def test_cls_pooling_uses_first_token(self, encoder):
        """[CLS] 池化应取第 0 个 token（ADR 0002）。"""
        out = encoder("任意文本")
        proj = encoder.proj
        expected = (proj.weight.sum(dim=1) + proj.bias).view(1, 1, -1)
        assert torch.allclose(out, expected, atol=1e-6)

    def test_freeze_bert_but_proj_trainable(self, encoder):
        """freeze=True 时 BERT 参数冻结，proj 保持可训练（B3-3）。"""
        for p in encoder._bert.parameters():
            assert p.requires_grad is False
        assert encoder.proj.weight.requires_grad is True

    def test_loader_eval_is_synchronized_to_train_parent(
        self, fake_bert, fake_tokenizer
    ):
        """真实 loader 常见返回 eval；父模块 train 时加载后须同步为 train。"""
        fake_bert.eval()
        enc = BertTextEncoder(CFG)
        with _patch_pretrained(fake_bert, fake_tokenizer):
            enc._ensure_model_loaded()

        assert enc._bert is not None
        assert enc.training is True
        assert enc._bert.training is True
        assert enc.proj.weight.requires_grad is True
        assert all(not parameter.requires_grad for parameter in enc._bert.parameters())

    def test_loader_train_is_synchronized_to_eval_parent(
        self, fake_bert, fake_tokenizer
    ):
        """父模块 eval 时首次加载不得把 BERT 留在 loader 的 train 模式。"""
        fake_bert.train()
        enc = BertTextEncoder(CFG).eval()
        with _patch_pretrained(fake_bert, fake_tokenizer):
            enc._ensure_model_loaded()

        assert enc._bert is not None
        assert enc.training is False
        assert enc._bert.training is False

        enc.train()
        assert enc._bert.training is True
        enc.eval()
        assert enc._bert.training is False

    def test_max_length_passed_to_tokenizer(self):
        """max_length 截断与 truncation 应传给 tokenizer（B3-13）。"""
        tokenizer = mock.MagicMock(wraps=_FakeTokenizer())
        enc = BertTextEncoder(CFG)
        with _patch_pretrained(_FakeBert(), tokenizer):
            out = enc("测试文本")
        assert out.shape == (1, 1, CFG.d_model)
        tokenizer.assert_called_with(
            "测试文本",
            padding=True,
            truncation=True,
            max_length=CFG.max_length,
            return_tensors="pt",
        )

    def test_device_dtype_passed_to_pretrained(self):
        """device/dtype 字符串经 resolve 后传给 AutoModel.from_pretrained。"""
        fake_bert = _FakeBert()
        fake_tokenizer = _FakeTokenizer()
        with mock.patch(
            "transformers.AutoModel.from_pretrained", return_value=fake_bert
        ) as m:
            with mock.patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=fake_tokenizer,
            ):
                BertTextEncoder(CFG)("测试")
        m.assert_called_once_with(
            "bert-base-chinese",
            dtype=torch.float32,
            device_map="cpu",
        )

    def test_load_failure_wraps_runtime_error(self):
        """加载失败应包装为中文 RuntimeError（沿用 asr_align 模式）。"""
        enc = BertTextEncoder(CFG)
        with mock.patch(
            "transformers.AutoModel.from_pretrained",
            side_effect=OSError("network down"),
        ):
            with pytest.raises(RuntimeError, match="无法加载 BERT-zh 模型"):
                enc._ensure_model_loaded()

    def test_gradient_flow_to_proj(self, encoder):
        """proj 梯度流：即使 BERT 冻结，proj.weight 仍应获得梯度。"""
        out = encoder("测试")
        out.sum().backward()
        assert encoder.proj.weight.grad is not None
        assert encoder.proj.weight.grad.abs().sum() > 0
