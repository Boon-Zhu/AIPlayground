"""时间对齐信号嵌入层测试（纯 nn.Module，无 mock）。

覆盖：输出形状、正弦编码确定性、时间敏感性、空序列、投影层梯度流。
测试配置使用 OmegaConf.create() 手写（决议 #19）。
"""

import torch
from omegaconf import OmegaConf

from src.models.alignment import AlignmentEmbedding


CFG = OmegaConf.create({"d_model": 512})
BATCH = 2
N_WORDS = 4


def _make_model() -> AlignmentEmbedding:
    return AlignmentEmbedding(CFG)


def _make_timestamps(batch: int = BATCH, n_words: int = N_WORDS) -> torch.Tensor:
    """生成递增词级时间戳 (B, N, 2)。"""
    base = torch.arange(n_words, dtype=torch.float32).unsqueeze(0) * 0.5
    ts = torch.stack([base, base + 0.3], dim=-1)
    return ts.expand(batch, n_words, 2)


class TestAlignmentEmbedding:
    def test_output_shape(self):
        """输出形状应为 (B, N_words, d_model)。"""
        model = _make_model()
        out = model(_make_timestamps())
        assert out.shape == (BATCH, N_WORDS, CFG.d_model), (
            f"期望 ({BATCH},{N_WORDS},{CFG.d_model})，实际 {out.shape}"
        )

    def test_deterministic(self):
        """正弦编码确定性：相同输入应产生相同输出。"""
        model = _make_model()
        model.eval()
        ts = _make_timestamps()
        out1 = model(ts)
        out2 = model(ts)
        assert torch.allclose(out1, out2)

    def test_time_sensitive(self):
        """时间值变化时嵌入应变化（编码对时间敏感）。"""
        model = _make_model()
        ts = _make_timestamps()
        out = model(ts)
        shifted = model(ts + 1.0)
        assert not torch.allclose(out, shifted), "时间平移后嵌入不应相同"

    def test_empty_sequence(self):
        """空序列 (B, 0, 2) 应返回 (B, 0, d_model)。"""
        model = _make_model()
        ts = torch.empty(BATCH, 0, 2)
        out = model(ts)
        assert out.shape == (BATCH, 0, CFG.d_model)

    def test_gradient_flow(self):
        """投影层应可训练（B3-12），梯度流经 proj 与输入。"""
        model = _make_model()
        model.train()
        ts = _make_timestamps()
        ts.requires_grad_(True)

        out = model(ts)
        out.sum().backward()

        assert model.proj.weight.grad is not None, "proj.weight 无梯度"
        assert model.proj.weight.grad.abs().sum() > 0, "proj.weight 梯度全零"
        assert ts.grad is not None, "时间戳输入无梯度"

    def test_frequency_buffer_not_trainable(self):
        """固定正弦频率基应为 buffer（非可训练参数）。"""
        model = _make_model()
        names = {name for name, _ in model.named_parameters()}
        assert "proj.weight" in names
        assert "proj.bias" in names
        assert all("_freqs" not in n for n in names)
