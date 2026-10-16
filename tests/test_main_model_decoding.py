"""末端诊断必须保留真实自回归轨迹，并正确处理常量信号。"""

import torch
from omegaconf import DictConfig, OmegaConf

from scripts.diagnose_main_model_decoding import (
    decode_branches,
    free_logits,
    mouth_correlation,
)
from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE
from src.training.vqvae_controls import controlled_generate, controlled_logits
from src.training.vqvae_experiment import MOUTH_CHANNELS


def test_free_logits_preserve_argmax_feedback_and_hard_decode() -> None:
    """真实注意力下逐步 logits 必须匹配原生成路径，并保留同一历史。"""
    torch.manual_seed(42)
    cfg = OmegaConf.load("configs/model/default.yaml")
    assert isinstance(cfg, DictConfig)
    cfg.d_model = 16
    cfg.fusion.n_layers = 1
    cfg.fusion.n_heads = 2
    cfg.fusion.dim_ff = 32
    cfg.fusion.dropout = 0.0
    model = BlendshapeGenerator(cfg, VQVAE(cfg)).eval()
    audio, memory = torch.randn(1, 9, 16), torch.randn(1, 2, 16)
    with torch.inference_mode():
        logits, history = free_logits(model, audio, memory, None, 3)
        expected = controlled_generate(model, audio, memory, 3, None)
        assert torch.equal(history, expected)
        for k in range(3):
            step = controlled_logits(model, audio, memory, history[:, :k], None)
            torch.testing.assert_close(logits[:, k], step[:, -1])
        branches, traces = decode_branches(model, logits, 1.0)
        assert torch.equal(history, traces["argmax"])
        torch.testing.assert_close(branches["argmax"], model.decode_codes(expected))
        assert all(v.shape == (1, 9, 52) for v in branches.values())
        certain = torch.full_like(logits, -1000)
        certain.scatter_(-1, history[..., None], 0)
        branches, _ = decode_branches(model, certain, 1.0)
        torch.testing.assert_close(branches["argmax"], branches["soft_direct"])
        torch.testing.assert_close(branches["argmax"], branches["soft_nearest"])


def test_pearson_excludes_zero_variance_on_either_side() -> None:
    """常量预测不能被赋予有效相关；有效通道使用相同总体尺度。"""
    truth = torch.zeros(9, 52)
    prediction = torch.ones_like(truth)
    empty = mouth_correlation(prediction, truth, 1e-8)
    assert empty["mouth_pearson"] is None
    assert empty["mouth_pearson_valid_channels"] == 0
    truth[:, MOUTH_CHANNELS[0]] = torch.arange(9)
    prediction[:, MOUTH_CHANNELS[0]] = 2 * torch.arange(9) + 1
    result = mouth_correlation(prediction, truth, 1e-8)
    assert result["mouth_pearson_valid_channels"] == 1
    assert abs(result["mouth_pearson"] - 1) < 1e-12
