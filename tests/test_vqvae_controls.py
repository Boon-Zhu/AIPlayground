"""验证对照干预的完整性：真实注意力实现、位置锚点和音频尾部掩码。"""

import torch
from omegaconf import DictConfig, OmegaConf

from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE
from src.training.vqvae_controls import controlled_generate, controlled_logits


def make_model() -> BlendshapeGenerator:
    """无预训练资源的真实小型主模型，仅使用其 Fusion Transformer。"""
    torch.manual_seed(42)
    cfg = OmegaConf.load("configs/model/default.yaml")
    assert isinstance(cfg, DictConfig)
    cfg.d_model = 16
    cfg.fusion.d_model = 16
    cfg.fusion.n_layers = 2
    cfg.fusion.n_heads = 2
    cfg.fusion.dim_ff = 32
    cfg.fusion.dropout = 0.0
    return BlendshapeGenerator(cfg, VQVAE(cfg)).eval()


def test_true_history_prefix_matches_teacher() -> None:
    """逐码真值前缀与等长教师强制相同；未来离散码不泄漏。"""
    model = make_model()
    audio = torch.randn(1, 18, 16)
    memory = torch.randn(1, 3, 16)
    codes = torch.randint(0, model.vqvae.quantizer.K, (1, 6))
    with torch.inference_mode():
        full = controlled_logits(model, audio, memory, codes[:, :-1], None)
        for k in range(6):
            prefix = controlled_logits(model, audio, memory, codes[:, :k], None)
            torch.testing.assert_close(prefix[:, -1], full[:, k])


def test_mask_and_position_anchor_make_padding_invariant() -> None:
    """改变音频长度会移动码块；固定位置并遮蔽尾部后结果应一致。"""
    model = make_model()
    audio = torch.randn(1, 9, 16)
    padded = torch.cat([audio, torch.randn(1, 9, 16)], dim=1)
    memory = torch.randn(1, 3, 16)
    history = torch.randint(0, model.vqvae.quantizer.K, (1, 2))
    with torch.inference_mode():
        baseline = controlled_logits(model, audio, memory, history, None)
        stock_padded = controlled_logits(model, padded, memory, history, None)
        assert not torch.allclose(baseline, stock_padded, atol=1e-4)
        cropped = controlled_logits(
            model, audio, memory, history, None, position_anchor=6
        )
        masked = controlled_logits(
            model, padded, memory, history, None, position_anchor=6, valid_audio_codes=3
        )
        torch.testing.assert_close(cropped, masked)
        # 临时 hook 必须清除，防止后续默认对照被污染。
        restored = controlled_logits(model, padded, memory, history, None)
        torch.testing.assert_close(restored, stock_padded)
        generated = controlled_generate(
            model, audio, memory, 3, None, position_anchor=6
        )
        generated_padded = controlled_generate(
            model, padded, memory, 3, None, position_anchor=6, valid_audio_codes=3
        )
        assert torch.equal(generated, generated_padded)
