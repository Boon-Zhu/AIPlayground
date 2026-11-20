"""单个历史错误必须与后续反馈严格区分，评分不得包含注入位置。"""

import torch
from omegaconf import DictConfig, OmegaConf

from scripts.diagnose_audio_history import continuation_logits
from scripts.diagnose_history_perturbation import (
    run_branches,
    select_replacement_code,
)
from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE
from src.training.vqvae_controls import controlled_logits


def test_replacement_excludes_truth_and_preserves_original_argmax() -> None:
    """原首选正确与错误均可替换；并列分数按最低索引选择且不改输入。"""
    logits = torch.tensor([1.0, 4.0, 3.0, 3.0])
    before = logits.clone()
    correct = select_replacement_code(logits, 1)
    assert correct.code == 2
    assert not correct.original_argmax_wrong
    assert correct.original_argmax_code == 1
    wrong = select_replacement_code(logits, 0)
    assert wrong.code == 1
    assert wrong.original_argmax_wrong
    assert torch.equal(logits, before)


def test_four_branches_use_exact_history_and_exclude_injected_position() -> None:
    """在真实注意力模型上复算每步输入，捕获错位、真值泄漏及多位置替换。"""
    torch.manual_seed(42)
    cfg = OmegaConf.load("configs/model/default.yaml")
    assert isinstance(cfg, DictConfig)
    cfg.d_model = 16
    cfg.fusion.n_layers = 1
    cfg.fusion.n_heads = 2
    cfg.fusion.dim_ff = 32
    cfg.fusion.dropout = 0.0
    model = BlendshapeGenerator(cfg, VQVAE(cfg)).eval()
    audio, memory = torch.randn(1, 18, 16), torch.randn(1, 2, 16)
    target = torch.tensor([[12, 8, 21, 32, 5, 17]])
    original = target.clone()
    prefix_length, count = 2, 3
    replacement = torch.tensor([99])
    with torch.inference_mode():
        branches = run_branches(
            model,
            audio,
            memory,
            None,
            target,
            target[:, :prefix_length],
            count,
            replacement,
        )
        assert set(branches) == {
            "clean_tf",
            "perturbed_tf",
            "clean_free",
            "perturbed_free",
        }
        for name, branch in branches.items():
            logits, feedback = branch["logits"], branch["feedback"]
            assert logits.shape == (1, count, cfg.codebook_size)
            assert feedback.shape == (1, prefix_length + count)
            expected_prefix = target[:, :prefix_length].clone()
            if name.startswith("perturbed"):
                expected_prefix[:, -1] = replacement
            assert torch.equal(feedback[:, :prefix_length], expected_prefix)
            expected_suffix = (
                target[:, prefix_length : prefix_length + count]
                if name.endswith("tf")
                else logits.argmax(-1)
            )
            assert torch.equal(feedback[:, prefix_length:], expected_suffix)
            for step in range(count):
                expected = controlled_logits(
                    model, audio, memory, feedback[:, : prefix_length + step], None
                )[:, -1]
                torch.testing.assert_close(logits[:, step], expected)
        for kind in ["clean", "perturbed"]:
            torch.testing.assert_close(
                branches[kind + "_tf"]["logits"][:, 0],
                branches[kind + "_free"]["logits"][:, 0],
            )
        old_logits, old_feedback = continuation_logits(
            model, audio, memory, None, target[:, :prefix_length], count
        )
        assert torch.equal(branches["clean_free"]["feedback"], old_feedback)
        torch.testing.assert_close(branches["clean_free"]["logits"], old_logits)
    assert torch.equal(target, original)
