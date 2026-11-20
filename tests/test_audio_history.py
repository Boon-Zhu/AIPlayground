"""固定历史回放与前缀释放必须保留预测、反馈和评分的区别。"""

import torch
from omegaconf import DictConfig, OmegaConf

from scripts.diagnose_audio_history import (
    aggregate_b,
    continuation_logits,
    fixed_history_logits,
)
from scripts.diagnose_main_model_decoding import free_logits
from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE
from src.training.vqvae_controls import controlled_logits


def test_fixed_history_replay_and_prefix_release() -> None:
    """真实注意力验证单次回放、零前缀等价、释放第一步与真值历史一致。"""
    torch.manual_seed(42)
    cfg = OmegaConf.load("configs/model/default.yaml")
    assert isinstance(cfg, DictConfig)
    cfg.d_model = 16
    cfg.fusion.n_layers = 1
    cfg.fusion.n_heads = 2
    cfg.fusion.dim_ff = 32
    cfg.fusion.dropout = 0.0
    model = BlendshapeGenerator(cfg, VQVAE(cfg)).eval()
    audio, memory = torch.randn(1, 15, 16), torch.randn(1, 2, 16)
    target = torch.tensor([[12, 8, 21, 32, 5]])
    with torch.inference_mode():
        free, free_history = free_logits(model, audio, memory, None, 5)
        replay = controlled_logits(model, audio, memory, free_history[:, :-1], None)
        torch.testing.assert_close(replay, free)
        fixed = fixed_history_logits(model, audio, memory, None, free_history[:, :-1])
        assert torch.equal(fixed, free)
        donor_audio = audio.flip(1)
        fixed_donor = fixed_history_logits(
            model, donor_audio, memory, None, free_history[:, :-1]
        )
        for k in range(5):
            expected = controlled_logits(
                model, donor_audio, memory, free_history[:, :k], None
            )[:, -1]
            assert torch.equal(fixed_donor[:, k], expected)
        zero, zero_history = continuation_logits(
            model, audio, memory, None, target[:, :0], 5
        )
        torch.testing.assert_close(zero, free)
        assert torch.equal(zero_history, free_history)
        teacher = controlled_logits(model, audio, memory, target[:, :-1], None)
        prefix = 2
        warm, history = continuation_logits(
            model, audio, memory, None, target[:, :prefix], 3
        )
        torch.testing.assert_close(warm[:, 0], teacher[:, prefix])
        assert torch.equal(history[:, :prefix], target[:, :prefix])
        assert torch.equal(history[:, prefix:], warm.argmax(-1))
        for h in range(3):
            expected = controlled_logits(
                model, audio, memory, history[:, : prefix + h], None
            )[:, -1]
            torch.testing.assert_close(warm[:, h], expected)


def test_continuation_summary_has_fixed_cohorts_and_absolute_positions() -> None:
    """每前缀仅评分已保存的续写预测；各距离覆盖固定，不把前缀塞进分母。"""
    rows = []
    for clip_id, source, prefixes in [
        ("short", "cncvs", []),
        ("medium", "cncvs", [5]),
        ("long", "etk", [5, 10]),
    ]:
        rows.append(
            {
                "clip_id": clip_id,
                "source": source,
                "continuations": {
                    str(k): {
                        mode: {
                            "ce": [float(k), float(k + 1)],
                            "accuracy": [0.0, 1.0],
                            "agreement_with_tf": [1.0, 0.0],
                        }
                        for mode in ["tf", "free", "warm"]
                    }
                    for k in prefixes
                },
            }
        )
    result = aggregate_b(rows, [5, 10])
    assert result["5"]["clip_ids"] == ["medium", "long"]
    assert result["10"]["clip_ids"] == ["long"]
    for prefix, count in [(5, 2), (10, 1)]:
        steps = result[str(prefix)]["steps"]
        assert [step["n_clips"] for step in steps] == [count, count]
        assert [step["absolute_code_index"] for step in steps] == [prefix, prefix + 1]
        assert [step["distance_from_release"] for step in steps] == [1, 2]
        assert steps[0]["metrics"]["warm"]["ce"] == float(prefix)
