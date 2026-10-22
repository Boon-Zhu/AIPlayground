"""ACK-BERT-FIX-401：BERT 懒加载模式与 resume 生命周期回归测试。"""

from __future__ import annotations

from pathlib import Path

from scripts.audit_text_encoder_lifecycle import (
    forward_logits,
    max_abs_diff,
    mode_snapshot,
    new_parent_model,
    patch_offline_bert,
    resume_equivalence,
)


def test_train_first_load_synchronizes_bert_to_parent_mode() -> None:
    """父模型 train 时首次懒加载必须立即得到 train BERT。"""
    with patch_offline_bert():
        model = new_parent_model()
        model.train()
        forward_logits(model, seed=4101)

        snapshot = mode_snapshot(model)

    assert snapshot["bert_training"] is True
    assert snapshot["parent_training"] is True
    assert snapshot["projection_requires_grad"] is True
    assert snapshot["bert_requires_grad_false"] == snapshot["bert_parameter_count"]


def test_eval_first_load_stays_eval_and_follows_later_switches() -> None:
    """父模型 eval 首次加载不改变推理模式，后续 train/eval 继续传播。"""
    with patch_offline_bert():
        model = new_parent_model()
        model.eval()
        forward_logits(model, seed=4201)
        assert mode_snapshot(model)["bert_training"] is False

        model.train()
        assert mode_snapshot(model)["bert_training"] is True

        model.eval()
        assert mode_snapshot(model)["bert_training"] is False


def test_first_train_lazy_and_preloaded_paths_match_with_same_rng() -> None:
    """同权重、同输入的首次训练路径不因 BERT 是否预物化而变化。"""
    with patch_offline_bert():
        lazy = new_parent_model(seed=4301)
        preloaded = new_parent_model(seed=4301)
        preloaded._materialize_frozen_encoders()  # pyright: ignore[reportPrivateUsage]
        preloaded.load_state_dict(lazy.state_dict(), strict=False)

        lazy.train()
        preloaded.train()
        lazy_logits = forward_logits(lazy, seed=4302)
        preloaded_logits = forward_logits(preloaded, seed=4302)

    assert max_abs_diff(lazy_logits, preloaded_logits) == 0.0


def test_normal_eval_output_is_stable_across_loading_order() -> None:
    """正常 eval 推理在懒加载与预物化两条路径上保持同输出。"""
    with patch_offline_bert():
        lazy = new_parent_model(seed=4401)
        preloaded = new_parent_model(seed=4401)
        preloaded._materialize_frozen_encoders()  # pyright: ignore[reportPrivateUsage]
        preloaded.load_state_dict(lazy.state_dict(), strict=False)

        lazy.eval()
        preloaded.eval()
        lazy_logits = forward_logits(lazy, seed=4402)
        preloaded_logits = forward_logits(preloaded, seed=4402)

    assert max_abs_diff(lazy_logits, preloaded_logits) == 0.0


def test_resume_first_epoch_matches_continuous_epoch_with_same_rng(
    tmp_path: Path,
) -> None:
    """resume 首轮不再因首次加载绕开父模型的 train 模式。"""
    observed = resume_equivalence(tmp_path)

    assert observed["resumed_mode_after_first_train_forward"]["bert_training"] is True
    assert observed["continuous_epoch2_vs_resumed_first_train_max_diff"] == 0.0
