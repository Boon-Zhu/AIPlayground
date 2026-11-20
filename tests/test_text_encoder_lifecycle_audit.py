"""ACK-BERT-FIX-401：BERT 懒加载、父模型 train/eval、resume 生命周期回归。

使用 transformers 的真实小型 BertModel 与真实 BlendshapeGenerator，仅 mock 外部
加载入口和 tokenizer。测试全部写入 pytest 临时目录，不产生正式审计产物。
"""

from __future__ import annotations

from pathlib import Path

import torch

from scripts.audit_text_encoder_lifecycle import (
    DeterministicTokenizer,
    dropout_source_isolation,
    lifecycle_observations,
    parse_training_log,
    probe_loader_default_mode,
    resume_equivalence,
)


def test_local_from_pretrained_returns_eval_mode(tmp_path: Path) -> None:
    """真实临时 save/load 的 BertModel 保存为 train，但 loader 返回 eval。"""
    observed = probe_loader_default_mode(tmp_path)

    assert observed["saved_model_training"] is True
    assert observed["loaded_model_training"] is False
    assert observed["loaded_model_eval"] is True


def test_lazy_loading_follows_parent_train_eval_train_lifecycle() -> None:
    """首次 train 前向加载即使用 train；eval 与后续 train 继续随父模型切换。"""
    observed = lifecycle_observations()

    assert observed["before_load"]["loaded"] is False
    assert observed["load_count_after_first_forward"] == 1
    assert observed["after_first_train_forward"]["bert_training"] is True
    assert observed["after_first_train_forward"]["text_encoder_training"] is True
    assert observed["after_evaluate"]["bert_training"] is False
    assert observed["after_subsequent_train"]["bert_training"] is True
    assert observed["after_subsequent_train"]["vqvae_training"] is False
    assert (
        observed["after_subsequent_train"]["bert_requires_grad_false"]
        == (observed["after_subsequent_train"]["bert_parameter_count"])
    )
    assert observed["after_subsequent_train"]["projection_requires_grad"] is True
    assert observed["eval_same_input_max_diff"] == 0.0
    assert observed["train_same_seed_repeat_max_diff"] == 0.0
    assert observed["first_train_vs_subsequent_train_max_diff"] == 0.0
    assert observed["first_train_vs_eval_max_diff"] > 1e-6


def test_lazy_and_preloaded_train_paths_are_equivalent() -> None:
    """同权重同 RNG 下，首次懒加载与预物化后的 train 输出一致。"""
    observed = lifecycle_observations()

    assert observed["preloaded_train_vs_first_lazy_train_max_diff"] == 0.0
    assert observed["forced_bert_eval_vs_preloaded_train_max_diff"] > 1e-6


def test_bert_and_fusion_dropout_sources_are_separated() -> None:
    """真实 BERT dropout 与 Fusion dropout 都能产生差异，来源可分别隔离。"""
    observed = dropout_source_isolation()

    assert observed["bert_eval_repeat_max_diff"] == 0.0
    assert observed["bert_only_train_different_seed_max_diff"] > 1e-6
    assert observed["fusion_only_train_different_seed_max_diff"] > 1e-6


def test_resume_first_epoch_matches_continuous_epoch_and_fault_remains_reachable(
    tmp_path: Path,
) -> None:
    """resume 首轮模式已一致；strict=False 忽略 BERT 仍是独立问题。"""
    observed = resume_equivalence(tmp_path)

    assert observed["continuous_epoch2_vs_resumed_first_train_max_diff"] == 0.0
    assert observed["continuous_epoch2_vs_resumed_after_mode_repair_max_diff"] == 0.0
    assert observed["strict_false_unexpected_keys_before_materialize"] > 0
    assert observed["strict_false_unexpected_are_bert"] is True
    assert observed["bert_grad_tensors_present_after_backward"] == 0
    assert observed["resumed_mode_after_first_train_forward"]["bert_training"] is True
    assert observed["resumed_mode_after_second_train_forward"]["bert_training"] is True
    assert observed["ignored_fault_vs_mode_repaired_resume_max_diff"] == 0.0
    assert observed["ignored_fault_vs_strictly_honored_fault_max_diff"] > 1e-6


def test_log_parser_requires_load_between_start_and_first_epoch(
    tmp_path: Path,
) -> None:
    """负对照：缺少加载行或顺序倒置时不能被日志解析器误判通过。"""
    valid = tmp_path / "valid.log"
    valid.write_text(
        "\n".join(
            [
                "阶段 2 训练开始",
                "加载 BERT-zh: bert-base-chinese",
                "step 10",
                "epoch 1: total=1",
                "epoch 2: total=2",
            ]
        ),
        encoding="utf-8",
    )
    broken = tmp_path / "broken.log"
    broken.write_text(
        "\n".join(
            [
                "加载 BERT-zh: bert-base-chinese",
                "阶段 2 训练开始",
                "epoch 1: total=1",
            ]
        ),
        encoding="utf-8",
    )

    parsed_valid = parse_training_log(valid, resumed=False)
    parsed_broken = parse_training_log(broken, resumed=False)
    assert parsed_valid["start_before_load_before_epoch_1"] is True
    assert parsed_broken["start_before_load_before_epoch_1"] is False


def test_offline_tokenizer_contract_is_deterministic() -> None:
    """离线 tokenizer 无网络且返回合法稳定张量。"""
    tokenizer = DeterministicTokenizer()
    first = tokenizer("测试")
    second = tokenizer("测试")
    assert torch.equal(first["input_ids"], second["input_ids"])
    assert first["input_ids"].dtype == torch.long
    assert first["attention_mask"].shape == first["input_ids"].shape
