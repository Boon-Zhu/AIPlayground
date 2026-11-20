"""离线 loss 排序诊断的变换、手算对账与配对统计契约。"""

from __future__ import annotations

import math

import pytest
import torch
from omegaconf import OmegaConf

from scripts.audit_loss_ranking import (
    CANDIDATE_NAMES,
    build_candidate_logits,
    compute_physical_metrics,
    paired_bootstrap_mean,
    production_and_manual_losses,
    summarize_paired_deltas,
    _transform_flow_summary,
)
from src.models.vq_vae import VQVAE
from src.training.vqvae_experiment import MOUTH_CHANNELS


def _toy_vqvae() -> VQVAE:
    torch.manual_seed(7)
    vqvae = VQVAE(
        OmegaConf.create(
            {
                "n_blendshape": 52,
                "latent_dim": 256,
                "codebook_size": 512,
                "commitment_cost": 0.25,
                "ema_decay": 0.99,
                "ema_epsilon": 1e-5,
                "activation": "gelu",
            }
        )
    )
    return vqvae.eval().requires_grad_(False)


def test_candidate_transforms_preserve_invalid_tail_and_change_valid_segment() -> None:
    """四种候选只改有效段；移位与均值广播均有可直接复算的契约。"""
    logits = torch.arange(6 * 4, dtype=torch.float32).reshape(1, 6, 4)
    candidate = build_candidate_logits(logits, valid_codes=4)

    assert tuple(candidate) == CANDIDATE_NAMES
    assert torch.equal(candidate["original"], logits)
    assert torch.equal(candidate["cyclic_shift_1"][:, 4:], logits[:, 4:])
    assert torch.equal(candidate["cyclic_shift_3"][:, 4:], logits[:, 4:])
    assert torch.equal(candidate["mean_broadcast"][:, 4:], logits[:, 4:])
    assert torch.equal(
        candidate["cyclic_shift_1"][:, :4],
        torch.roll(logits[:, :4], shifts=1, dims=1),
    )
    assert torch.equal(
        candidate["cyclic_shift_3"][:, :4],
        torch.roll(logits[:, :4], shifts=3, dims=1),
    )
    mean_rows = candidate["mean_broadcast"][:, :4]
    assert torch.allclose(mean_rows, mean_rows[:, :1].expand_as(mean_rows))
    assert len({candidate[name].numpy().tobytes() for name in CANDIDATE_NAMES}) == 4


def test_production_losses_match_independent_hand_calculation() -> None:
    """实际生产 CE/STE velocity 前向必须等于独立硬码手算。"""
    torch.manual_seed(11)
    vqvae = _toy_vqvae()
    logits = torch.randn(1, 4, 512)
    target_codes = torch.tensor([[3, 8, 13, 21]])
    truth = torch.rand(1, 12, 52)
    valid_codes = torch.tensor([4])
    valid_frames = valid_codes * 3

    actual, manual, errors = production_and_manual_losses(
        logits,
        target_codes,
        truth,
        valid_codes,
        valid_frames,
        vqvae,
        ce_weight=1.0,
        velocity_weight=1.0,
        temperature=1.0,
    )

    for metric in ("ce", "weighted_ce", "velocity", "weighted_velocity", "total"):
        assert errors[f"{metric}_abs"] <= 1e-6
        assert actual[metric] == pytest.approx(manual[metric], abs=1e-6)
    assert math.isfinite(actual["total"])


def test_candidate_transform_reaches_velocity_and_physical_scoring() -> None:
    """故障对照：变换后的 logits 必须改变硬码/物理输出，而不是只换元数据。"""
    torch.manual_seed(17)
    vqvae = _toy_vqvae()
    logits = torch.zeros(1, 6, 512)
    logits[0, torch.arange(6), torch.tensor([1, 2, 3, 4, 5, 6])] = 8.0
    truth = torch.rand(1, 18, 52)
    valid_codes = torch.tensor([6])
    valid_frames = torch.tensor([18])
    candidate = build_candidate_logits(logits, valid_codes=6)
    original_actual, _, original_errors = production_and_manual_losses(
        candidate["original"],
        torch.argmax(candidate["original"], -1),
        truth,
        valid_codes,
        valid_frames,
        vqvae,
        ce_weight=1.0,
        velocity_weight=1.0,
        temperature=1.0,
    )
    shifted_actual, _, shifted_errors = production_and_manual_losses(
        candidate["cyclic_shift_1"],
        torch.argmax(candidate["original"], -1),
        truth,
        valid_codes,
        valid_frames,
        vqvae,
        ce_weight=1.0,
        velocity_weight=1.0,
        temperature=1.0,
    )
    assert shifted_errors["velocity_abs"] <= 1e-6
    assert original_errors["velocity_abs"] <= 1e-6
    assert shifted_actual["velocity"] != original_actual["velocity"]

    original_prediction = vqvae.decode_from_codes(
        torch.argmax(candidate["original"], -1)
    )
    shifted_prediction = vqvae.decode_from_codes(
        torch.argmax(candidate["cyclic_shift_1"], -1)
    )
    assert not torch.equal(original_prediction, shifted_prediction)


def test_physical_metrics_report_action_and_mouth_subset_separately() -> None:
    """训练动作通道口径与口部评价子集必须同时存在，不能混报。"""
    prediction = torch.zeros(6, 52)
    truth = torch.ones(6, 52)
    prediction[:, MOUTH_CHANNELS] = torch.linspace(0.0, 1.0, len(MOUTH_CHANNELS))
    metrics = compute_physical_metrics(
        prediction.unsqueeze(0),
        truth.unsqueeze(0),
        valid_codes=2,
        pearson_std_floor=1e-8,
    )
    expected_keys = {
        "full_centered_mse_10hz",
        "mouth_centered_mse_10hz",
        "full_pearson",
        "mouth_pearson",
        "full_amplitude",
        "mouth_amplitude",
        "truth_full_amplitude",
        "truth_mouth_amplitude",
        "physical_velocity_mae_action",
        "physical_velocity_mae_mouth",
    }
    assert expected_keys.issubset(metrics)
    assert metrics["full_pearson_total_channels"] == 51
    assert metrics["mouth_pearson_total_channels"] == len(MOUTH_CHANNELS)


def test_physical_metrics_ignore_neutral_error() -> None:
    prediction = torch.zeros(6, 52)
    truth = torch.ones(6, 52)
    prediction[..., 1:] = 1.0
    prediction[..., 0] = 100.0
    metrics = compute_physical_metrics(
        prediction.unsqueeze(0),
        truth.unsqueeze(0),
        valid_codes=2,
        pearson_std_floor=1e-8,
    )
    assert metrics["full_mae"] == pytest.approx(0.0)
    assert metrics["physical_velocity_mae_action"] == pytest.approx(0.0)


def test_paired_summary_keeps_parent_branches_separate() -> None:
    """相关候选与 TF/free 分支不能汇成独立样本；统计键必须保留父分支。"""
    rows = []
    for parent in ("tf", "free"):
        for clip_index in range(3):
            base = {
                "group": "B0",
                "cohort": "common_30",
                "parent_branch": parent,
                "clip_id": f"clip_{clip_index}",
                "source": "unit",
                "valid_codes": 30,
                "candidate": "original",
                "ce": 1.0,
                "velocity": 0.1,
                "total": 1.1,
                "mouth_centered_mse_10hz": 0.2,
                "mouth_pearson": 0.5,
                "mouth_amplitude": 0.1,
                "truth_mouth_amplitude": 0.2,
                "weighted_ce": 1.0,
                "weighted_velocity": 0.1,
                "ce_share": 1.0 / 1.1,
            }
            rows.append(base)
            for candidate in CANDIDATE_NAMES[1:]:
                shifted = dict(base)
                shifted.update(
                    candidate=candidate,
                    velocity=0.05,
                    total=0.95,
                    mouth_centered_mse_10hz=0.3,
                    mouth_pearson=0.4,
                    mouth_amplitude=0.05,
                )
                rows.append(shifted)

    aggregate, pairs, counterexamples = summarize_paired_deltas(
        rows, bootstrap_replicates=50
    )
    assert {(row["parent_branch"], row["candidate"]) for row in aggregate} == {
        (parent, candidate)
        for parent in ("tf", "free")
        for candidate in CANDIDATE_NAMES[1:]
    }
    assert all(row["n_clips"] == 3 for row in aggregate)
    assert len(pairs) == 18
    assert len(counterexamples) == 18

    interval = paired_bootstrap_mean([0.1, 0.2, 0.3], replicates=100, seed=9)
    assert interval["mean"] == pytest.approx(0.2)
    assert interval["low"] <= interval["mean"] <= interval["high"]


def test_transform_flow_distinguishes_logit_change_from_hard_code_collapse() -> None:
    """logits 已变化但硬码/预测/损失相同时，传播计数必须保留这一事实。"""
    base = {
        "group": "B0",
        "parent_branch": "free",
        "clip_id": "clip",
        "candidate": "original",
        "logits_sha256": "a",
        "hard_codes_sha256": "b",
        "prediction_sha256": "c",
        "ce": 1.0,
        "velocity": 0.1,
        "total": 1.1,
        "mouth_centered_mse_10hz": 0.2,
    }
    collapsed = dict(
        base,
        candidate="mean_broadcast",
        logits_sha256="changed",
    )
    result = _transform_flow_summary([base, collapsed])
    assert result == [
        {
            "group": "B0",
            "parent_branch": "free",
            "candidate": "mean_broadcast",
            "n_clips": 1,
            "logits_changed": 1,
            "hard_codes_changed": 0,
            "prediction_changed": 0,
            "ce_changed": 0,
            "velocity_changed": 0,
            "total_changed": 0,
            "mouth_centered_mse_changed": 0,
        }
    ]
