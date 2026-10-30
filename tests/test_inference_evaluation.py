"""推理验收指标与基线阶梯测试（第六批）。

覆盖：指标手算对照、重叠帧口径、逐通道排名、契约违规（形状/值域/NaN/帧数偏差）、
三个常数类基线与 VQ-VAE 往返（桩模型）。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.blendshape import BLENDSHAPE_NAMES
from src.inference.evaluation import (
    N_BLENDSHAPE,
    check_contract,
    compute_metrics,
    constant_baseline,
    copy_last_baseline,
    overlap_pair,
    per_channel_mae,
    vqvae_roundtrip,
)


class _StubVQVAE:
    """桩 VQ-VAE：编码取整列均值，解码把码广播回 3 帧。"""

    def __init__(self) -> None:
        self.encoded_shape: tuple[int, ...] | None = None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        self.encoded_shape = tuple(x.shape)
        t = x.shape[1] // 3
        return x[:, : t * 3].reshape(x.shape[0], t, 3, x.shape[2]).mean(dim=2).round()

    def decode_from_codes(self, indices: torch.Tensor) -> torch.Tensor:
        return indices.repeat_interleave(3, dim=1)


def test_compute_metrics_matches_hand_calculation() -> None:
    gt = np.zeros((3, N_BLENDSHAPE), dtype=np.float32)
    pred = np.full((3, N_BLENDSHAPE), 0.5, dtype=np.float32)
    metrics = compute_metrics(gt, pred)
    assert metrics.frames == 3
    assert metrics.mse == pytest.approx(0.25)
    assert metrics.mae == pytest.approx(0.5)
    # 两条序列的帧间差分都恒为 0 → velocity MAE = 0
    assert metrics.velocity_mae == pytest.approx(0.0)


def test_inference_action_metrics_ignore_neutral_and_keep_52_channel_contract() -> None:
    """推理序列仍通过 52 维契约，但直接动作指标不读取 _neutral。"""
    gt = np.zeros((3, N_BLENDSHAPE), dtype=np.float32)
    pred = np.zeros_like(gt)
    pred[:, 0] = 0.8

    neutral_only = compute_metrics(gt, pred, channel_names=BLENDSHAPE_NAMES)
    assert check_contract(gt, pred) == []
    assert neutral_only.mse == pytest.approx(0.0)
    assert neutral_only.mae == pytest.approx(0.0)
    assert neutral_only.velocity_mae == pytest.approx(0.0)

    pred[:, 1] = 0.2
    action_change = compute_metrics(gt, pred, channel_names=BLENDSHAPE_NAMES)
    assert action_change.mse == pytest.approx(0.04 / 51)
    assert action_change.mae == pytest.approx(0.2 / 51)


def test_compute_metrics_uses_overlap_prefix() -> None:
    gt = np.zeros((5, N_BLENDSHAPE), dtype=np.float32)
    pred = np.ones((3, N_BLENDSHAPE), dtype=np.float32)
    metrics = compute_metrics(gt, pred)
    assert metrics.frames == 3

    left, right = overlap_pair(gt, pred)
    assert left.shape == right.shape == (3, N_BLENDSHAPE)


def test_compute_metrics_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="期望"):
        compute_metrics(np.zeros((4, 51), dtype=np.float32), np.zeros((4, 51)))


def test_velocity_mae_detects_frame_difference() -> None:
    gt = np.zeros((3, N_BLENDSHAPE), dtype=np.float32)
    gt[1:] = 0.2
    pred = np.zeros((3, N_BLENDSHAPE), dtype=np.float32)
    metrics = compute_metrics(gt, pred)
    # 真值帧间差分 = [0.2, 0.0]，预测全 0 → MAE = (0.2 + 0.0) / 2 = 0.1
    assert metrics.velocity_mae == pytest.approx(0.1)


def test_per_channel_mae_ranking_is_descending() -> None:
    gt = np.zeros((2, N_BLENDSHAPE), dtype=np.float32)
    pred = np.zeros((2, N_BLENDSHAPE), dtype=np.float32)
    pred[:, 0] = 1.0
    pred[:, 7] = 0.9
    pred[:, 3] = 0.3
    ranking = per_channel_mae(gt, pred)
    assert ranking[0] == ("cheekSquintLeft", pytest.approx(0.9))
    assert ranking[1] == ("browInnerUp", pytest.approx(0.3))
    assert len(ranking) == 51
    assert "_neutral" not in {name for name, _ in ranking}


def test_per_channel_mae_rejects_name_mismatch() -> None:
    with pytest.raises(ValueError, match="无法识别通道"):
        per_channel_mae(
            np.zeros((2, N_BLENDSHAPE)), np.zeros((2, N_BLENDSHAPE)), ("a", "b")
        )


def test_check_contract_detects_each_violation() -> None:
    good = np.zeros((4, N_BLENDSHAPE), dtype=np.float32)
    assert check_contract(good, good) == []

    assert any("形状" in v for v in check_contract(good, np.zeros((4, 10))))

    out_of_range = good.copy()
    out_of_range[0, 0] = 1.5
    assert any("值域" in v for v in check_contract(good, out_of_range))

    nan_pred = good.copy()
    nan_pred[0, 0] = np.nan
    assert any("NaN" in v for v in check_contract(good, nan_pred))

    longer = np.zeros((9, N_BLENDSHAPE), dtype=np.float32)
    assert any("帧数偏差" in v for v in check_contract(good, longer))
    assert check_contract(good, longer, max_frame_delta=5) == []


def test_constant_baseline_modes() -> None:
    gt = np.zeros((3, N_BLENDSHAPE), dtype=np.float32)
    gt[0] = 0.0
    gt[1] = 0.5
    gt[2] = 1.0
    zero = constant_baseline(gt, mode="zero")
    assert np.allclose(zero, 0.0)
    mean = constant_baseline(gt, mode="mean")
    assert mean.shape == gt.shape
    assert np.allclose(mean, 0.5)
    with pytest.raises(ValueError, match="常数基线"):
        constant_baseline(gt, mode="median")


def test_copy_last_baseline_repeats_first_frame() -> None:
    gt = np.arange(4 * N_BLENDSHAPE, dtype=np.float32).reshape(4, N_BLENDSHAPE)
    baseline = copy_last_baseline(gt)
    assert np.allclose(baseline, gt[0])
    assert baseline.shape == gt.shape


def test_vqvae_roundtrip_truncates_to_multiple_of_three() -> None:
    gt = np.clip(np.random.default_rng(0).random((7, N_BLENDSHAPE)), 0, 1).astype(
        np.float32
    )
    stub = _StubVQVAE()
    reconstructed = vqvae_roundtrip(gt, stub)
    assert reconstructed.shape == (6, N_BLENDSHAPE)
    assert reconstructed.dtype == np.float32
    # 桩：每 3 帧的码被四舍五入后广播回去，误差应远小于随机噪声
    assert float(np.abs(reconstructed - gt[:6]).mean()) < 0.5


def test_vqvae_roundtrip_rejects_too_short() -> None:
    gt = np.zeros((2, N_BLENDSHAPE), dtype=np.float32)
    with pytest.raises(ValueError, match="不足"):
        vqvae_roundtrip(gt, _StubVQVAE())
