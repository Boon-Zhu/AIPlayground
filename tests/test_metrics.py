"""训练评估指标测试（第四批）：已知值 / 掩码 / 码准确率。"""

from __future__ import annotations

import pytest
import torch

from src.blendshape import ACTION_CHANNEL_INDICES, BLENDSHAPE_NAMES
from src.training.metrics import code_accuracy, compute_blendshape_metrics


class TestBlendshapeMetrics:
    def test_neutral_is_excluded_from_action_metrics(self) -> None:
        """52 维契约保留 _neutral，但动作误差只平均 51 个有效动作通道。"""
        pred = torch.zeros((1, 3, 52))
        target = torch.zeros_like(pred)
        pred[..., 0] = 1.0
        valid = torch.tensor([3])

        neutral_only = compute_blendshape_metrics(
            pred, target, valid, channel_names=BLENDSHAPE_NAMES
        )
        assert neutral_only == {"mse": 0.0, "mae": 0.0, "velocity_mae": 0.0}

        pred[..., 1] = 0.2
        action_change = compute_blendshape_metrics(
            pred, target, valid, channel_names=BLENDSHAPE_NAMES
        )
        assert action_change["mse"] == pytest.approx(0.04 / 51)
        assert action_change["mae"] == pytest.approx(0.2 / 51)
        assert action_change["velocity_mae"] == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("channel_names", "message"),
        [
            (BLENDSHAPE_NAMES[:-1], "缺少通道.*noseSneerRight"),
            (
                (*BLENDSHAPE_NAMES[:-1], "jawOpen"),
                "重复通道.*jawOpen",
            ),
            (
                (*BLENDSHAPE_NAMES[:-1], "unknownChannel"),
                "无法识别通道.*unknownChannel",
            ),
            (
                (BLENDSHAPE_NAMES[1], BLENDSHAPE_NAMES[0], *BLENDSHAPE_NAMES[2:]),
                "顺序与当前输出契约不一致",
            ),
        ],
    )
    def test_invalid_channel_metadata_fails_explicitly(
        self, channel_names: tuple[str, ...], message: str
    ) -> None:
        """缺失、重复、未知或乱序元数据不得退化为位置猜测。"""
        with pytest.raises(ValueError, match=message):
            compute_blendshape_metrics(
                torch.zeros((1, 2, 52)),
                torch.zeros((1, 2, 52)),
                torch.tensor([2]),
                channel_names=channel_names,
            )

    def test_metadata_without_action_channels_fails_explicitly(self) -> None:
        """只传入 _neutral 时不能静默产生空动作集合。"""
        with pytest.raises(ValueError, match="未包含任何有效动作通道"):
            compute_blendshape_metrics(
                torch.zeros((1, 2, 1)),
                torch.zeros((1, 2, 1)),
                torch.tensor([2]),
                channel_names=("_neutral",),
            )

    def test_known_values(self) -> None:
        """常数偏移：mse=0.04、mae=0.2、velocity_mae=0。"""
        pred = torch.full((2, 10, 52), 0.7)
        target = torch.full((2, 10, 52), 0.5)
        valid = torch.full((2,), 10, dtype=torch.long)
        metrics = compute_blendshape_metrics(pred, target, valid)
        assert metrics["mse"] == pytest.approx(0.04)
        assert metrics["mae"] == pytest.approx(0.2)
        assert metrics["velocity_mae"] == pytest.approx(0.0)

    def test_valid_frames_mask(self) -> None:
        """valid_frames=5：只统计前 5 帧；velocity 只计帧 1..4。"""
        torch.manual_seed(0)
        pred = torch.rand(2, 8, 52)
        target = torch.rand_like(pred)
        valid = torch.tensor([5, 5])
        metrics = compute_blendshape_metrics(pred, target, valid)
        pred_action = pred[..., ACTION_CHANNEL_INDICES]
        target_action = target[..., ACTION_CHANNEL_INDICES]
        assert metrics["mse"] == pytest.approx(
            float(((pred_action[:, :5] - target_action[:, :5]) ** 2).mean())
        )
        assert metrics["mae"] == pytest.approx(
            float((pred_action[:, :5] - target_action[:, :5]).abs().mean())
        )
        pred_v = pred_action[:, 1:5] - pred_action[:, 0:4]
        target_v = target_action[:, 1:5] - target_action[:, 0:4]
        assert metrics["velocity_mae"] == pytest.approx(
            float((pred_v - target_v).abs().mean())
        )

    def test_zero_valid_guard(self) -> None:
        """valid_frames 全 0 时指标有限（clamp 防除零）。"""
        pred = torch.rand(1, 8, 52)
        target = torch.rand_like(pred)
        valid = torch.zeros(1, dtype=torch.long)
        metrics = compute_blendshape_metrics(pred, target, valid)
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())


class TestCodeAccuracy:
    def test_masked_accuracy(self) -> None:
        """argmax 全 0；valid=4 时正确率 4/8=0.5；valid=2 时 3/4=0.75。"""
        logits = torch.zeros(2, 4, 5)
        codes = torch.tensor([[0, 1, 0, 0], [0, 0, 0, 1]])
        # 样本1 对 3/4，样本2 对 3/4 → 6/8=0.75
        assert code_accuracy(logits, codes, torch.full((2,), 4)) == pytest.approx(0.75)
        # valid=2：样本1 对 1/2，样本2 对 2/2 → 3/4=0.75
        assert code_accuracy(logits, codes, torch.full((2,), 2)) == pytest.approx(0.75)

    def test_zero_valid_guard(self) -> None:
        logits = torch.randn(1, 3, 5)
        codes = torch.zeros(1, 3, dtype=torch.long)
        assert code_accuracy(logits, codes, torch.zeros(1, dtype=torch.long)) == 0.0
