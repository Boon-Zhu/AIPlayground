"""独立核对：原时间监督的手算值、证据边界、消费者聚合与恢复合同。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.blendshape import BLENDSHAPE_NAMES
from src.data.dataset import BlendshapeDataset, BlendshapeSample
from src.data.missing_evidence import EvidenceStatusCode
from src.training.dense_original_time import (
    DenseOriginalTimeSettings,
    configured_dense_supervision,
    dense_original_time_loss,
    validate_dense_resume,
)
from src.training.train_vqvae import evaluate
import src.training.train_vqvae as training


def _config(name: str = "stage1_v3", overrides: list[str] | None = None) -> DictConfig:
    with initialize_config_dir(
        config_dir=str(Path("configs").resolve()), version_base=None
    ):
        return compose(config_name=name, overrides=overrides or [])


def _settings() -> DenseOriginalTimeSettings:
    return DenseOriginalTimeSettings(0.0, 1.0, 1.0, 0.25, 0.25)


def test_independent_hand_calculation_and_gap_gradient() -> None:
    """两可靠相邻帧、一个缺口、一个独立帧：缺口两边不得连接。"""
    target = torch.zeros((1, 5, 52), dtype=torch.float64)
    prediction = torch.tensor([1.0, 3.0, float("nan"), 4.0, 999.0])[None, :, None]
    prediction = prediction.expand(1, 5, 52).double().clone().requires_grad_()
    status = torch.tensor([[0, 0, 1, 0, 0]], dtype=torch.int8)
    result = dense_original_time_loss(
        {"reconstructed": prediction, "commitment_loss": torch.tensor(2.0)},
        target,
        torch.tensor([4]),
        torch.ones((1, 5), dtype=torch.bool),
        status,
        _settings(),
    )
    assert result["dense_position"].item() == pytest.approx(26 / 3)
    assert result["dense_change"].item() == pytest.approx(1.0)
    assert result["total"].item() == pytest.approx(26 / 3 + 1 + 0.5)
    result["total"].backward()
    assert prediction.grad is not None
    assert bool(torch.isfinite(prediction.grad).all())
    assert not bool(prediction.grad[:, [2, 4]].any())
    assert not bool(prediction.grad[..., 0].any())
    assert prediction.grad[0, 3, 1].item() == pytest.approx(8 / (3 * 51))


@pytest.mark.parametrize("channel", ["eyeBlinkLeft", "eyeBlinkRight", "mouthPucker"])
def test_all_action_channels_receive_equal_weight(channel: str) -> None:
    target = torch.zeros((1, 3, 52), dtype=torch.float64)
    prediction = target.clone()
    prediction[..., BLENDSHAPE_NAMES.index(channel)] = 0.5
    prediction[..., 0] = float("nan")
    prediction.requires_grad_()
    result = dense_original_time_loss(
        {"reconstructed": prediction, "commitment_loss": prediction.new_zeros(())},
        target,
        torch.tensor([3]),
        torch.ones((1, 3), dtype=torch.bool),
        torch.zeros((1, 3), dtype=torch.int8),
        _settings(),
    )
    assert result["total"].item() == pytest.approx(0.25 / 51)
    result["total"].backward()
    assert prediction.grad is not None
    assert not bool(prediction.grad[..., 0].any())


def test_unknown_only_and_isolated_reliable_frame_remain_finite() -> None:
    truth = torch.zeros((2, 6, 52), dtype=torch.float64)
    pred = torch.ones_like(truth, requires_grad=True)
    direct = torch.ones((2, 6), dtype=torch.bool)
    status = torch.full((2, 6), int(EvidenceStatusCode.UNKNOWN), dtype=torch.int8)
    status[1, 2] = int(EvidenceStatusCode.RELIABLE)
    result = dense_original_time_loss(
        {"reconstructed": pred, "commitment_loss": pred.new_zeros(())},
        truth,
        torch.tensor([6, 6]),
        direct,
        status,
        _settings(),
    )
    assert result["dense_position"].item() == pytest.approx(1.0)
    assert result["dense_change"].item() == 0
    result["total"].backward()
    assert pred.grad is not None
    assert not bool(pred.grad[0].any())
    assert torch.count_nonzero(pred.grad) == 51


def test_default_selects_dense_and_legacy_configuration_stays_legacy() -> None:
    current = _config()
    assert current.data.synthetic.enabled
    assert configured_dense_supervision(current) == DenseOriginalTimeSettings(
        1e-7, 1.0, 1.0, 0.25, 0.25
    )
    legacy = _config("config", ["training=loss_round2"])
    assert configured_dense_supervision(legacy) is None
    assert legacy.training.position_supervision.objective == "finite_anchors"


@pytest.mark.parametrize(
    "parameter",
    [
        "residual_epsilon",
        "amplitude_scale",
        "position_weight",
        "change_weight",
        "commitment_weight",
    ],
)
def test_resume_rejects_each_changed_formula_parameter(parameter: str) -> None:
    settings = _settings()
    state = {"stage1_dense_supervision": settings.contract()}
    changed = replace(settings, **{parameter: getattr(settings, parameter) + 0.1})
    with pytest.raises(ValueError, match="不兼容"):
        validate_dense_resume(state, changed)


def test_resume_cannot_cross_legacy_dense_in_either_direction() -> None:
    settings = _settings()
    with pytest.raises(ValueError, match="不兼容"):
        validate_dense_resume({}, settings)
    with pytest.raises(ValueError, match="不兼容"):
        validate_dense_resume({"stage1_dense_supervision": settings.contract()}, None)
    validate_dense_resume({}, None)
    validate_dense_resume({"stage1_dense_supervision": settings.contract()}, settings)


class _Samples(BlendshapeDataset):
    def __init__(self) -> None:
        self.samples: list[BlendshapeSample] = []
        for index, valid in enumerate((3, 6, 9)):
            status = torch.zeros(9, dtype=torch.int8)
            status[1] = int(EvidenceStatusCode.INTERPOLATED)
            self.samples.append(
                {
                    "blendshape": torch.full((9, 52), (index + 1) / 10),
                    "valid_frames": valid,
                    "clip_id": f"review_{index}",
                    "start_frame": 0,
                    "evidence_status": status,
                    "direct_frame_mask": torch.ones(9, dtype=torch.bool),
                    "change_endpoint_weights": torch.ones(9),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> BlendshapeSample:
        return self.samples[index]


class _Prediction(torch.nn.Module):
    def forward(
        self, x: torch.Tensor, valid_frames: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        ramp = torch.arange(x.shape[1], dtype=x.dtype).reshape(1, -1, 1)
        error = x[:, :1] * ramp
        code_counts = valid_frames // 3
        commitment = (x[:, 0, 1] * code_counts).sum() / code_counts.sum()
        return {"reconstructed": x + error, "commitment_loss": commitment}


def test_validation_loss_uses_global_frame_pair_and_code_statistics() -> None:
    cfg = _config()
    results = []
    for batch in (1, 2, 3):
        cfg.training.batch_size = batch
        results.append(evaluate(_Prediction(), _Samples(), torch.device("cpu"), cfg))
    for key in (
        "loss",
        "loss_total",
        "loss_dense_position",
        "loss_dense_change",
        "loss_commitment",
    ):
        assert results[0][key] == pytest.approx(results[1][key], rel=1e-6)
        assert results[0][key] == pytest.approx(results[2][key], rel=1e-6)
    assert results[0]["loss_commitment"] == pytest.approx((0.1 + 0.4 + 0.9) / 6 * 0.25)
    assert results[0]["loss"] == pytest.approx(
        results[0]["loss_dense_position"]
        + results[0]["loss_dense_change"]
        + results[0]["loss_commitment"]
    )


@pytest.mark.parametrize("current_dense", [False, True])
def test_standard_resume_rejects_before_loading_model_or_optimizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, current_dense: bool
) -> None:
    """从实际运行器进入恢复流程；只含合同的 checkpoint 必须先被拒绝。"""
    cfg = _config("stage1_v3" if current_dense else "config")
    cfg.training.device = "cpu"
    cfg.training.num_workers = 0
    cfg.training.checkpoint_dir = str(tmp_path / "checkpoints")
    cfg.training.output_dir = str(tmp_path / "output")
    checkpoint = tmp_path / "previous.pt"
    torch.save(
        {"stage1_dense_supervision": None if current_dense else _settings().contract()},
        checkpoint,
    )
    cfg.training.resume = str(checkpoint)
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(training, "build_model", lambda _: model)
    monkeypatch.setattr(
        training, "build_data", lambda *args, **kwargs: (_Samples(), _Samples())
    )
    with pytest.raises(ValueError, match="不兼容"):
        training.run(cfg)
