"""全帧原时间监督的配置、真实证据、数据范围和模型消费者检查。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
from omegaconf import DictConfig

from src.data.dataset import (
    BlendshapeDataset,
    SyntheticBlendshapeDataset,
    blendshape_collate,
)
from src.data.missing_evidence import write_blendshape_evidence
from src.training.dense_original_time import (
    OBJECTIVE,
    configured_dense_supervision,
    dense_original_time_loss,
    validate_dense_resume,
)
from src.training.stage1_data_scope import configured_stage1_files
from src.training.train_vqvae import (
    _configured_anchors,
    _configured_change_supervision,
    _move_blendshape_batch,
    _stage1_batch_loss,
    build_data,
    build_model,
)


def make_config(overrides: list[str] | None = None) -> DictConfig:
    with hydra.initialize_config_dir(
        config_dir=str(Path("configs").resolve()), version_base="1.3"
    ):
        return hydra.compose(config_name="stage1_v3", overrides=overrides or [])


def scope_fixture(tmp_path: Path) -> DictConfig:
    cfg = make_config()
    cfg.data.synthetic.enabled = False
    cfg.data.seq_len = 9
    cfg.data.stride = 3
    cfg.data.blink_reference.enabled = False
    cfg.data.missing_evidence.unknown_policy = "mask"
    cfg.data.missing_evidence.interpolated_endpoint_weight = 0.25
    cfg.data.missing_evidence.pair_weight_floor = 0.25
    cfg.data.missing_evidence.long_gap_frames = 6
    cfg.training.data_dir = str(tmp_path)
    for clip in ("a", "b"):
        path = tmp_path / clip / f"{clip}_blendshape.npy"
        path.parent.mkdir()
        np.save(path, np.zeros((9, 52), dtype=np.float32))
        write_blendshape_evidence(
            path,
            statuses=[
                "reliable",
                "reliable",
                "interpolated",
                "edge_copy",
                "unknown",
                "reliable",
                "reliable",
                "reliable",
                "reliable",
            ],
            reasons=[
                "detected",
                "detected",
                "linear_interpolation",
                "edge_copy",
                "unknown",
                "detected",
                "detected",
                "detected",
                "detected",
            ],
        )
    split = tmp_path / "splits.json"
    split.write_text(
        json.dumps({"train": ["a"], "val": ["b"], "test": ["test_not_loaded"]})
    )
    scope = tmp_path / "scope.json"
    scope.write_text(
        json.dumps(
            {
                "schema_version": "loss-calibration-scope/v1",
                "split": "train",
                "admission_version": "TEST",
                "clips": {"a": {"status": "admitted"}},
            }
        )
    )
    cfg.training.data_scope = {
        "splits_file": str(split),
        "splits_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
        "scope_file": str(scope),
        "scope_sha256": hashlib.sha256(scope.read_bytes()).hexdigest(),
        "admission_version": "TEST",
    }
    return cfg


def test_new_default_and_explicit_historical_recipes() -> None:
    cfg = make_config()
    assert cfg.data.synthetic.enabled
    settings = configured_dense_supervision(cfg)
    assert settings is not None
    assert settings.position_weight == 1 and settings.change_weight == 0.25
    assert not cfg.training.loss_calibration.enabled
    assert not cfg.training.activity_supervision.enabled
    assert _configured_anchors(cfg) == (None, None)
    assert _configured_change_supervision(cfg, None).objective == OBJECTIVE
    for name in ("default", "loss_round1", "loss_round2"):
        legacy = make_config([f"training={name}"])
        assert configured_dense_supervision(legacy) is None
    real = make_config(["training=loss_dense_v3", "data=loss_round1"])
    assert not real.data.synthetic.enabled
    assert real.training.resume is None
    assert real.training.compact_checkpoint
    assert (
        real.training.data_scope.splits_file == "data/loss_round1_20261107/splits.json"
    )


def test_real_scope_preserves_evidence_without_loading_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = scope_fixture(tmp_path)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("新模式不应加载旧数值标定")

    monkeypatch.setattr(
        "src.training.train_vqvae.load_configured_loss_scale_calibration", forbidden
    )
    train, val = build_data(cfg)
    assert isinstance(train, BlendshapeDataset) and isinstance(val, BlendshapeDataset)
    assert train.files == [str(tmp_path / "a/a_blendshape.npy")]
    assert val.files == [str(tmp_path / "b/b_blendshape.npy")]
    sample = train[0]
    assert isinstance(sample, dict)
    assert "anchor_mask" not in sample and "activity_states" not in sample
    batch = _move_blendshape_batch(blendshape_collate([sample]), torch.device("cpu"))
    assert batch["change_endpoint_weights"][0, 2] == 0.25
    prediction = torch.full_like(batch["blendshape"], 0.2, requires_grad=True)
    loss = _stage1_batch_loss(
        {"reconstructed": prediction, "commitment_loss": prediction.sum() * 0},
        batch,
        cfg,
        None,
        "0.95",
        _configured_change_supervision(cfg, None),
        None,
        None,
    )
    loss["total"].backward()
    assert prediction.grad is not None
    assert not prediction.grad[..., 0].any()
    assert not prediction.grad[:, 2:5].any()
    assert (prediction.grad[0, 0, 1:] != 0).all()


def test_scope_hash_and_membership_fail_closed(tmp_path: Path) -> None:
    cfg = scope_fixture(tmp_path)
    assert len(configured_stage1_files(cfg)[0]) == 1
    path = Path(cfg.training.data_scope.splits_file)
    path.write_text(json.dumps({"train": ["b"], "val": ["a"], "test": []}))
    with pytest.raises(ValueError, match="SHA256"):
        configured_stage1_files(cfg)
    cfg.training.data_scope.splits_sha256 = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    with pytest.raises(ValueError, match="admitted"):
        configured_stage1_files(cfg)
    cfg.training.data_scope = None
    with pytest.raises(ValueError, match="data_scope"):
        build_data(cfg)


def test_unreliable_nan_and_neutral_do_not_pollute_loss() -> None:
    cfg = make_config()
    settings = configured_dense_supervision(cfg)
    assert settings is not None
    target = torch.zeros(1, 6, 52, dtype=torch.float64)
    target[:, 2] = float("nan")
    prediction = torch.full_like(target, 0.1, requires_grad=True)
    direct = torch.tensor([[True, True, False, True, True, False]])
    status = torch.tensor([[0, 0, 3, 0, 0, 3]])
    loss = dense_original_time_loss(
        {"reconstructed": prediction, "commitment_loss": torch.tensor(0.0)},
        target,
        torch.tensor([5]),
        direct,
        status,
        settings,
    )
    assert torch.isfinite(loss["total"])
    loss["total"].backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()
    assert not prediction.grad[:, [2, 5]].any()
    assert not prediction.grad[..., 0].any()


def test_real_model_forward_backward_consumes_new_loss_without_ema_update() -> None:
    cfg = make_config()
    cfg.model.latent_dim = 16
    cfg.model.codebook_size = 8
    model = build_model(cfg).eval()
    before = model.quantizer._ema_cluster_size.clone()
    dataset = SyntheticBlendshapeDataset(
        num_samples=2, seq_len=9, noise_std=0.02, seed=42, return_evidence=True
    )
    batch = _move_blendshape_batch(
        blendshape_collate([dataset[0], dataset[1]]), torch.device("cpu")
    )
    out = model(batch["blendshape"], valid_frames=batch["valid_frames"])
    losses = _stage1_batch_loss(
        out,
        batch,
        cfg,
        None,
        "0.95",
        _configured_change_supervision(cfg, None),
        None,
        None,
    )
    losses["total"].backward()
    assert losses["dense_position"] > 0 and losses["dense_change"] > 0
    assert any(p.grad is not None and bool(p.grad.any()) for p in model.parameters())
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    torch.testing.assert_close(before, model.quantizer._ema_cluster_size)


def test_resume_rejects_both_directions_and_changed_dense_parameters() -> None:
    settings = configured_dense_supervision(make_config())
    assert settings is not None
    validate_dense_resume({}, None)
    validate_dense_resume({"stage1_dense_supervision": settings.contract()}, settings)
    with pytest.raises(ValueError, match="不兼容"):
        validate_dense_resume({}, settings)
    with pytest.raises(ValueError, match="不兼容"):
        validate_dense_resume({"stage1_dense_supervision": settings.contract()}, None)
    cfg = make_config()
    cfg.training.dense_original_time.residual_epsilon *= 2
    with pytest.raises(ValueError, match="不兼容"):
        validate_dense_resume(
            {"stage1_dense_supervision": settings.contract()},
            configured_dense_supervision(cfg),
        )


@pytest.mark.parametrize(
    "override",
    [
        "training.loss_calibration.enabled=true",
        "training.activity_supervision.enabled=true",
        "training.loss_weights.velocity=1",
        "training.dense_original_time.amplitude_scale=0",
    ],
)
def test_rejects_mixed_or_invalid_configuration(override: str) -> None:
    with pytest.raises(ValueError):
        configured_dense_supervision(make_config([override]))
