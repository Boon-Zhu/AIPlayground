"""10 Hz 首轮实验：有效帧、码本统计与一致性正则的实际训练路径。"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.models.vq_vae import VQVAE
from src.training.losses import vqvae_loss


def _model() -> VQVAE:
    torch.manual_seed(42)
    return VQVAE(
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


def test_padding_does_not_update_ema_or_commitment() -> None:
    """相同有效潜变量、不同补零潜变量，应产生相同 EMA 与 commitment。"""
    first, second = _model(), _model()
    z = torch.randn(2, 4, 256)
    changed = z.clone()
    changed[:, 2:] += 100
    valid = torch.tensor([2, 2])
    out_a = first.quantizer(z, valid_codes=valid)
    out_b = second.quantizer(changed, valid_codes=valid)
    torch.testing.assert_close(out_a["commitment_loss"], out_b["commitment_loss"])
    torch.testing.assert_close(first.quantizer.codebook, second.quantizer.codebook)
    torch.testing.assert_close(
        first.quantizer._ema_cluster_size, second.quantizer._ema_cluster_size
    )


def test_padding_does_not_contribute_to_reconstruction_loss() -> None:
    target = torch.zeros(1, 6, 52)
    recon = target.clone()
    recon[:, 3:] = 1
    loss = vqvae_loss(
        {"reconstructed": recon, "commitment_loss": torch.tensor(0.0)},
        target,
        OmegaConf.create({"l1": 1.0, "velocity": 10.0, "commitment": 0.25}),
        valid_frames=torch.tensor([3]),
    )
    assert loss["total"].item() == 0


def test_model_valid_frames_excludes_incomplete_codes() -> None:
    model = _model()
    model(torch.rand(1, 12, 52), valid_frames=torch.tensor([8]))
    assert model.quantizer._ema_cluster_size.sum().item() == torch.tensor(0.02).item()


def test_consistency_is_scale_invariant_and_differentiable() -> None:
    from src.training.vqvae_experiment import normalized_latent_error

    first = torch.randn(2, 3, 256, requires_grad=True)
    second = first.detach() + 0.1
    original = normalized_latent_error(first, second, 1e-8)
    scaled = normalized_latent_error(first * 0.1, second * 0.1, 1e-8)
    torch.testing.assert_close(original, scaled)
    shifted = normalized_latent_error(first + 100, second + 100, 1e-8)
    torch.testing.assert_close(original, shifted, rtol=1e-4, atol=1e-5)
    original.mean().backward()
    assert first.grad is not None and first.grad.abs().sum() > 0


def test_temporal_regularizer_preserves_dynamic_and_invalid_positions() -> None:
    from src.training.vqvae_experiment import temporal_consistency

    z = torch.randn(1, 4, 256, requires_grad=True)
    target = torch.zeros(1, 12, 52)
    target[:, 3:6] = 1
    valid = torch.tensor([4])
    loss = temporal_consistency(z, target, valid, 0.001, 1e-8)
    assert loss.item() == 0  # 唯一完整有效码，不能形成相邻码对


def test_splits_reject_overlap_and_allow_unread_test(tmp_path: Path) -> None:
    from src.training.vqvae_experiment import load_experiment_splits
    from src.training.train_transformer import load_splits

    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"train": ["a"], "val": ["b"], "test": ["a"]}))
    with pytest.raises(ValueError, match="跨划分"):
        load_experiment_splits(path)
    with pytest.raises(ValueError, match="跨划分"):
        load_splits(str(path), ["a", "b"])
    path.write_text(json.dumps({"train": ["a"], "val": ["b"], "test": ["c"]}))
    assert load_splits(str(path), ["a", "b"], validate_test=False)["test"] == ["c"]
    with pytest.raises(ValueError, match="未知"):
        load_splits(str(path), ["a", "b"])


def test_regularizer_training_updates_ema_once(tmp_path: Path) -> None:
    from tests.test_train_vqvae import _make_cfg
    from src.training.vqvae_experiment import train_experiment

    cfg = _make_cfg(tmp_path, synthetic=False, epochs=1, batch_size=2)
    for name, frames in (("a", 9), ("b", 12), ("c", 12), ("d", 12)):
        directory = tmp_path / name
        directory.mkdir()
        np.save(
            directory / f"{name}_blendshape.npy",
            np.full((frames, 52), 0.1, dtype=np.float32),
        )
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": ["a", "b"], "val": ["c"], "test": ["d"]}))
    cfg.training.vqvae_experiment = {
        "root": str(tmp_path / "run"),
        "group": "R1",
        "splits_file": str(splits),
        "train_calibration_clips": 2,
        "stable_quantile": 0.25,
        "loader_cache_clips": 2,
        "temporal_weight": 0.0,
        "robustness_weight": 0.01,
        "noise_std": 0.003,
        "epsilon": 1e-8,
        "cpu_threads": 1,
    }
    train_experiment(cfg)
    state = torch.load(tmp_path / "checkpoints" / "R1" / "best.pt", weights_only=True)
    # 3+4 个有效码，EMA 一次更新：7*(1-0.99)。扰动分支不得加倍。
    assert state["model_state_dict"][
        "quantizer._ema_cluster_size"
    ].sum().item() == pytest.approx(0.07)
    assert (tmp_path / "run" / "R1" / "training_complete.json").exists()


def test_selection_rejects_collapse_even_when_reconstruction_improves() -> None:
    from scripts.run_vqvae_round1 import select_candidates

    cfg = OmegaConf.create(
        {
            "training": {
                "vqvae_experiment": {
                    "noise_std": 0.003,
                    "reconstruction_tolerance": 0.1,
                    "dynamic_tolerance": 0.1,
                    "minimum_stability_gain": 0.1,
                    "minimum_effective_codes": 25,
                    "maximum_top_code_fraction": 0.1,
                    "max_candidates": 2,
                }
            }
        }
    )
    baseline = {
        "mae": 0.02,
        "mouth_mae": 0.02,
        "dynamic_mouth_velocity_mae": 0.01,
        "amplitude_relative_error": 0.3,
        "noise_0.003_switch_rate": 0.1,
        "effective_codes": 400,
        "top_code_fraction": 0.01,
    }
    collapsed = {
        **baseline,
        "mae": 0.01,
        "noise_0.003_switch_rate": 0.0,
        "effective_codes": 1,
        "top_code_fraction": 1.0,
    }
    suitable = {**baseline, "noise_0.003_switch_rate": 0.08}
    names, audit = select_candidates(
        cfg,
        {
            "B0": {"aggregate": baseline},
            "R1": {"aggregate": collapsed},
            "T1": {"aggregate": suitable},
        },
    )
    assert names == ["T1"]
    assert not audit["R1"]["passed"]
