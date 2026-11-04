"""阶段 1 训练脚本测试（第四批）：合成数据跑通 / checkpoint / resume /
滚动与里程碑保留 / 真实文件划分 / 空验证集。

策略：CPU、num_workers=0、warmup_steps=0，epochs=1（T-12），断言产物与
loss 有限，不断言收敛。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from src.data.dataset import BlendshapeDataset
from src.data.missing_evidence import EvidenceStatus, write_blendshape_evidence
from src.models.vq_vae import VQVAE
from src.training.train_vqvae import build_data, run
from src.training.loss_scale_calibration import (
    build_loss_scale_calibration,
    write_loss_scale_calibration,
)


def _make_cfg(
    tmp_path: Path,
    *,
    synthetic: bool = True,
    num_samples: int = 8,
    epochs: int = 1,
    batch_size: int = 4,
    keep_last: int = 5,
    milestone: int = 10,
    resume: str | None = None,
) -> DictConfig:
    return OmegaConf.create(
        {
            "seed": 42,
            "model": {
                "n_blendshape": 52,
                "latent_dim": 256,
                "codebook_size": 512,
                "commitment_cost": 0.25,
                "ema_decay": 0.99,
                "ema_epsilon": 1e-5,
                "activation": "gelu",
            },
            "data": {
                "blendshape_dim": 52,
                "fps": 30,
                "seq_len": 90,
                "stride": 45,
                "synthetic": {
                    "enabled": synthetic,
                    "num_samples": num_samples,
                    "noise_std": 0.02,
                    "seed": 42,
                },
            },
            "training": {
                "device": "cpu",
                "cudnn_benchmark": True,
                "data_dir": str(tmp_path),
                "checkpoint_dir": str(tmp_path / "checkpoints"),
                "output_dir": str(tmp_path / "outputs"),
                "num_workers": 0,
                "log_interval": 1,
                "eval_interval": 1,
                "resume": resume,
                "keep_last_epochs": keep_last,
                "milestone_interval": milestone,
                "epochs": epochs,
                "lr": 1e-3,
                "batch_size": batch_size,
                "optimizer": {
                    "name": "adamw",
                    "betas": [0.9, 0.999],
                    "weight_decay": 1e-4,
                },
                "grad_clip_norm": 1.0,
                "lr_scheduler": {
                    "name": "cosine",
                    "warmup_steps": 0,
                    "min_lr": 1e-6,
                },
                "loss_weights": {"l1": 1.0, "velocity": 10.0, "commitment": 0.25},
            },
        }
    )


def _make_blendshape_file(path: Path, t_frames: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(
        path,
        np.random.RandomState(0).uniform(0, 1, (t_frames, 52)).astype(np.float32),
    )


def _make_multispan_calibration_fixture(
    tmp_path: Path,
    *,
    spans: tuple[int, ...] = (1, 2, 4),
) -> tuple[Path, Path, Path]:
    """构造真实训练配置校验所需的完整 TEST ONLY 标定资产。"""
    data_root = tmp_path / "data"
    clip_id = "clip_calibration_guard"
    path = data_root / clip_id / f"{clip_id}_blendshape.npy"
    _make_blendshape_file(path, 9)
    write_blendshape_evidence(
        path,
        statuses=[EvidenceStatus.RELIABLE] * 9,
        reasons=["ok"] * 9,
        metadata={"fixture": "TEST ONLY calibration guard"},
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": [clip_id], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    scope_path.write_text(
        json.dumps(
            {
                "schema_version": "loss-calibration-scope/v1",
                "admission_version": "TEST ONLY guard-v1",
                "split": "train",
                "clips": {
                    clip_id: {"status": "admitted", "reason": "fixture"},
                },
            }
        ),
        encoding="utf-8",
    )
    asset_path = tmp_path / "calibration.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=list(spans),  # TEST ONLY
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    return data_root, splits_path, asset_path


class TestRun:
    def test_synthetic_run_produces_checkpoints(self, tmp_path: Path) -> None:
        """合成数据 epochs=1：三个 checkpoint 产物存在，裸导出可加载。"""
        cfg = _make_cfg(tmp_path)
        run(cfg)
        ckpt_dir = Path(cfg.training.checkpoint_dir) / "vqvae"
        assert (ckpt_dir / "checkpoint_epoch_1.pt").is_file()
        assert (ckpt_dir / "best.pt").is_file()
        final = ckpt_dir / "vqvae_final.pt"
        assert final.is_file()
        fresh = VQVAE(cfg.model)
        fresh.load_state_dict(torch.load(final, weights_only=True))

    def test_resume_continues_epoch(self, tmp_path: Path) -> None:
        """从 checkpoint_epoch_1.pt 恢复后续训练。"""
        cfg = _make_cfg(tmp_path, epochs=1)
        run(cfg)
        ckpt_dir = Path(cfg.training.checkpoint_dir) / "vqvae"
        cfg2 = _make_cfg(
            tmp_path,
            epochs=2,
            resume=str(ckpt_dir / "checkpoint_epoch_1.pt"),
        )
        run(cfg2)
        assert (ckpt_dir / "checkpoint_epoch_2.pt").is_file()

    def test_rolling_cleanup_without_milestone(self, tmp_path: Path) -> None:
        """keep_last=1、无里程碑：epoch 3 后仅保留最近 1 个。"""
        cfg = _make_cfg(tmp_path, epochs=3, keep_last=1, milestone=0)
        run(cfg)
        ckpt_dir = Path(cfg.training.checkpoint_dir) / "vqvae"
        assert not (ckpt_dir / "checkpoint_epoch_1.pt").exists()
        assert not (ckpt_dir / "checkpoint_epoch_2.pt").exists()
        assert (ckpt_dir / "checkpoint_epoch_3.pt").is_file()

    def test_milestone_kept_after_cleanup(self, tmp_path: Path) -> None:
        """keep_last=1、milestone_interval=2：epoch 1 里程碑保留，epoch 2 删除。"""
        cfg = _make_cfg(tmp_path, epochs=3, keep_last=1, milestone=2)
        run(cfg)
        ckpt_dir = Path(cfg.training.checkpoint_dir) / "vqvae"
        assert (ckpt_dir / "checkpoint_epoch_1.pt").is_file()
        assert not (ckpt_dir / "checkpoint_epoch_2.pt").exists()
        assert (ckpt_dir / "checkpoint_epoch_3.pt").is_file()

    def test_empty_val_skips_best(self, tmp_path: Path) -> None:
        """合成 1 样本 → val 为空：跳过评估与 best，仅保留 final。"""
        cfg = _make_cfg(tmp_path, num_samples=1)
        run(cfg)
        ckpt_dir = Path(cfg.training.checkpoint_dir) / "vqvae"
        assert not (ckpt_dir / "best.pt").exists()
        assert (ckpt_dir / "vqvae_final.pt").is_file()

    def test_all_long_gap_clips_fail_clearly_and_write_report(
        self, tmp_path: Path
    ) -> None:
        """整片段隔离导致空训练集时明确失败，审计记录先原子落盘。"""
        for clip_id in ("clip_gap_a", "clip_gap_b"):
            path = tmp_path / "data" / f"{clip_id}_blendshape.npy"
            _make_blendshape_file(path, 6)
            write_blendshape_evidence(
                path,
                statuses=[
                    EvidenceStatus.RELIABLE,
                    EvidenceStatus.UNKNOWN,
                    EvidenceStatus.UNKNOWN,
                    EvidenceStatus.UNKNOWN,
                    EvidenceStatus.RELIABLE,
                    EvidenceStatus.RELIABLE,
                ],
                reasons=["ok", "missing", "missing", "missing", "ok", "ok"],
                metadata={"fixture": "test_only_long_gap"},
            )
        cfg = _make_cfg(tmp_path, synthetic=False)
        cfg.data.missing_evidence = {
            "enabled": True,
            "unknown_policy": "mask",
            "interpolated_endpoint_weight": 0.4,  # TEST ONLY
            "pair_weight_floor": 0.1,  # TEST ONLY
            "long_gap_frames": 2,  # TEST ONLY，不是生产冻结判据
        }

        with pytest.raises(ValueError, match="训练集为空"):
            run(cfg)

        report = json.loads(
            (tmp_path / "outputs" / "missing_evidence_vqvae.json").read_text(
                encoding="utf-8"
            )
        )
        assert {entry["clip_id"] for entry in report["isolated_clips"]} == {
            "clip_gap_a",
            "clip_gap_b",
        }

    def test_enabled_loss_calibration_is_consumed_before_training(
        self, tmp_path: Path
    ) -> None:
        """配置启用标定资产时，真实阶段 1 入口先校验资产而非静默忽略。"""
        cfg = _make_cfg(tmp_path)
        cfg.training.loss_calibration = {
            "enabled": True,
            "asset_path": str(tmp_path / "missing-calibration.json"),
            "splits_file": str(tmp_path / "missing-splits.json"),
            "spans": [1],
            "quantile": 0.95,
            "allow_partial_evidence": False,
            "verify_sources": True,
        }

        with pytest.raises(FileNotFoundError, match="标定"):
            run(cfg)

    def test_multispan_mode_requires_calibration_before_training(
        self, tmp_path: Path
    ) -> None:
        """选择多跨度目标但未启用资产时，入口在训练前明确失败。"""
        cfg = _make_cfg(tmp_path)
        cfg.training.loss_weights.multi_span_change = 1.0  # TEST ONLY
        cfg.training.change_supervision = {
            "objective": "multi_span_directional_change",
            "penalty": "l1",
            "span_weights": {"1": 1.0},  # TEST ONLY
            "huber_delta": None,
        }

        with pytest.raises(ValueError, match="loss_calibration"):
            run(cfg)

    @pytest.mark.parametrize(
        ("missing_evidence", "match"),
        [
            (
                {
                    "enabled": False,
                    "interpolated_endpoint_weight": 0.4,  # TEST ONLY
                    "pair_weight_floor": 0.1,  # TEST ONLY
                    "long_gap_frames": None,
                    "unknown_policy": "mask",
                },
                "missing_evidence.enabled",
            ),
            (
                {
                    "enabled": True,
                    "interpolated_endpoint_weight": None,
                    "pair_weight_floor": None,
                    "long_gap_frames": None,
                    "unknown_policy": "mask",
                },
                "interpolated_endpoint_weight",
            ),
        ],
    )
    def test_multispan_mode_requires_evidence_gate_and_parameters(
        self,
        tmp_path: Path,
        missing_evidence: dict[str, object],
        match: str,
    ) -> None:
        """历史证据关闭或插值参数缺失时，真实入口在训练前明确失败。"""
        data_root, splits_path, asset_path = _make_multispan_calibration_fixture(
            tmp_path
        )
        cfg = _make_cfg(tmp_path)
        cfg.training.data_dir = str(data_root)
        cfg.data.missing_evidence = missing_evidence
        cfg.training.loss_calibration = {
            "enabled": True,
            "asset_path": str(asset_path),
            "splits_file": str(splits_path),
            "spans": [1, 2, 4],
            "quantile": 0.95,
            "allow_partial_evidence": False,
        }
        cfg.training.loss_weights.multi_span_change = 1.0  # TEST ONLY
        cfg.training.change_supervision = {
            "objective": "multi_span_directional_change",
            "penalty": "l1",
            "span_weights": {"1": 0.2, "2": 0.3, "4": 0.5},  # TEST ONLY
            "huber_delta": None,
        }

        with pytest.raises(ValueError, match=match):
            run(cfg)

    @pytest.mark.parametrize(
        ("configured_spans", "span_weights", "match"),
        [
            ([1, 3], {"1": 0.5, "3": 0.5}, "逐项加倍"),
            ([1, 1.9], {"1": 1.0}, "正整数"),
        ],
    )
    def test_multispan_training_config_rejects_invalid_span_sequence(
        self,
        tmp_path: Path,
        configured_spans: list[int | float],
        span_weights: dict[str, float],
        match: str,
    ) -> None:
        """训练配置必须复用严格正整数倍增序列，不得截断或接受普通升序。"""
        data_root, splits_path, asset_path = _make_multispan_calibration_fixture(
            tmp_path
        )
        cfg = _make_cfg(tmp_path)
        cfg.training.data_dir = str(data_root)
        cfg.data.missing_evidence = {
            "enabled": True,
            "interpolated_endpoint_weight": 0.4,  # TEST ONLY
            "pair_weight_floor": 0.1,  # TEST ONLY
            "long_gap_frames": None,
            "unknown_policy": "mask",
        }
        cfg.training.loss_calibration = {
            "enabled": True,
            "asset_path": str(asset_path),
            "splits_file": str(splits_path),
            "spans": configured_spans,
            "quantile": 0.95,
            "allow_partial_evidence": False,
        }
        cfg.training.loss_weights.multi_span_change = 1.0  # TEST ONLY
        cfg.training.change_supervision = {
            "objective": "multi_span_directional_change",
            "penalty": "l1",
            "span_weights": span_weights,
            "huber_delta": None,
        }

        with pytest.raises(ValueError, match=match):
            run(cfg)

    def test_multispan_training_config_rejects_noncanonical_span_weight_key(
        self, tmp_path: Path
    ) -> None:
        """Hydra 字符串键只允许规范整数文本，不得把其他文本截断后匹配。"""
        data_root, splits_path, asset_path = _make_multispan_calibration_fixture(
            tmp_path
        )
        cfg = _make_cfg(tmp_path)
        cfg.training.data_dir = str(data_root)
        cfg.data.missing_evidence = {
            "enabled": True,
            "interpolated_endpoint_weight": 0.4,  # TEST ONLY
            "pair_weight_floor": 0.1,  # TEST ONLY
            "long_gap_frames": None,
            "unknown_policy": "mask",
        }
        cfg.training.loss_calibration = {
            "enabled": True,
            "asset_path": str(asset_path),
            "splits_file": str(splits_path),
            "spans": [1, 2, 4],
            "quantile": 0.95,
            "allow_partial_evidence": False,
        }
        cfg.training.loss_weights.multi_span_change = 1.0  # TEST ONLY
        cfg.training.change_supervision = {
            "objective": "multi_span_directional_change",
            "penalty": "l1",
            "span_weights": {"1": 0.2, "2.0": 0.3, "4": 0.5},  # TEST ONLY
            "huber_delta": None,
        }

        with pytest.raises(ValueError, match="整数键"):
            run(cfg)

    def test_multispan_mode_accepts_geometric_spans_starting_above_one(
        self, tmp_path: Path
    ) -> None:
        """新多跨度模式接受 d=2 的 [2,4,8]，04 资产和训练配置共用同一规则。"""
        data_root, splits_path, asset_path = _make_multispan_calibration_fixture(
            tmp_path,
            spans=(2, 4, 8),
        )
        cfg = _make_cfg(tmp_path)
        cfg.training.data_dir = str(data_root)
        cfg.data.missing_evidence = {
            "enabled": True,
            "interpolated_endpoint_weight": 0.4,  # TEST ONLY
            "pair_weight_floor": 0.1,  # TEST ONLY
            "long_gap_frames": None,
            "unknown_policy": "mask",
        }
        cfg.training.loss_calibration = {
            "enabled": True,
            "asset_path": str(asset_path),
            "splits_file": str(splits_path),
            "spans": [2, 4, 8],
            "quantile": 0.95,
            "allow_partial_evidence": False,
        }
        cfg.training.loss_weights.multi_span_change = 1.0  # TEST ONLY
        cfg.training.change_supervision = {
            "objective": "multi_span_directional_change",
            "penalty": "l1",
            "span_weights": {"2": 0.2, "4": 0.3, "8": 0.5},  # TEST ONLY
            "huber_delta": None,
        }

        run(cfg)

        state = torch.load(
            tmp_path / "checkpoints" / "vqvae" / "checkpoint_epoch_1.pt",
            weights_only=True,
        )
        assert state["stage1_change_supervision"]["spans"] == [2, 4, 8]
        assert state["stage1_change_supervision"]["span_weights"] == {
            2: 0.2,
            4: 0.3,
            8: 0.5,
        }

    def test_adjacent_velocity_calibration_requires_span_one(
        self, tmp_path: Path
    ) -> None:
        """只有旧 adjacent_velocity 资产消费必须包含相邻跨度 1。"""
        data_root, splits_path, asset_path = _make_multispan_calibration_fixture(
            tmp_path,
            spans=(2, 4, 8),
        )
        cfg = _make_cfg(tmp_path)
        cfg.training.data_dir = str(data_root)
        cfg.training.loss_calibration = {
            "enabled": True,
            "asset_path": str(asset_path),
            "splits_file": str(splits_path),
            "spans": [2, 4, 8],
            "quantile": 0.95,
            "allow_partial_evidence": False,
        }

        with pytest.raises(ValueError, match="adjacent_velocity.*span=1"):
            run(cfg)

    def test_run_consumes_complete_loss_calibration_asset(self, tmp_path: Path) -> None:
        """真实入口共同消费资产、多跨度选择和 02 逐帧证据。"""
        data_root = tmp_path / "data"
        data_root.mkdir()
        clip_ids = ["clip_cal_a", "clip_cal_b", "clip_cal_val"]
        evidence_statuses = [
            EvidenceStatus.EDGE_COPY,
            *([EvidenceStatus.INTERPOLATED] * 3),
            *([EvidenceStatus.RELIABLE] * 85),
            EvidenceStatus.UNKNOWN,
        ]
        for clip_index, clip_id in enumerate(clip_ids):
            clip_dir = data_root / clip_id
            clip_dir.mkdir()
            path = clip_dir / f"{clip_id}_blendshape.npy"
            values = np.linspace(
                0.0,
                0.5,
                90 * 52,
                dtype=np.float32,
            ).reshape(90, 52)
            values[:, :] += clip_index * 0.1
            np.save(path, values)
            write_blendshape_evidence(
                path,
                statuses=evidence_statuses,
                reasons=[
                    "ok" if status == EvidenceStatus.RELIABLE else status.value
                    for status in evidence_statuses
                ],
                metadata={"fixture": "TEST ONLY calibration and evidence chain"},
            )
        splits_path = tmp_path / "splits.json"
        splits_path.write_text(
            json.dumps({"train": clip_ids[:2], "val": clip_ids[2:], "test": []}),
            encoding="utf-8",
        )
        scope_path = tmp_path / "scope.json"
        scope_path.write_text(
            json.dumps(
                {
                    "schema_version": "loss-calibration-scope/v1",
                    "admission_version": "TEST ONLY complete",
                    "split": "train",
                    "clips": {
                        clip_id: {"status": "admitted", "reason": "fixture"}
                        for clip_id in clip_ids[:2]
                    },
                }
            ),
            encoding="utf-8",
        )
        asset_path = tmp_path / "calibration.json"
        asset = build_loss_scale_calibration(
            data_root=data_root,
            splits_path=splits_path,
            scope_path=scope_path,
            spans=[1, 2, 4],  # TEST ONLY
            quantiles=[0.9, 0.95, 0.99],
            endpoint_scale_floor=0.01,  # TEST ONLY
            activity_reference_floor=0.02,  # TEST ONLY
            provisional_quantile=0.95,
        )
        write_loss_scale_calibration(asset_path, asset)
        cfg = _make_cfg(tmp_path, synthetic=False)
        cfg.training.data_dir = str(data_root)
        cfg.data.missing_evidence = {
            "enabled": True,
            "interpolated_endpoint_weight": 0.4,  # TEST ONLY
            "pair_weight_floor": 0.1,  # TEST ONLY
            "long_gap_frames": None,
            "unknown_policy": "mask",
        }
        cfg.training.loss_calibration = {
            "enabled": True,
            "asset_path": str(asset_path),
            "splits_file": str(splits_path),
            "spans": [1, 2, 4],
            "quantile": 0.95,
            "allow_partial_evidence": False,
            "verify_sources": True,
        }
        cfg.training.loss_weights.multi_span_change = 0.5
        cfg.training.change_supervision = {
            "objective": "multi_span_directional_change",
            "penalty": "l1",
            "span_weights": {"1": 0.2, "2": 0.3, "4": 0.5},  # TEST ONLY
            "huber_delta": None,
        }

        run(cfg)

        state = torch.load(
            tmp_path / "checkpoints" / "vqvae" / "checkpoint_epoch_1.pt",
            weights_only=True,
        )
        written_asset = json.loads(asset_path.read_text(encoding="utf-8"))
        assert (
            state["loss_calibration"]["asset_fingerprint"]
            == written_asset["asset_fingerprint"]
        )
        assert state["loss_calibration"]["coverage"]["scope_status"] == "complete"
        assert state["stage1_change_supervision"] == {
            "objective": "multi_span_directional_change",
            "penalty": "l1",
            "spans": [1, 2, 4],
            "span_weights": {1: 0.2, 2: 0.3, 4: 0.5},
            "huber_delta": None,
        }
        assert (
            state["loss_calibration"]["change_supervision"]
            == state["stage1_change_supervision"]
        )
        for key in (
            "loss_multi_span_change",
            "loss_change_span_1",
            "loss_change_span_2",
            "loss_change_span_4",
        ):
            assert key in state["val_metrics"]
            assert np.isfinite(state["val_metrics"][key])
        assert state["val_metrics"]["loss_velocity"] == pytest.approx(0.0)
        run_log = (tmp_path / "outputs" / "train_vqvae.log").read_text(encoding="utf-8")
        assert "multi_span_change=" in run_log
        assert "change_span_1=" in run_log
        assert "change_span_2=" in run_log
        assert "change_span_4=" in run_log
        assert "change_span_1_pairs=" in run_log
        assert "change_span_2_pairs=" in run_log
        assert "change_span_4_pairs=" in run_log


class TestBuildData:
    def test_real_build_data_passes_blink_reference_policy_to_dataset(
        self, tmp_path: Path
    ) -> None:
        """阶段 1 训练入口实际接入眨眼参照消费策略。"""
        for name in ("a", "b", "c"):
            _make_blendshape_file(tmp_path / f"{name}_blendshape.npy", 90)
        cfg = _make_cfg(tmp_path, synthetic=False)
        cfg.data.blink_reference = {"enabled": True, "required": False}

        train_ds, val_ds = build_data(cfg)

        for dataset in (train_ds, val_ds):
            assert isinstance(dataset, BlendshapeDataset)
            assert dataset.blink_references.enabled
            sample = dataset[0]
            assert not isinstance(sample, torch.Tensor)
            blink_reference = sample.get("blink_reference")
            assert blink_reference is not None
            assert blink_reference["left"]["state"] == "incomplete_or_uncertain"

    def test_real_files_split_3_to_2_1(self, tmp_path: Path) -> None:
        """3 个真实文件 → train 2 / val 1（T-5 精确规则）。"""
        for name in ("a", "b", "c"):
            _make_blendshape_file(tmp_path / f"{name}_blendshape.npy", 90)
        cfg = _make_cfg(tmp_path, synthetic=False)
        train_ds, val_ds = build_data(cfg)
        assert len(train_ds) == 2
        assert len(val_ds) == 1

    def test_split_deterministic(self, tmp_path: Path) -> None:
        """同 seed 划分可复现。"""
        for name in ("a", "b", "c", "d"):
            _make_blendshape_file(tmp_path / f"{name}_blendshape.npy", 90)
        cfg = _make_cfg(tmp_path, synthetic=False)
        train1, val1 = build_data(cfg)
        train2, val2 = build_data(cfg)
        assert isinstance(train1, BlendshapeDataset)
        assert isinstance(train2, BlendshapeDataset)
        assert isinstance(val1, BlendshapeDataset)
        assert isinstance(val2, BlendshapeDataset)
        assert train1.files == train2.files
        assert val1.files == val2.files

    def test_missing_files_raises(self, tmp_path: Path) -> None:
        cfg = _make_cfg(tmp_path, synthetic=False)
        with pytest.raises(FileNotFoundError, match="未找到"):
            build_data(cfg)


def test_finite_anchor_run_consumes_synthetic_fixture(tmp_path: Path) -> None:
    from src.blendshape import ACTION_CHANNEL_NAMES

    cfg = _make_cfg(tmp_path, num_samples=3, batch_size=2)
    cfg.data.seq_len = 9
    cfg.training.loss_weights.anchors = 0.1
    cfg.training.position_supervision = {
        "objective": "finite_anchors",
        "frozen": True,
        "grid_spacing": 2,
        "max_per_channel": 4,
        "prominence": 0.1,
        "min_separation": 1,
        "channel_weights": {name: 1.0 for name in ACTION_CHANNEL_NAMES},
    }
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        train, val = build_data(cfg)
        from src.data.dataset import blendshape_collate

        batch = blendshape_collate([train[0]])
        assert "anchor_mask" in batch
        assert batch["anchor_mask"].shape == (1, 9, 52)
        assert not batch["anchor_mask"][..., 0].any()
        assert len(val) == 1
        run(cfg)
        assert (tmp_path / "checkpoints/vqvae/vqvae_final.pt").is_file()
    finally:
        torch.set_num_threads(previous_threads)


def test_evaluate_anchor_loss_independent_of_batch_partition(tmp_path: Path) -> None:
    from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
    from src.data.dataset import SyntheticBlendshapeDataset
    from src.training.train_vqvae import evaluate

    cfg = _make_cfg(tmp_path, num_samples=3, batch_size=1)
    cfg.data.seq_len = 9
    cfg.training.loss_weights.anchors = 0.1
    cfg.training.position_supervision = {
        "objective": "finite_anchors",
        "frozen": True,
        "grid_spacing": 2,
        "max_per_channel": 4,
        "prominence": 0.1,
        "min_separation": 1,
        "channel_weights": {name: 1.0 for name in ACTION_CHANNEL_NAMES},
    }
    ds = SyntheticBlendshapeDataset(num_samples=3, seq_len=9, return_evidence=True)
    eye = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    jaw = BLENDSHAPE_NAMES.index("jawOpen")
    ds.data = [torch.zeros(9, 52) for _ in range(3)]
    ds.anchors = [torch.zeros(9, 52, dtype=torch.bool) for _ in range(3)]
    ds.data[0][:, eye] = 1
    ds.data[1][:, eye] = 5
    ds.data[2][:, jaw] = 3
    ds.anchors[0][:3, eye] = True
    ds.anchors[1][0, eye] = True
    ds.anchors[2][0, jaw] = True

    class ZeroModel(torch.nn.Module):
        def forward(
            self, x: torch.Tensor, valid_frames: torch.Tensor
        ) -> dict[str, torch.Tensor]:
            return {
                "reconstructed": torch.zeros_like(x),
                "commitment_loss": x.new_zeros(()),
            }

    values = []
    for size in (1, 2, 3, 4):
        cfg.training.batch_size = size
        values.append(evaluate(ZeroModel(), ds, torch.device("cpu"), cfg))
    assert [v["loss_anchors"] for v in values] == pytest.approx(
        [0.25, 0.25, 0.25, 0.25]
    )
    assert [v["loss"] for v in values] == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_empty_anchor_crop_trains_and_evaluates_with_source_reference(
    tmp_path: Path,
) -> None:
    from src.blendshape import ACTION_CHANNEL_NAMES
    from src.data.dataset import blendshape_collate
    from src.data.key_state_anchors import AnchorSettings
    from src.data.missing_evidence import MissingEvidenceSettings
    from src.training.train_vqvae import evaluate, train_epoch
    from torch.utils.data import DataLoader, Subset
    from torch.utils.tensorboard import SummaryWriter

    path = tmp_path / "empty_crop_blendshape.npy"
    data = np.zeros((15, 52), dtype=np.float32)
    data[:, 1] = np.linspace(0, 0.1, 15)
    np.save(path, data)
    write_blendshape_evidence(
        path, statuses=[EvidenceStatus.RELIABLE] * 15, reasons=["ok"] * 15
    )
    ds = BlendshapeDataset(
        str(tmp_path),
        seq_len=6,
        stride=3,
        return_evidence=True,
        missing_evidence=MissingEvidenceSettings(enabled=True),
        anchor_settings=AnchorSettings(2, 2, 0.5, 1),
    )
    sample = ds[1]
    assert (
        isinstance(sample, dict)
        and "anchor_mask" in sample
        and not sample["anchor_mask"].any()
    )
    assert "anchor_reference" in sample
    cfg = _make_cfg(tmp_path, num_samples=3, batch_size=1)
    cfg.training.loss_weights.anchors = 0.1
    cfg.training.position_supervision = {
        "objective": "finite_anchors",
        "frozen": True,
        "grid_spacing": 2,
        "max_per_channel": 2,
        "prominence": 0.5,
        "min_separation": 1,
        "channel_weights": {name: 1.0 for name in ACTION_CHANNEL_NAMES},
    }

    class LinearModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.factor = torch.nn.Parameter(torch.tensor(0.5))

        def forward(
            self, x: torch.Tensor, valid_frames: torch.Tensor
        ) -> dict[str, torch.Tensor]:
            return {
                "reconstructed": x * self.factor,
                "commitment_loss": self.factor * 0,
            }

    for size in (1, 2):
        model = LinearModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        loader = DataLoader(
            Subset(ds, [1, 0]), batch_size=size, collate_fn=blendshape_collate
        )
        writer = SummaryWriter(str(tmp_path / f"tb{size}"))
        try:
            result, _ = train_epoch(
                model, loader, optimizer, scheduler, torch.device("cpu"), cfg, writer, 0
            )
            assert result["velocity"] > 0
            cfg.training.batch_size = size
            assert evaluate(model, ds, torch.device("cpu"), cfg)["loss_anchors"] >= 0
            with pytest.raises(ValueError, match="验证集锚点集为空"):
                evaluate(model, Subset(ds, [1]), torch.device("cpu"), cfg)
        finally:
            writer.close()


def test_calibrated_build_data_respects_frozen_split_and_exclusions(
    tmp_path: Path,
) -> None:
    data_root, splits_path, asset_path = _make_multispan_calibration_fixture(tmp_path)
    _make_blendshape_file(data_root / "extra" / "extra_blendshape.npy", 9)
    cfg = _make_cfg(tmp_path, synthetic=False)
    cfg.training.data_dir = str(data_root)
    cfg.training.loss_calibration = {
        "enabled": True,
        "asset_path": str(asset_path),
        "splits_file": str(splits_path),
        "spans": [1, 2, 4],
        "quantile": "0.95",
        "allow_partial_evidence": False,
    }
    train, val = build_data(cfg)
    assert isinstance(train, BlendshapeDataset)
    assert {Path(path).name for path in train.files} == {
        "clip_calibration_guard_blendshape.npy"
    }
    assert isinstance(val, BlendshapeDataset)
    assert val.files == []


def test_calibrated_build_data_excludes_pending_and_test(tmp_path: Path) -> None:
    root = tmp_path / "data"
    ids = ["admitted", "pending", "excluded", "validation", "heldout"]
    for clip_id in ids:
        path = root / clip_id / f"{clip_id}_blendshape.npy"
        _make_blendshape_file(path, 9)
        write_blendshape_evidence(
            path,
            statuses=[EvidenceStatus.RELIABLE] * 9,
            reasons=["ok"] * 9,
            metadata={"fixture": "TEST ONLY"},
        )
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": ids[:3], "val": ids[3:4], "test": ids[4:]}))
    scope = tmp_path / "scope.json"
    scope.write_text(
        json.dumps(
            {
                "schema_version": "loss-calibration-scope/v1",
                "admission_version": "TEST ONLY",
                "split": "train",
                "clips": {
                    "admitted": {"status": "admitted", "reason": "fixture"},
                    "pending": {"status": "pending", "reason": "fixture"},
                    "excluded": {"status": "excluded", "reason": "fixture"},
                },
            }
        )
    )
    asset = build_loss_scale_calibration(
        data_root=root,
        splits_path=splits,
        scope_path=scope,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,
        activity_reference_floor=0.02,
        provisional_quantile=0.95,
    )
    asset_path = tmp_path / "asset.json"
    write_loss_scale_calibration(asset_path, asset)
    cfg = _make_cfg(tmp_path, synthetic=False)
    cfg.training.data_dir = str(root)
    cfg.training.loss_calibration = {
        "enabled": True,
        "asset_path": str(asset_path),
        "splits_file": str(splits),
        "spans": [1],
        "quantile": "0.95",
        "allow_partial_evidence": True,
    }
    train, val = build_data(cfg)
    assert isinstance(train, BlendshapeDataset) and isinstance(val, BlendshapeDataset)
    assert [Path(path).name for path in train.files] == ["admitted_blendshape.npy"]
    assert [Path(path).name for path in val.files] == ["validation_blendshape.npy"]


def test_calibrated_long_gap_failure_writes_current_isolation_report(
    tmp_path: Path,
) -> None:
    """标定资产自洽但训练范围改变时，先覆盖旧报告并拒绝启动。"""
    root, splits_path, _ = _make_multispan_calibration_fixture(tmp_path)
    clip_id = "clip_calibration_guard"
    path = root / clip_id / f"{clip_id}_blendshape.npy"
    statuses = [
        EvidenceStatus.RELIABLE,
        EvidenceStatus.RELIABLE,
        EvidenceStatus.INTERPOLATED,
        EvidenceStatus.INTERPOLATED,
        EvidenceStatus.INTERPOLATED,
        *([EvidenceStatus.RELIABLE] * 4),
    ]
    write_blendshape_evidence(path, statuses=statuses, reasons=["fixture"] * 9)
    asset = build_loss_scale_calibration(
        data_root=root,
        splits_path=splits_path,
        scope_path=tmp_path / "scope.json",
        spans=[1, 2, 4],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,
        activity_reference_floor=0.02,
        provisional_quantile=0.95,
    )
    asset_path = tmp_path / "updated-calibration.json"
    write_loss_scale_calibration(asset_path, asset)
    cfg = _make_cfg(tmp_path, synthetic=False)
    cfg.training.data_dir = str(root)
    cfg.data.missing_evidence = {
        "enabled": True,
        "unknown_policy": "mask",
        "interpolated_endpoint_weight": 0.4,
        "pair_weight_floor": 0.1,
        "long_gap_frames": 2,
    }
    cfg.training.loss_calibration = {
        "enabled": True,
        "asset_path": str(asset_path),
        "splits_file": str(splits_path),
        "spans": [1, 2, 4],
        "quantile": "0.95",
        "allow_partial_evidence": False,
    }
    report_path = tmp_path / "outputs" / "missing_evidence_vqvae.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text('{"stale": true}', encoding="utf-8")

    with pytest.raises(ValueError, match="标定 admitted train"):
        run(cfg)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert "stale" not in report
    assert report["stage"] == "stage1"
    assert report["evidence_summary"]["isolated_clips"] == 1
    assert report["isolated_clips"] == [
        {
            "clip_id": clip_id,
            "reason": "continuous_missing_evidence_exceeds_threshold",
            "rule_version": report["rule_version"],
            "affected_ranges": [{"start_frame": 2, "end_frame": 5, "length": 3}],
            "threshold_frames": 2,
        }
    ]
    assert report["rule_version"]
    assert not (tmp_path / "checkpoints" / "vqvae" / "vqvae_final.pt").exists()


def test_compact_run_keeps_recent_full_checkpoints_and_resume_best(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path, num_samples=4, epochs=3, batch_size=4)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    run(cfg)
    directory = tmp_path / "checkpoints" / "vqvae"
    assert not (directory / "checkpoint_epoch_1.pt").exists()
    assert (directory / "checkpoint_epoch_2.pt").is_file()
    assert (directory / "checkpoint_epoch_3.pt").is_file()
    state = torch.load(directory / "checkpoint_epoch_3.pt", weights_only=True)
    assert "best_val_loss" in state
    assert "train_metrics" in state
    assert "run_provenance" in state
    assert (directory / "best.pt").is_file()
    assert (directory / "vqvae_final.pt").is_file()


def test_compact_failure_preserves_recovery_points_and_records_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.training.train_vqvae as training

    cfg = _make_cfg(tmp_path, num_samples=4, epochs=2, batch_size=4)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    original = training.evaluate
    count = 0

    def failing_evaluate(*args, **kwargs):
        nonlocal count
        count += 1
        metrics = original(*args, **kwargs)
        if count == 2:
            metrics["loss"] = float("nan")
        return metrics

    monkeypatch.setattr(training, "evaluate", failing_evaluate)
    with pytest.raises(FloatingPointError, match="val.loss"):
        run(cfg)
    directory = tmp_path / "checkpoints" / "vqvae"
    assert (directory / "checkpoint_epoch_1.pt").is_file()
    assert (directory / "best.pt").is_file()
    assert not (directory / "checkpoint_epoch_2.pt").exists()
    assert "FloatingPointError" in (directory / "failures.jsonl").read_text()


def test_compact_rejects_existing_directory_and_changed_resume_config(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path, num_samples=4, epochs=1, batch_size=4)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    run(cfg)
    directory = tmp_path / "checkpoints" / "vqvae"
    original = (directory / "best.pt").read_bytes()
    with pytest.raises(ValueError, match="必须为空"):
        run(cfg)
    cfg.training.resume = str(directory / "checkpoint_epoch_1.pt")
    cfg.training.epochs = 2
    cfg.training.loss_weights.l1 = 3.0
    with pytest.raises(ValueError, match="发生变化"):
        run(cfg)
    assert (directory / "best.pt").read_bytes() == original


def test_compact_resumes_after_best_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.training.train_vqvae as training

    cfg = _make_cfg(tmp_path, num_samples=4, epochs=1, batch_size=4)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    original = training._save_checkpoint

    def fail_best(path, state):
        if path.name == "best.pt":
            raise OSError("simulated best write failure")
        original(path, state)

    with monkeypatch.context() as patch:
        patch.setattr(training, "_save_checkpoint", fail_best)
        with pytest.raises(OSError, match="best write"):
            run(cfg)
    directory = tmp_path / "checkpoints" / "vqvae"
    assert (directory / "checkpoint_epoch_1.pt").is_file()
    cfg.training.resume = str(directory / "checkpoint_epoch_1.pt")
    cfg.training.epochs = 2
    run(cfg)
    assert (directory / "best.pt").is_file()
    assert (directory / "checkpoint_epoch_2.pt").is_file()


@pytest.mark.parametrize("source", ["checkpoint_epoch_1.pt", "best.pt"])
def test_compact_fork_preserves_source_and_inherits_best(
    tmp_path: Path, source: str
) -> None:
    cfg = _make_cfg(tmp_path, num_samples=4, epochs=2, batch_size=4)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    run(cfg)
    directory = tmp_path / "checkpoints" / "vqvae"
    before = {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    source_state = torch.load(directory / source, weights_only=True)
    source_best = torch.load(directory / "best.pt", weights_only=True)
    cfg.training.resume = str(directory / source)
    cfg.training.checkpoint_dir = str(tmp_path / "fork_checkpoints")
    cfg.training.output_dir = str(tmp_path / "fork_outputs")
    cfg.training.epochs = int(source_state["epoch"]) + 1
    run(cfg)
    fork_dir = tmp_path / "fork_checkpoints" / "vqvae"
    state = torch.load(
        fork_dir / f"checkpoint_epoch_{cfg.training.epochs}.pt", weights_only=True
    )
    assert state["best_val_loss"] <= source_best["best_val_loss"]
    assert state["run_provenance"]["fork"]["source_checkpoint_sha256"]
    assert {
        p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()
    } == before


def test_compact_rng_roundtrip_weights_only(tmp_path: Path) -> None:
    import random
    import numpy as np
    from src.training.compact_checkpoint import capture_rng, restore_rng

    state = {"rng_state": capture_rng()}
    path = tmp_path / "rng.pt"
    torch.save(state, path)
    expected = (random.random(), np.random.random(), torch.rand(4))
    restore_rng(torch.load(path, weights_only=True))
    actual = (random.random(), np.random.random(), torch.rand(4))
    assert actual[:2] == expected[:2]
    assert torch.equal(actual[2], expected[2])


def test_compact_corrupt_best_repaired_only_from_best_epoch(tmp_path: Path) -> None:
    from src.training.compact_checkpoint import restore_best

    provenance = {"id": "test"}
    state = {
        "run_provenance": provenance,
        "best_val_loss": 1.0,
        "val_metrics": {"loss": 1.0},
    }
    path = tmp_path / "best.pt"
    path.write_bytes(b"broken")
    assert (
        restore_best(state, provenance, tmp_path / "checkpoint_epoch_1.pt", tmp_path)
        == 1.0
    )
    assert torch.load(path, weights_only=True) == state
    path.write_bytes(b"broken")
    state["val_metrics"]["loss"] = 2.0
    with pytest.raises(ValueError, match="无法恢复"):
        restore_best(state, provenance, tmp_path / "checkpoint_epoch_1.pt", tmp_path)
    assert path.read_bytes() == b"broken"


@pytest.mark.parametrize(
    "stage,suffix",
    [("vqvae", "_blendshape_evidence.json"), ("transformer", "_audio_features.pt")],
)
def test_compact_data_fingerprint_tracks_changes(
    tmp_path: Path, stage: str, suffix: str
) -> None:
    from src.training.compact_checkpoint import _data_assets

    cfg = _make_cfg(tmp_path, num_samples=4, epochs=1, batch_size=4)
    cfg.data.synthetic.enabled = False
    root = tmp_path / "data"
    clip = root / "clip"
    clip.mkdir(parents=True)
    (clip / "clip_blendshape.npy").write_bytes(b"blend")
    cfg.training.data_dir = str(root)
    before = _data_assets(cfg, stage)
    target = clip / ("clip" + suffix)
    target.write_bytes(b"first")
    after = _data_assets(cfg, stage)
    assert before != after
    target.write_bytes(b"second")
    assert after != _data_assets(cfg, stage)
    target.unlink()
    assert before == _data_assets(cfg, stage)


def test_compact_fork_prepare_failure_can_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.training.compact_checkpoint as compact

    cfg = _make_cfg(tmp_path, num_samples=4, epochs=1, batch_size=4)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    run(cfg)
    source = tmp_path / "checkpoints" / "vqvae"
    before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    cfg.training.resume = str(source / "checkpoint_epoch_1.pt")
    cfg.training.checkpoint_dir = str(tmp_path / "fork_checkpoints")
    cfg.training.output_dir = str(tmp_path / "fork_output")
    cfg.training.epochs = 2
    original = compact.torch.save

    def fail(state, path):
        path.write_bytes(b"partial")
        raise OSError("fork failure")

    with monkeypatch.context() as patch:
        patch.setattr(compact.torch, "save", fail)
        with pytest.raises(OSError, match="fork failure"):
            run(cfg)
    target = tmp_path / "fork_checkpoints" / "vqvae"
    assert not (target / "best.pt.tmp").exists()
    assert "fork failure" in (target / "failures.jsonl").read_text()
    assert {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()} == before
    assert compact.torch.save is original
    run(cfg)
    assert (target / "checkpoint_epoch_2.pt").is_file()


def test_compact_resume_preserves_next_epoch_sample_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.training.train_vqvae as training

    original_epoch = training.train_epoch
    original_getitem = training.SyntheticBlendshapeDataset.__getitem__
    orders: list[list[int]] = []
    recording = False
    fail_second = False

    def getitem(dataset, index):
        if recording:
            orders[-1].append(index)
        return original_getitem(dataset, index)

    def epoch(*args, **kwargs):
        nonlocal recording
        if fail_second and len(orders) == 1:
            raise RuntimeError("interrupt")
        orders.append([])
        recording = True
        try:
            return original_epoch(*args, **kwargs)
        finally:
            recording = False

    monkeypatch.setattr(training.SyntheticBlendshapeDataset, "__getitem__", getitem)
    monkeypatch.setattr(training, "train_epoch", epoch)
    cfg = _make_cfg(tmp_path / "full", num_samples=8, epochs=2, batch_size=4)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    run(cfg)
    expected = orders[1]
    orders.clear()
    cfg = _make_cfg(tmp_path / "resume", num_samples=8, epochs=2, batch_size=4)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    fail_second = True
    with pytest.raises(RuntimeError, match="interrupt"):
        run(cfg)
    fail_second = False
    cfg.training.resume = str(
        tmp_path / "resume/checkpoints/vqvae/checkpoint_epoch_1.pt"
    )
    run(cfg)
    assert orders[1] == expected


def test_compact_fork_pending_marker_write_failure_can_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, num_samples=4, epochs=1, batch_size=4)
    cfg.training.compact_checkpoint = True
    cfg.training.keep_last_epochs = 2
    cfg.training.milestone_interval = 0
    run(cfg)
    source = tmp_path / "checkpoints" / "vqvae"
    before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    cfg.training.resume = str(source / "checkpoint_epoch_1.pt")
    cfg.training.checkpoint_dir = str(tmp_path / "fork_checkpoints")
    cfg.training.output_dir = str(tmp_path / "fork_output")
    cfg.training.epochs = 2
    original = Path.write_text

    def fail_marker(
        path: Path,
        data: str,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> int:
        if path.name.startswith("compact_preparing.json"):
            original(path, "{", encoding="utf-8")
            raise OSError("pending write failure")
        return original(path, data, encoding=encoding, errors=errors, newline=newline)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", fail_marker)
        with pytest.raises(OSError, match="pending write failure"):
            run(cfg)
    target = tmp_path / "fork_checkpoints" / "vqvae"
    assert not list(target.iterdir())
    assert {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()} == before
    run(cfg)
    assert (target / "checkpoint_epoch_2.pt").is_file()
