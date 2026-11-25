"""阶段 2 正式准备入口的依赖、检查人口与失败反馈。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.data.missing_evidence import evidence_path, write_blendshape_evidence
from src.training.stage2_preparation import Stage2PreparationError, prepare_stage2
from src.training.train_transformer import run
from tests.test_stage2_supervision import full_startup_config
from tests.test_train_transformer import _make_cfg


def test_independent_failures_then_repair_exposes_downstream_cache(
    tmp_path: Path,
) -> None:
    cfg = full_startup_config(tmp_path)
    summary = Path(cfg.training.data_dir) / "val" / "val_summary.json"
    summary_before = summary.read_bytes()
    summary.write_bytes(b"{}")
    gate = cfg.training.transformer.vq_gate
    frozen_manifest = gate.manifest
    gate.manifest = None
    codes = summary.with_name("val_codes.npy")
    codes_before = codes.read_bytes()
    np.save(codes, np.full(24, 99, dtype=np.int64))

    with (
        patch("src.training.train_transformer.build_optimizer") as optimizer,
        patch("src.training.stage2_preparation.require_cache_binding") as binding,
        patch("src.training.stage2_preparation.prepare_stage2_dataset") as supervision,
        pytest.raises(Stage2PreparationError) as caught,
    ):
        run(cfg)
    optimizer.assert_not_called()
    binding.assert_not_called()
    supervision.assert_not_called()
    assert caught.value.report.status == "blocked"
    steps = caught.value.report.steps
    assert steps["splits"].status == "passed"
    assert steps["context_manifest"].status == steps["vq"].status == "failed"
    assert str(summary) in steps["context_manifest"].detail
    assert steps["context"].status == "blocked"
    assert "context_manifest" in steps["context"].blocked_by
    assert (
        steps["dataset.train"].status == steps["supervision.train"].status == "blocked"
    )
    assert steps["cache_binding"].status == "blocked"
    assert set(steps["cache_binding"].blocked_by) == {"context", "vq"}
    assert not hasattr(caught.value, "datasets")

    summary.write_bytes(summary_before)
    with (
        patch("src.training.stage2_preparation.require_cache_binding") as binding,
        pytest.raises(Stage2PreparationError) as vq_only,
    ):
        prepare_stage2(cfg)
    binding.assert_not_called()
    steps = vq_only.value.report.steps
    assert steps["context"].status == steps["supervision.train"].status == "passed"
    assert steps["vq"].status == "failed"
    assert set(steps["cache_binding"].blocked_by) == {"vq"}

    gate.manifest = frozen_manifest
    with pytest.raises(Stage2PreparationError) as drift:
        prepare_stage2(cfg)
    steps = drift.value.report.steps
    assert steps["vq"].status == steps["context"].status == "passed"
    assert steps["cache_binding"].status == "failed"
    assert "val" in steps["cache_binding"].detail
    assert str(codes) in steps["cache_binding"].detail
    assert steps["cache_binding"].coverage["compared_files"] == {
        "blendshape": 3,
        "codes": 3,
    }
    assert set(steps["cache_binding"].coverage["passed_clip_ids"]) == {"train", "test"}

    codes.write_bytes(codes_before)
    prepared = prepare_stage2(cfg)
    assert prepared.report.status == "ready"
    assert prepared.report.steps["cache_binding"].status == "passed"
    assert prepared.report.steps["dataset.train"].coverage["active_clip_ids"] == [
        "train"
    ]
    assert prepared.report.steps["supervision.train"].coverage["windows"] == 3
    assert tuple(map(len, prepared.datasets)) == (3, 1, 1)


def test_cache_binding_includes_clips_without_windows(tmp_path: Path) -> None:
    cfg = full_startup_config(tmp_path)
    cfg.training.transformer.action_supervision.enabled = False
    cfg.data.missing_evidence.long_gap_frames = 4
    root = Path(cfg.training.data_dir)
    gt = root / "val" / "val_blendshape.npy"
    count = len(np.load(gt))
    write_blendshape_evidence(
        gt, statuses=["unknown"] * count, reasons=["TEST ONLY"] * count
    )
    result = prepare_stage2(cfg)
    _, val, _ = result.datasets
    assert len(val) == 0
    assert result.report.steps["dataset.val"].coverage["isolated_clip_ids"] == ["val"]
    assert result.report.steps["dataset.val"].coverage["active_clip_ids"] == []
    assert set(result.report.steps["cache_binding"].coverage["passed_clip_ids"]) == {
        "train",
        "val",
        "test",
    }
    assert result.report.steps["cache_binding"].status == "passed"
    codes = gt.with_name("val_codes.npy")
    np.save(codes, np.full(count // 3, 99, dtype=np.int64))
    with pytest.raises(Stage2PreparationError) as caught:
        prepare_stage2(cfg)
    step = caught.value.report.steps["cache_binding"]
    assert step.status == "failed"
    assert "val" in step.detail and "codes" in step.detail


def test_skipping_test_dataset_keeps_its_context_gate(tmp_path: Path) -> None:
    cfg = full_startup_config(tmp_path)
    cfg.training.transformer.build_test_dataset = False
    root = Path(cfg.training.data_dir) / "test"
    np.save(root / "test_codes.npy", np.full(30, 99, dtype=np.int64))
    result = prepare_stage2(cfg)
    assert tuple(map(len, result.datasets)) == (3, 1, 0)
    assert result.report.steps["dataset.test"].status == "skipped"
    assert set(result.report.steps["cache_binding"].coverage["requested_clip_ids"]) == {
        "train",
        "val",
    }
    assert result.report.steps["cache_binding"].status == "passed"
    summary = root / "test_summary.json"
    summary.write_bytes(b"{}")
    with pytest.raises(Stage2PreparationError) as caught:
        prepare_stage2(cfg)
    assert str(summary) in caught.value.report.steps["context_manifest"].detail


def test_invalid_split_evidence_leaves_independent_checks_observable(
    tmp_path: Path,
) -> None:
    cfg = full_startup_config(tmp_path)
    root = Path(cfg.training.data_dir)
    sidecar = evidence_path(root / "val" / "val_blendshape.npy")
    sidecar.write_text("[]")
    codes = root / "test" / "test_codes.npy"
    np.save(codes, np.full(30, 99, dtype=np.int64))
    with pytest.raises(Stage2PreparationError) as caught:
        prepare_stage2(cfg)
    steps = caught.value.report.steps
    assert steps["dataset.val"].status == "failed"
    assert str(sidecar) in steps["dataset.val"].detail
    assert steps["supervision.val"].status == "blocked"
    assert steps["supervision.val"].blocked_by == ("dataset.val",)
    assert str(sidecar) in steps["supervision.val"].detail
    assert (
        steps["supervision.train"].status
        == steps["supervision.test"].status
        == "passed"
    )
    assert steps["cache_binding"].status == "failed"
    assert str(codes) in steps["cache_binding"].detail


def test_synthetic_data_reports_only_applicable_gates(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    prepared = prepare_stage2(cfg)
    assert prepared.report.status == "ready"
    assert not prepared.requires_resume_vq_binding
    assert tuple(map(len, prepared.datasets)) == (6, 1, 1)
    for gate in ("context_manifest", "context", "vq", "cache_binding"):
        assert prepared.report.steps[gate].status == "skipped"
    cfg.training.transformer.action_supervision = {"enabled": True}
    with pytest.raises(Stage2PreparationError) as caught:
        prepare_stage2(cfg)
    steps = caught.value.report.steps
    assert steps["dataset.synthetic"].status == "failed"
    assert "无源合成 Dataset" in steps["dataset.synthetic"].detail
    assert steps["windows"].status == "blocked"


def test_empty_train_windows_and_invalid_validation_evidence_are_both_reported(
    tmp_path: Path,
) -> None:
    cfg = full_startup_config(tmp_path)
    cfg.training.transformer.action_supervision.enabled = False
    # train 唯一片段的第 100..102 帧均为 unknown，超过阈值后整段隔离。
    cfg.data.missing_evidence.long_gap_frames = 2
    root = Path(cfg.training.data_dir)
    sidecar = evidence_path(root / "val" / "val_blendshape.npy")
    sidecar.write_text("[]")

    with pytest.raises(Stage2PreparationError) as caught:
        prepare_stage2(cfg)
    steps = caught.value.report.steps
    assert caught.value.report.status == "blocked"
    assert steps["dataset.train"].status == "passed"
    assert steps["dataset.train"].coverage["isolated_clip_ids"] == ["train"]
    assert steps["dataset.train"].coverage["windows"] == 0
    assert steps["train_windows"].status == "failed"
    assert "训练集为空" in steps["train_windows"].detail
    assert steps["dataset.val"].status == "failed"
    assert str(sidecar) in steps["dataset.val"].detail
    assert steps["cache_binding"].status == steps["dataset.test"].status == "passed"


def test_malformed_action_supervision_and_missing_vq_preserve_both_failures(
    tmp_path: Path,
) -> None:
    cfg = full_startup_config(tmp_path)
    cfg.training.transformer.action_supervision = False
    cfg.training.transformer.vq_gate.manifest = None

    with pytest.raises(Stage2PreparationError) as caught:
        prepare_stage2(cfg)
    steps = caught.value.report.steps
    assert caught.value.report.status == "blocked"
    assert steps["action_mode"].status == steps["vq"].status == "failed"
    assert "action_supervision" in steps["action_mode"].detail
    assert "VQ" in steps["vq"].detail
    assert steps["context"].status == "passed"
    assert steps["cache_binding"].status == "blocked"
    assert set(steps["cache_binding"].blocked_by) == {"vq"}
    assert steps["supervision_assets"].status == "blocked"
    assert "action_mode" in steps["supervision_assets"].detail
    assert "action_mode" in steps["supervision_settings"].blocked_by
    for split in ("train", "val", "test"):
        assert steps[f"dataset.{split}"].status == "passed"
        assert steps[f"supervision.{split}"].status == "blocked"


def test_calibration_and_blink_asset_failures_are_reported_together(
    tmp_path: Path,
) -> None:
    cfg = full_startup_config(tmp_path)
    missing = tmp_path / "absent-scales.json"
    cfg.training.loss_calibration.asset_path = str(missing)
    cfg.training.transformer.action_supervision.blink.frozen_sha256 = "0" * 64

    with pytest.raises(Stage2PreparationError) as caught:
        prepare_stage2(cfg)
    steps = caught.value.report.steps
    assert steps["supervision_calibration"].status == "failed"
    assert str(missing) in steps["supervision_calibration"].detail
    assert steps["supervision_blink"].status == "failed"
    assert "frozen" in steps["supervision_blink"].detail
    assert steps["supervision_activity"].status == "blocked"
    assert "supervision_calibration" in steps["supervision_activity"].blocked_by
    assert steps["supervision_assets"].status == "blocked"
    assert steps["supervision.train"].status == "blocked"
    assert steps["cache_binding"].status == steps["dataset.train"].status == "passed"


def test_context_fingerprint_coverage_distinguishes_scan_from_early_failure(
    tmp_path: Path,
) -> None:
    cfg = full_startup_config(tmp_path)
    gate = cfg.training.transformer.context_gate
    manifest = Path(gate.manifest)
    fingerprints = json.loads(manifest.read_text())["input_fingerprints"]
    changed = Path(cfg.training.data_dir) / "test" / "test_summary.json"
    assert str(changed) in fingerprints
    changed.write_bytes(b"{}")

    with pytest.raises(Stage2PreparationError) as drift:
        prepare_stage2(cfg)
    step = drift.value.report.steps["context_manifest"]
    assert step.status == "failed"
    assert str(changed) in step.detail
    assert step.coverage["requested_input_count"] == len(fingerprints)
    assert set(step.coverage["checked_inputs"]) == set(fingerprints)
    assert set(step.coverage["verified_inputs"]) == set(fingerprints) - {str(changed)}

    gate.manifest = None
    with pytest.raises(Stage2PreparationError) as missing_manifest:
        prepare_stage2(cfg)
    unscanned = missing_manifest.value.report.steps["context_manifest"]
    assert unscanned.status == "failed"
    assert not unscanned.coverage.get("checked_inputs")
    assert not unscanned.coverage.get("verified_inputs")


def test_unknown_data_mode_blocks_both_branches_and_shared_training_steps(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.data.synthetic.enabled = "unknown"
    with (
        patch("src.training.stage2_preparation.require_vq_admission") as vq,
        patch("src.training.stage2_preparation.MultimodalDataset") as real_dataset,
        patch(
            "src.training.stage2_preparation.SyntheticMultimodalDataset"
        ) as synthetic,
        patch("src.training.train_transformer.build_optimizer") as optimizer,
        pytest.raises(Stage2PreparationError) as caught,
    ):
        run(cfg)
    vq.assert_not_called()
    real_dataset.assert_not_called()
    synthetic.assert_not_called()
    optimizer.assert_not_called()
    steps = caught.value.report.steps
    assert caught.value.report.status == "blocked"
    assert steps["data_mode"].status == "failed"
    assert "data.synthetic.enabled" in steps["data_mode"].detail
    assert steps["action_mode"].status == "passed"
    for name in (
        "train_windows",
        "windows",
        "evidence",
        "context",
        "vq",
        "cache_binding",
        "dataset.train",
        "dataset.synthetic",
    ):
        assert steps[name].status == "blocked"
        assert steps[name].blocked_by == ("data_mode",)
        assert "data.synthetic.enabled" in steps[name].detail
