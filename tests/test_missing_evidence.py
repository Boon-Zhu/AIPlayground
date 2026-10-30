"""缺失证据从 Dataset 到训练 loss 与验收入口的高层契约测试。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.data.dataset import (
    BlendshapeDataset,
    MultimodalDataset,
    blendshape_collate,
    multimodal_collate,
)
from src.data.missing_evidence import (
    EVIDENCE_SCHEMA_VERSION,
    EvidenceStatus,
    MissingEvidenceSettings,
    write_blendshape_evidence,
)
from src.models.vq_vae import VQVAE
from src.training.losses import velocity_consistency_loss, vqvae_loss


def test_vqvae_loss_uses_direct_and_change_evidence_masks() -> None:
    """手算 fixture：插值端点有限参与变化，边缘补帧不参与任何真实动作项。"""
    target = torch.zeros(1, 4, 2)
    reconstructed = torch.tensor(
        [
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [0.0, 0.0],
                [1.0, 1.0],
            ]
        ]
    )
    direct_frame_mask = torch.tensor([[True, False, True, False]])
    change_endpoint_weights = torch.tensor([[1.0, 0.4, 1.0, 0.0]])

    losses = vqvae_loss(
        {
            "reconstructed": reconstructed,
            "commitment_loss": torch.tensor(0.0),
        },
        target,
        OmegaConf.create({"l1": 1.0, "velocity": 1.0, "commitment": 0.25}),
        valid_frames=torch.tensor([4]),
        direct_frame_mask=direct_frame_mask,
        change_endpoint_weights=change_endpoint_weights,
    )

    # 手算：直接项只含帧 0/2，两者误差均为 0。
    assert losses["l1"].item() == pytest.approx(0.0)
    # 手算变化项：pair 权重 = [0.4, 0.4, 0]，加权 L1 均值 = 1。
    assert losses["velocity"].item() == pytest.approx(1.0)
    assert losses["commitment"].item() == pytest.approx(0.0)


def _make_evidence_clip(
    root: Path, clip_id: str, statuses: Sequence[str | EvidenceStatus]
) -> Path:
    """构造五件套 + 逐帧证据的合成片段。"""
    clip_dir = root / clip_id
    clip_dir.mkdir(parents=True)
    frames = len(statuses)
    np.save(
        clip_dir / f"{clip_id}_blendshape.npy",
        np.zeros((frames, 52), dtype=np.float32),
    )
    torch.save(
        torch.zeros(150, 1280),
        clip_dir / f"{clip_id}_audio_features.pt",
    )
    n_codes = frames // 3
    np.save(clip_dir / f"{clip_id}_codes.npy", np.zeros(n_codes, dtype=np.int64))
    (clip_dir / f"{clip_id}_alignment.json").write_text(
        '[{"text":"你","start":0.0,"end":0.1,"score":1.0}]',
        encoding="utf-8",
    )
    (clip_dir / f"{clip_id}_summary.json").write_text(
        '{"emotion":"平静","traits":["沉稳"],"context":"测试"}',
        encoding="utf-8",
    )
    write_blendshape_evidence(
        clip_dir / f"{clip_id}_blendshape.npy",
        statuses=statuses,
        reasons=[
            "ok" if value == EvidenceStatus.RELIABLE else value for value in statuses
        ],
        metadata={"fixture": "test_only_missing_evidence"},
    )
    return clip_dir


def test_multimodal_dataset_carries_evidence_into_loss_batch(tmp_path: Path) -> None:
    """窗口 padding、插值端点和可靠帧在 Dataset/collate 中保持不同语义。"""
    statuses = [
        EvidenceStatus.RELIABLE,
        EvidenceStatus.INTERPOLATED,
        EvidenceStatus.RELIABLE,
        EvidenceStatus.EDGE_COPY,
        EvidenceStatus.UNKNOWN,
    ]
    _make_evidence_clip(tmp_path, "clip_001", statuses)
    settings = MissingEvidenceSettings(
        enabled=True,
        interpolated_endpoint_weight=0.4,  # TEST ONLY，不是生产标定值
        pair_weight_floor=0.1,  # TEST ONLY，不是生产标定值
        long_gap_frames=3,  # TEST ONLY，不是生产冻结判据
        unknown_policy="mask",
    )
    dataset = MultimodalDataset(
        str(tmp_path),
        ["clip_001"],
        seq_len=6,
        stride=3,
        missing_evidence=settings,
    )

    sample = dataset[0]
    batch = multimodal_collate([sample])

    assert EVIDENCE_SCHEMA_VERSION == batch["evidence_schema_version"]
    assert batch["evidence_status"][0].tolist() == [0, 1, 0, 2, 3, 3]
    assert batch["direct_frame_mask"][0].tolist() == [
        True,
        False,
        True,
        False,
        False,
        False,
    ]
    torch.testing.assert_close(
        batch["change_endpoint_weights"],
        torch.tensor([[1.0, 0.4, 1.0, 0.0, 0.0, 0.0]]),
    )


def test_stage1_dataset_carries_same_evidence_contract(tmp_path: Path) -> None:
    """阶段 1 Dataset 使用同一逐帧证据契约，不另造 neutral 或通道规则。"""
    clip_dir = _make_evidence_clip(
        tmp_path,
        "clip_stage1",
        [
            EvidenceStatus.RELIABLE,
            EvidenceStatus.INTERPOLATED,
            EvidenceStatus.RELIABLE,
        ],
    )
    settings = MissingEvidenceSettings(
        enabled=True,
        interpolated_endpoint_weight=0.4,  # TEST ONLY，不是生产标定值
        pair_weight_floor=0.1,  # TEST ONLY，不是生产标定值
        unknown_policy="mask",
    )
    dataset = BlendshapeDataset(
        str(clip_dir),
        seq_len=6,
        stride=3,
        files=[str(clip_dir / "clip_stage1_blendshape.npy")],
        return_evidence=True,
        missing_evidence=settings,
    )

    batch = blendshape_collate([dataset[0]])
    assert batch["direct_frame_mask"][0].tolist() == [
        True,
        False,
        True,
        False,
        False,
        False,
    ]
    torch.testing.assert_close(
        batch["change_endpoint_weights"],
        torch.tensor([[1.0, 0.4, 1.0, 0.0, 0.0, 0.0]]),
    )


def test_long_gap_isolates_entire_clip_with_audit_range(tmp_path: Path) -> None:
    """长缺失以源片段为单位隔离，记录规则版本、阈值与受影响范围。"""
    _make_evidence_clip(
        tmp_path,
        "clip_gap",
        [
            EvidenceStatus.RELIABLE,
            EvidenceStatus.UNKNOWN,
            EvidenceStatus.UNKNOWN,
            EvidenceStatus.UNKNOWN,
            EvidenceStatus.RELIABLE,
            EvidenceStatus.RELIABLE,
        ],
    )
    settings = MissingEvidenceSettings(
        enabled=True,
        interpolated_endpoint_weight=0.4,  # TEST ONLY
        pair_weight_floor=0.1,  # TEST ONLY
        long_gap_frames=2,  # TEST ONLY，不是生产冻结判据
        unknown_policy="mask",
    )
    dataset = MultimodalDataset(
        str(tmp_path),
        ["clip_gap"],
        seq_len=6,
        stride=3,
        missing_evidence=settings,
    )

    assert len(dataset) == 0
    assert len(dataset.isolated_clips) == 1
    record = dataset.isolated_clips[0].to_dict()
    assert record["clip_id"] == "clip_gap"
    assert record["threshold_frames"] == 2
    assert record["affected_ranges"] == [
        {"start_frame": 1, "end_frame": 4, "length": 3}
    ]


def test_stage2_velocity_excludes_unknown_and_edge_pairs() -> None:
    """阶段 2 动作辅助项只消费证据端点；CE 使用独立的 valid_codes 掩码。"""
    torch.manual_seed(4)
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
    ).eval()
    logits = torch.randn(1, 2, 512)
    target = torch.rand(1, 6, 52)
    valid_frames = torch.tensor([6])
    endpoint_weights = torch.tensor([[1.0, 0.4, 1.0, 0.0, 0.0, 0.0]])

    loss = velocity_consistency_loss(
        logits,
        target,
        valid_frames,
        vqvae,
        change_endpoint_weights=endpoint_weights,
    )["velocity_consistency"]
    all_excluded = velocity_consistency_loss(
        logits,
        target,
        valid_frames,
        vqvae,
        change_endpoint_weights=torch.zeros(1, 6),
    )["velocity_consistency"]

    assert torch.isfinite(loss)
    assert all_excluded.item() == 0.0


def test_all_unknown_evidence_is_stable_and_contributes_no_action_loss(
    tmp_path: Path,
) -> None:
    """全缺失样本返回有限零动作项，并保留 commitment 的内部职责。"""
    _make_evidence_clip(
        tmp_path,
        "clip_unknown",
        [EvidenceStatus.UNKNOWN] * 6,
    )
    settings = MissingEvidenceSettings(
        enabled=True,
        interpolated_endpoint_weight=0.4,  # TEST ONLY
        pair_weight_floor=0.1,  # TEST ONLY
        unknown_policy="mask",
    )
    dataset = MultimodalDataset(
        str(tmp_path),
        ["clip_unknown"],
        seq_len=6,
        stride=3,
        missing_evidence=settings,
    )
    batch = multimodal_collate([dataset[0]])
    target = batch["blendshape"]
    losses = vqvae_loss(
        {
            "reconstructed": torch.ones_like(target),
            "commitment_loss": torch.tensor(0.25),
        },
        target,
        OmegaConf.create({"l1": 1.0, "velocity": 10.0, "commitment": 0.25}),
        valid_frames=batch["valid_frames"],
        direct_frame_mask=batch["direct_frame_mask"],
        change_endpoint_weights=batch["change_endpoint_weights"],
    )

    assert losses["l1"].item() == 0.0
    assert losses["velocity"].item() == 0.0
    assert losses["commitment"].item() == pytest.approx(0.0625)
    assert torch.isfinite(losses["total"])
