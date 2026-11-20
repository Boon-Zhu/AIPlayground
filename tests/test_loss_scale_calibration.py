"""训练尺度标定资产的高层构建、校验与训练消费契约测试。"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.blendshape import BLENDSHAPE_NAMES
from src.data.dataset import BlendshapeDataset, blendshape_collate
from src.data.missing_evidence import (
    EvidenceStatus,
    MissingEvidenceSettings,
    write_blendshape_evidence,
)
from src.training.loss_scale_calibration import (
    CALIBRATION_SCHEMA_VERSION,
    build_loss_scale_calibration,
    load_configured_loss_scale_calibration,
    load_loss_scale_calibration,
    write_loss_scale_calibration,
)
from src.training.losses import vqvae_loss


def _write_clip(
    data_root: Path,
    clip_id: str,
    *,
    channel_one: list[float],
    statuses: list[EvidenceStatus],
) -> None:
    """写入测试专用 Blendshape 与证据 sidecar。"""
    clip_dir = data_root / clip_id
    clip_dir.mkdir(parents=True)
    data = np.zeros((len(channel_one), len(BLENDSHAPE_NAMES)), dtype=np.float32)
    data[:, 1] = np.asarray(channel_one, dtype=np.float32)
    blendshape_path = clip_dir / f"{clip_id}_blendshape.npy"
    np.save(blendshape_path, data)
    write_blendshape_evidence(
        blendshape_path,
        statuses=statuses,
        reasons=[
            "ok" if status == EvidenceStatus.RELIABLE else status.value
            for status in statuses
        ],
        metadata={"fixture": "TEST ONLY synthetic calibration"},
    )


def _write_scope(
    path: Path,
    *,
    admitted: list[str],
    pending: list[str],
    excluded: list[str] | None = None,
) -> None:
    """写测试专用准入来源；split 与版本均为显式字段。"""
    path.write_text(
        json.dumps(
            {
                "schema_version": "loss-calibration-scope/v1",
                "admission_version": "TEST ONLY admission-v1",
                "split": "train",
                "clips": {
                    clip_id: {"status": "admitted", "reason": "fixture"}
                    for clip_id in admitted
                }
                | {
                    clip_id: {"status": "pending", "reason": "fixture pending"}
                    for clip_id in pending
                }
                | {
                    clip_id: {"status": "excluded", "reason": "fixture excluded"}
                    for clip_id in (excluded or [])
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _rewrite_asset_with_fresh_fingerprint(
    path: Path,
    payload: dict[str, object],
) -> None:
    """按资产 canonical 规则重签 JSON，模拟绕过内容指纹的未知 schema/rule。"""
    unsigned = dict(payload)
    unsigned.pop("asset_fingerprint", None)
    encoded = json.dumps(
        unsigned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    unsigned["asset_fingerprint"] = hashlib.sha256(encoded).hexdigest()
    path.write_text(json.dumps(unsigned, ensure_ascii=False), encoding="utf-8")


def test_builds_partial_train_only_asset_with_equal_weighted_intra_clip_pairs(
    tmp_path: Path,
) -> None:
    """手算 fixture：pending 不读取，插值端点有效，静止 pair 与动作 pair 等权。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_admitted",
        channel_one=[0.0, 0.1, 0.2, 0.3],
        statuses=[
            EvidenceStatus.RELIABLE,
            EvidenceStatus.INTERPOLATED,
            EvidenceStatus.RELIABLE,
            EvidenceStatus.UNKNOWN,
        ],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps(
            {
                "train": ["clip_admitted", "clip_pending"],
                "val": ["missing_val"],
                "test": ["missing_test"],
            }
        ),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(
        scope_path,
        admitted=["clip_admitted"],
        pending=["clip_pending"],
    )
    output_path = tmp_path / "calibration.json"

    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1, 2],  # TEST ONLY，不是生产跨度配置
        quantiles=[0.9, 0.95, 0.99],  # TEST ONLY，不是生产冻结值
        endpoint_scale_floor=0.01,  # TEST ONLY，不是生产下限
        activity_reference_floor=0.02,  # TEST ONLY，不是生产下限
        provisional_quantile=0.95,  # TEST ONLY，仅验证暂定标记
    )
    write_loss_scale_calibration(output_path, asset)
    loaded = load_loss_scale_calibration(output_path)

    assert loaded.payload["schema_version"] == CALIBRATION_SCHEMA_VERSION
    assert loaded.payload["scope"]["split"] == "train"
    assert loaded.payload["scope"]["admission_version"] == "TEST ONLY admission-v1"
    assert loaded.payload["scope"]["non_admitted_clips"] == [
        {
            "clip_id": "clip_pending",
            "status": "pending",
            "reason": "fixture pending",
        }
    ]
    assert loaded.payload["coverage"] == {
        "scope_status": "partial_evidence",
        "raw_train_clip_count": 2,
        "admitted_clip_count": 1,
        "calibrated_clip_count": 1,
        "pending_clip_count": 1,
        "excluded_clip_count": 0,
        "admitted_coverage_ratio": 1.0,
        "is_complete": False,
        "pending_clip_ids": ["clip_pending"],
        "excluded_clip_ids": [],
    }
    assert loaded.payload["quantiles"] == {
        "candidates": [0.9, 0.95, 0.99],
        "provisional_selected": 0.95,
        "provisional_status": "P95_tentative_not_experimentally_optimal",
        "comparison_candidates": [0.9, 0.99],
    }
    channel = "browDownLeft"
    assert loaded.payload["channels"] == [
        name for name in BLENDSHAPE_NAMES if name != "_neutral"
    ]
    span_one = loaded.payload["statistics"]["endpoint_change"][channel]["1"]
    assert span_one["valid_pair_count"] == 2
    assert span_one["invalid_pair_count"] == 1
    assert span_one["excluded_reason_counts"] == {"unknown_endpoint": 1}
    assert span_one["quantiles"] == {
        "0.9": pytest.approx(0.1),
        "0.95": pytest.approx(0.1),
        "0.99": pytest.approx(0.1),
    }
    span_two = loaded.payload["statistics"]["endpoint_change"][channel]["2"]
    assert span_two["valid_pair_count"] == 1
    assert span_two["invalid_pair_count"] == 1
    assert span_two["quantiles"] == {
        "0.9": pytest.approx(0.2),
        "0.95": pytest.approx(0.2),
        "0.99": pytest.approx(0.2),
    }

    activity_span_one = loaded.payload["statistics"]["activity_reference"][channel]["1"]
    assert activity_span_one["valid_pair_count"] == 2
    assert activity_span_one["quantiles"] == {
        "0.9": pytest.approx(0.1),
        "0.95": pytest.approx(0.1),
        "0.99": pytest.approx(0.1),
    }
    assert loaded.payload["floors"] == {
        "endpoint_change_scale": {
            "value": 0.01,
            "status": "explicit_value_not_frozen",
        },
        "activity_reference": {
            "value": 0.02,
            "status": "explicit_value_not_frozen",
        },
    }


def test_multispan_change_uses_raw_increments_with_explicit_span_weights(
    tmp_path: Path,
) -> None:
    """手算 fixture：跨度先各自归约，且保留方向增量而不是除以跨度形成速率。"""
    data_root = tmp_path / "data"
    target_channel = [0.0, 0.1, 0.2, 0.4, 0.8]
    _write_clip(
        data_root,
        "clip_multispan",
        channel_one=target_channel,
        statuses=[EvidenceStatus.RELIABLE] * 5,
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_multispan"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_multispan"], pending=[])
    asset_path = tmp_path / "multispan.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1, 2, 4],  # TEST ONLY，不是生产跨度配置
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=1.0,  # TEST ONLY：固定单位尺度以隔离归约语义
        activity_reference_floor=1.0,  # TEST ONLY，不是生产下限
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    loaded = load_loss_scale_calibration(asset_path)

    target = torch.zeros(1, 5, 52)
    reconstruction = torch.zeros(1, 5, 52, requires_grad=True)
    target[0, :, 1] = torch.tensor(target_channel)
    with torch.no_grad():
        reconstruction[0, :, 1] = torch.tensor([0.0, 0.2, 0.4, 0.8, 1.0])

    losses = vqvae_loss(
        {
            "reconstructed": reconstruction,
            "commitment_loss": torch.tensor(0.0),
        },
        target,
        OmegaConf.create(
            {
                "l1": 0.0,
                "velocity": 10.0,
                "multi_span_change": 1.0,
                "commitment": 0.0,
            }
        ),
        valid_frames=torch.tensor([5]),
        direct_frame_mask=torch.ones(1, 5, dtype=torch.bool),
        change_endpoint_weights=torch.ones(1, 5),
        scale_calibration=loaded,
        change_objective="multi_span_directional_change",
        change_spans=(1, 2, 4),
        change_span_weights={1: 0.2, 2: 0.3, 4: 0.5},
    )

    # 单通道未除以 k 的均值为：span1=0.15、span2=1/6、span4=0.2；
    # 显式跨度组合后为 0.18，再对 51 个动作通道取平均。
    assert losses["velocity"].item() == pytest.approx(0.0)
    assert losses["multi_span_change"].item() == pytest.approx(0.18 / 51)
    assert losses["change_span_1"].item() == pytest.approx((0.2 * 0.15) / 51)
    assert losses["change_span_2"].item() == pytest.approx((0.3 * (1.0 / 6.0)) / 51)
    assert losses["change_span_4"].item() == pytest.approx((0.5 * 0.2) / 51)
    losses["multi_span_change"].backward()
    assert reconstruction.grad is not None
    assert torch.isfinite(reconstruction.grad).all()
    assert reconstruction.grad.abs().sum() > 0


def test_multispan_change_keeps_short_span_when_a_long_span_exceeds_window(
    tmp_path: Path,
) -> None:
    """不可用长跨度留空，不把仍有效的短跨度一起丢弃。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_reference",
        channel_one=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        statuses=[EvidenceStatus.RELIABLE] * 6,
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_reference"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_reference"], pending=[])
    asset_path = tmp_path / "short-span.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1, 2, 4],  # TEST ONLY
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=1.0,  # TEST ONLY
        activity_reference_floor=1.0,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)

    target = torch.zeros(1, 3, 52)
    reconstruction = torch.zeros(1, 3, 52)
    target[0, :, 1] = torch.tensor([0.0, 0.1, 0.2])
    reconstruction[0, :, 1] = torch.tensor([0.0, 0.2, 0.4])

    losses = vqvae_loss(
        {
            "reconstructed": reconstruction,
            "commitment_loss": torch.tensor(0.0),
        },
        target,
        OmegaConf.create(
            {
                "l1": 0.0,
                "velocity": 10.0,
                "multi_span_change": 1.0,
                "commitment": 0.0,
            }
        ),
        valid_frames=torch.tensor([3]),
        change_endpoint_weights=torch.ones(1, 3),
        scale_calibration=load_loss_scale_calibration(asset_path),
        change_objective="multi_span_directional_change",
        change_spans=(1, 2, 4),
        change_span_weights={1: 0.25, 2: 0.25, 4: 0.5},
    )

    # span=1/2 的原始增量误差均值为 0.1/0.2；span=4 无 pair，按空集合跳过。
    assert losses["velocity"].item() == pytest.approx(0.0)
    assert losses["multi_span_change"].item() == pytest.approx(0.075 / 51)
    assert losses["change_span_1"].item() == pytest.approx((0.25 * 0.1) / 51)
    assert losses["change_span_2"].item() == pytest.approx((0.25 * 0.2) / 51)
    assert "change_span_4" not in losses


def test_multispan_change_rejects_non_doubling_spans() -> None:
    """多跨度组合必须从首项开始按 d, 2d, 4d... 逐项加倍。"""
    target = torch.zeros(1, 3, 52)
    with pytest.raises(ValueError, match="逐项加倍"):
        vqvae_loss(
            {
                "reconstructed": torch.zeros_like(target),
                "commitment_loss": torch.tensor(0.0),
            },
            target,
            OmegaConf.create(
                {
                    "l1": 0.0,
                    "velocity": 0.0,
                    "multi_span_change": 1.0,
                    "commitment": 0.0,
                }
            ),
            change_objective="multi_span_directional_change",
            change_spans=(1, 3),
            change_span_weights={1: 0.5, 3: 0.5},
        )


def test_multispan_change_rejects_fractional_spans_without_truncation() -> None:
    """浮点跨度不得被 int() 截断成合法整数。"""
    target = torch.zeros(1, 3, 52)
    with pytest.raises(ValueError, match="正整数"):
        vqvae_loss(
            {
                "reconstructed": torch.zeros_like(target),
                "commitment_loss": torch.tensor(0.0),
            },
            target,
            OmegaConf.create(
                {
                    "l1": 0.0,
                    "velocity": 0.0,
                    "multi_span_change": 1.0,
                    "commitment": 0.0,
                }
            ),
            change_objective="multi_span_directional_change",
            change_spans=cast("tuple[int, ...]", (1, 1.9)),
            change_span_weights={1: 1.0},
        )


def test_multispan_change_rejects_fractional_span_weight_key() -> None:
    """直接 loss 映射中的浮点键不得借 Python 相等性冒充整数键。"""
    target = torch.zeros(1, 3, 52)
    with pytest.raises(ValueError, match="整数键"):
        vqvae_loss(
            {
                "reconstructed": torch.zeros_like(target),
                "commitment_loss": torch.tensor(0.0),
            },
            target,
            OmegaConf.create(
                {
                    "l1": 0.0,
                    "velocity": 0.0,
                    "multi_span_change": 1.0,
                    "commitment": 0.0,
                }
            ),
            change_objective="multi_span_directional_change",
            change_spans=(1,),
            change_span_weights=cast("dict[int, float]", {1.0: 1.0}),
        )


def test_multispan_change_supports_explicit_huber_comparison(
    tmp_path: Path,
) -> None:
    """Huber 仅作为显式对照；固定尺度归一化后按指定 delta 手算。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_huber",
        channel_one=[0.0, 0.0, 0.0],
        statuses=[EvidenceStatus.RELIABLE] * 3,
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_huber"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_huber"], pending=[])
    asset_path = tmp_path / "huber.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1, 2],  # TEST ONLY
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.5,  # TEST ONLY：验证 Huber 在归一化后计算
        activity_reference_floor=1.0,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    loaded = load_loss_scale_calibration(asset_path)
    target = torch.zeros(1, 3, 52)
    reconstruction = torch.zeros(1, 3, 52)
    reconstruction[0, :, 1] = torch.tensor([0.0, 2.0, 4.0])

    losses = vqvae_loss(
        {
            "reconstructed": reconstruction,
            "commitment_loss": torch.tensor(0.0),
        },
        target,
        OmegaConf.create(
            {
                "l1": 0.0,
                "velocity": 0.0,
                "multi_span_change": 1.0,
                "commitment": 0.0,
            }
        ),
        valid_frames=torch.tensor([3]),
        change_endpoint_weights=torch.ones(1, 3),
        scale_calibration=loaded,
        change_objective="multi_span_directional_change",
        change_spans=(1, 2),
        change_span_weights={1: 0.25, 2: 0.75},
        change_penalty="huber",
        change_huber_delta=1.0,  # TEST ONLY
    )

    # 原始误差 2/4 先用固定尺度 0.5 归一化为 4/8，再应用 Huber(delta=1)：
    # span1 均值 3.5，span2 为 7.5；加权后 6.5，再对 51 通道平均。
    assert losses["multi_span_change"].item() == pytest.approx(6.5 / 51)


def test_multispan_change_excludes_padding_edge_neutral_and_keeps_finite_gradient(
    tmp_path: Path,
) -> None:
    """无效跨度端点与 `_neutral` 不贡献 loss/梯度，动作预测梯度保持有限。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_mask",
        channel_one=[0.0, 0.0, 0.0, 0.0, 0.0],
        statuses=[
            EvidenceStatus.RELIABLE,
            EvidenceStatus.RELIABLE,
            EvidenceStatus.RELIABLE,
            EvidenceStatus.EDGE_COPY,
            EvidenceStatus.UNKNOWN,
        ],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_mask"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_mask"], pending=[])
    asset_path = tmp_path / "mask.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1, 2],  # TEST ONLY
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=1.0,  # TEST ONLY
        activity_reference_floor=1.0,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    loaded = load_loss_scale_calibration(asset_path)

    target = torch.zeros(1, 5, 52)
    prediction = torch.zeros(1, 5, 52, requires_grad=True)
    with torch.no_grad():
        prediction[:, 3:, 1] = 10.0  # 边缘复制与 padding 区
        prediction[:, :, 0] = 20.0  # `_neutral`

    losses = vqvae_loss(
        {
            "reconstructed": prediction,
            "commitment_loss": torch.tensor(0.0),
        },
        target,
        OmegaConf.create(
            {
                "l1": 0.0,
                "velocity": 99.0,
                "multi_span_change": 1.0,
                "commitment": 0.0,
            }
        ),
        valid_frames=torch.tensor([3]),
        direct_frame_mask=torch.tensor([[True, True, True, False, False]]),
        change_endpoint_weights=torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]]),
        scale_calibration=loaded,
        change_objective="multi_span_directional_change",
        change_spans=(1, 2),
        change_span_weights={1: 0.5, 2: 0.5},
    )

    assert losses["multi_span_change"].item() == pytest.approx(0.0)
    losses["multi_span_change"].backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert torch.count_nonzero(prediction.grad[:, 3:]) == 0
    assert torch.count_nonzero(prediction.grad[..., 0]) == 0


def test_multispan_change_consumes_dataset_evidence_and_calibration_together(
    tmp_path: Path,
) -> None:
    """Dataset 证据权重与固定 channel×span 尺度共同进入多跨度总损失。"""
    data_root = tmp_path / "data"
    clip_id = "clip_evidence_chain"
    _write_clip(
        data_root,
        clip_id,
        channel_one=[0.0, 0.1, 0.3, 0.6, 0.6],
        statuses=[
            EvidenceStatus.RELIABLE,
            EvidenceStatus.INTERPOLATED,
            EvidenceStatus.RELIABLE,
            EvidenceStatus.EDGE_COPY,
            EvidenceStatus.UNKNOWN,
        ],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": [clip_id], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=[clip_id], pending=[])
    asset_path = tmp_path / "evidence-chain.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1, 2],  # TEST ONLY
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=1.0,  # TEST ONLY
        activity_reference_floor=1.0,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)

    blendshape_path = data_root / clip_id / f"{clip_id}_blendshape.npy"
    dataset = BlendshapeDataset(
        str(data_root),
        seq_len=5,
        stride=5,
        files=[str(blendshape_path)],
        return_evidence=True,
        missing_evidence=MissingEvidenceSettings(
            enabled=True,
            interpolated_endpoint_weight=0.4,  # TEST ONLY
            pair_weight_floor=0.1,  # TEST ONLY
        ),
    )
    batch = blendshape_collate([dataset[0]])  # type: ignore[list-item]
    torch.testing.assert_close(
        batch["change_endpoint_weights"],
        torch.tensor([[1.0, 0.4, 1.0, 0.0, 0.0]]),
    )

    target = batch["blendshape"]
    prediction = target.clone().requires_grad_()
    with torch.no_grad():
        prediction[0, :, 1] += torch.tensor([0.5, 0.0, 0.0, 10.0, 10.0])
        prediction[0, :, 0] = 20.0

    losses = vqvae_loss(
        {
            "reconstructed": prediction,
            "commitment_loss": torch.tensor(0.0),
        },
        target,
        OmegaConf.create(
            {
                "l1": 0.0,
                "velocity": 99.0,
                "multi_span_change": 1.0,
                "commitment": 0.0,
            }
        ),
        valid_frames=batch["valid_frames"],
        direct_frame_mask=batch["direct_frame_mask"],
        change_endpoint_weights=batch["change_endpoint_weights"],
        scale_calibration=load_loss_scale_calibration(asset_path),
        change_objective="multi_span_directional_change",
        change_spans=(1, 2),
        change_span_weights={1: 0.25, 2: 0.75},
    )

    # 插值端点组成相邻 pair；span=1 为 (0.5×0.4)/0.8=0.25，
    # span=2 为 0.5；显式跨度加权和为 0.4375，再对 51 个动作通道平均。
    assert losses["l1"].item() == pytest.approx(0.0)
    assert losses["velocity"].item() == pytest.approx(0.0)
    assert losses["change_span_1"].item() == pytest.approx((0.25 * 0.25) / 51)
    assert losses["change_span_2"].item() == pytest.approx((0.75 * 0.5) / 51)
    assert losses["multi_span_change"].item() == pytest.approx(0.4375 / 51)

    losses["multi_span_change"].backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert torch.count_nonzero(prediction.grad[..., 0]) == 0
    assert torch.count_nonzero(prediction.grad[:, 3:]) == 0


def test_multispan_change_preserves_change_direction(tmp_path: Path) -> None:
    """预测下降与真值上升是反向变化，不能靠比较两个绝对值伪装成一致。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_direction",
        channel_one=[0.0, 0.2],
        statuses=[EvidenceStatus.RELIABLE] * 2,
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_direction"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_direction"], pending=[])
    asset_path = tmp_path / "direction.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],  # TEST ONLY
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=1.0,  # TEST ONLY
        activity_reference_floor=1.0,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    loaded = load_loss_scale_calibration(asset_path)
    target = torch.zeros(1, 2, 52)
    target[0, :, 1] = torch.tensor([0.0, 0.2])
    prediction = torch.zeros(1, 2, 52)
    prediction[0, :, 1] = torch.tensor([0.0, -0.2])

    losses = vqvae_loss(
        {
            "reconstructed": prediction,
            "commitment_loss": torch.tensor(0.0),
        },
        target,
        OmegaConf.create(
            {
                "l1": 0.0,
                "velocity": 0.0,
                "multi_span_change": 1.0,
                "commitment": 0.0,
            }
        ),
        valid_frames=torch.tensor([2]),
        change_endpoint_weights=torch.ones(1, 2),
        scale_calibration=loaded,
        change_objective="multi_span_directional_change",
        change_spans=(1,),
        change_span_weights={1: 1.0},
    )

    assert losses["multi_span_change"].item() == pytest.approx(0.4 / 51)


def test_multispan_change_empty_and_invalid_asset_boundaries(
    tmp_path: Path,
) -> None:
    """空 pair 有限归零；缺失/未知/零/非有限尺度在消费边界明确失败。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_boundary",
        channel_one=[0.0, 0.2, 0.4],
        statuses=[EvidenceStatus.RELIABLE] * 3,
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_boundary"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_boundary"], pending=[])
    asset_path = tmp_path / "boundary.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1, 2],  # TEST ONLY
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=1.0,  # TEST ONLY
        activity_reference_floor=1.0,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    weights = OmegaConf.create(
        {
            "l1": 0.0,
            "velocity": 0.0,
            "multi_span_change": 1.0,
            "commitment": 0.0,
        }
    )
    out = {
        "reconstructed": torch.zeros(1, 3, 52),
        "commitment_loss": torch.tensor(0.0),
    }
    target = torch.zeros(1, 3, 52)

    with pytest.raises(ValueError, match="scale_calibration"):
        vqvae_loss(
            out,
            target,
            weights,
            valid_frames=torch.tensor([3]),
            change_endpoint_weights=torch.ones(1, 3),
            change_objective="multi_span_directional_change",
            change_spans=(1,),
            change_span_weights={1: 1.0},
        )

    loaded = load_loss_scale_calibration(asset_path)
    with pytest.raises(ValueError, match="span=4"):
        vqvae_loss(
            out,
            target,
            weights,
            valid_frames=torch.tensor([3]),
            change_endpoint_weights=torch.ones(1, 3),
            scale_calibration=loaded,
            change_objective="multi_span_directional_change",
            change_spans=(4,),
            change_span_weights={4: 1.0},
        )

    zero_asset = load_loss_scale_calibration(asset_path)
    zero_asset.payload["statistics"]["endpoint_change"]["browDownLeft"]["1"][
        "quantiles"
    ]["0.95"] = 0.0
    zero_asset.payload["floors"]["endpoint_change_scale"]["value"] = None
    with pytest.raises(ValueError, match="零"):
        vqvae_loss(
            out,
            target,
            weights,
            valid_frames=torch.tensor([3]),
            change_endpoint_weights=torch.ones(1, 3),
            scale_calibration=zero_asset,
            change_objective="multi_span_directional_change",
            change_spans=(1,),
            change_span_weights={1: 1.0},
        )

    nonfinite_asset = load_loss_scale_calibration(asset_path)
    nonfinite_asset.payload["statistics"]["endpoint_change"]["browDownLeft"]["1"][
        "quantiles"
    ]["0.95"] = float("nan")
    with pytest.raises(ValueError, match="有限"):
        vqvae_loss(
            out,
            target,
            weights,
            valid_frames=torch.tensor([3]),
            change_endpoint_weights=torch.ones(1, 3),
            scale_calibration=nonfinite_asset,
            change_objective="multi_span_directional_change",
            change_spans=(1,),
            change_span_weights={1: 1.0},
        )

    empty_loss = vqvae_loss(
        {
            "reconstructed": torch.zeros(1, 1, 52),
            "commitment_loss": torch.tensor(0.0),
        },
        torch.zeros(1, 1, 52),
        weights,
        valid_frames=torch.tensor([1]),
        change_endpoint_weights=torch.ones(1, 1),
        scale_calibration=load_loss_scale_calibration(asset_path),
        change_objective="multi_span_directional_change",
        change_spans=(1,),
        change_span_weights={1: 1.0},
    )
    assert empty_loss["multi_span_change"].item() == 0.0
    assert torch.isfinite(empty_loss["multi_span_change"])


def test_build_rejects_pending_asset_rewritten_as_complete(tmp_path: Path) -> None:
    """手工篡改 coverage 不能把 admitted 子集升级为完整真实标定。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_admitted",
        channel_one=[0.0, 0.1],
        statuses=[EvidenceStatus.RELIABLE, EvidenceStatus.RELIABLE],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps(
            {
                "train": ["clip_admitted", "clip_pending"],
                "val": [],
                "test": [],
            }
        ),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(
        scope_path,
        admitted=["clip_admitted"],
        pending=["clip_pending"],
    )
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    asset.payload["coverage"]["scope_status"] = "complete"
    asset.payload["coverage"]["is_complete"] = True
    with pytest.raises(ValueError, match="partial evidence|覆盖|complete"):
        write_loss_scale_calibration(tmp_path / "tampered-signed.json", asset)
    output_path = tmp_path / "tampered.json"
    output_path.write_text(json.dumps(asset.payload), encoding="utf-8")

    with pytest.raises(ValueError, match="指纹|partial|complete"):
        load_loss_scale_calibration(output_path)


def test_configs_keep_real_calibration_inputs_and_parameters_pending() -> None:
    """Hydra 默认配置不得把合成值、P95 或下限声明为已冻结生产参数。"""
    training = OmegaConf.load(Path("configs/training/default.yaml"))
    calibration = OmegaConf.load(
        Path("configs/training/loss_calibration.yaml")
    ).calibration

    assert training.loss_calibration == {
        "enabled": False,
        "asset_path": None,
        "splits_file": None,
        "spans": [],
        "quantile": 0.95,
        "allow_partial_evidence": False,
    }
    assert training.loss_weights.multi_span_change is None
    assert training.change_supervision == {
        "objective": "adjacent_velocity",
        "penalty": "l1",
        "span_weights": {},
        "huber_delta": None,
    }
    assert calibration.data_root is None
    assert calibration.scope_file is None
    assert calibration.output_file is None
    assert calibration.spans == []
    assert calibration.quantiles == [0.9, 0.95, 0.99]
    assert calibration.provisional_quantile == 0.95
    assert calibration.provisional_status == ("tentative_not_experimentally_optimal")
    assert calibration.endpoint_scale_floor is None
    assert calibration.activity_reference_floor is None


def test_hydra_cli_builds_and_validates_asset(tmp_path: Path) -> None:
    """真实 CLI 入口消费 Hydra 配置，产出可通过结构校验的资产。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_cli",
        channel_one=[0.0, 0.1, 0.2],
        statuses=[
            EvidenceStatus.RELIABLE,
            EvidenceStatus.RELIABLE,
            EvidenceStatus.RELIABLE,
        ],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_cli"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_cli"], pending=[])
    output_path = tmp_path / "calibration.json"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/make_loss_calibration.py",
            f"calibration.data_root={data_root}",
            f"calibration.splits_file={splits_path}",
            f"calibration.scope_file={scope_path}",
            f"calibration.output_file={output_path}",
            "calibration.spans=[1,2]",
            "calibration.endpoint_scale_floor=0.01",
            "calibration.activity_reference_floor=0.02",
        ],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    loaded = load_loss_scale_calibration(output_path)
    assert loaded.payload["coverage"]["scope_status"] == "complete"
    assert loaded.payload["spans"] == [1, 2]


def test_writer_refuses_to_overwrite_historical_asset(tmp_path: Path) -> None:
    """标定工具默认不得覆盖已有历史资产。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_history",
        channel_one=[0.0, 0.1],
        statuses=[EvidenceStatus.RELIABLE, EvidenceStatus.RELIABLE],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_history"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_history"], pending=[])
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    output_path = tmp_path / "calibration.json"
    write_loss_scale_calibration(output_path, asset)
    original = output_path.read_bytes()

    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        write_loss_scale_calibration(output_path, asset)
    assert output_path.read_bytes() == original


def test_training_loss_consumes_loaded_fixed_endpoint_scales(tmp_path: Path) -> None:
    """已加载资产按 channel×span 固定尺度归一化；旧调用不传资产时行为不变。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_loss",
        channel_one=[0.0, 0.1, 0.2],
        statuses=[
            EvidenceStatus.RELIABLE,
            EvidenceStatus.RELIABLE,
            EvidenceStatus.RELIABLE,
        ],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_loss"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_loss"], pending=[])
    asset_path = tmp_path / "calibration.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    loaded = load_loss_scale_calibration(asset_path)

    target = np.load(data_root / "clip_loss" / "clip_loss_blendshape.npy")
    predicted = target.copy()
    predicted[1, 1] = 0.2
    losses = vqvae_loss(
        {
            "reconstructed": torch.from_numpy(predicted[None]),
            "commitment_loss": torch.tensor(0.0),
        },
        torch.from_numpy(target[None]),
        OmegaConf.create({"l1": 0.0, "velocity": 1.0, "commitment": 0.0}),
        valid_frames=torch.tensor([3]),
        direct_frame_mask=torch.ones(1, 3, dtype=torch.bool),
        change_endpoint_weights=torch.ones(1, 3),
        scale_calibration=loaded,
        scale_quantile="0.95",
    )

    # browDownLeft 两个 pair 均产生归一化误差 1；先对两个 pair 求均值，
    # 再在 51 个动作通道上平均，因此为 1/51。下限 0.01 仅保护零尺度通道。
    assert losses["velocity"].item() == pytest.approx(1.0 / 51.0)


def test_training_configuration_rejects_changed_admitted_source(
    tmp_path: Path,
) -> None:
    """训练配置即使显式关闭诊断校验，也必须校验 admitted 源文件 SHA。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_changed",
        channel_one=[0.0, 0.1, 0.2],
        statuses=[
            EvidenceStatus.RELIABLE,
            EvidenceStatus.RELIABLE,
            EvidenceStatus.RELIABLE,
        ],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_changed"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_changed"], pending=[])
    asset_path = tmp_path / "calibration.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)

    changed = np.load(data_root / "clip_changed" / "clip_changed_blendshape.npy")
    changed[0, 1] = 0.5
    np.save(data_root / "clip_changed" / "clip_changed_blendshape.npy", changed)

    with pytest.raises(ValueError, match="源数据指纹"):
        load_configured_loss_scale_calibration(
            OmegaConf.create(
                {
                    "enabled": True,
                    "asset_path": str(asset_path),
                    "splits_file": str(splits_path),
                    "spans": [1],
                    "quantile": 0.95,
                    "allow_partial_evidence": False,
                    "verify_sources": False,
                }
            ),
            data_root=data_root,
        )


def test_training_configuration_validates_every_configured_span_scale(
    tmp_path: Path,
) -> None:
    """span=1 有尺度不代表后续跨度可用；训练启动前必须逐跨度校验。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_zero_span",
        channel_one=[0.0, 0.1, 0.0],
        statuses=[EvidenceStatus.RELIABLE] * 3,
    )
    blendshape_path = data_root / "clip_zero_span" / "clip_zero_span_blendshape.npy"
    values = np.load(blendshape_path)
    values[:, 1:] = np.asarray([0.0, 0.1, 0.0], dtype=np.float32)[:, None]
    np.save(blendshape_path, values)
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps(
            {
                "train": ["clip_zero_span"],
                "val": [],
                "test": [],
            }
        ),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_zero_span"], pending=[])
    asset_path = tmp_path / "zero-span.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1, 2],  # TEST ONLY
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=None,
        activity_reference_floor=None,
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)

    with pytest.raises(ValueError, match="span=2"):
        load_configured_loss_scale_calibration(
            {
                "enabled": True,
                "asset_path": str(asset_path),
                "splits_file": str(splits_path),
                "spans": [1, 2],
                "quantile": 0.95,
                "allow_partial_evidence": False,
            },
            data_root=data_root,
        )


def test_configured_calibration_accepts_geometric_spans_starting_above_one(
    tmp_path: Path,
) -> None:
    """通用 04 加载器不得强制 span=1；[2,4,8] 是合法倍增序列。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_span_origin_two",
        channel_one=np.linspace(0.0, 0.8, 9).tolist(),
        statuses=[EvidenceStatus.RELIABLE] * 9,
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_span_origin_two"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_span_origin_two"], pending=[])
    asset_path = tmp_path / "span-origin-two.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[2, 4, 8],  # TEST ONLY
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)

    loaded = load_configured_loss_scale_calibration(
        {
            "enabled": True,
            "asset_path": str(asset_path),
            "splits_file": str(splits_path),
            "spans": [2, 4, 8],
            "quantile": 0.95,
            "allow_partial_evidence": False,
        },
        data_root=data_root,
    )

    assert loaded is not None
    assert loaded.payload["spans"] == [2, 4, 8]


def test_training_configuration_rejects_tampered_source_summary_fingerprint(
    tmp_path: Path,
) -> None:
    """训练配置即使显式关闭诊断校验，也必须校验源数据汇总指纹。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_summary",
        channel_one=[0.0, 0.1],
        statuses=[EvidenceStatus.RELIABLE, EvidenceStatus.RELIABLE],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_summary"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_summary"], pending=[])
    asset_path = tmp_path / "summary-calibration.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    payload = json.loads(asset_path.read_text(encoding="utf-8"))
    payload["source_fingerprint"] = "0" * 64
    _rewrite_asset_with_fresh_fingerprint(asset_path, payload)

    with pytest.raises(ValueError, match="汇总指纹"):
        load_configured_loss_scale_calibration(
            {
                "enabled": True,
                "asset_path": str(asset_path),
                "splits_file": str(splits_path),
                "spans": [1],
                "quantile": 0.95,
                "allow_partial_evidence": False,
                "verify_sources": False,
            },
            data_root=data_root,
        )


def test_unknown_rule_version_is_rejected_after_fingerprint_recompute(
    tmp_path: Path,
) -> None:
    """schema 正确但未知 rule_version 的已重签资产仍必须拒绝。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_rule",
        channel_one=[0.0, 0.1],
        statuses=[EvidenceStatus.RELIABLE, EvidenceStatus.RELIABLE],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_rule"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_rule"], pending=[])
    asset_path = tmp_path / "rule-calibration.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    payload = json.loads(asset_path.read_text(encoding="utf-8"))
    payload["rule_version"] = "unknown-rule/v999"
    _rewrite_asset_with_fresh_fingerprint(asset_path, payload)

    with pytest.raises(ValueError, match="rule_version"):
        load_loss_scale_calibration(asset_path)


def test_empty_pair_asset_and_loss_are_stable_and_explicit(tmp_path: Path) -> None:
    """资产记录空 pair，loss 在无跨度的窗口返回有限零而不是广播或 NaN。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_empty",
        channel_one=[0.0],
        statuses=[EvidenceStatus.RELIABLE],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_empty"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_empty"], pending=[])
    asset_path = tmp_path / "empty-calibration.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    loaded = load_loss_scale_calibration(asset_path)
    record = loaded.payload["statistics"]["endpoint_change"]["browDownLeft"]["1"]
    assert record["valid_pair_count"] == 0
    assert record["invalid_pair_count"] == 0
    assert record["quantiles"] == {"0.9": None, "0.95": None, "0.99": None}

    target = np.load(data_root / "clip_empty" / "clip_empty_blendshape.npy")
    losses = vqvae_loss(
        {
            "reconstructed": torch.from_numpy(target[None]),
            "commitment_loss": torch.tensor(0.0),
        },
        torch.from_numpy(target[None]),
        OmegaConf.create({"l1": 0.0, "velocity": 1.0, "commitment": 0.0}),
        valid_frames=torch.tensor([1]),
        direct_frame_mask=torch.ones(1, 1, dtype=torch.bool),
        change_endpoint_weights=torch.ones(1, 1),
        scale_calibration=loaded,
        scale_quantile="0.95",
    )
    assert losses["velocity"].item() == 0.0
    assert torch.isfinite(losses["velocity"]).all()


def test_incompatible_scope_version_fails_before_reading_blendshape(
    tmp_path: Path,
) -> None:
    """scope schema 版本不符时明确失败，不能从错误准入来源生成资产。"""
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["not_read"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    scope_path.write_text(
        json.dumps(
            {
                "schema_version": "loss-calibration-scope/unsupported",
                "admission_version": "TEST ONLY",
                "split": "train",
                "clips": {
                    "not_read": {
                        "status": "admitted",
                        "reason": "fixture",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="scope schema_version"):
        build_loss_scale_calibration(
            data_root=tmp_path / "does-not-exist",
            splits_path=splits_path,
            scope_path=scope_path,
            spans=[1],
            quantiles=[0.9, 0.95, 0.99],
            endpoint_scale_floor=None,
            activity_reference_floor=None,
            provisional_quantile=0.95,
        )


def test_partial_asset_requires_explicit_training_opt_in(tmp_path: Path) -> None:
    """pending 资产默认拒绝进入训练，显式 TEST ONLY opt-in 后才可消费。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_ready",
        channel_one=[0.0, 0.1],
        statuses=[EvidenceStatus.RELIABLE, EvidenceStatus.RELIABLE],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps(
            {
                "train": ["clip_ready", "clip_pending"],
                "val": [],
                "test": [],
            }
        ),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(
        scope_path,
        admitted=["clip_ready"],
        pending=["clip_pending"],
    )
    asset_path = tmp_path / "partial-calibration.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    settings = {
        "enabled": True,
        "asset_path": str(asset_path),
        "splits_file": str(splits_path),
        "spans": [1],
        "quantile": 0.95,
        "allow_partial_evidence": False,
        "verify_sources": True,
    }

    with pytest.raises(ValueError, match="partial evidence"):
        load_configured_loss_scale_calibration(settings, data_root=data_root)

    settings["allow_partial_evidence"] = True
    loaded = load_configured_loss_scale_calibration(settings, data_root=data_root)
    assert loaded is not None
    assert loaded.payload["coverage"]["scope_status"] == "partial_evidence"
    assert loaded.payload["coverage"]["pending_clip_ids"] == ["clip_pending"]
    assert loaded.payload["coverage"]["raw_train_clip_count"] == 2
    assert loaded.payload["coverage"]["admitted_clip_count"] == 1
    assert loaded.payload["coverage"]["calibrated_clip_count"] == 1
    assert loaded.payload["coverage"]["admitted_coverage_ratio"] == 1.0
    assert loaded.payload["coverage"]["is_complete"] is False


def test_excluded_train_clips_do_not_block_full_admitted_coverage(
    tmp_path: Path,
) -> None:
    """冻结准入理由排除的片段不属于合格集，不阻止 admitted 全覆盖声明。"""
    data_root = tmp_path / "data"
    for clip_id in ("clip_admitted_a", "clip_admitted_b"):
        _write_clip(
            data_root,
            clip_id,
            channel_one=[0.0, 0.1],
            statuses=[EvidenceStatus.RELIABLE, EvidenceStatus.RELIABLE],
        )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps(
            {
                "train": [
                    "clip_admitted_a",
                    "clip_admitted_b",
                    "clip_excluded",
                ],
                "val": [],
                "test": [],
            }
        ),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(
        scope_path,
        admitted=["clip_admitted_a", "clip_admitted_b"],
        pending=[],
        excluded=["clip_excluded"],
    )
    asset_path = tmp_path / "complete-admitted.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)
    loaded = load_loss_scale_calibration(asset_path)

    assert loaded.payload["coverage"] == {
        "scope_status": "complete",
        "raw_train_clip_count": 3,
        "admitted_clip_count": 2,
        "calibrated_clip_count": 2,
        "pending_clip_count": 0,
        "excluded_clip_count": 1,
        "admitted_coverage_ratio": 1.0,
        "is_complete": True,
        "pending_clip_ids": [],
        "excluded_clip_ids": ["clip_excluded"],
    }


def test_unmeasured_admitted_clip_blocks_complete_declaration(tmp_path: Path) -> None:
    """即使没有 pending，admitted 的实际标定覆盖不足也不能标记 complete。"""
    data_root = tmp_path / "data"
    clip_ids = ["clip_measured_a", "clip_measured_b"]
    for clip_id in clip_ids:
        _write_clip(
            data_root,
            clip_id,
            channel_one=[0.0, 0.1],
            statuses=[EvidenceStatus.RELIABLE, EvidenceStatus.RELIABLE],
        )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": clip_ids, "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=clip_ids, pending=[])
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )
    asset.payload["coverage"]["calibrated_clip_count"] = 1
    asset.payload["coverage"]["admitted_coverage_ratio"] = 0.5

    with pytest.raises(ValueError, match="partial evidence|覆盖|complete"):
        write_loss_scale_calibration(tmp_path / "incomplete.json", asset)


def test_pair_statistics_are_equal_weighted_across_clips_and_include_static(
    tmp_path: Path,
) -> None:
    """片段长度不同仍逐 pair 等权，静止通道的零增量也计入有效 pair。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_short",
        channel_one=[0.0, 0.05],
        statuses=[EvidenceStatus.RELIABLE, EvidenceStatus.RELIABLE],
    )
    _write_clip(
        data_root,
        "clip_long",
        channel_one=[0.0, 0.1, 0.2, 0.3, 0.4],
        statuses=[EvidenceStatus.RELIABLE] * 5,
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps(
            {
                "train": ["clip_short", "clip_long"],
                "val": [],
                "test": [],
            }
        ),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(
        scope_path,
        admitted=["clip_short", "clip_long"],
        pending=[],
    )
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )

    endpoint = asset.payload["statistics"]["endpoint_change"]["browDownLeft"]["1"]
    assert endpoint["valid_pair_count"] == 5
    assert endpoint["quantiles"]["0.95"] == pytest.approx(0.1)
    static = asset.payload["statistics"]["endpoint_change"]["browDownRight"]["1"]
    assert static["valid_pair_count"] == 5
    assert static["quantiles"] == {"0.9": 0.0, "0.95": 0.0, "0.99": 0.0}
    assert asset.endpoint_scale("browDownRight", 1, "0.95") == pytest.approx(0.01)
    assert asset.activity_reference("browDownRight", 1, "0.95") == pytest.approx(0.02)


def test_training_consumption_rejects_unprotected_zero_endpoint_scale(
    tmp_path: Path,
) -> None:
    """多数近零通道不能在没有显式端点下限时进入训练。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_zero_scale",
        channel_one=[0.0, 0.1],
        statuses=[EvidenceStatus.RELIABLE, EvidenceStatus.RELIABLE],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_zero_scale"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_zero_scale"], pending=[])
    asset_path = tmp_path / "unprotected-calibration.json"
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=None,
        activity_reference_floor=None,
        provisional_quantile=0.95,
    )
    write_loss_scale_calibration(asset_path, asset)

    with pytest.raises(ValueError, match="endpoint_scale_floor"):
        load_configured_loss_scale_calibration(
            {
                "enabled": True,
                "asset_path": str(asset_path),
                "splits_file": str(splits_path),
                "spans": [1],
                "quantile": 0.95,
                "allow_partial_evidence": False,
                "verify_sources": True,
            },
            data_root=data_root,
        )


def test_edge_copy_endpoints_are_recorded_as_ineligible_pairs(
    tmp_path: Path,
) -> None:
    """边缘复制补帧不冒充原片段真值，也不产生有效标定 pair。"""
    data_root = tmp_path / "data"
    _write_clip(
        data_root,
        "clip_edge",
        channel_one=[0.0, 0.1, 0.2],
        statuses=[
            EvidenceStatus.RELIABLE,
            EvidenceStatus.EDGE_COPY,
            EvidenceStatus.RELIABLE,
        ],
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["clip_edge"], "val": [], "test": []}),
        encoding="utf-8",
    )
    scope_path = tmp_path / "scope.json"
    _write_scope(scope_path, admitted=["clip_edge"], pending=[])
    asset = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits_path,
        scope_path=scope_path,
        spans=[1],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,  # TEST ONLY
        activity_reference_floor=0.02,  # TEST ONLY
        provisional_quantile=0.95,
    )

    record = asset.payload["statistics"]["endpoint_change"]["browDownLeft"]["1"]
    assert record["valid_pair_count"] == 0
    assert record["invalid_pair_count"] == 2
    assert record["excluded_reason_counts"] == {"edge_copy_endpoint": 2}
