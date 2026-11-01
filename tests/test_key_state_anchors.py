from typing import Any, cast

import pytest
import torch
from omegaconf import OmegaConf

from src.data.key_state_anchors import (
    AnchorSettings,
    select_key_state_anchors,
    crop_key_state_anchors,
)
from src.training.losses import vqvae_loss


def test_source_anchors_keep_identity_and_reliable_endpoints():
    names = ("_neutral", "eyeBlinkLeft", "jawOpen")
    gt = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ]
    )
    settings = AnchorSettings(
        grid_spacing=2, max_per_channel=3, prominence=0.5, min_separation=1
    )
    anchors = select_key_state_anchors(
        gt,
        torch.tensor([False, True, True, True, True, True]),
        names,
        settings,
        stage=1,
    )
    assert anchors[:, 0].sum() == 0
    assert anchors[:, 1].nonzero().flatten().tolist() == [1, 2, 5]
    assert anchors[:, 2].nonzero().flatten().tolist() == [1, 4, 5]
    assert torch.equal(crop_key_state_anchors(anchors, 1, 5), anchors[1:5])
    stage2 = select_key_state_anchors(
        gt,
        torch.tensor([False, True, True, True, True, True]),
        names,
        settings,
        stage=2,
    )
    assert not stage2[:, 1].any()
    assert torch.equal(stage2[:, 2], anchors[:, 2])


def test_finite_anchor_loss_replaces_dense_and_reduces_by_channel():
    names = ("_neutral", "eyeBlinkLeft", "jawOpen")
    target = torch.zeros((1, 3, 3))
    pred = torch.tensor(
        [[[99.0, 2.0, 4.0], [99.0, 2.0, 0.0], [99.0, 2.0, 0.0]]], requires_grad=True
    )
    mask = torch.tensor(
        [[[False, True, True], [False, True, False], [False, True, False]]]
    )
    out = {"reconstructed": pred, "commitment_loss": torch.tensor(0.0)}
    weights = OmegaConf.create(
        {"l1": 1.0, "velocity": 0.0, "commitment": 0.0, "anchors": 1.0}
    )
    result = vqvae_loss(
        out,
        target,
        weights,
        channel_names=names,
        position_objective="finite_anchors",
        anchor_mask=mask,
        anchor_channel_weights={"eyeBlinkLeft": 1.0, "jawOpen": 1.0},
    )
    assert result["l1"].item() == 0
    assert result["anchors"].item() == pytest.approx(3.0)


def test_slow_peak_plateau_and_recovery_use_source_grid():
    values = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 1, 1, 0.8, 0.6, 0.4, 0.2, 0, 0, 0, 0.1]
    gt = torch.tensor([[0.0, v] for v in values])
    anchors = select_key_state_anchors(
        gt,
        torch.ones(len(values), dtype=torch.bool),
        ("_neutral", "jawOpen"),
        AnchorSettings(2, 5, 0.5, 2),
        stage=1,
    )
    assert anchors[:, 1].nonzero().flatten().tolist() == [0, 6, 14, 16]
    assert gt[6, 1] == 1
    assert gt[14, 1] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("grid_spacing", 2.0),
        ("grid_spacing", True),
        ("max_per_channel", 3.0),
        ("min_separation", False),
    ],
)
def test_anchor_integer_settings_reject_float_and_bool(field, value):
    values = dict(grid_spacing=2, max_per_channel=3, prominence=0.5, min_separation=1)
    values[field] = value
    with pytest.raises(ValueError):
        AnchorSettings(**cast(Any, values))


def test_dataset_crops_one_source_mask_and_preserves_padding(tmp_path):
    import numpy as np
    from src.blendshape import BLENDSHAPE_NAMES
    from src.data.dataset import BlendshapeDataset, blendshape_collate
    from src.data.missing_evidence import (
        EvidenceStatus,
        MissingEvidenceSettings,
        write_blendshape_evidence,
    )

    path = tmp_path / "clip_blendshape.npy"
    data = np.zeros((10, 52), dtype=np.float32)
    data[:, BLENDSHAPE_NAMES.index("jawOpen")] = [
        0,
        0,
        0.2,
        0.4,
        0.6,
        1,
        0.6,
        0.3,
        0,
        0,
    ]
    np.save(path, data)
    write_blendshape_evidence(
        path, statuses=[EvidenceStatus.RELIABLE] * 10, reasons=["ok"] * 10
    )
    ds = BlendshapeDataset(
        str(tmp_path),
        seq_len=6,
        stride=3,
        return_evidence=True,
        missing_evidence=MissingEvidenceSettings(enabled=True),
        anchor_settings=AnchorSettings(1, 4, 0.4, 1),
    )
    one, two = ds[0], ds[1]
    assert isinstance(one, dict) and isinstance(two, dict)
    assert "anchor_mask" in one and "anchor_mask" in two
    assert torch.equal(one["anchor_mask"][3:], two["anchor_mask"][:3])
    batch = blendshape_collate([one, two])
    assert "anchor_mask" in batch
    assert batch["anchor_mask"].shape == (2, 6, 52)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_anchor_loss_rejects_invalid_weights(bad):
    target = torch.zeros((1, 2, 2))
    out = {"reconstructed": target, "commitment_loss": torch.tensor(0.0)}
    weights = OmegaConf.create(
        {"l1": 1.0, "velocity": 0.0, "commitment": 0.0, "anchors": 1.0}
    )
    mask = torch.tensor([[[False, True], [False, True]]])
    with pytest.raises(ValueError, match="权重"):
        vqvae_loss(
            out,
            target,
            weights,
            channel_names=("_neutral", "jawOpen"),
            position_objective="finite_anchors",
            anchor_mask=mask,
            anchor_channel_weights={"jawOpen": bad},
        )


def test_empty_invalid_and_dense_anchor_inputs_fail():
    target = torch.zeros((1, 2, 2))
    out = {"reconstructed": target, "commitment_loss": torch.tensor(0.0)}
    weights = OmegaConf.create(
        {"l1": 1.0, "velocity": 0.0, "commitment": 0.0, "anchors": 1.0}
    )
    mask = torch.zeros_like(target, dtype=torch.bool)
    with pytest.raises(ValueError, match="源锚点参照"):
        vqvae_loss(
            out,
            target,
            weights,
            channel_names=("_neutral", "jawOpen"),
            position_objective="finite_anchors",
            anchor_mask=mask,
            anchor_channel_weights={"jawOpen": 1.0},
        )
    with pytest.raises(ValueError, match="互斥"):
        vqvae_loss(
            out,
            target,
            weights,
            channel_names=("_neutral", "jawOpen"),
            anchor_mask=mask,
        )
    with pytest.raises(ValueError, match="坐标"):
        crop_key_state_anchors(mask[0], 0, 3)
    with pytest.raises(ValueError, match="没有可靠"):
        select_key_state_anchors(
            target[0],
            torch.zeros(2, dtype=torch.bool),
            ("_neutral", "jawOpen"),
            AnchorSettings(1, 2, 0.5, 1),
            stage=1,
        )


def test_anchor_target_is_grid_value_not_nearby_peak():
    gt = torch.tensor(
        [[0.0, 0.0], [0.0, 0.3], [0.0, 0.8], [0.0, 1.0], [0.0, 0.2], [0.0, 0.0]]
    )
    mask = select_key_state_anchors(
        gt,
        torch.ones(6, dtype=torch.bool),
        ("_neutral", "jawOpen"),
        AnchorSettings(2, 3, 0.5, 1),
        stage=1,
    )
    assert mask[:, 1].nonzero().flatten().tolist() == [0, 2, 5]
    assert gt[2, 1].item() == pytest.approx(0.8)
    assert not mask[3, 1]


def test_short_source_padding_has_no_anchor(tmp_path):
    import numpy as np
    from src.data.dataset import BlendshapeDataset
    from src.data.missing_evidence import (
        EvidenceStatus,
        MissingEvidenceSettings,
        write_blendshape_evidence,
    )

    path = tmp_path / "short_blendshape.npy"
    np.save(path, np.zeros((3, 52), dtype=np.float32))
    write_blendshape_evidence(
        path, statuses=[EvidenceStatus.RELIABLE] * 3, reasons=["ok"] * 3
    )
    ds = BlendshapeDataset(
        str(tmp_path),
        seq_len=6,
        return_evidence=True,
        missing_evidence=MissingEvidenceSettings(enabled=True),
        anchor_settings=AnchorSettings(1, 2, 0.1, 1),
    )
    sample = ds[0]
    assert isinstance(sample, dict) and "anchor_mask" in sample
    assert not sample["anchor_mask"][3:].any()


def test_empty_crop_requires_valid_reference_and_coordinates():
    from src.data.key_state_anchors import AnchorWindowReference

    target = torch.zeros((1, 2, 2))
    out = {"reconstructed": target, "commitment_loss": torch.tensor(0.0)}
    weights = OmegaConf.create(
        {"l1": 1.0, "velocity": 1.0, "commitment": 0.0, "anchors": 1.0}
    )
    mask = torch.zeros_like(target, dtype=torch.bool)
    source = torch.tensor([[False, True], [False, False], [False, False]])
    common: dict[str, Any] = dict(
        channel_names=("_neutral", "jawOpen"),
        position_objective="finite_anchors",
        anchor_mask=mask,
        anchor_channel_weights={"jawOpen": 1.0},
        valid_frames=torch.tensor([2]),
        anchor_clip_ids=["clip"],
        anchor_start_frames=torch.tensor([1]),
    )
    reference = AnchorWindowReference("clip", 1, 3, source)
    result = vqvae_loss(out, target, weights, anchor_references=[reference], **common)
    assert result["anchors"].item() == 0
    with pytest.raises(ValueError, match="身份"):
        vqvae_loss(
            out,
            target,
            weights,
            anchor_references=[AnchorWindowReference("other", 1, 3, source)],
            **common,
        )
    with pytest.raises(ValueError, match="裁窗"):
        vqvae_loss(
            out,
            target,
            weights,
            anchor_references=[
                AnchorWindowReference(
                    "clip",
                    1,
                    3,
                    torch.tensor([[False, True], [False, True], [False, False]]),
                )
            ],
            **common,
        )
    with pytest.raises(ValueError, match="参照"):
        vqvae_loss(out, target, weights, **common)
