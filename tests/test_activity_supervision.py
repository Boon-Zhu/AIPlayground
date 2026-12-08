"""合成活动参照与归约契约。"""

import pytest
import torch

from src.blendshape import ACTION_CHANNEL_NAMES
from src.data.activity_references import ActivityReference, build_activity_states


def test_activity_reduction_scalar_reads_do_not_scale_with_channel_count() -> None:
    from torch.profiler import ProfilerActivity, profile

    from src.training.activity_supervision import GROUPS, reduce_activity_change

    def scalar_reads(names: tuple[str, ...]) -> int:
        errors = torch.ones(1, 3, len(names), requires_grad=True)
        states = torch.tensor([-1, 0, 1]).reshape(1, 3, 1).expand_as(errors)
        with profile(activities=[ProfilerActivity.CPU]) as trace:
            loss = reduce_activity_change(
                errors,
                torch.ones(1, 3),
                states,
                names,
                stage=1,
                state_weights={0: 1.0, 1: 2.0},
                group_weights=dict.fromkeys(GROUPS, 0.2),
            )
            loss.backward()
        # CUDA 张量参与 Python 分支时也经过这一标量读取操作。
        return sum(op.count for op in trace.key_averages() if op.key == "aten::item")

    assert scalar_reads(ACTION_CHANNEL_NAMES) <= scalar_reads(("jawOpen",))


def test_source_hysteresis_is_cropped_without_reset() -> None:
    gt = torch.tensor([[0.0], [1.0], [0.6], [0.6], [0.6]])
    reference = ActivityReference(
        ("jawOpen",), (1,), {(1, "jawOpen"): 1.0}, 0.1, 0.2, 0.8
    )
    states = build_activity_states(gt, reference)
    assert states[1][:, 0].tolist() == [1, 1, 0, 0]
    assert states[1][1:3, 0].tolist() == [1, 0]


def test_group_reduction_unknown_and_stage_two() -> None:
    from src.training.activity_supervision import reduce_activity_change

    names = ("eyeBlinkLeft", "eyeSquintLeft", "jawOpen")
    errors = torch.tensor([[[9.0, 2.0, 4.0], [9.0, 6.0, 8.0]]], requires_grad=True)
    states = torch.tensor([[[1, -1, 0], [1, 1, 1]]])
    result = reduce_activity_change(
        errors,
        torch.ones(1, 2),
        states,
        names,
        stage=2,
        state_weights={0: 1.0, 1: 3.0},
        group_weights={
            "mouth_jaw": 2.0,
            "eyelid": 1.0,
            "eye_direction": 1.0,
            "brow": 1.0,
            "cheek_nose": 1.0,
        },
    )
    # eyelid=(2+3*6)/4=5; jaw=(4+3*8)/4=7; weighted sum=19
    assert result.item() == 19.0
    result.backward()
    assert errors.grad is not None
    assert errors.grad[0, :, 0].tolist() == [0.0, 0.0]


def test_closed_interval_and_unknown_initial_state() -> None:
    from src.data.activity_references import crop_activity_states

    ref = ActivityReference(("jawOpen",), (2,), {(2, "jawOpen"): 1.0}, 0.1, 0.2, 0.8)
    gt = torch.tensor([[0.0], [0.1], [0.5], [1.0], [0.0], [0.5]])
    states = build_activity_states(gt, ref)
    assert states[2][:, 0].tolist() == [-1, 1, 1, 1]
    assert crop_activity_states(states, start=2, length=4)[2][:, 0].tolist() == [1, 1]


def test_invalid_asset_and_empty_groups_fail_closed() -> None:
    import pytest
    from src.training.activity_supervision import (
        functional_groups,
        reduce_activity_change,
    )

    with pytest.raises(ValueError, match="精确匹配"):
        ActivityReference(("jawOpen",), (1,), {}, 0.1, 0.2, 0.8)
    assert functional_groups(("eyeBlinkLeft", "eyeSquintLeft"), stage=2)["eyelid"] == (
        1,
    )
    errors = torch.tensor([[[2.0]]], requires_grad=True)
    result = reduce_activity_change(
        errors,
        torch.zeros(1, 1),
        torch.tensor([[[-1]]]),
        ("jawOpen",),
        stage=1,
        state_weights={0: 1.0, 1: 2.0},
        group_weights={
            "mouth_jaw": 1.0,
            "eyelid": 1.0,
            "eye_direction": 1.0,
            "brow": 1.0,
            "cheek_nose": 1.0,
        },
    )
    result.backward()
    assert result.item() == 0 and errors.grad is not None and errors.grad.item() == 0


def test_dataset_collate_preserves_source_state_across_windows(tmp_path) -> None:
    import numpy as np
    from src.blendshape import BLENDSHAPE_NAMES
    from src.data.dataset import BlendshapeDataset, blendshape_collate

    values = np.zeros((5, 52), dtype=np.float32)
    values[:, BLENDSHAPE_NAMES.index("jawOpen")] = [0, 1, 0.6, 0.6, 0.6]
    path = tmp_path / "clip.npy"
    np.save(path, values)
    from src.data.missing_evidence import write_blendshape_evidence

    write_blendshape_evidence(path, statuses=["reliable"] * 5, reasons=["ok"] * 5)
    ref = ActivityReference(("jawOpen",), (1,), {(1, "jawOpen"): 1.0}, 0.1, 0.2, 0.8)
    dataset = BlendshapeDataset(
        str(tmp_path), seq_len=3, stride=1, return_evidence=True, activity_reference=ref
    )
    batch = blendshape_collate([dataset[1]])
    states = batch.get("activity_states")
    assert states is not None
    assert states[1][0, :, 0].tolist() == [1, 0]


def test_evaluate_global_activity_reduction_is_batch_invariant(tmp_path) -> None:
    import numpy as np
    from omegaconf import OmegaConf
    from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
    from src.data.dataset import BlendshapeDataset
    from src.training.loss_scale_calibration import LossScaleCalibration
    from src.training.train_vqvae import Stage1ChangeSupervision, evaluate

    for number, jaw in enumerate(([0, 0, 0], [0, 1, 0], [0, 0.5, 0])):
        values = np.zeros((3, 52), dtype=np.float32)
        values[:, BLENDSHAPE_NAMES.index("jawOpen")] = jaw
        np.save(tmp_path / f"clip{number}.npy", values)
    reference = ActivityReference(
        ACTION_CHANNEL_NAMES,
        (1,),
        {(1, name): 1.0 for name in ACTION_CHANNEL_NAMES},
        0.1,
        0.2,
        0.8,
    )
    dataset = BlendshapeDataset(
        str(tmp_path),
        seq_len=3,
        stride=3,
        return_evidence=True,
        activity_reference=reference,
    )
    scale = LossScaleCalibration(
        {
            "floors": {"endpoint_change_scale": {"value": 1.0}},
            "statistics": {
                "endpoint_change": {
                    name: {"1": {"quantiles": {"0.95": 1.0}}}
                    for name in ACTION_CHANNEL_NAMES
                }
            },
        }
    )
    groups = {
        "mouth_jaw": 1.0,
        "eyelid": 1.0,
        "eye_direction": 1.0,
        "brow": 1.0,
        "cheek_nose": 1.0,
    }
    settings = Stage1ChangeSupervision(
        "multi_span_directional_change",
        "l1",
        (1,),
        {1: 1.0},
        None,
        reference,
        {0: 1.0, 1: 3.0},
        groups,
    )

    class Model(torch.nn.Module):
        def forward(self, x, valid_frames):
            offset = torch.arange(x.shape[1], device=x.device).view(1, -1, 1) * (
                x[:, 1:2, :] + 0.1
            )
            return {"reconstructed": x + offset, "commitment_loss": x.new_zeros(())}

    cfg = OmegaConf.create(
        {
            "training": {
                "batch_size": 1,
                "loss_weights": {
                    "l1": 0.0,
                    "velocity": 0.0,
                    "commitment": 0.0,
                    "multi_span_change": 1.0,
                },
            }
        }
    )
    first = evaluate(
        Model(),
        dataset,
        torch.device("cpu"),
        cfg,
        scale_calibration=scale,
        change_supervision=settings,
    )
    cfg.training.batch_size = 3
    second = evaluate(
        Model(),
        dataset,
        torch.device("cpu"),
        cfg,
        scale_calibration=scale,
        change_supervision=settings,
    )
    assert first["loss_multi_span_change"] > 0
    assert first["loss_multi_span_change"] == pytest.approx(
        second["loss_multi_span_change"]
    )
    assert first["loss"] == pytest.approx(second["loss"])


def test_stage1_run_consumes_activity_calibration(tmp_path) -> None:
    import json
    import numpy as np
    from tests.test_train_vqvae import _make_cfg
    from src.data.missing_evidence import EvidenceStatus, write_blendshape_evidence
    from src.training.loss_scale_calibration import (
        build_loss_scale_calibration,
        write_loss_scale_calibration,
    )
    from src.training.train_vqvae import run
    from src.blendshape import ACTION_CHANNEL_NAMES

    root = tmp_path / "data"
    ids = ["synthetic_a", "synthetic_b", "synthetic_val"]
    for index, clip_id in enumerate(ids):
        folder = root / clip_id
        folder.mkdir(parents=True)
        path = folder / f"{clip_id}_blendshape.npy"
        x = np.linspace(0, 0.5, 90 * 52, dtype=np.float32).reshape(90, 52) + index * 0.1
        np.save(path, x)
        write_blendshape_evidence(
            path,
            statuses=[EvidenceStatus.RELIABLE] * 90,
            reasons=["ok"] * 90,
            metadata={"fixture": "TEST ONLY"},
        )
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": ids[:2], "val": ids[2:], "test": []}))
    scope = tmp_path / "scope.json"
    scope.write_text(
        json.dumps(
            {
                "schema_version": "loss-calibration-scope/v1",
                "admission_version": "TEST ONLY",
                "split": "train",
                "clips": {
                    name: {"status": "admitted", "reason": "fixture"}
                    for name in ids[:2]
                },
            }
        )
    )
    asset_path = tmp_path / "asset.json"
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
    write_loss_scale_calibration(asset_path, asset)
    cfg = _make_cfg(tmp_path, synthetic=False)
    cfg.training.data_dir = str(root)
    cfg.data.missing_evidence = {
        "enabled": True,
        "interpolated_endpoint_weight": 0.4,
        "pair_weight_floor": 0.1,
        "long_gap_frames": None,
        "unknown_policy": "mask",
    }
    cfg.training.loss_calibration = {
        "enabled": True,
        "asset_path": str(asset_path),
        "splits_file": str(splits),
        "spans": [1],
        "quantile": 0.95,
        "allow_partial_evidence": False,
        "verify_sources": True,
    }
    cfg.training.loss_weights.multi_span_change = 0.5
    cfg.training.change_supervision = {
        "objective": "multi_span_directional_change",
        "penalty": "l1",
        "span_weights": {"1": 1.0},
        "huber_delta": None,
    }
    cfg.training.activity_supervision = {
        "enabled": True,
        "quantile": 0.9,
        "alpha": 0.2,
        "beta": 0.8,
        "state_weights": {"static": 1.0, "active": 3.0},
        "group_weights": {
            "mouth_jaw": 1.0,
            "eyelid": 1.0,
            "eye_direction": 1.0,
            "brow": 1.0,
            "cheek_nose": 1.0,
        },
    }
    cfg.training.loss_weights.anchors = 0.1
    cfg.training.position_supervision = {
        "objective": "finite_anchors",
        "frozen": True,
        "grid_spacing": 3,
        "max_per_channel": 4,
        "prominence": 0.1,
        "min_separation": 1,
        "channel_weights": {name: 1.0 for name in ACTION_CHANNEL_NAMES},
    }
    run(cfg)
    checkpoint = torch.load(
        tmp_path / "checkpoints/vqvae/checkpoint_epoch_1.pt", weights_only=True
    )
    assert checkpoint["stage1_change_supervision"]["activity"]["floor"] == 0.02
    assert (
        checkpoint["loss_calibration"]["asset_fingerprint"]
        == json.loads(asset_path.read_text())["asset_fingerprint"]
    )
    assert checkpoint["val_metrics"]["loss_multi_span_change"] > 0
    assert checkpoint["val_metrics"]["loss_anchors"] >= 0
    assert checkpoint["val_metrics"]["loss_l1"] == 0


def test_activity_asset_floor_and_span_fail_closed() -> None:
    from src.data.activity_references import activity_reference_from_calibration
    from src.training.loss_scale_calibration import LossScaleCalibration

    asset = LossScaleCalibration(
        {"spans": [1], "floors": {"activity_reference": {"value": None}}}
    )
    with pytest.raises(ValueError, match="独立"):
        activity_reference_from_calibration(
            asset, spans=(1,), quantile="0.9", alpha=0.2, beta=0.8
        )
    asset.payload["floors"]["activity_reference"]["value"] = 0.1
    with pytest.raises(ValueError, match="跨度"):
        activity_reference_from_calibration(
            asset, spans=(2,), quantile="0.9", alpha=0.2, beta=0.8
        )


def test_initial_unknown_remains_base_weighted_and_prediction_has_no_effect() -> None:
    from src.training.activity_supervision import reduce_activity_change

    states = torch.tensor([[[-1], [1]]])
    errors = torch.tensor([[[2.0], [6.0]]], requires_grad=True)
    result = reduce_activity_change(
        errors,
        torch.ones(1, 2),
        states,
        ("jawOpen",),
        stage=1,
        state_weights={0: 7.0, 1: 3.0},
        group_weights={
            "mouth_jaw": 1.0,
            "eyelid": 1.0,
            "eye_direction": 1.0,
            "brow": 1.0,
            "cheek_nose": 1.0,
        },
    )
    assert result.item() == 5.0
    result.backward()
    assert errors.grad is not None
    assert errors.grad.flatten().tolist() == [0.25, 0.75]


def test_equal_endpoints_with_internal_motion_is_active() -> None:
    ref = ActivityReference(("jawOpen",), (2,), {(2, "jawOpen"): 1.0}, 0.1, 0.2, 0.8)
    assert (
        build_activity_states(torch.tensor([[0.0], [1.0], [0.0]]), ref)[2][0, 0].item()
        == 1
    )


@pytest.mark.parametrize("gap_status", ["unknown", "edge_copy", "interpolated"])
def test_dataset_missing_evidence_does_not_control_later_hysteresis(
    tmp_path, gap_status
) -> None:
    import numpy as np
    from src.blendshape import BLENDSHAPE_NAMES
    from src.data.dataset import BlendshapeDataset, blendshape_collate
    from src.data.missing_evidence import (
        MissingEvidenceSettings,
        write_blendshape_evidence,
    )

    ref = ActivityReference(
        ("jawOpen",), (1, 2), {(s, "jawOpen"): 1.0 for s in (1, 2)}, 0.1, 0.2, 0.8
    )
    settings = MissingEvidenceSettings(
        enabled=True, interpolated_endpoint_weight=0.4, pair_weight_floor=0.1
    )
    batches = []
    for idx, filler in enumerate((0.0, 100.0)):
        folder = tmp_path / str(idx)
        folder.mkdir()
        values = np.zeros((7, 52), dtype=np.float32)
        values[:, BLENDSHAPE_NAMES.index("jawOpen")] = [
            0.0,
            1.0,
            filler,
            0.0,
            0.4,
            0.5,
            0.6,
        ]
        path = folder / "clip.npy"
        np.save(path, values)
        statuses = [
            "reliable",
            "reliable",
            gap_status,
            "reliable",
            "reliable",
            "reliable",
            "reliable",
        ]
        write_blendshape_evidence(
            path,
            statuses=statuses,
            reasons=["ok" if s == "reliable" else "missing" for s in statuses],
        )
        dataset = BlendshapeDataset(
            str(folder),
            seq_len=4,
            stride=1,
            return_evidence=True,
            missing_evidence=settings,
            activity_reference=ref,
        )
        batches.append(
            blendshape_collate([dataset[0], dataset[1], dataset[2], dataset[3]])
        )
    for span in (1, 2):
        left = batches[0].get("activity_states")
        right = batches[1].get("activity_states")
        assert left is not None and right is not None
        assert torch.equal(left[span], right[span])
        assert left[span][3, 0, 0].item() == -1
        assert left[span][2, 1, 0].item() == -1
    # Reliable endpoints across missing interior remain eligible for baseline change.
    assert batches[0]["change_endpoint_weights"][0, 1].item() == 1.0
    assert batches[0]["change_endpoint_weights"][0, 3].item() == 1.0
    if gap_status == "interpolated":
        assert batches[0]["change_endpoint_weights"][0, 2].item() == pytest.approx(0.4)
    else:
        assert batches[0]["change_endpoint_weights"][0, 2].item() == 0.0
    from omegaconf import OmegaConf
    from src.training.loss_scale_calibration import LossScaleCalibration
    from src.training.losses import vqvae_loss

    batch = batches[0]
    names = ("jawOpen",)
    channel = BLENDSHAPE_NAMES.index("jawOpen")
    target = batch["blendshape"][1:2, :3, channel : channel + 1]
    prediction = target.detach().clone()
    prediction[:, 2] += 0.5
    prediction.requires_grad_()
    calibration = LossScaleCalibration(
        {
            "floors": {"endpoint_change_scale": {"value": 1.0}},
            "statistics": {
                "endpoint_change": {"jawOpen": {"2": {"quantiles": {"0.95": 1.0}}}}
            },
        }
    )
    states = batch.get("activity_states")
    assert states is not None
    result = vqvae_loss(
        {"reconstructed": prediction, "commitment_loss": torch.tensor(0.0)},
        target,
        OmegaConf.create(
            {"l1": 0.0, "velocity": 0.0, "commitment": 0.0, "multi_span_change": 1.0}
        ),
        channel_names=names,
        change_endpoint_weights=batch["change_endpoint_weights"][1:2, :3],
        scale_calibration=calibration,
        change_objective="multi_span_directional_change",
        change_spans=(2,),
        change_span_weights={2: 1.0},
        activity_states={2: states[2][1:2, :1]},
        activity_state_weights={0: 1.0, 1: 3.0},
        activity_group_weights={
            "mouth_jaw": 1.0,
            "eyelid": 1.0,
            "eye_direction": 1.0,
            "brow": 1.0,
            "cheek_nose": 1.0,
        },
    )
    assert result["multi_span_change"].item() == pytest.approx(0.5)
    result["total"].backward()
    assert prediction.grad is not None and prediction.grad[0, 2, 0].item() != 0


def test_zero_activity_weights_fail_closed() -> None:
    from src.training.activity_supervision import reduce_activity_change

    groups = {
        "mouth_jaw": 1.0,
        "eyelid": 1.0,
        "eye_direction": 1.0,
        "brow": 1.0,
        "cheek_nose": 1.0,
    }
    args = (
        torch.ones(1, 1, 1),
        torch.ones(1, 1),
        torch.zeros(1, 1, 1, dtype=torch.int8),
        ("jawOpen",),
    )
    with pytest.raises(ValueError):
        reduce_activity_change(
            *args, stage=1, state_weights={0: 0.0, 1: 1.0}, group_weights=groups
        )
    with pytest.raises(ValueError):
        reduce_activity_change(
            *args,
            stage=1,
            state_weights={0: 1.0, 1: 1.0},
            group_weights={**groups, "mouth_jaw": 0.0},
        )


@pytest.mark.parametrize(
    "state_weights,group_weights",
    [
        (
            {"static": 0.0, "active": 1.0},
            {
                "mouth_jaw": 1.0,
                "eyelid": 1.0,
                "eye_direction": 1.0,
                "brow": 1.0,
                "cheek_nose": 1.0,
            },
        ),
        (
            {"static": 1.0, "active": 1.0},
            {
                "mouth_jaw": 0.0,
                "eyelid": 0.0,
                "eye_direction": 0.0,
                "brow": 0.0,
                "cheek_nose": 0.0,
            },
        ),
        (
            {"static": 1.0, "active": 1.0},
            {
                "mouth_jaw": 0.0,
                "eyelid": 1.0,
                "eye_direction": 1.0,
                "brow": 1.0,
                "cheek_nose": 1.0,
            },
        ),
    ],
)
def test_stage1_configuration_rejects_zero_coverage(
    tmp_path, state_weights, group_weights
) -> None:
    from tests.test_train_vqvae import _make_cfg
    from src.training.train_vqvae import _configured_change_supervision
    from src.training.loss_scale_calibration import LossScaleCalibration

    cfg = _make_cfg(tmp_path)
    cfg.data.missing_evidence = {
        "enabled": True,
        "interpolated_endpoint_weight": 0.4,
        "pair_weight_floor": 0.1,
    }
    cfg.training.loss_calibration = {"spans": [1]}
    cfg.training.loss_weights.multi_span_change = 1.0
    cfg.training.change_supervision = {
        "objective": "multi_span_directional_change",
        "penalty": "l1",
        "span_weights": {"1": 1.0},
        "huber_delta": None,
    }
    cfg.training.activity_supervision = {
        "enabled": True,
        "quantile": 0.9,
        "alpha": 0.2,
        "beta": 0.8,
        "state_weights": state_weights,
        "group_weights": group_weights,
    }
    with pytest.raises(ValueError, match="大于零"):
        _configured_change_supervision(cfg, LossScaleCalibration({}))
