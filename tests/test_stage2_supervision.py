"""Ticket 14：实际冻结 VQ 解码、GT 主目标、梯度和消费链 fixture。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
from src.data.dataset import MultimodalDataset, multimodal_collate
from src.data.missing_evidence import MissingEvidenceSettings, write_blendshape_evidence
from src.data.stage2_dataset import prepare_stage2_dataset
from src.models.vq_vae import VQVAE
from src.training.activity_supervision import GROUPS
from src.training.loss_scale_calibration import (
    build_loss_scale_calibration,
    write_loss_scale_calibration,
)
from src.training.stage2_admission import require_vq_admission, require_cache_binding
from src.training.train_transformer import evaluate, train_epoch, build_data
from src.training.stage2_supervision import Stage2Objective


def fixture_config(tmp_path: Path) -> tuple[Any, MultimodalDataset, VQVAE]:
    """所有参数仅用于 CPU 消费契约，不是训练选参或生产尺度。"""
    from tests.test_train_transformer import _make_clip

    data_root = tmp_path / "data"
    for clip_id, length in (("train", 180), ("val", 72), ("test", 90)):
        _make_clip(data_root, clip_id, length)
        gt = np.full((length, 52), 0.05, dtype=np.float32)
        for center in range(30, length, 60):
            for t in range(max(0, center - 8), min(length, center + 9)):
                gt[
                    t,
                    [
                        BLENDSHAPE_NAMES.index("eyeBlinkLeft"),
                        BLENDSHAPE_NAMES.index("eyeBlinkRight"),
                    ],
                ] = 0.05 + 0.9 * max(0, 1 - abs(t - center) / 8)
        gt[:, BLENDSHAPE_NAMES.index("jawOpen")] = 0.2 + 0.1 * np.sin(
            np.arange(length) / 8
        )
        path = data_root / clip_id / f"{clip_id}_blendshape.npy"
        np.save(path, gt)
        statuses = ["reliable"] * length
        statuses[100:103] = ["unknown"] * max(0, min(3, length - 100))
        write_blendshape_evidence(
            path, statuses=statuses, reasons=["TEST ONLY"] * length
        )
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({k: [k] for k in ("train", "val", "test")}))
    scope = tmp_path / "scope.json"
    scope.write_text(
        json.dumps(
            {
                "schema_version": "loss-calibration-scope/v1",
                "admission_version": "TEST ONLY",
                "split": "train",
                "clips": {"train": {"status": "admitted", "reason": "fixture"}},
            }
        )
    )
    calibration = build_loss_scale_calibration(
        data_root=data_root,
        splits_path=splits,
        scope_path=scope,
        spans=[1, 2, 4],
        quantiles=[0.9, 0.95, 0.99],
        endpoint_scale_floor=0.01,
        activity_reference_floor=0.02,
        provisional_quantile=0.95,
    )
    asset = tmp_path / "scales.json"
    write_loss_scale_calibration(asset, calibration)
    training = OmegaConf.load("configs/training/stage2_action.yaml")
    default = OmegaConf.load("configs/training/default.yaml")
    training = OmegaConf.merge(default, training)
    assert isinstance(training, DictConfig)
    del training["defaults"]
    action = training.transformer.action_supervision
    from tests.test_stage2_blink import candidate_assets

    action.blink = candidate_assets(tmp_path)
    action.weights = {"change": 1.0, "anchors": 0.2, "blink": 1.0, "ce": 0.3}
    action.span_weights = {1: 1.0, 2: 0.5, 4: 0.25}
    action.state_weights = {0: 1.0, 1: 2.0}
    action.group_weights = {k: 1.0 for k in GROUPS}
    action.anchor_settings = {
        "grid_spacing": 3,
        "max_per_channel": 8,
        "prominence": 0.01,
        "min_separation": 3,
    }
    action.anchor_channel_weights = {
        k: 1.0
        for k in ACTION_CHANNEL_NAMES
        if k not in {"eyeBlinkLeft", "eyeBlinkRight"}
    }
    action.activity_quantile = 0.95
    action.activity_alpha, action.activity_beta = 0.2, 0.8
    training.loss_calibration = {
        "enabled": True,
        "asset_path": str(asset),
        "splits_file": str(splits),
        "spans": [1, 2, 4],
        "quantile": 0.95,
    }
    training.transformer.batch_size = 2
    training.transformer.splits_file = str(splits)
    training.data_dir = str(data_root)
    training.log_interval = 1
    model_cfg = {
        "n_blendshape": 52,
        "latent_dim": 8,
        "codebook_size": 8,
        "commitment_cost": 0.25,
        "ema_decay": 0.99,
        "ema_epsilon": 1e-5,
        "activation": "gelu",
    }
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "training": training,
            "model": model_cfg,
            "data": {
                "seq_len": 90,
                "stride": 45,
                "fps": 30,
                "max_words": 200,
                "audio_feature_dim": 1280,
                "audio_feature_fps": 50.0,
                "max_cached_clips": 1,
                "synthetic": {"enabled": False},
                "missing_evidence": {"enabled": True},
            },
        }
    )
    ds = MultimodalDataset(
        str(data_root),
        ["train", "val"],
        missing_evidence=MissingEvidenceSettings(enabled=True),
        max_cached_clips=1,
    )
    prepare_stage2_dataset(ds, cfg)
    torch.manual_seed(13)
    vq = VQVAE(OmegaConf.create(model_cfg)).eval().requires_grad_(False)
    return cfg, ds, vq


@pytest.fixture
def prepared(tmp_path):
    return fixture_config(tmp_path)


def batch_for(
    ds: MultimodalDataset, indices: list[int] | None = None
) -> dict[str, Any]:
    return dict(
        multimodal_collate(
            [ds[i] for i in (indices if indices is not None else range(len(ds)))]
        )
    )


def test_main_target_components_gradient_masks_and_frozen_vq(prepared) -> None:
    cfg, ds, vq = prepared
    batch = batch_for(ds)
    logits = torch.randn(len(ds), 30, 8, requires_grad=True)
    captures = []
    hook = vq.decoder.register_forward_hook(
        lambda module, args, output: captures.append(output)
    )
    objective: Stage2Objective = ds.stage2_sources.objective
    components, _ = objective(logits, batch, vq, 1.0)
    for key in ("change", "anchors", "blink", "ce"):
        gradient = torch.autograd.grad(components[key], logits, retain_graph=True)[0]
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    decoder_grad = torch.autograd.grad(
        components["total"], captures[0], retain_graph=True
    )[0]
    assert decoder_grad[..., 0].count_nonzero() == 0
    assert decoder_grad[-1, 72:].count_nonzero() == 0
    components["total"].backward()
    assert all(p.grad is None for p in vq.parameters())
    assert logits.grad is not None
    assert logits.grad[-1, 24:].count_nonzero() == 0
    assert logits.grad[-1, :24].abs().sum() > 0
    hook.remove()
    # 改变原始 GT 中未被离散码重建表示的动作，不能被 CE 掩盖。
    assert components["anchors"] > 0


def test_only_blink_channels_leave_general_action_path(prepared) -> None:
    _, ds, vq = prepared
    batch = batch_for(ds)
    captured = []
    hook = vq.decoder.register_forward_hook(
        lambda module, args, out: captured.append(out)
    )
    logits = torch.randn(len(ds), 30, 8, requires_grad=True)
    components, _ = ds.stage2_sources.objective(logits, batch, vq, 1.0)
    gradient = torch.autograd.grad(
        components["change"] + components["anchors"], captured[0], retain_graph=True
    )[0]
    for name in ("_neutral", "eyeBlinkLeft", "eyeBlinkRight"):
        assert gradient[..., BLENDSHAPE_NAMES.index(name)].count_nonzero() == 0
    for name in ("eyeSquintLeft", "eyeWideRight", "jawOpen"):
        assert gradient[..., BLENDSHAPE_NAMES.index(name)].abs().sum() > 0
    blink_grad = torch.autograd.grad(components["blink"], captured[0])[0]
    others = [
        i
        for i, name in enumerate(BLENDSHAPE_NAMES)
        if name not in {"eyeBlinkLeft", "eyeBlinkRight"}
    ]
    assert blink_grad[..., others].count_nonzero() == 0
    hook.remove()


@pytest.mark.parametrize("key", ["change", "anchors", "blink", "ce"])
def test_independent_component_switches(prepared, key) -> None:
    _, ds, vq = prepared
    objective = ds.stage2_sources.objective
    objective.weights = {name: float(name == key) for name in objective.weights}
    logits = torch.randn(len(ds), 30, 8, requires_grad=True)
    values, _ = objective(logits, batch_for(ds), vq, 1.0)
    torch.testing.assert_close(values["total"], values[key])
    assert torch.autograd.grad(values["total"], logits)[0].abs().sum() > 0
    if key == "blink":
        objective.settings["blink"]["enabled"] = False
        values, _ = objective(logits, batch_for(ds), vq, 1.0)
        assert values["total"] == 0
        assert torch.autograd.grad(values["total"], logits)[0].count_nonzero() == 0


@pytest.mark.parametrize(
    "field",
    [
        "start_frame",
        "clip_id",
        "valid_frames",
        "valid_codes",
        "blendshape",
        "direct_frame_mask",
        "change_endpoint_weights",
    ],
)
def test_source_identity_and_evidence_cannot_be_forged(prepared, field) -> None:
    _, ds, vq = prepared
    batch = batch_for(ds)
    if field == "clip_id":
        batch[field][0] = "missing-source"
    elif field in {"direct_frame_mask"}:
        batch[field][0, 0] = False
    elif field in {"blendshape", "change_endpoint_weights"}:
        batch[field][0, 0] = 0.9
    else:
        batch[field][0] += 1
    with pytest.raises((ValueError, KeyError)):
        ds.stage2_sources.objective(
            torch.randn(len(ds), 30, 8, requires_grad=True), batch, vq, 1.0
        )


def test_invalid_codes_and_logits_do_not_change_valid_loss(prepared) -> None:
    _, ds, vq = prepared
    batch = batch_for(ds)
    logits = torch.randn(len(ds), 30, 8, requires_grad=True)
    values, _ = ds.stage2_sources.objective(logits, batch, vq, 1.0)
    modified = logits.detach().clone()
    modified[-1, 24:] = float("nan")
    changed = copy.deepcopy(batch)
    changed["codes"][-1, 24:] = 999
    actual, _ = ds.stage2_sources.objective(modified.requires_grad_(), changed, vq, 1.0)
    for key in values:
        torch.testing.assert_close(values[key], actual[key])


class FixtureGenerator(nn.Module):
    """用可训练 logits 和真实 VQ 解码器隔离外部音文编码器。"""

    def __init__(self, vq: VQVAE) -> None:
        super().__init__()
        self.vqvae = vq
        self.logits = nn.Parameter(torch.randn(1, 30, 8))

    def train(self, mode: bool = True):
        super().train(mode)
        self.vqvae.eval()
        return self

    def forward(
        self,
        audio: torch.Tensor,
        text: list[str],
        timestamps: torch.Tensor,
        codes: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {"logits": self.logits.expand(len(codes), -1, -1)}

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return self.vqvae.decode_from_codes(codes)


def test_actual_train_and_evaluate_use_components_and_global_statistics(
    prepared, tmp_path
) -> None:
    cfg, ds, vq = prepared
    model = FixtureGenerator(vq)
    before = model.logits.detach().clone()
    optimizer = torch.optim.AdamW([model.logits], lr=0.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    with SummaryWriter(str(tmp_path / "tb")) as writer:
        metrics, step = train_epoch(
            cast(Any, model),
            DataLoader(ds, batch_size=2, collate_fn=multimodal_collate),
            optimizer,
            scheduler,
            torch.device("cpu"),
            cfg,
            writer,
            0,
        )
    assert step == 2
    assert not torch.equal(before, model.logits)
    assert all(
        key in metrics
        for key in ("change", "anchors", "blink_event", "blink_ordinary", "ce")
    )
    cfg.training.transformer.batch_size = 1
    first = evaluate(cast(Any, model), ds, torch.device("cpu"), cfg)
    cfg.training.transformer.batch_size = 3
    second = evaluate(cast(Any, model), ds, torch.device("cpu"), cfg)
    for key in ("loss", "change", "anchors", "blink", "ce"):
        assert first[key] == pytest.approx(second[key], rel=1e-5, abs=1e-6)
    assert all(p.grad is None for p in vq.parameters())


def test_actual_build_data_requires_context_and_builds_planned_sources(
    prepared, tmp_path
) -> None:
    cfg, _, _ = prepared
    with pytest.raises(ValueError, match="Context|manifest"):
        build_data(cfg)
    freeze_context_fixture(cfg, tmp_path)
    train, val, test = build_data(cfg)
    assert isinstance(train, MultimodalDataset)
    assert train.stage2_sources is not None
    assert len(train) == 3 and len(val) == 1 and len(test) == 1


@pytest.mark.parametrize("state", ["pass", "fail", "insufficient_evidence"])
def test_actual_vq_startup_gate_recomputes_three_states(tmp_path, state) -> None:
    from tests.test_vqvae_admission import _fixture

    manifest, asset = _fixture(tmp_path)
    if state == "fail":
        manifest["protocol"]["blink"]["max_amplitude_error"] = 0
    if state == "insufficient_evidence":
        manifest["protocol"]["quality"]["blink_min_clips"] = 2
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    cfg = OmegaConf.create(
        {
            "model": manifest["model"],
            "training": {
                "output_dir": str(tmp_path / "out"),
                "transformer": {
                    "vqvae_checkpoint": manifest["checkpoint"]["path"],
                    "vq_gate": {"manifest": str(path), "sha256": asset(path)["sha256"]},
                },
            },
        }
    )
    if state == "pass":
        cache = require_vq_admission(cfg)
        assert cache["checkpoint_sha256"] == manifest["checkpoint"]["sha256"]
        with pytest.raises(ValueError, match="缺少"):
            require_cache_binding(cache, tmp_path, ["absent"])
        cfg.training.transformer.vq_gate.sha256 = "0" * 64
        with pytest.raises(ValueError, match="指纹"):
            require_vq_admission(cfg)
    else:
        with pytest.raises(ValueError, match=state):
            require_vq_admission(cfg)


def test_resume_cannot_replace_admitted_vq_parameters_or_buffers(prepared) -> None:
    from src.training.stage2_admission import require_resume_vq_binding

    _, _, vq = prepared
    state = {f"vqvae.{key}": value.clone() for key, value in vq.state_dict().items()}
    require_resume_vq_binding(vq, state)
    key = next(k for k in state if "codebook" in k)
    state[key] = state[key] + 0.01
    with pytest.raises(ValueError, match="resume"):
        require_resume_vq_binding(vq, state)
    state.pop(key)
    with pytest.raises(ValueError, match="resume"):
        require_resume_vq_binding(vq, state)


def test_no_evidence_gives_zero_action_gradient_but_preserves_ce(prepared) -> None:
    cfg, ds, vq = prepared
    source = ds.stage2_sources["val"]
    from src.training.stage2_supervision import build_stage2_source

    replacement = build_stage2_source(
        source.truth.numpy(),
        ["unknown"] * len(source.truth),
        ds.stage2_sources.candidate,
        ds.stage2_sources.activity,
        ds.stage2_sources.anchors,
        window_length=90,
        stride=45,
    )
    objective = Stage2Objective(
        ds.stage2_sources.settings,
        ds.stage2_sources.calibration,
        "0.95",
        {"val": replacement},
    )
    batch = batch_for(ds, [len(ds) - 1])
    batch["direct_frame_mask"].zero_()
    batch["change_endpoint_weights"].zero_()
    logits = torch.randn(1, 30, 8, requires_grad=True)
    components, _ = objective(logits, batch, vq, 1.0)
    for key in ("change", "anchors", "blink"):
        assert components[key] == 0
        assert (
            torch.autograd.grad(components[key], logits, retain_graph=True)[
                0
            ].count_nonzero()
            == 0
        )
    assert components["ce"] > 0


def test_vq_requires_frozen_eval_and_valid_temperature(prepared) -> None:
    _, ds, vq = prepared
    objective = ds.stage2_sources.objective
    batch = batch_for(ds)
    logits = torch.randn(len(ds), 30, 8, requires_grad=True)
    vq.train()
    with pytest.raises(ValueError, match="冻结"):
        objective(logits, batch, vq, 1.0)
    vq.eval()
    with pytest.raises(ValueError, match="temperature"):
        objective(logits, batch, vq, float("nan"))
    next(vq.parameters()).requires_grad_(True)
    with pytest.raises(ValueError, match="冻结"):
        objective(logits, batch, vq, 1.0)


@pytest.mark.parametrize(
    "variant",
    [
        "exact",
        "shifted",
        "missing_eye",
        "explicit_none",
        "unknown_boundary",
        "all_unknown",
        "outside_window",
        "long_closure",
        "no_recovery",
    ],
)
def test_high_level_blink_boundary_matrix(prepared, variant) -> None:
    """控制解码器前向输出，同时保留真实解码器 Jacobian，逐项检查高层归属。"""
    from tests.test_stage2_blink import config
    from scripts.experiments.blink_candidate_v2.fixtures import fixture
    from scripts.experiments.blink_candidate_v4.candidate import (
        BlinkDenseOriginalTimeCandidate as Reference,
    )
    from src.training.stage2_supervision import build_stage2_source

    _, ds, vq = prepared
    cfg = config()
    gt, initial, statuses = fixture(variant, cfg)
    gt, initial = gt.astype(np.float32), initial.astype(np.float32)
    source = build_stage2_source(
        gt,
        statuses,
        cfg["candidate"],
        ds.stage2_sources.activity,
        ds.stage2_sources.anchors,
        window_length=90,
        stride=45,
    )
    objective = Stage2Objective(
        ds.stage2_sources.settings,
        ds.stage2_sources.calibration,
        "0.95",
        {"val": source},
    )
    batch = batch_for(ds, [len(ds) - 1])
    batch["blendshape"][0, :72] = torch.from_numpy(gt)
    batch["direct_frame_mask"][0, :72] = source.reliable
    batch["change_endpoint_weights"][0, :72] = source.endpoints
    fixed = torch.nn.functional.pad(torch.from_numpy(initial), (0, 0, 0, 18))[None]
    hook = vq.decoder.register_forward_hook(
        lambda module, args, out: fixed + (out - out.detach())
    )
    logits = torch.randn(1, 30, 8, requires_grad=True)
    components, _ = objective(logits, batch, vq, 1.0)
    reference = Reference(gt, statuses, cfg["candidate"])(torch.from_numpy(initial))[
        "total"
    ]
    torch.testing.assert_close(components["blink"], reference)
    grad = torch.autograd.grad(components["blink"], logits)[0]
    assert torch.isfinite(grad).all()
    if variant in {"exact", "explicit_none", "all_unknown", "unknown_boundary"}:
        assert reference == 0
    else:
        assert reference > 0 and grad.abs().sum() > 0
    hook.remove()


def test_overlong_support_is_removed_from_actual_dataset_plan(prepared) -> None:
    from src.training.stage2_supervision import build_stage2_source

    _, ds, vq = prepared
    gt = np.full((300, 52), 0.05, dtype=np.float32)
    eyes = [BLENDSHAPE_NAMES.index(n) for n in ("eyeBlinkLeft", "eyeBlinkRight")]
    gt[80:210, eyes] = 0.9
    source = build_stage2_source(
        gt,
        ["reliable"] * 300,
        ds.stage2_sources.candidate,
        ds.stage2_sources.activity,
        ds.stage2_sources.anchors,
        window_length=90,
        stride=45,
    )
    assert source.plan.isolated_events and source.plan.isolated_windows
    for window in source.plan.windows:
        assert all(
            window.end_frame <= item.start_frame or window.start_frame >= item.end_frame
            for item in source.plan.isolated_events
        )
    # 本例源级支持覆盖整个片段；空计划不能被误当成成功训练样本。
    assert not source.plan.windows
    with pytest.raises(ValueError, match="无可训练窗口"):
        Stage2Objective(
            ds.stage2_sources.settings,
            ds.stage2_sources.calibration,
            "0.95",
            {"isolated": source},
        )
    sources = {"isolated": source, "val": ds.stage2_sources["val"]}
    objective = Stage2Objective(
        ds.stage2_sources.settings, ds.stage2_sources.calibration, "0.95", sources
    )
    result, _ = objective(
        torch.randn(1, 30, 8, requires_grad=True), batch_for(ds, [len(ds) - 1]), vq, 1.0
    )
    assert objective.source_count == 1
    assert torch.isfinite(result["total"])


def test_unencoded_source_tail_fails_closed(prepared) -> None:
    cfg, ds, _ = prepared
    path = ds.data_dir / "val" / "val_blendshape.npy"
    gt = np.load(path)[:-1]
    np.save(path, gt)
    write_blendshape_evidence(
        path, statuses=["reliable"] * len(gt), reasons=["TEST ONLY"] * len(gt)
    )
    tail_ds = MultimodalDataset(
        str(ds.data_dir),
        ["val"],
        missing_evidence=MissingEvidenceSettings(enabled=True),
    )
    with pytest.raises(ValueError, match="源尾"):
        prepare_stage2_dataset(tail_ds, cfg)


def freeze_context_fixture(
    cfg: Any, tmp_path: Path, classification: str = "none"
) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    from src.training.context_admission import freeze_context_admission

    observations = tmp_path / "observations.json"
    observations.write_text(
        json.dumps(
            {
                "schema_version": "context-observations/v1",
                "observations": [
                    {
                        "clip_id": k,
                        "classification": classification if k == "train" else "none",
                        "review_status": "unreviewed",
                        "evidence": [
                            {"code": "fixture_conflict", "detail": "TEST ONLY"}
                        ]
                        if k == "train" and classification != "none"
                        else [],
                        "impact_scope": {"fields": [], "description": "TEST ONLY"},
                        "source_files": [
                            str(Path(cfg.training.data_dir) / k / f"{k}_summary.json")
                        ],
                        "split": k,
                    }
                    for k in ("train", "val", "test")
                ],
            }
        )
    )
    criteria = tmp_path / "criteria.json"
    criteria.write_text(
        json.dumps(
            {
                "criteria_version": "TEST ONLY",
                "failure_rate": {
                    "metric": "unresolved_fraction",
                    "threshold": 0.5,
                    "comparison": "gt",
                },
                "systemic_evidence_codes": [],
            }
        )
    )
    decision = freeze_context_admission(
        round_id="TEST ONLY",
        splits_path=Path(cfg.training.transformer.splits_file),
        observations_path=observations,
        criteria_path=criteria,
        output_dir=tmp_path / "context",
    )
    cfg.training.transformer.context_gate.manifest = str(decision.manifest_path)


def full_startup_config(tmp_path: Path):
    """微型真实模型类 + 文件级 Context/VQ/标定资产；外部 BERT 在调用处 mock。"""
    from tests.test_vqvae_admission import _fixture
    from tests.test_train_transformer import MODEL_CFG
    from src.data.fingerprints import file_sha256

    cfg, _, _ = fixture_config(tmp_path)
    admit = tmp_path / "admission-input"
    admit.mkdir()
    manifest, asset = _fixture(admit)
    cfg.model = OmegaConf.merge(MODEL_CFG, manifest["model"])
    assert isinstance(cfg.model, DictConfig)
    cfg.model.d_model = 16
    for group in ("audio_encoder", "text_encoder", "alignment", "fusion"):
        cfg.model[group].d_model = 16
    cfg.model.fusion.n_layers = 1
    cfg.model.fusion.n_heads = 2
    cfg.model.fusion.dim_ff = 32
    cfg.training.device = "cpu"
    cfg.training.output_dir = str(tmp_path / "run")
    cfg.training.checkpoint_dir = str(tmp_path / "checkpoints")
    cfg.training.num_workers = 0
    cfg.training.transformer.epochs = 1
    cfg.training.transformer.generate_smoke_interval = 0
    cfg.training.transformer.vqvae_checkpoint = manifest["checkpoint"]["path"]
    vq = VQVAE(cfg.model).eval()
    vq.load_state_dict(torch.load(manifest["checkpoint"]["path"], weights_only=True))
    cache_path = Path(manifest["cache_manifest"]["path"])
    cache = json.loads(cache_path.read_text())
    for name in ("train", "val", "test"):
        gt_path = Path(cfg.training.data_dir) / name / f"{name}_blendshape.npy"
        codes_path = gt_path.with_name(f"{name}_codes.npy")
        with torch.no_grad():
            codes = vq.encode(torch.from_numpy(np.load(gt_path))[None])[0].numpy()
        np.save(codes_path, codes)
        cache["clips"][name] = {
            "ground_truth_sha256": file_sha256(gt_path),
            "codes_sha256": file_sha256(codes_path),
        }
    cache_path.write_text(json.dumps(cache))
    manifest["cache_manifest"] = asset(cache_path)
    path = admit / "manifest.json"
    path.write_text(json.dumps(manifest))
    cfg.training.transformer.vq_gate = {
        "manifest": str(path),
        "sha256": file_sha256(path),
    }
    freeze_context_fixture(cfg, tmp_path)
    return cfg


def test_complete_startup_updates_tiny_model_and_rejects_resume_vq_change(
    tmp_path,
) -> None:
    from unittest.mock import patch
    from tests.test_train_transformer import _FakeBert, _FakeTokenizer
    from src.training.train_transformer import run

    cfg = full_startup_config(tmp_path)
    with (
        patch("transformers.AutoModel.from_pretrained", return_value=_FakeBert()),
        patch(
            "transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()
        ),
    ):
        run(cfg)
        path = (
            Path(cfg.training.checkpoint_dir) / "transformer" / "checkpoint_epoch_1.pt"
        )
        state = torch.load(path, weights_only=True)
        assert state["epoch"] == 1
        assert all(
            k in state["val_metrics"] for k in ("change", "anchors", "blink", "ce")
        )
        assert (Path(cfg.training.output_dir) / "stage2_source_plans.json").is_file()
        expected = torch.load(
            cfg.training.transformer.vqvae_checkpoint, weights_only=True
        )
        for k, v in expected.items():
            torch.testing.assert_close(state["model_state_dict"][f"vqvae.{k}"], v)
        key = next(
            k
            for k in state["model_state_dict"]
            if k.startswith("vqvae.") and "codebook" in k
        )
        state["model_state_dict"][key] += 0.01
        bad = tmp_path / "bad-resume.pt"
        torch.save(state, bad)
        cfg.training.resume = str(bad)
        cfg.training.transformer.epochs = 2
        with pytest.raises(ValueError, match="resume"):
            run(cfg)
        assert not path.with_name("checkpoint_epoch_2.pt").exists()


@pytest.mark.parametrize(
    "failure",
    [
        "cache_codes",
        "vq_missing",
        "context_drift",
        "unfrozen_weights",
        "confirmed_conflict",
        "evidence_backed_suspicion",
    ],
)
def test_complete_startup_blocks_before_optimizer_update(
    tmp_path, monkeypatch, failure
) -> None:
    from src.training import train_transformer

    cfg = full_startup_config(tmp_path)
    if failure == "cache_codes":
        path = Path(cfg.training.data_dir) / "val" / "val_codes.npy"
        np.save(path, np.ones(24, dtype=np.int64))
    elif failure == "vq_missing":
        cfg.training.transformer.vq_gate.manifest = None
    elif failure == "context_drift":
        path = Path(cfg.training.data_dir) / "val" / "val_summary.json"
        path.write_text("{}")
    elif failure in {"confirmed_conflict", "evidence_backed_suspicion"}:
        freeze_context_fixture(cfg, tmp_path / "blocked-context", failure)
    else:
        cfg.training.transformer.action_supervision.weights.change = None

    def forbidden(*args, **kwargs):
        pytest.fail("failure gate reached optimizer creation")

    monkeypatch.setattr(train_transformer, "build_optimizer", forbidden)
    with pytest.raises((ValueError, TypeError)):
        train_transformer.run(cfg)
