"""VQ-VAE 准入通过现有验收入口运行；仅使用合成协议。"""

import hashlib
import json

import pytest

from scripts.verify_inference import main


def _args(path, out):
    return [
        "--vqvae-admission",
        str(path),
        "--vqvae-admission-sha256",
        hashlib.sha256(path.read_bytes()).hexdigest(),
        "--out",
        str(out),
    ]


def test_admission_requires_frozen_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"version": "fixture"}))
    with pytest.raises(ValueError, match="协议"):
        main(_args(path, tmp_path / "out"))


def _fixture(tmp_path, blink_frame=12):
    import hashlib

    import numpy as np
    import torch
    from omegaconf import OmegaConf

    from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
    from src.data.blink_references import (
        BlinkDetectionSettings,
        build_blink_source_reference,
        write_blink_source_reference,
    )
    from src.data.missing_evidence import write_blendshape_evidence
    from src.models.vq_vae import VQVAE

    def asset(path):
        return {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    model_cfg = dict(
        n_blendshape=52,
        latent_dim=8,
        codebook_size=8,
        commitment_cost=0.25,
        ema_decay=0.99,
        ema_epsilon=0.00001,
        activation="gelu",
    )
    torch.manual_seed(0)
    model = VQVAE(OmegaConf.create(model_cfg)).eval()
    checkpoint = tmp_path / "weights.pt"
    torch.save(model.state_dict(), checkpoint)
    gt = np.full((30, 52), 0.49, dtype=np.float32)
    gt[:, BLENDSHAPE_NAMES.index("jawOpen")] = [0.4, 0.6] * 15
    gt[blink_frame, BLENDSHAPE_NAMES.index("eyeBlinkLeft")] = 0.52
    gt_path = tmp_path / "fixture_blendshape.npy"
    np.save(gt_path, gt)
    ev = write_blendshape_evidence(
        gt_path, statuses=["reliable"] * 30, reasons=["detected"] * 30
    )
    source = build_blink_source_reference(
        clip_id="fixture",
        sequence=gt,
        evidence_statuses=["reliable"] * 30,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.503,
            pair_tolerance_frames=0,
            plateau_atol=0.0,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="fixture-blink-v1",
    )
    blink = write_blink_source_reference(gt_path, source)
    with torch.no_grad():
        codes = model.encode(torch.from_numpy(gt)[None])[0].numpy()
    code_path = tmp_path / "codes.npy"
    np.save(code_path, codes)
    cache = tmp_path / "cache.json"
    cache.write_text(
        json.dumps(
            {
                "schema_version": "vqvae-code-cache-v1",
                "version": "fixture-cache-v1",
                "extraction_version": "fixture-extractor-v1",
                "checkpoint_sha256": asset(checkpoint)["sha256"],
                "clips": {
                    "fixture": {
                        "ground_truth_sha256": asset(gt_path)["sha256"],
                        "codes_sha256": asset(code_path)["sha256"],
                    }
                },
            }
        )
    )
    applicability = {
        "mouth_ranges": [[0, 30]],
        "static_ranges": [[0, 30]],
        "mouth_evidence": {"source": "synthetic", "version": "v1"},
        "static_evidence": {"source": "synthetic", "version": "v1"},
    }
    from scripts.verify_inference import ARTIFACT_SUFFIXES, ClipRef, input_fingerprints

    for suffix in ARTIFACT_SUFFIXES:
        path = tmp_path / f"fixture{suffix}"
        if not path.exists():
            path.write_bytes(b"TEST ONLY fixture")
    (tmp_path / "transcript.txt").write_text("TEST ONLY", encoding="utf-8")
    clip_ref = ClipRef("fixture", "etk", "B1", tmp_path, tmp_path, 1.0)
    sample_path = tmp_path / "sample.json"
    sample_path.write_text(
        json.dumps(
            {
                "sample_version": "fixture-v1",
                "clips": [
                    {
                        "clip_id": "fixture",
                        **applicability,
                        "evidence_version": "TEST ONLY",
                        "input_fingerprints": input_fingerprints(clip_ref),
                    }
                ],
            }
        )
    )
    quality = dict(
        version="fixture-v1",
        sample_manifest=str(sample_path),
        sample_sha256=asset(sample_path)["sha256"],
        generation_mode="isolated",
        mouth_channels=["jawOpen"],
        mouth_min_gt_change=0.01,
        mouth_max_change_error=1.0,
        mouth_max_position_error=1.0,
        static_channels=["jawOpen"],
        static_long_span=2,
        static_max_short_change=1.0,
        static_max_long_change=1.0,
        blink_max_penalty=1.0,
        mouth_min_clips=1,
        mouth_min_units=1,
        blink_min_clips=1,
        blink_min_units=1,
        static_min_clips=1,
        static_min_units=1,
    )
    protocol = {
        "version": "fixture-only",
        "quality": quality,
        "blink": {
            "max_peak_error_frames": 2,
            "max_amplitude_error": 1.0,
            "max_closing_mae": 1.0,
            "max_recovery_mae": 1.0,
            "max_frame_mae": 1.0,
            "max_false_closure_frames": 60,
        },
        "anchors": {
            "grid_spacing": 1,
            "max_per_channel": 4,
            "prominence": 0.01,
            "min_separation": 1,
        },
        "anchor_channel_weights": {name: 1.0 for name in ACTION_CHANNEL_NAMES},
        "activity": {
            "spans": [1],
            "reference": {"1": {name: 0.1 for name in ACTION_CHANNEL_NAMES}},
            "floor": 0.01,
            "alpha": 0.2,
            "beta": 0.8,
        },
    }
    manifest = {
        "version": "fixture-manifest-v1",
        "protocol": protocol,
        "model": model_cfg,
        "checkpoint": asset(checkpoint),
        "cache_manifest": asset(cache),
        "clips": [
            {
                "clip_id": "fixture",
                "ground_truth": asset(gt_path),
                "blink_reference": asset(blink),
                "blink_rule_version": "fixture-blink-v1",
                "evidence": asset(ev),
                "evidence_rule_version": "ack-missing-supervision-1029/p25-v1",
                "codes": asset(code_path),
            }
        ],
    }
    return manifest, asset


def test_admission_real_model_three_states_and_bound_assets(tmp_path):
    manifest, asset = _fixture(tmp_path)
    path = tmp_path / "manifest.json"
    out = tmp_path / "out"

    def run():
        path.write_text(json.dumps(manifest))
        code = main(_args(path, out))
        return code, json.loads((out / "vqvae_admission.json").read_text())

    code, report = run()
    assert code == 0, report["clips"][0]["quality"]
    assert report["status"] == "pass"
    panel = report["clips"][0]["diagnostics"]
    assert len(panel["action"]["channel_mae"]) == 51
    assert "_neutral" not in panel["action"]["channel_mae"]
    assert panel["internal_metrics"]["ce"] is None
    assert panel["decoder"]["decode_from_codes_max_difference"] < 1e-6
    manifest["protocol"]["blink"]["max_peak_error_frames"] = 0
    manifest["protocol"]["blink"]["max_amplitude_error"] = 0
    code, report = run()
    assert code == 1 and report["status"] == "fail"
    manifest["protocol"]["blink"]["max_amplitude_error"] = 1
    manifest["protocol"]["blink"]["max_peak_error_frames"] = 2
    manifest["protocol"]["quality"]["blink_min_clips"] = 2
    code, report = run()
    assert code == 1 and report["status"] == "insufficient_evidence"
    manifest["cache_manifest"] = {"path": str(tmp_path / "missing"), "sha256": "0" * 64}
    with pytest.raises(FileNotFoundError, match="缓存版本"):
        run()


@pytest.mark.parametrize(
    "asset_name, label",
    [
        ("checkpoint", "权重"),
        ("blink_reference", "眨眼参照"),
        ("cache_manifest", "缓存版本"),
    ],
)
def test_admission_missing_required_assets(tmp_path, asset_name, label):
    manifest, _ = _fixture(tmp_path)
    target = (
        manifest
        if asset_name in {"checkpoint", "cache_manifest"}
        else manifest["clips"][0]
    )
    target[asset_name] = {"path": str(tmp_path / "absent"), "sha256": "0" * 64}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(FileNotFoundError, match=label):
        main(_args(path, tmp_path / "out"))


def test_admission_rejects_unbound_or_changed_cache(tmp_path):
    manifest, asset = _fixture(tmp_path)
    path = tmp_path / "manifest.json"
    cache_path = tmp_path / "cache.json"
    cache = json.loads(cache_path.read_text())
    del cache["checkpoint_sha256"]
    cache_path.write_text(json.dumps(cache))
    manifest["cache_manifest"] = asset(cache_path)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="缓存版本"):
        main(_args(path, tmp_path / "out"))


def test_stage1_rejects_original_time_shift(tmp_path):
    manifest, _ = _fixture(tmp_path, blink_frame=13)
    manifest["protocol"]["blink"]["max_peak_error_frames"] = 0
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    out = tmp_path / "out"
    assert main(_args(path, out)) == 1
    blink = json.loads((out / "vqvae_admission.json").read_text())["clips"][0][
        "quality"
    ]["blink"]
    assert blink["semantics"] == "stage1_original_time"
    assert blink["status"] == "fail"
    assert blink["events"][0]["peak_error_frames"] > 0


def test_diagnostic_preserves_training_flags_and_ema(tmp_path):
    import numpy as np
    import torch
    from omegaconf import DictConfig, OmegaConf

    from src.inference.vqvae_admission import diagnose_reconstruction
    from src.models.vq_vae import VQVAE

    manifest, _ = _fixture(tmp_path)
    model_config = OmegaConf.create(manifest["model"])
    assert isinstance(model_config, DictConfig)
    model = VQVAE(model_config)
    model.load_state_dict(torch.load(manifest["checkpoint"]["path"], weights_only=True))
    model.train()
    model.encoder.eval()
    flags = [module.training for module in model.modules()]
    before = {name: value.clone() for name, value in model.state_dict().items()}
    gt = np.load(manifest["clips"][0]["ground_truth"]["path"])
    with torch.enable_grad():
        prediction, panel = diagnose_reconstruction(
            model, gt, np.ones(len(gt), dtype=bool), manifest["protocol"]
        )
    assert prediction.shape == gt.shape
    assert panel["internal_metrics"]["commitment"] >= 0
    assert [module.training for module in model.modules()] == flags
    assert all(
        torch.equal(before[name], value) for name, value in model.state_dict().items()
    )


@pytest.mark.parametrize(
    "field, capability",
    [("mouth_max_change_error", "mouth"), ("static_max_short_change", "static")],
)
def test_each_capability_can_independently_block_admission(tmp_path, field, capability):
    manifest, _ = _fixture(tmp_path)
    manifest["protocol"]["quality"][field] = 0.0
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    out = tmp_path / "out"
    assert main(_args(path, out)) == 1
    report = json.loads((out / "vqvae_admission.json").read_text())
    assert report["coverage"][capability]["status"] == "fail"
    assert report["stage2_admitted"] is False


def test_neutral_decoder_change_does_not_change_action_score(tmp_path):
    import torch

    from src.blendshape import BLENDSHAPE_NAMES

    manifest, asset = _fixture(tmp_path)
    path = tmp_path / "manifest.json"
    out = tmp_path / "out"

    def run():
        path.write_text(json.dumps(manifest))
        assert main(_args(path, out)) == 0
        return json.loads((out / "vqvae_admission.json").read_text())["clips"][0]

    before = run()
    checkpoint = tmp_path / "weights.pt"
    weights = torch.load(checkpoint, weights_only=True)
    weights["decoder.tail.0.bias"][BLENDSHAPE_NAMES.index("_neutral")] += 4
    torch.save(weights, checkpoint)
    manifest["checkpoint"] = asset(checkpoint)
    cache_path = tmp_path / "cache.json"
    cache = json.loads(cache_path.read_text())
    cache["checkpoint_sha256"] = manifest["checkpoint"]["sha256"]
    cache_path.write_text(json.dumps(cache))
    manifest["cache_manifest"] = asset(cache_path)
    after = run()
    assert before["quality"] == after["quality"]
    assert before["diagnostics"]["action"] == after["diagnostics"]["action"]


def test_admission_rejects_stale_blink_reference(tmp_path):
    import numpy as np

    manifest, asset = _fixture(tmp_path)
    gt_path = tmp_path / "fixture_blendshape.npy"
    gt = np.load(gt_path)
    gt[12, 0] = 0.7
    np.save(gt_path, gt)
    manifest["clips"][0]["ground_truth"] = asset(gt_path)
    sample_path = tmp_path / "sample.json"
    sample = json.loads(sample_path.read_text())
    sample["clips"][0]["input_fingerprints"]["_blendshape.npy"] = asset(gt_path)[
        "sha256"
    ]
    sample_path.write_text(json.dumps(sample))
    manifest["protocol"]["quality"]["sample_sha256"] = asset(sample_path)["sha256"]
    cache_path = tmp_path / "cache.json"
    cache = json.loads(cache_path.read_text())
    cache["clips"]["fixture"]["ground_truth_sha256"] = asset(gt_path)["sha256"]
    cache_path.write_text(json.dumps(cache))
    manifest["cache_manifest"] = asset(cache_path)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="眨眼参照"):
        main(_args(path, tmp_path / "out"))


def test_mouth_position_floor_is_consumed_by_stage1_admission(tmp_path):
    manifest, _ = _fixture(tmp_path)
    manifest["protocol"]["quality"]["mouth_max_position_error"] = 0.0
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    out = tmp_path / "out"
    assert main(_args(path, out)) == 1
    report = json.loads((out / "vqvae_admission.json").read_text())
    assert report["coverage"]["mouth"]["status"] == "fail"
    assert report["clips"][0]["quality"]["mouth"]["position_error"] > 0


def test_admission_rejects_cache_content_even_with_matching_manifest(tmp_path):
    import numpy as np

    manifest, asset = _fixture(tmp_path)
    codes_path = tmp_path / "codes.npy"
    codes = np.load(codes_path)
    codes[0] = (codes[0] + 1) % 8
    np.save(codes_path, codes)
    manifest["clips"][0]["codes"] = asset(codes_path)
    cache_path = tmp_path / "cache.json"
    cache = json.loads(cache_path.read_text())
    cache["clips"]["fixture"]["codes_sha256"] = asset(codes_path)["sha256"]
    cache_path.write_text(json.dumps(cache))
    manifest["cache_manifest"] = asset(cache_path)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    before = codes_path.read_bytes()
    with pytest.raises(ValueError, match="离散码缓存与权重及 GT 不一致"):
        main(_args(path, tmp_path / "out"))
    assert codes_path.read_bytes() == before


def test_admission_manifest_hash_must_be_frozen(tmp_path):
    manifest, _ = _fixture(tmp_path)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    args = _args(path, tmp_path / "out")
    args[3] = "0" * 64
    with pytest.raises(ValueError, match="清单 SHA256"):
        main(args)


@pytest.mark.parametrize("key", ["_blendshape.npy", "evidence"])
@pytest.mark.parametrize("bad", ["stale", "missing"])
def test_admission_rejects_unbound_quality_sample_inputs(tmp_path, key, bad):
    manifest, asset = _fixture(tmp_path)
    sample_path = tmp_path / "sample.json"
    sample = json.loads(sample_path.read_text())
    fingerprints = sample["clips"][0]["input_fingerprints"]
    if bad == "missing":
        del fingerprints[key]
    else:
        fingerprints[key] = "0" * 64
    sample_path.write_text(json.dumps(sample))
    manifest["protocol"]["quality"]["sample_sha256"] = asset(sample_path)["sha256"]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="样本.*指纹"):
        main(_args(manifest_path, tmp_path / "out"))


def test_admission_anchor_error_reduces_channels_before_weights(tmp_path, monkeypatch):
    from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
    from src.models.vq_vae import VQVAE

    manifest, _ = _fixture(tmp_path)
    manifest["protocol"]["anchor_channel_weights"] = {
        name: (0.25 if name == "jawOpen" else 0.75 if name == "browInnerUp" else 0.0)
        for name in ACTION_CHANNEL_NAMES
    }
    original_forward = VQVAE.forward

    def fixed_errors(self, x, *args, **kwargs):
        out = original_forward(self, x, *args, **kwargs)
        reconstructed = x.clone()
        reconstructed[..., BLENDSHAPE_NAMES.index("jawOpen")] += 0.1
        reconstructed[..., BLENDSHAPE_NAMES.index("browInnerUp")] += 0.2
        out["reconstructed"] = reconstructed
        return out

    monkeypatch.setattr(VQVAE, "forward", fixed_errors)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    out_dir = tmp_path / "out"
    assert main(_args(manifest_path, out_dir)) == 0
    action = json.loads((out_dir / "vqvae_admission.json").read_text())["clips"][0][
        "diagnostics"
    ]["action"]
    assert action["anchor_channel_count"]["jawOpen"] == 4
    assert action["anchor_channel_count"]["browInnerUp"] == 2
    assert action["anchor_channel_mae"]["jawOpen"] == pytest.approx(0.1)
    assert action["anchor_channel_mae"]["browInnerUp"] == pytest.approx(0.2)
    assert action["anchor_mae"] == pytest.approx(0.175)


@pytest.mark.parametrize("bad_weights", [None, {}, {"jawOpen": 1.0}])
def test_admission_requires_frozen_anchor_channel_weights(tmp_path, bad_weights):
    manifest, _ = _fixture(tmp_path)
    manifest["protocol"]["anchor_channel_weights"] = bad_weights
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="锚点.*权重"):
        main(_args(path, tmp_path / "out"))
