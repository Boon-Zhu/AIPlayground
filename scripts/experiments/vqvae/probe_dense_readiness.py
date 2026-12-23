"""在真实数据上检查全帧原时间监督与历史卷积边界，全程不更新权重或 EMA。"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import time
import traceback
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.data.dataset import blendshape_collate
from src.training.compact_checkpoint import _data_assets
from src.training.train_vqvae import (
    _configured_anchors,
    _configured_change_supervision,
    _move_blendshape_batch,
    _stage1_batch_loss,
    build_data,
    build_model,
)

ROOT = Path(__file__).resolve().parents[3]
FROZEN_DATA = "f5c2ad673d97214533e1e1242b9c8a5619f30673ea8eee8f214f6232096cf9c7"
BAD_CLIP = "cs2_video_0036_0011"


def state_digest(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def batch_indices(dataset, batch_size, bad_index):
    """优先包含历史坏片段及真实余 1/2 帧短窗，再均匀取整个划分。"""
    selected = [] if bad_index is None else [bad_index]
    for remainder in (1, 2):
        selected.append(
            next(
                i
                for i in range(len(dataset))
                if dataset.window_valid_frames(i) < dataset.seq_len
                and dataset.window_valid_frames(i) % 3 == remainder
            )
        )
    evenly_spaced = torch.linspace(0, len(dataset) - 1, batch_size).long().tolist()
    return list(dict.fromkeys(selected + evenly_spaced))[:batch_size]


def batch_probe(model, cfg, dataset, indices, device):
    raw = blendshape_collate([dataset[i] for i in indices])
    original = raw["valid_frames"].tolist()
    batch = _move_blendshape_batch(raw, device)
    x = batch["blendshape"].detach().requires_grad_()
    batch["blendshape"] = x
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    out = model(x, valid_frames=batch["valid_frames"])
    stats = {}
    objective = _configured_change_supervision(cfg, None)
    losses = _stage1_batch_loss(
        out,
        batch,
        cfg,
        None,
        str(cfg.training.loss_calibration.quantile),
        objective,
        *_configured_anchors(cfg),
        dense_statistics=stats,
    )
    assert all(torch.isfinite(value).all() for value in losses.values())
    assert torch.isfinite(out["reconstructed"]).all()
    lengths = batch["valid_frames"]
    valid = torch.arange(x.shape[1], device=device)[None] < lengths[:, None]
    reliable = valid & batch["direct_frame_mask"] & (batch["evidence_status"] == 0)
    counts = {
        "position_count": int(reliable.sum()) * 51,
        "change_count": int((reliable[:, 1:] & reliable[:, :-1]).sum()) * 51,
        "commitment_count": int((lengths // 3).sum()),
    }
    assert all(int(stats[k]) == v for k, v in counts.items())
    losses["total"].backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    grad_norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g) for g in gradients])
    ).item()
    assert grad_norm > 0 and torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[~valid]).item() == 0
    torch.cuda.synchronize()
    return {
        "indices": indices,
        "clip_ids": raw["clip_id"],
        "window_starts": raw["start_frame"].tolist(),
        "source_lengths": original,
        "aligned_lengths": lengths.tolist(),
        "counts": counts,
        "losses": {key: value.item() for key, value in losses.items()},
        "gradient_norm_before_clip": grad_norm,
        "all_parameter_gradients_finite": True,
        "max_abs_gradient": max(g.abs().max().item() for g in gradients),
        "nonzero_tail_input_gradients": 0,
        "seconds": time.monotonic() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def boundary_probe(model, cfg, data, indices, device):
    raw = blendshape_collate([data[i] for i in indices])
    batch = _move_blendshape_batch(raw, device)
    lengths = batch["valid_frames"]
    x = batch["blendshape"].detach().requires_grad_()
    start = time.monotonic()
    out = model(x, valid_frames=lengths)
    stats = {}
    losses = _stage1_batch_loss(
        out,
        batch,
        cfg,
        None,
        str(cfg.training.loss_calibration.quantile),
        _configured_change_supervision(cfg, None),
        *_configured_anchors(cfg),
        dense_statistics=stats,
    )
    losses["total"].backward()
    valid = torch.arange(x.shape[1], device=device)[None] < lengths[:, None]
    assert torch.isfinite(x.grad).all() and not torch.count_nonzero(x.grad[~valid])
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    assert all(torch.isfinite(t).all() for t in out.values())
    corrupt = x.detach().clone()
    corrupt[~valid] = 1e6
    with torch.no_grad():
        perturbed = model(corrupt, valid_frames=lengths)
        for key in out:
            torch.testing.assert_close(perturbed[key], out[key], atol=0, rtol=0)
        legacy = model.quantizer(model.encoder(x[:1]), valid_codes=lengths[:1] // 3)[
            "commitment_loss"
        ].item()
        singles = []
        for i, n in enumerate(lengths.tolist()):
            single = model(x[i : i + 1, :n])
            rec = out["reconstructed"][i : i + 1, :n]
            delta = (rec - single["reconstructed"]).abs().max().item()
            torch.testing.assert_close(
                rec, single["reconstructed"], atol=1e-5, rtol=1e-4
            )
            assert torch.equal(
                out["code_indices"][i, : n // 3], single["code_indices"][0]
            )
            singles.append(
                {
                    "clip_id": raw["clip_id"][i],
                    "source_frames": raw["valid_frames"][i].item(),
                    "aligned_frames": n,
                    "max_reconstruction_delta_vs_alone": delta,
                    "commitment": single["commitment_loss"].item(),
                }
            )
        average = sum(s["commitment"] * s["aligned_frames"] for s in singles) / int(
            lengths.sum()
        )
        torch.testing.assert_close(
            out["commitment_loss"],
            out["commitment_loss"].new_tensor(average),
            atol=1e-6,
            rtol=1e-4,
        )
    assert singles[0]["clip_id"] == BAD_CLIP and singles[0]["source_frames"] == 72
    assert legacy > 1e8 and 0.1 < singles[0]["commitment"] < 0.3
    return {
        "mixed": singles,
        "legacy_mask_only_bad_clip_commitment": legacy,
        "fixed_bad_clip_commitment": singles[0]["commitment"],
        "mixed_commitment": out["commitment_loss"].item(),
        "perturbation_all_outputs_identical": True,
        "finite_gradients": True,
        "nonzero_tail_input_gradients": 0,
        "mixed_dense_losses": {k: v.item() for k, v in losses.items()},
        "seconds": time.monotonic() - start,
    }


def run(path, checkpoint):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(
            config_name="stage1_v3",
            overrides=["training=loss_dense_v3", "data=loss_round1"],
        )
    with (path / "resolved_config.yaml").open("x") as stream:
        stream.write(OmegaConf.to_yaml(cfg, resolve=True))
    torch.manual_seed(int(cfg.seed))
    torch.backends.cudnn.benchmark = bool(cfg.training.cudnn_benchmark)
    device = torch.device("cuda")
    result = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "model_dtype": "float32",
        "no_optimizer": True,
        "eval_mode": True,
    }
    start = time.monotonic()
    assets = _data_assets(cfg, "vqvae")
    digest = hashlib.sha256(
        json.dumps(assets, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == FROZEN_DATA
    train, val = build_data(cfg)
    result["data"] = {
        "digest": digest,
        "states": len(assets),
        "files": sum(v != "<missing>" for v in assets.values()),
        "train_val": [
            (len(ds.files), len(ds), len(ds.isolated_clips)) for ds in (train, val)
        ],
        "sha256": {
            name: hashlib.sha256(
                Path(cfg.training.data_scope[f"{name}_file"]).read_bytes()
            ).hexdigest()
            for name in ("splits", "scope")
        },
        "elapsed_seconds": time.monotonic() - start,
    }
    assert result["data"]["train_val"] == [(21741, 56075, 0), (2826, 7246, 0)]
    splits = [("train", train), ("val", val)]
    bad_ds, bad_index = next(
        (ds, i)
        for _, ds in splits
        for i, (file_index, _) in enumerate(ds.windows)
        if Path(ds.files[file_index]).parent.name == BAD_CLIP
    )
    selections = {
        name: batch_indices(
            ds, int(cfg.training.batch_size), bad_index if ds is bad_ds else None
        )
        for name, ds in splits
    }
    model = build_model(cfg).to(device).eval()
    before = state_digest(model)
    result["fresh_batches"] = {
        name: batch_probe(model, cfg, ds, selections[name], device)
        for name, ds in splits
    }
    after = state_digest(model)
    assert before == after
    result["fresh_state_sha256_before_after"] = [before, after]
    legacy = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert legacy["epoch"] == 70
    model.load_state_dict(legacy["model_state_dict"], strict=True)
    model.zero_grad(set_to_none=True)
    before = state_digest(model)
    key = next(name for name, ds in splits if ds is bad_ds)
    result["frozen_epoch70"] = boundary_probe(
        model, cfg, bad_ds, selections[key][:3], device
    )
    after = state_digest(model)
    assert before == after
    result["frozen_state_sha256_before_after"] = [before, after]
    result["historical_checkpoint"] = {
        "path": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    result["process_max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["elapsed_seconds"] = time.monotonic() - start
    result["status"] = "pass"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        payload = run(args.output, args.checkpoint)
    except Exception:
        with (args.output / "failure.txt").open("x") as record:
            traceback.print_exc(file=record)
        raise
    with (args.output / "result.json").open("x") as record:
        json.dump(payload, record, ensure_ascii=False, indent=2, allow_nan=False)
    print(args.output / "result.json", payload["status"])
