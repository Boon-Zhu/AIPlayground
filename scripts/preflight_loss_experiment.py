"""首轮阶段 1 的真实资产/GPU 无参数更新预检。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import BlendshapeDataset, blendshape_collate
from src.data.missing_evidence import MissingEvidenceSettings
from src.training.loss_scale_calibration import load_configured_loss_scale_calibration
from src.training.train_vqvae import (
    _configured_anchors,
    _configured_change_supervision,
    _move_blendshape_batch,
    _stage1_batch_loss,
    build_model,
)


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """实际 batch32 前后向检查；不创建优化器，不更新参数或 EMA。"""
    start = time.monotonic()
    torch.manual_seed(int(cfg.seed))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda")
    asset = load_configured_loss_scale_calibration(
        cfg.training.loss_calibration, data_root=cfg.training.data_dir
    )
    assert asset is not None
    change = _configured_change_supervision(cfg, asset)
    anchors, weights = _configured_anchors(cfg)
    split = json.loads(Path(cfg.training.loss_calibration.splits_file).read_text())
    # 每来源分层选取 train，覆盖三种来源；仅作输入/梯度检查。
    names = sorted({c.split("_")[0] for c in split["train"]})
    chosen: list[str] = []
    for source in names:
        chosen.extend(
            [c for c in split["train"] if c.startswith(source + "_")][
                : int(cfg.training.batch_size)
            ]
        )
    root = Path(cfg.training.data_dir)
    ds = BlendshapeDataset(
        str(root),
        seq_len=int(cfg.data.seq_len),
        stride=int(cfg.data.stride),
        files=[str(root / c / f"{c}_blendshape.npy") for c in chosen],
        return_evidence=True,
        missing_evidence=MissingEvidenceSettings.from_config(cfg.data),
        activity_reference=change.activity_reference,
        anchor_settings=anchors,
    )
    model = build_model(cfg).to(device).eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sample_indices = (
        torch.linspace(0, len(ds) - 1, int(cfg.training.batch_size)).long().tolist()
    )
    batch = _move_blendshape_batch(
        blendshape_collate([ds[i] for i in sample_indices]), device
    )
    torch.cuda.synchronize()
    batch_start = time.monotonic()
    out = model(batch["blendshape"], valid_frames=batch["valid_frames"])
    losses = _stage1_batch_loss(
        out,
        batch,
        cfg,
        asset,
        str(cfg.training.loss_calibration.quantile),
        change,
        anchors,
        weights,
    )
    if any(not torch.isfinite(v).all() for v in losses.values()):
        raise ValueError("nonfinite_loss")
    losses["total"].backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(cfg.training.grad_clip_norm), error_if_nonfinite=True
    )
    torch.cuda.synchronize()
    if any(not torch.equal(before[k], v) for k, v in model.state_dict().items()):
        raise ValueError("preflight_modified_model")
    assert "activity_states" in batch and "anchor_mask" in batch
    result = {
        "purpose": "real_asset_cuda_forward_backward_no_optimizer_no_parameter_or_ema_updates",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "batch_size": len(sample_indices),
        "losses": {k: float(v.detach()) for k, v in losses.items()},
        "gradient_norm_before_clip": float(norm),
        "forward_backward_seconds": time.monotonic() - batch_start,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": time.monotonic() - start,
        "asset_fingerprint": asset.payload["asset_fingerprint"],
        "floor_hits": {},
        "sample_states": {
            str(span): {str(s): int((states == s).sum()) for s in (-1, 0, 1)}
            for span, states in batch["activity_states"].items()
        },
        "sample_anchor_count": int(batch["anchor_mask"].sum()),
    }
    for kind, floor, quantile in (
        (
            "endpoint_change",
            asset.payload["floors"]["endpoint_change_scale"]["value"],
            str(cfg.training.loss_calibration.quantile),
        ),
        (
            "activity_reference",
            asset.payload["floors"]["activity_reference"]["value"],
            str(cfg.training.activity_supervision.quantile),
        ),
    ):
        result["floor_hits"][kind] = sum(
            row["quantiles"][quantile] < floor
            for spans in asset.payload["statistics"][kind].values()
            for row in spans.values()
        )
    destination = Path(cfg.training.preparation.preflight_output)
    with destination.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
