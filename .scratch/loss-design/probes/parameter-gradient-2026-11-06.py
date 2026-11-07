"""无参数更新的真实 train 小样本梯度与锚点研究；不生成正式训练资产。"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
from src.data.activity_references import (
    ActivityReference,
    build_activity_states,
    crop_activity_states,
)
from src.data.key_state_anchors import AnchorSettings, select_key_state_anchors
from src.models.vq_vae import VQVAE
from src.training.activity_supervision import GROUPS
from src.training.loss_scale_calibration import LossScaleCalibration
from src.training.losses import vqvae_loss


def fingerprint(model: VQVAE) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    cfg = OmegaConf.load(sys.argv[1])
    path = Path(cfg.output_file)
    if path.exists():
        raise FileExistsError(path)
    stats = json.loads(Path(cfg.research_statistics).read_text())
    rows = [r for r in stats["sample_statistics"] if r["span"] in cfg.spans]
    endpoint = defaultdict(dict)
    activity = {}
    for row in rows:
        endpoint[row["channel"]][str(row["span"])] = {
            "quantiles": row["endpoint_quantiles"]
        }
        activity[row["span"], row["channel"]] = row["range_quantiles"][
            cfg.activity_quantile
        ]
    calibration = LossScaleCalibration(
        {
            "statistics": {"endpoint_change": dict(endpoint)},
            "floors": {"endpoint_change_scale": {"value": float(cfg.endpoint_floor)}},
        }
    )
    reference = ActivityReference(
        ACTION_CHANNEL_NAMES,
        tuple(cfg.spans),
        activity,
        cfg.activity_floor,
        cfg.alpha,
        cfg.beta,
    )
    ids = list(stats["sample"]["fingerprints"])
    groups = defaultdict(list)
    for clip_id in ids:
        groups[clip_id.split("_")[0]].append(clip_id)
    selected = [
        groups[name][i] for i in range(cfg.clips_per_source) for name in sorted(groups)
    ]
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    model = VQVAE(OmegaConf.load(cfg.model_config)).eval()
    initial_hash = fingerprint(model)
    parameters = list(model.named_parameters())
    tensors = [value for _, value in parameters]
    prepared = []
    anchor_stats = []
    for clip_id in selected:
        data_path = Path(cfg.data_root) / clip_id / f"{clip_id}_blendshape.npy"
        if (
            hashlib.sha256(data_path.read_bytes()).hexdigest()
            != stats["sample"]["fingerprints"][clip_id]
        ):
            raise ValueError(f"fingerprint mismatch: {clip_id}")
        data = torch.from_numpy(np.load(data_path))
        reliable = torch.ones(len(data), dtype=torch.bool)
        anchor = select_key_state_anchors(
            data, reliable, BLENDSHAPE_NAMES, AnchorSettings(**cfg.anchors), stage=1
        )
        alternative = select_key_state_anchors(
            data,
            reliable,
            BLENDSHAPE_NAMES,
            AnchorSettings(**cfg.alternative_anchors),
            stage=1,
        )
        states = build_activity_states(data[:, 1:], reference, reliable_frames=reliable)
        start = max((len(data) - cfg.seq_len) // (2 * cfg.stride), 0) * cfg.stride
        valid = min(len(data) - start, cfg.seq_len)
        target = torch.zeros(cfg.seq_len, len(BLENDSHAPE_NAMES))
        target[:valid] = data[start : start + valid]
        mask = torch.zeros_like(target, dtype=torch.bool)
        mask[:valid] = anchor[start : start + valid]
        prepared.append(
            (
                clip_id,
                start,
                valid,
                target,
                mask,
                crop_activity_states(states, start=start, length=cfg.seq_len),
            )
        )
        anchor_stats.append(
            {
                "clip_id": clip_id,
                "frames": len(data),
                "start_frame": start,
                "anchor_counts": anchor[:, 1:].sum(dim=0).tolist(),
                "alternative_counts": alternative[:, 1:].sum(dim=0).tolist(),
                "window_anchor_count": int(mask.sum()),
                "state_fractions": {
                    str(k): {
                        str(s): float((v == s).float().mean()) if v.numel() else None
                        for s in (-1, 0, 1)
                    }
                    for k, v in states.items()
                },
            }
        )
    batches = []
    for offset in range(0, len(prepared), cfg.batch_size):
        batch = prepared[offset : offset + cfg.batch_size]
        target = torch.stack([b[3] for b in batch])
        valid = torch.tensor([b[2] for b in batch])
        mask = torch.stack([b[4] for b in batch])
        states = {k: torch.stack([b[5][k] for b in batch]) for k in cfg.spans}
        out = model(target, valid)
        losses = vqvae_loss(
            out,
            target,
            cfg.loss_weights,
            valid,
            channel_names=BLENDSHAPE_NAMES,
            scale_calibration=calibration,
            change_objective="multi_span_directional_change",
            change_spans=list(cfg.spans),
            change_span_weights={k: 1 / len(cfg.spans) for k in cfg.spans},
            activity_states=states,
            activity_state_weights={0: 1.0, 1: 1.0},
            activity_group_weights={k: 1 / len(GROUPS) for k in GROUPS},
            position_objective="finite_anchors",
            anchor_mask=mask,
            anchor_channel_weights={name: 1.0 for name in ACTION_CHANNEL_NAMES},
        )
        norms = {}
        vectors = {}
        for key in ("multi_span_change", "anchors", "commitment", "total"):
            grads = torch.autograd.grad(
                losses[key], tensors, retain_graph=True, allow_unused=True
            )
            norms[key] = {}
            vectors[key] = {}
            for part in ("encoder", "decoder"):
                vec = torch.cat(
                    [
                        (torch.zeros_like(p) if g is None else g).flatten()
                        for (n, p), g in zip(parameters, grads, strict=True)
                        if n.startswith(part)
                    ]
                )
                if not torch.isfinite(vec).all():
                    raise ValueError("nonfinite gradient")
                norms[key][part] = float(vec.norm())
                vectors[key][part] = vec
        cosines = {
            part: float(
                torch.nn.functional.cosine_similarity(
                    vectors["multi_span_change"][part], vectors["anchors"][part], dim=0
                )
            )
            for part in ("encoder", "decoder")
        }
        batches.append(
            {
                "clips": [b[0] for b in batch],
                "losses": {k: float(v.detach()) for k, v in losses.items()},
                "weighted_gradient_norms": norms,
                "action_gradient_cosine": cosines,
                "unique_codes": int(out["code_indices"].unique().numel()),
            }
        )
        print("batch", len(batches), norms, flush=True)
    final_hash = fingerprint(model)
    if initial_hash != final_hash:
        raise ValueError("model state changed during no-update probe")
    result = {
        "purpose": "exploratory_no_update_probe_not_training_or_production_calibration",
        "config": OmegaConf.to_container(cfg),
        "parameter_and_buffer_sha256": initial_hash,
        "state_unchanged": True,
        "optimizer_created": False,
        "batches": batches,
        "source_anchor_and_activity_observations": anchor_stats,
    }
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
