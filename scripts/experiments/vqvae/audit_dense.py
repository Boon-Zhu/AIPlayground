"""对真实阶段 1 训练窗口回放损失及参数梯度，不执行训练更新。"""

import csv
import json
import random
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from src.blendshape import ACTION_CHANNEL_INDICES, BLENDSHAPE_NAMES
from src.data.dataset import blendshape_collate
from src.data.fingerprints import file_sha256
from src.data.missing_evidence import EvidenceStatusCode
from src.training.dense_original_time import configured_dense_supervision
from src.training.train_vqvae import (
    _configured_anchors,
    _configured_change_supervision,
    _move_blendshape_batch,
    _stage1_batch_loss,
    build_data,
    build_model,
)


def audit(cfg, model, raw, j):
    b = _move_blendshape_batch(raw, torch.device("cpu"))
    x = b["blendshape"]
    lengths = b["valid_frames"]
    out = model(x, valid_frames=lengths)
    y = out["reconstructed"]
    loss = _stage1_batch_loss(
        out,
        b,
        cfg,
        None,
        str(cfg.training.loss_calibration.quantile),
        _configured_change_supervision(cfg, None),
        *_configured_anchors(cfg),
    )
    settings = configured_dense_supervision(cfg)
    mask = (
        (torch.arange(x.size(1)) < lengths[:, None])
        & b["direct_frame_mask"]
        & (b["evidence_status"] == int(EvidenceStatusCode.RELIABLE))
    )
    pairs = mask[:, 1:] & mask[:, :-1]
    assert mask.any(1).all() and j in ACTION_CHANNEL_INDICES
    residual = (y.detach() - x).double()
    residual[:, :, BLENDSHAPE_NAMES.index("_neutral")] = 0

    # 独立使用差分算子的转置计算输出梯度。
    def term(e, m, w):
        den = m.sum().item() * len(ACTION_CHANNEL_INDICES)
        z = (
            e.sign()
            * (e.abs() - settings.residual_epsilon).clamp_min(0)
            * m[:, :, None]
        )
        factor = w / settings.amplitude_scale**2 / max(1, den)
        return z.square() * factor, 2 * z * factor

    pos, g = term(residual, mask, settings.position_weight)
    change, h = term(residual.diff(dim=1), pairs, settings.change_weight)
    g[:, 1:] += h
    g[:, :-1] -= h
    for key, v in [("dense_position", pos), ("dense_change", change)]:
        torch.testing.assert_close(
            loss[key].detach().double(), v.sum(), rtol=1e-5, atol=1e-10
        )
    gy = torch.autograd.grad(loss["total"], y, retain_graph=True)[0]
    torch.testing.assert_close(gy.double(), g, rtol=1e-5, atol=1e-11)
    assert not gy[~mask].count_nonzero()
    params = tuple(model.encoder.parameters())

    def grad(value, seed=None):
        return torch.cat(
            [
                p.flatten()
                for p in torch.autograd.grad(
                    value, params, grad_outputs=seed, retain_graph=True
                )
            ]
        )

    def cos(a, b):
        return torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-20).item()

    seed = torch.zeros_like(gy)
    seed[:, :, j] = gy[:, :, j]
    jaw = grad(y, seed)
    other = grad(y, gy - seed)
    commit = grad(loss["commitment"])
    total = grad(loss["total"])
    torch.testing.assert_close(jaw + other + commit, total, atol=1e-8, rtol=1e-4)
    assert jaw.norm() > 0 and torch.isfinite(total).all()
    agg = dict(
        valid=int(mask.sum()),
        pairs=int(pairs.sum()),
        trimmed=int((raw["valid_frames"] - lengths).sum()),
        max_grad_error=float((gy - g).abs().max()),
        jaw_norm=jaw.norm().item(),
        other_norm=other.norm().item(),
        commit_norm=commit.norm().item(),
        total_norm=total.norm().item(),
        cos_other=cos(jaw, other),
        cos_commit=cos(jaw, commit),
        cos_total=cos(jaw, total),
        cos_reconstruction=cos(jaw, jaw + other),
        cos_recon_commit=cos(jaw + other, commit),
    )
    # 通道置为该窗口的可靠帧均值，保留原始分母，测算丢失该通道全部动态的代价。
    mean = (x[:, :, j] * mask).sum(1) / mask.sum(1)
    flat = (mean[:, None] - x[:, :, j]).double()[:, :, None]
    zero_pos, _ = term(-x[:, :, j : j + 1].double(), mask, settings.position_weight)
    zero_change, _ = term(
        -x[:, :, j : j + 1].double().diff(dim=1), pairs, settings.change_weight
    )
    fpos, _ = term(flat, mask, settings.position_weight)
    fchange, _ = term(flat.diff(dim=1), pairs, settings.change_weight)
    # 只消除重建的平均偏移，不裁剪，保留全部相邻差分。
    centered = (
        residual[:, :, j] - ((residual[:, :, j] * mask).sum(1) / mask.sum(1))[:, None]
    )
    cp, _ = term(centered[:, :, None], mask, settings.position_weight)
    rows = []
    for i, m in enumerate(mask):
        v = x[i, m, j]
        u = y[i, m, j].detach()
        dw = gy[i, m, j]
        rows.append(
            dict(
                clip=b["clip_id"][i],
                start=int(b["start_frame"][i]),
                frames=int(m.sum()),
                span=float(v.max() - v.min()),
                gt_mean=float(v.mean()),
                pred_mean=float(u.mean()),
                mae=float((v - u).abs().mean()),
                position=float(pos[i, :, j].sum()),
                change=float(change[i, :, j].sum()),
                all_motion=float(pos[i].sum() + change[i].sum()),
                flat=float(fpos[i].sum() + fchange[i].sum()),
                zero=float(zero_pos[i].sum() + zero_change[i].sum()),
                centered=float(cp[i].sum() + change[i, :, j].sum()),
                pred_span=float(u.max() - u.min()),
                corr=float(torch.corrcoef(torch.stack([v, u]))[0, 1])
                if v.std() > 0 and u.std() > 0
                else None,
                output_rms=float(dw.square().mean().sqrt()),
                logit_rms=float((dw * u * (1 - u)).square().mean().sqrt()),
            )
        )
    return agg, rows


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_loss_audit",
)
def main(options: DictConfig):
    source = (
        Path("outputs/runs/vqvae") / options.run_id / "control/attempt_1/resolved.yaml"
    )
    cfg = OmegaConf.load(source)
    train, _ = build_data(cfg)
    bs = cfg.training.batch_size
    indices = random.Random(options.seed).sample(
        range(len(train)), bs * options.batches
    )
    model = build_model(cfg).eval()
    batches = []
    windows = []
    files = [source]
    for epoch, name in options.weights.items():
        path = Path("checkpoints") / options.run_id / "vqvae" / name
        state = torch.load(path, map_location="cpu", weights_only=True)
        files.append(path)
        weights = state.get("model_state_dict", state)
        model.load_state_dict(weights)
        for n in range(options.batches):
            raw = blendshape_collate([train[i] for i in indices[n * bs : (n + 1) * bs]])
            stats, rows = audit(
                cfg, model, raw, BLENDSHAPE_NAMES.index(options.channel)
            )
            batches.append(dict(epoch=epoch, batch=n, **stats))
            windows.extend(
                dict(
                    epoch=epoch,
                    batch=n,
                    small=row["span"] <= options.small_range,
                    **row,
                )
                for row in rows
            )
        assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())
    dest = Path(options.output)
    dest.mkdir(exist_ok=False, parents=True)
    for name, records in [("batches", batches), ("windows", windows)]:
        with (dest / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (dest / "audit.json").write_text(
        json.dumps(
            dict(
                options=OmegaConf.to_container(options),
                indices=indices,
                sha256={str(f): file_sha256(f) for f in files},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
