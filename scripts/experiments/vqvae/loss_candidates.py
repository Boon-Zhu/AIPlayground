"""冻结 VQ-VAE 的候选损失及独立窗口梯度对照，不更新模型或 EMA。"""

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
from src.training.dense_original_time import (
    configured_dense_supervision,
    dense_original_time_loss,
    reliable_masks,
)
from src.training.train_vqvae import _move_blendshape_batch, build_data, build_model


def ranges(x, m):
    hi = x.masked_fill(~m, -torch.inf).amax(1)
    lo = x.masked_fill(~m, torch.inf).amin(1)
    return torch.where(m.any(1), hi - lo, 0.0)


def extras(y, x, m, settings, opt, *, center=False):
    """逐窗口附加代价；只读 GT 计算幅度，跨缺失区间的差分无效。"""
    c = opt.study
    if not (
        0 <= c.quiet < c.active <= opt.small_range < c.upper
        and c.floor > 0
        and c.reference > 0
        and c.gradient_cap > 0
        and c.position_gain >= 0
        and c.change_gain >= 0
        and c.spans
        and all(isinstance(k, int) and 0 < k < x.shape[1] for k in c.spans)
    ):
        raise ValueError("无效的幅度区间、增益或时间跨度")
    amp = ranges(x, m)
    gate = ((amp - c.quiet) / (c.active - c.quiet)).clamp(0, 1) * (
        (c.upper - amp) / (c.upper - opt.small_range)
    ).clamp(0, 1)
    weight = gate * c.reference / amp.clamp_min(c.floor)
    error = torch.where(m, y - x, 0.0)

    def cost(e, valid):
        h = (
            (e.abs() - settings.residual_epsilon).relu() / settings.amplitude_scale
        ).square()
        return (h * valid).sum(1) / (
            valid.sum().clamp_min(1) * len(ACTION_CHANNEL_INDICES)
        )

    offset = (
        error.sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
        if center
        else 0
    )
    position = weight * c.position_gain * cost(error - offset, m)
    dynamics = []
    for k in c.spans:
        valid = m.unfold(1, k + 1, 1).all(-1)
        dynamics.append(cost(error[:, k:] - error[:, :-k], valid))
    return position, weight * c.change_gain * torch.stack(dynamics).mean(0)


def candidates(base, y, x, m, j, settings, opt):
    """返回基线和五个消融版本，限制附加梯度而不重缩放原监督。"""
    pos, dyn = extras(y[:, :, j], x[:, :, j], m, settings, opt)

    def norm(loss):
        grad = torch.autograd.grad(loss, y, retain_graph=True)[0][:, :, j]
        return grad.norm(dim=1)

    combined = pos + dyn
    limit = opt.study.gradient_cap * norm(base)

    def bound(v):
        ratio = (limit / norm(v.sum()).clamp_min(torch.finfo(y.dtype).tiny)).clamp(
            max=1
        )
        return base + (v * ratio.detach()).sum(), ratio

    bounded, r1 = bound(combined)
    centered, r2 = bound(
        extras(y[:, :, j], x[:, :, j], m, settings, opt, center=True)[0] + dyn
    )
    return dict(
        base=base,
        position=base + pos.sum(),
        change=base + dyn.sum(),
        combined=base + combined.sum(),
        bounded=bounded,
        centered=centered,
    ), {"bounded": r1, "centered": r2}


def forward(model, data, ids, opt):
    b = _move_blendshape_batch(
        blendshape_collate([data[i] for i in ids]), torch.device("cpu")
    )
    out = model(b["blendshape"], valid_frames=b["valid_frames"])
    x = b["blendshape"]
    args = (x, b["valid_frames"], b["direct_frame_mask"], b["evidence_status"])
    m, p = reliable_masks(*args)
    j = BLENDSHAPE_NAMES.index(opt.channel)
    a = ranges(x[:, :, j], m)
    groups = {
        "quiet": a <= opt.study.quiet,
        "small": (a > opt.study.quiet) & (a <= opt.small_range),
        "middle": (a > opt.small_range) & (a < opt.study.upper),
        "large": a >= opt.study.upper,
    }
    return out, args, m, p, groups


def vector(loss, params):
    return torch.cat(
        [v.flatten() for v in torch.autograd.grad(loss, params, retain_graph=True)]
    )


def validation(model, data, parts, opt, j):
    sums = {}
    counts = {}
    sizes = {}
    blink = [BLENDSHAPE_NAMES.index(ch) for ch in opt.study.blink]
    for ids in parts:
        out, args, m, p, groups = forward(model, data, ids, opt)
        err = out["reconstructed"] - args[0]

        def add(name, e):
            if e.numel():
                grad = vector(e.square().sum(), tuple(model.decoder.parameters()))
                if name not in sums:
                    sums[name] = torch.zeros_like(grad)
                    counts[name] = 0
                sums[name] += grad
                counts[name] += e.numel()

        for name, mask in groups.items():
            sizes[name] = sizes.get(name, 0) + int(mask.sum())
            add(name, err[:, :, j][m & mask[:, None]])
            add(name + "_delta", err[:, :, j].diff(dim=1)[p & mask[:, None]])
        add("blink", err[:, :, blink][m])
        add("all", err[:, :, ACTION_CHANNEL_INDICES][m])
        add("blink_delta", err[:, :, blink].diff(dim=1)[p])
    return {k: v.double() / counts[k] for k, v in sums.items()}, sizes


def measure(model, data, ids, opt, settings, targets, j):
    out, args, m, _, groups = forward(model, data, ids, opt)
    y = out["reconstructed"]
    base = dense_original_time_loss(out, *args, settings)["total"]
    losses, ratio = candidates(base, y, args[0], m, j, settings, opt)
    enc = tuple(model.encoder.parameters())
    dec = tuple(model.decoder.parameters())
    rows = []
    windows = []
    for name, loss in losses.items():
        gy = torch.autograd.grad(loss, y, retain_graph=True)[0]
        if name == "base":
            original = gy
        others = [k for k in range(y.shape[-1]) if k != j]
        assert (
            torch.equal(gy[:, :, others], original[:, :, others])
            and not gy[~m].count_nonzero()
        )
        if name in ratio:
            assert (
                (gy[:, :, j] - original[:, :, j]).norm(dim=1)
                <= original[:, :, j].norm(dim=1) * opt.study.gradient_cap + 1e-10
            ).all()
        seed = torch.zeros_like(gy)
        seed[:, :, j] = gy[:, :, j]
        g = torch.cat(
            [
                v.flatten()
                for v in torch.autograd.grad(
                    y, enc, grad_outputs=seed, retain_graph=True
                )
            ]
        )
        en = vector(loss, enc)
        de = vector(loss, dec)
        assert (
            torch.isfinite(de).all()
            and torch.isfinite(en).all()
            and torch.isfinite(g).all()
        )
        if name == "base":
            e0, d0 = en, de

        def cos(a, b):
            return torch.nn.functional.cosine_similarity(
                a.double(), b.double(), dim=0
            ).item()

        direction = de.double() / de.double().norm()
        scores = {k: torch.dot(direction, v).item() for k, v in targets.items()}
        rows.append(
            dict(
                variant=name,
                encoder_norm=en.norm().item(),
                decoder_norm=de.norm().item(),
                jaw_encoder=g.norm().item(),
                encoder_cos=cos(e0, en),
                decoder_cos=cos(d0, de),
                jaw_total_cos=cos(g, en),
                **scores,
            )
        )
        logits = gy[:, :, j] * y[:, :, j].detach() * (1 - y[:, :, j].detach())
        for group, mask in groups.items():
            for i in mask.nonzero().flatten().tolist():
                windows.append(
                    dict(
                        index=ids[i],
                        variant=name,
                        group=group,
                        logit_rms=logits[i, m[i]].square().mean().sqrt().item(),
                        limited=bool(ratio[name][i] < 1) if name in ratio else False,
                    )
                )
    return rows, windows


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_loss_candidates",
)
def main(opt: DictConfig):
    source = Path("outputs/runs/vqvae") / opt.run_id / "control/attempt_1/resolved.yaml"
    cfg = OmegaConf.load(source)
    settings = configured_dense_supervision(cfg)
    train, val = build_data(cfg)
    bs = cfg.training.batch_size

    def parts(ds, seed, skip=()):
        ids = [
            i
            for i, (idx, _) in enumerate(ds.windows)
            if Path(ds.files[idx]).stem.removesuffix("_blendshape") not in opt.exclude
            and idx not in skip
        ]
        selected = random.Random(seed).sample(ids, bs * opt.batches)
        return [selected[i : i + bs] for i in range(0, len(selected), bs)]

    tp = parts(train, opt.seed)
    vp = parts(val, opt.validation_seed)
    skip = {val.windows[i][0] for part in vp for i in part}
    cp = parts(val, opt.confirm_seed, skip)
    assert not skip.intersection(val.windows[i][0] for part in cp for i in part)
    j = BLENDSHAPE_NAMES.index(opt.channel)
    assert j in ACTION_CHANNEL_INDICES
    model = build_model(cfg).eval()
    files = [source, Path(__file__)]
    batches = []
    windows = []
    for epoch, name in opt.weights.items():
        path = Path("checkpoints") / opt.run_id / "vqvae" / name
        files.append(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        weights = state.get("model_state_dict", state)
        model.load_state_dict(weights)
        targets, sizes = validation(model, val, vp, opt, j)
        second, sizes2 = validation(model, val, cp, opt, j)
        targets.update({"confirm_" + k: v for k, v in second.items()})
        print("validation", epoch, sizes, sizes2, flush=True)
        for n, ids in enumerate(tp):
            rows, items = measure(model, train, ids, opt, settings, targets, j)
            batches.extend(dict(epoch=epoch, batch=n, **row) for row in rows)
            windows.extend(dict(epoch=epoch, batch=n, **row) for row in items)
        assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())
    dest = Path(opt.output)
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in [("windows", windows), ("batches", batches)]:
        with (dest / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (dest / "study.json").write_text(
        json.dumps(
            dict(
                options=OmegaConf.to_container(opt),
                train=tp,
                val=vp,
                sizes=sizes,
                confirm=cp,
                confirm_sizes=sizes2,
                sha256={str(p): file_sha256(p) for p in files},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
