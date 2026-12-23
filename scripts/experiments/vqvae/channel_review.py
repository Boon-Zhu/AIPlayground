"""整片真值离散码往返，对照全部动作通道。"""

import csv
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from matplotlib import pyplot as plt
from omegaconf import DictConfig, OmegaConf

from scripts.experiments.vqvae.check_controlled import select
from scripts.experiments.vqvae.controlled import initial
from scripts.experiments.vqvae.screen import classify
from src.blendshape import ACTION_CHANNEL_INDICES, ACTION_CHANNEL_NAMES
from src.data.fingerprints import file_sha256
from src.data.missing_evidence import (
    EvidenceStatus,
    MissingEvidenceSettings,
    load_blendshape_evidence,
)
from src.training.dense_original_time import configured_dense_supervision
from src.training.train_vqvae import build_data, build_model


def correlation(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    d = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return np.divide((a * b).sum(0), d, out=np.full_like(d, np.nan), where=d > 0)


def metrics(x, y, mask, s, opt, rules):
    pairs = mask[:-1] & mask[1:]
    dx = np.diff(x, axis=0)[pairs]
    dy = np.diff(y, axis=0)[pairs]
    a, b = x[mask], y[mask]
    assert len(a) > 1 and len(dx) > 0
    q = np.quantile(a, opt.review.quantiles, axis=0)

    def h(t):
        return (np.maximum(abs(t) - s.residual_epsilon, 0) ** 2).mean(
            0
        ) / s.amplitude_scale**2

    err = b - a
    flat = s.position_weight * h(a - a.mean(0)) + s.change_weight * h(dx)
    delta = s.change_weight * h(dy - dx)
    tv = abs(dx).sum(0)
    values = dict(
        spread=q[1] - q[0],
        gt_range=np.ptp(a, 0),
        pred_range=np.ptp(b, 0),
        mae=abs(err).mean(0),
        max_error=abs(err).max(0),
        r=correlation(a, b),
        delta_r=correlation(dx, dy),
        tv_ratio=np.divide(
            abs(dy).sum(0), tv, out=np.full_like(tv, np.nan), where=tv > 0
        ),
        cost=s.position_weight * h(err) + delta,
        centered=s.position_weight * h(err - err.mean(0)) + delta,
        flat=flat,
    )
    for k, ch in enumerate(ACTION_CHANNEL_NAMES):
        row = {
            name: float(v[k]) if np.isfinite(v[k]) else None
            for name, v in values.items()
        }
        # 优先档只用整段量；完整低档判别需要连续的局部窗口。
        row["worst_mae"] = 0.0
        priority = classify(row, rules)[0] == "优先"
        del row["worst_mae"]
        yield dict(channel=ch, priority=priority, **row)


def write(dest, name, rows):
    with (dest / name).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_channel_review",
)
@torch.inference_mode()
def main(opt: DictConfig):
    rules = hydra.compose(config_name=opt.review.screen_config).rules
    cfg, source = initial(opt)
    s = configured_dense_supervision(cfg)
    _, val = build_data(cfg)
    selection = select(val, opt, cfg.training.batch_size)
    paths = {
        "E100": source,
        opt.review.compare: Path(opt.checkpoint) / f"{opt.review.compare}.pt",
    }
    models = {}
    for key, path in paths.items():
        model = build_model(cfg).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[key] = model
    rows = []
    clips = {}
    hashes = {}
    for i in selection:
        path = Path(val.files[val.windows[i][0]])
        clip = path.stem.removesuffix("_blendshape")
        raw = np.load(path).astype(np.float32)
        evidence = load_blendshape_evidence(
            path,
            frame_count=len(raw),
            settings=MissingEvidenceSettings(unknown_policy="fail"),
            clip_id=clip,
        )
        n = len(raw) // 3 * 3
        x = torch.from_numpy(raw[:n])[None]
        m = np.array([t == EvidenceStatus.RELIABLE for t in evidence.statuses[:n]])
        assert x.isfinite().all() and clip not in clips
        hashes[clip] = [
            file_sha256(path),
            file_sha256(path.with_name(clip + "_blendshape_evidence.json")),
        ]
        gt = x[0].numpy()[:, ACTION_CHANNEL_INDICES].astype(float)
        clips[clip] = {"GT": gt}
        for key, model in models.items():
            y = (
                model.decode_from_codes(model.encode(x))[0]
                .numpy()[:, ACTION_CHANNEL_INDICES]
                .astype(float)
            )
            assert y.shape == gt.shape and np.isfinite(y).all()
            clips[clip][key] = y
            rows.extend(
                dict(clip=clip, arm=key, frames=n, reliable=int(m.sum()), **row)
                for row in metrics(gt, y, m, s, opt, rules)
            )
    dest = Path(opt.report)
    dest.mkdir(exist_ok=False, parents=True)
    write(dest, "metrics.csv", rows)
    (dest / "manifest.json").write_text(
        json.dumps(
            dict(
                options=OmegaConf.to_container(opt, resolve=True),
                rules=OmegaConf.to_container(rules),
                weights={k: file_sha256(v) for k, v in paths.items()},
                clips=hashes,
            ),
            indent=2,
        )
    )
    summary = []
    for key in models:
        for ch in ACTION_CHANNEL_NAMES:
            group = [r for r in rows if r["arm"] == key and r["channel"] == ch]
            for name, g in [
                ("all", group),
                ("large", [r for r in group if r["gt_range"] >= opt.study.upper]),
                ("wide", [r for r in group if r["spread"] >= opt.review.min_spread]),
            ]:
                if not g:
                    continue
                summary.append(
                    dict(
                        arm=key,
                        channel=ch,
                        scope=name,
                        n=len(g),
                        priority=sum(r["priority"] for r in g),
                        worse=sum(r["cost"] > r["flat"] for r in g),
                        shape_worse=sum(r["centered"] > r["flat"] for r in g),
                        mae=np.mean([r["mae"] for r in g]),
                        median_r=np.nanmedian(
                            [r["r"] if r["r"] is not None else np.nan for r in g]
                        ),
                    )
                )
    write(dest, "summary.csv", summary)
    print("finished", len(clips), len(rows), flush=True)
    fig, axes = plt.subplots(
        len(opt.review.examples), 1, figsize=(14, 16), layout="constrained"
    )
    for ax, ch in zip(axes, opt.review.examples, strict=True):
        pool = [
            r
            for r in rows
            if r["arm"] == "E100"
            and r["channel"] == ch
            and r["reliable"] == r["frames"]
            and r["spread"] >= opt.review.min_spread
        ]
        if not pool:
            ax.set_visible(False)
            continue
        item = max(pool, key=lambda r: r["mae"])
        for (key, arr), c, ls in zip(
            clips[item["clip"]].items(),
            ["#18365a", "#e66723", "#00857d"],
            ["-", "--", "-."],
            strict=True,
        ):
            ax.plot(arr[:, ACTION_CHANNEL_NAMES.index(ch)], label=key, color=c, ls=ls)
        ax.set_ylim(bottom=0)
        ax.set_title(
            f"{ch}   /   {item['clip']}   /   E100 MAE {item['mae']:.3f}", loc="left"
        )
        ax.grid(alpha=0.2)
        ax.legend(ncol=3)
    fig.savefig(dest / "examples.pdf")
    fig.savefig(dest / "examples.png", dpi=120)


if __name__ == "__main__":
    main()
