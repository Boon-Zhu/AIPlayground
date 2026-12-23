"""复核 Issue #11 冻结数组，历史干预只比较放开后的配对后缀。"""

import json
from pathlib import Path
import hydra
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf
from scripts.experiments.stage2_abc import onset, runs, variants
from scripts.experiments.stage2_review import coordination, segments
from scripts.experiments.vqvae.dimensions import corr
from src.blendshape import ACTION_CHANNEL_INDICES, ACTION_CHANNEL_NAMES


def timing(cfg, x, y):
    jaw = ACTION_CHANNEL_NAMES.index("jawOpen")
    speed = abs(np.diff(x, axis=0)).mean(axis=1)
    quiet = speed <= np.median(speed)
    return dict(
        jaw=corr(x[:, jaw], y[:, jaw])
        if np.ptp(x[:, jaw]) >= cfg.review.action_range
        else None,
        quiet=abs(np.diff(y, axis=0))[quiet].mean(),
        gt_quiet=speed[quiet].mean(),
    )


def measure(cfg, x, y, ids):
    loss = cfg.proposal.loss
    err = y - x

    def cost(e):
        return np.square(np.maximum(abs(e) - loss.residual_epsilon, 0)).mean()

    p = cost(err)
    d = cost(np.diff(err, axis=0))
    tv = abs(np.diff(x, axis=0)).sum()
    return dict(
        used=len(np.unique(ids)),
        repeat=(np.diff(ids) == 0).mean() if len(ids) > 1 else np.nan,
        longest=max(k for _, k in runs(ids)),
        onset=onset(ids, cfg.abc.sustained),
        position=p,
        change=d,
        action=p + loss.change_weight * d,
        tv_ratio=abs(np.diff(y, axis=0)).sum() / tv if tv else np.nan,
        coordination=coordination(x, y),
        closed=sum(
            segments(y[:, ACTION_CHANNEL_NAMES.index(name)], cfg.review.closed)
            for name in ("eyeBlinkLeft", "eyeBlinkRight")
        ),
    )


def distribution(scores, truth, history):
    z = scores.astype(float)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    two = np.partition(p, -2, axis=1)
    first, second = two[:, -1], two[:, -2]
    result = dict(
        top1=first, top2=second, gap=first - second, entropy=-(p * np.log(p)).sum(1)
    )
    for key, ids in [("target", truth), ("prev", np.roll(history, 1))]:
        prob = p[np.arange(len(p)), ids]
        rank = 1.0 + (p > prob[:, None]).sum(1)
        if key == "prev":
            prob[0] = rank[0] = np.nan
        result[key] = prob
        result[key + "_rank"] = rank
    return result


def chart(pdf, cfg, title, series, out):
    ch = cfg.review.channels
    fig, axes = plt.subplots(
        len(ch) + len(series) - 1, figsize=(12, 15), sharex=True, layout="constrained"
    )
    gt = series["gt"]
    for axis, name in zip(axes, ch):
        for label, y in series.items():
            axis.plot(
                np.arange(len(gt)) / cfg.review.fps,
                y[:, ACTION_CHANNEL_NAMES.index(name)],
                lw=1,
                label=label,
            )
        axis.set_ylabel(name)
    axes[0].legend(ncol=len(series), fontsize=8)
    for axis, (label, y) in zip(axes[len(ch) :], list(series.items())[1:]):
        im = axis.imshow(
            abs(y - gt).T,
            aspect="auto",
            vmin=0,
            vmax=cfg.review.heat_max,
            cmap="magma",
            interpolation="nearest",
            extent=(0, len(gt) / cfg.review.fps, len(ACTION_CHANNEL_NAMES) - 0.5, -0.5),
        )
        axis.set_ylabel(label)
    fig.colorbar(im, ax=axes[len(ch) :], label="Absolute error / action channel")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    pdf.savefig(fig)
    if cfg.review.example in title:
        fig.savefig(out / (title.split()[0] + ".png"))
    plt.close(fig)


def review_clip(cfg, epoch, path, rows, steps, pairs, pdf, out):
    clip = path.stem
    c = cfg.abc
    with (
        np.load(path) as data,
        np.load(Path(cfg.curves) / f"whole_{epoch}" / path.name) as old,
    ):
        truth = old["target_codes"]
        plans = json.loads(str(data["plans"]))
        if plans != [list(v) for v in variants(c, old["free_codes"])]:
            raise ValueError(path)

        def channels(y):
            return y[:, ACTION_CHANNEL_INDICES].astype(float)

        x = channels(old["gt"])
        codes = data["codes"]
        ys = data["y"]
        logits = data["logits"]
        np.testing.assert_array_equal(codes[0], old["free_codes"])
        baseline = channels(ys[0])
        base = dict(epoch=epoch, clip=clip)
        series = dict(gt=x, teacher=channels(old["teacher"]), free=baseline)
        phase = np.full(len(truth), "before", dtype="<U8")
        for start, length in runs(codes[0]):
            if length >= c.sustained:
                phase[start : start + length] = "during"
                phase[start + length :] = "after"
        for mode in ("teacher", "free"):
            hist = truth if mode == "teacher" else codes[0]
            scores = data["teacher"] if mode == "teacher" else logits[0]
            steps.append(
                pd.DataFrame(
                    dict(
                        **base,
                        mode=mode,
                        t=np.arange(len(truth)),
                        phase=phase,
                        code=scores.argmax(1),
                        **distribution(scores, truth, hist),
                    )
                )
            )
        for j, (mode, seed, lo, hi) in enumerate(plans):
            ids = codes[j]
            y = channels(ys[j])
            if hi:
                np.testing.assert_array_equal(ids[:lo], codes[0, :lo])
                np.testing.assert_array_equal(ids[lo:hi], truth[lo:hi])
                np.testing.assert_array_equal(ids[hi:], logits[j, hi:].argmax(1))
                cut = hi * (len(x) // len(ids))
                ref = measure(cfg, x[cut:], baseline[cut:], codes[0, hi:])
                obs = measure(cfg, x[cut:], y[cut:], ids[hi:])
                pairs.append(
                    dict(
                        **base,
                        mode=mode,
                        release=hi,
                        remaining=len(ids) - hi,
                        changed=int(ids[hi] != codes[0, hi]),
                        **obs,
                        **{"base_" + k: v for k, v in ref.items()},
                    )
                )
                if lo:
                    series[mode] = y
            else:
                rows.append(
                    dict(
                        **base,
                        mode=mode,
                        seed=seed,
                        **measure(cfg, x, y, ids),
                        **timing(cfg, x, y),
                    )
                )
                if seed == c.seeds[0] and mode in ("top_k", "full"):
                    series[mode] = y
        chart(pdf, cfg, f"E{epoch} {clip}  /  seed {c.seeds[0]}", series, out)


@hydra.main(
    version_base=None, config_path="../../configs", config_name="training/stage2_abc"
)
def main(conf):
    root = Path(conf.abc.raw)
    cfg = OmegaConf.load(root / "settings.yaml")
    out = Path(conf.abc.results)
    out.mkdir(parents=True, exist_ok=False)
    rows, steps, pairs = [], [], []
    with PdfPages(out / "curves.pdf") as pdf:
        for epoch in cfg.abc.epochs:
            files = sorted((root / str(epoch)).glob("*.npz"))
            if len(files) != cfg.proposal.evaluation.free_clips:
                raise ValueError("整片结果不完整")
            for path in files:
                review_clip(cfg, epoch, path, rows, steps, pairs, pdf, out)
    a = pd.DataFrame(rows)
    b = pd.concat(steps)
    d = pd.DataFrame(pairs)
    a.to_csv(out / "clips.csv", index=False)
    b.to_csv(out / "steps.csv", index=False)
    d.to_csv(out / "pairs.csv", index=False)
    eligible = d[d.remaining >= cfg.abc.sustained]
    eligible.groupby(["epoch", "mode"]).agg(
        n=("clip", "size"),
        changed=("changed", "sum"),
        relapse=("onset", lambda x: (x >= 0).sum()),
        immediate=("onset", lambda x: (x == 0).sum()),
        repeat=("repeat", "mean"),
        action=("action", "mean"),
        baseline=("base_action", "mean"),
    ).to_csv(out / "recovery.csv")
    means = a.groupby(["epoch", "mode", "seed"]).mean(numeric_only=True)
    means["closed"] = a.groupby(["epoch", "mode", "seed"]).closed.sum()
    means.drop(columns="onset").groupby(level=[0, 1]).agg(["mean", "std"]).to_csv(
        out / "summary.csv"
    )
    b.groupby(["epoch", "mode", "phase"]).mean(numeric_only=True).to_csv(
        out / "phases.csv"
    )


if __name__ == "__main__":
    main()
