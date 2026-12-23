"""阶段 2 整片四路复核，按片段等权，原时间评价，时差仅作诊断。"""

import csv
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf
from scripts.experiments.vqvae.dimensions import corr, metrics
from scripts.experiments.vqvae.screen import classify
from src.blendshape import ACTION_CHANNEL_INDICES, ACTION_CHANNEL_NAMES


def action(x, y, w, eps):
    e = y - x
    return np.square(np.maximum(abs(e) - eps, 0)).mean(axis=0) + w * np.square(
        np.maximum(abs(np.diff(e, axis=0)) - eps, 0)
    ).mean(axis=0)


def best_lag(x, y, limit):
    options = []
    for lag in range(-limit, limit + 1):
        start = max(0, -lag)
        end = min(len(x), len(x) - lag)
        if end - start > 2:
            r = corr(x[start:end], y[start + lag : end + lag])
            if r is not None:
                options.append((r, -abs(lag), lag))
    return max(options)[2] if options else None


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot(pdf, clip, arrays, c):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fig, ax = plt.subplots(
        len(c.channels) + 1,
        1,
        figsize=(12, 10),
        sharex=True,
        height_ratios=[1] * len(c.channels) + [2.7],
        layout="constrained",
    )
    t = np.arange(len(arrays["gt"])) / c.fps
    for axis, ch in zip(ax[:-1], c.channels, strict=True):
        for key, color in zip(
            ("gt", "target", "teacher", "free"),
            ("#152637", "#008679", "#7953af", "#e15126"),
            strict=True,
        ):
            axis.plot(
                t,
                arrays[key][:, ACTION_CHANNEL_NAMES.index(ch)],
                color=color,
                label=key,
                lw=1.6,
            )
        axis.set_ylabel(ch, rotation=0, ha="right")
        axis.grid(alpha=0.18)
        axis.set_ylim(bottom=0, top=max(0.1, axis.get_ylim()[1]))
    ax[0].legend(loc="upper right", ncol=4)
    fig.suptitle(clip + "   /   E" + str(c.epochs) + "   /   original time")
    image = ax[-1].imshow(
        abs(arrays["free"] - arrays["gt"]).T,
        aspect="auto",
        norm=Normalize(0, c.heat_max),
        extent=[0, len(t) / c.fps, len(ACTION_CHANNEL_NAMES) - 0.5, -0.5],
        cmap="magma",
        interpolation="nearest",
    )
    idx = np.arange(0, len(ACTION_CHANNEL_NAMES), 4)
    ax[-1].set_yticks(idx, [ACTION_CHANNEL_NAMES[i] for i in idx], fontsize=8)
    ax[-1].set_xlabel("Time (s)")
    fig.colorbar(image, ax=ax[-1], label="Free vs GT  |error|", extend="max")
    pdf.savefig(fig)
    if clip == c.example:
        fig.savefig(Path(c.output) / "example.png", dpi=110)
    plt.close(fig)


def coordination(x, y):
    """全脸协同的描述量，比较非对角协方差方向。"""

    def cross(a):
        return np.cov(a.T)[np.triu_indices(a.shape[1], 1)]

    a, b = cross(x), cross(y)
    length = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / length) if length else 0.0


def segments(x, threshold):
    closed = x >= threshold
    return int(closed[0]) + int((closed[1:] & ~closed[:-1]).sum())


@hydra.main(
    version_base=None, config_path="../../configs", config_name="training/stage2_review"
)
def main(cfg):
    from matplotlib.backends.backend_pdf import PdfPages

    c = cfg.review
    root = Path(cfg.curves)
    out = Path(c.output)
    out.mkdir(parents=True, exist_ok=False)
    rules = OmegaConf.merge(
        *[
            OmegaConf.load(f"configs/training/vqvae_screen{suffix}.yaml").rules
            for suffix in ("", "_v11")
        ]
    )
    loss = cfg.proposal.loss
    w = cfg.proposal.evaluation.local_frames
    rows = []
    channel_rows = []
    local = []
    prev = {}
    summary = []
    initial = sorted((root / "whole_0").glob("*.npz"))
    if len(initial) != cfg.proposal.evaluation.free_clips:
        raise ValueError("验证范围不完整")
    with PdfPages(out / "curves.pdf") as pdf:
        for epoch in range(c.epochs + 1):
            for source in initial:
                clip = source.stem
                with np.load(root / f"whole_{epoch}" / source.name) as data:
                    if not data["mask"].all():
                        raise ValueError("本次复核要求全段可靠")
                    arrays = {
                        k: data[k][:, ACTION_CHANNEL_INDICES].astype(float)
                        for k in ("gt", "target", "teacher", "free")
                    }
                    codes = {
                        k: data[k + "_codes"] for k in ("target", "teacher", "free")
                    }
                with np.load(source) as base:
                    if not np.array_equal(
                        base["target_codes"], codes["target"]
                    ) or not np.array_equal(
                        base["gt"][:, ACTION_CHANNEL_INDICES], arrays["gt"]
                    ):
                        raise ValueError(clip)
                if epoch == c.epochs:
                    plot(pdf, clip, arrays, c)
                gt = arrays["gt"]
                target = arrays["target"]
                base_cost = action(
                    gt, target, loss.change_weight, loss.residual_epsilon
                )
                for mode in ("target", "teacher", "free"):
                    y = arrays[mode]
                    acc = np.mean(codes[mode] == codes["target"])
                    cost = action(gt, y, loss.change_weight, loss.residual_epsilon)
                    mean = cost.mean()
                    last = prev.get((clip, mode))
                    item = dict(
                        epoch=epoch,
                        clip=clip,
                        mode=mode,
                        frames=len(gt),
                        accuracy=acc,
                        used=len(np.unique(codes[mode])),
                        repeat=np.mean(np.diff(codes[mode]) == 0),
                        top_share=np.bincount(codes[mode]).max() / len(codes[mode]),
                        coordination=coordination(gt, y),
                        position=np.square(
                            np.maximum(abs(y - gt) - loss.residual_epsilon, 0)
                        ).mean(),
                        change=np.square(
                            np.maximum(
                                abs(np.diff(y - gt, axis=0)) - loss.residual_epsilon, 0
                            )
                        ).mean(),
                        action=mean,
                        gain=base_cost.mean() - mean,
                        diverge=int(
                            last is not None and acc < last[0] and mean < last[1]
                        ),
                        tv_ratio=abs(np.diff(y, axis=0)).sum()
                        / abs(np.diff(gt, axis=0)).sum(),
                    )
                    rows.append(item)
                    prev[clip, mode] = (acc, mean)
                    if mode == "target" and epoch:
                        continue
                    for j, name in enumerate(ACTION_CHANNEL_NAMES):
                        x, z = gt[:, j], y[:, j]
                        m = metrics(x, z, w, 0)
                        group = classify(m, rules)[0]
                        blink = name in ("eyeBlinkLeft", "eyeBlinkRight")
                        channel_rows.append(
                            dict(
                                epoch=epoch,
                                clip=clip,
                                mode=mode,
                                channel=name,
                                priority=group,
                                lag=best_lag(x, z, c.lag_frames)
                                if m["gt_range"] >= c.action_range
                                else None,
                                gt_closed=segments(x, c.closed) if blink else None,
                                pred_closed=segments(z, c.closed) if blink else None,
                                action=cost[j],
                                gain=base_cost[j] - cost[j],
                                **m,
                            )
                        )
                    if mode != "target" and epoch:

                        def window_cost(z):
                            return action(
                                np.lib.stride_tricks.sliding_window_view(
                                    gt, w, axis=0
                                ).transpose(2, 0, 1),
                                np.lib.stride_tricks.sliding_window_view(
                                    z, w, axis=0
                                ).transpose(2, 0, 1),
                                loss.change_weight,
                                loss.residual_epsilon,
                            )

                        delta = window_cost(target) - window_cost(y)
                        for j, name in enumerate(ACTION_CHANNEL_NAMES):
                            start = int(delta[:, j].argmax())
                            if delta[start, j] > 0:
                                local.append(
                                    dict(
                                        epoch=epoch,
                                        clip=clip,
                                        mode=mode,
                                        channel=name,
                                        start=start,
                                        end=start + w - 1,
                                        gain=delta[start, j],
                                    )
                                )
            for mode in ("target", "teacher", "free"):
                selected = [
                    r for r in rows if r["epoch"] == epoch and r["mode"] == mode
                ]
                summary.append(
                    dict(
                        epoch=epoch,
                        mode=mode,
                        **{
                            key: np.mean([r[key] for r in selected])
                            for key in (
                                "position",
                                "change",
                                "action",
                                "accuracy",
                                "used",
                                "repeat",
                                "top_share",
                                "coordination",
                                "tv_ratio",
                            )
                        },
                        better=sum(int(r["gain"] > 0) for r in selected),
                        diverge=sum(r["diverge"] for r in selected),
                    )
                )
            print(summary[-1], flush=True)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "clips.csv", rows)
    write_csv(out / "channels.csv", channel_rows)
    if local:
        write_csv(out / "local.csv", sorted(local, key=lambda r: -r["gain"]))


if __name__ == "__main__":
    main()
