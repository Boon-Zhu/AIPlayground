"""独立验证窗口与已人工查看的整片分别评价。"""

import csv
import json
import random
from pathlib import Path

import hydra
import numpy as np
import torch
from matplotlib import pyplot as plt
from omegaconf import DictConfig

from scripts.experiments.vqvae.controlled import initial
from scripts.experiments.vqvae.dimensions import corr
from scripts.experiments.vqvae.loss_candidates import forward
from src.blendshape import ACTION_CHANNEL_INDICES, BLENDSHAPE_NAMES
from src.data.fingerprints import file_sha256
from src.training.dense_original_time import configured_dense_supervision
from src.training.train_vqvae import build_data, build_model


def select(val, opt, bs):
    skip = set()
    for seed in (opt.validation_seed, opt.confirm_seed):
        ids = [
            i
            for i, (idx, _) in enumerate(val.windows)
            if Path(val.files[idx]).stem.removesuffix("_blendshape") not in opt.exclude
            and idx not in skip
        ]
        skip.update(
            val.windows[i][0] for i in random.Random(seed).sample(ids, bs * opt.batches)
        )
    rng = random.Random(opt.test_seed)
    pool = list(range(len(val)))
    rng.shuffle(pool)
    selected = []
    for index in pool:
        idx, _ = val.windows[index]
        if (
            idx in skip
            or Path(val.files[idx]).stem.removesuffix("_blendshape") in opt.exclude
        ):
            continue
        selected.append(index)
        skip.add(idx)
        if len(selected) == opt.test_windows:
            return selected
    raise ValueError("独立来源不足")


def score(gt, pred, m, p, j, blink, s):
    e = pred - gt
    d = e.diff(dim=0)
    x = gt[:, j]
    y = pred[:, j]

    def penalty(v):
        return (
            ((v.abs() - s.residual_epsilon).relu() / s.amplitude_scale).square().mean()
        )

    def cost(v):
        return s.position_weight * penalty(v[m]) + s.change_weight * penalty(
            v.diff()[p]
        )

    flat = x[m].mean() - x
    return dict(
        mae=float(e[m, j].abs().mean()),
        delta=float(d[p, j].abs().mean()),
        r=corr(x[m].numpy(), y[m].numpy()),
        gt_span=float(x[m].max() - x[m].min()),
        span=float(y[m].max() - y[m].min()),
        jaw_cost=float(cost(y - x)),
        mean_cost=float(cost(flat)),
        zero_cost=float(cost(-x)),
        blink=float(e[m][:, blink].abs().mean()),
        blink_delta=float(d[p][:, blink].abs().mean()),
        overall=float(e[m][:, ACTION_CHANNEL_INDICES].abs().mean()),
    )


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_control",
)
@torch.inference_mode()
def main(opt: DictConfig):
    cfg, source = initial(opt)
    settings = configured_dense_supervision(cfg)
    bs = cfg.training.batch_size
    _, val = build_data(cfg)
    selection = select(val, opt, bs)
    model = build_model(cfg).eval()
    j = BLENDSHAPE_NAMES.index(opt.channel)
    blink = [BLENDSHAPE_NAMES.index(c) for c in opt.study.blink]
    cases = json.loads(Path(opt.blind).read_text())["cases"]
    paths = {"E100": source, **{k: Path(opt.checkpoint) / f"{k}.pt" for k in opt.arms}}
    records = []
    examples = []
    curves = {}
    for key, path in paths.items():
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        for start in range(0, len(selection), bs):
            ids = selection[start : start + bs]
            out, args, m, p, groups = forward(model, val, ids, opt)
            x = args[0]
            alt = x.clone()
            alt[:, :, j] = torch.where(
                m,
                (x[:, :, j] * m).sum(1, keepdim=True) / m.sum(1, keepdim=True),
                x[:, :, j],
            )
            codes = model(alt, valid_frames=args[1])["code_indices"]
            for i, index in enumerate(ids):
                assert p[i].any()
                n = int(args[1][i]) // 3
                changed = int((codes[i, :n] != out["code_indices"][i, :n]).sum())
                group = next(g for g, v in groups.items() if v[i])
                clip = Path(val.files[val.windows[index][0]]).stem.removesuffix(
                    "_blendshape"
                )
                records.append(
                    dict(
                        arm=key,
                        index=index,
                        clip=clip,
                        group=group,
                        codes=n,
                        changed=changed,
                        **score(
                            x[i],
                            out["reconstructed"][i],
                            m[i],
                            p[i],
                            j,
                            blink,
                            settings,
                        ),
                    )
                )
        for no, clip in enumerate(cases, 1):
            root = Path(cfg.training.data_dir) / clip
            x = torch.from_numpy(np.load(root / f"{clip}_blendshape.npy")).float()
            assert len(x) % 3 == 0 and json.loads(
                (root / f"{clip}_blendshape_evidence.json").read_text()
            )["frame_status"] == ["reliable"] * len(x)
            alt = x.clone()
            alt[:, j] = x[:, j].mean()
            codes = model.encode(x[None])
            y = model.decode_from_codes(codes)[0]
            changed = int((model.encode(alt[None]) != codes).sum())
            m = torch.ones(len(x), dtype=torch.bool)
            examples.append(
                dict(
                    arm=key,
                    id=no,
                    clip=clip,
                    codes=codes.numel(),
                    changed=changed,
                    **score(x, y, m, m[1:], j, blink, settings),
                )
            )
            curves.setdefault(no, {"GT": x[:, j].numpy()})[key] = y[:, j].numpy()
        print("evaluated", key, flush=True)
    dest = Path(opt.report)
    dest.mkdir(exist_ok=False, parents=True)
    for name, rows in [("windows", records), ("cases", examples)]:
        with (dest / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (dest / "weights.json").write_text(
        json.dumps({k: file_sha256(p) for k, p in paths.items()}, indent=2)
    )
    fig, axes = plt.subplots(6, 1, figsize=(14, 16), layout="constrained")
    for ax, (no, v) in zip(axes, curves.items(), strict=True):
        for (name, z), color, ls in zip(
            v.items(),
            ["#172940", "#8391a1", "#b76700", "#007f85", "#b53868"],
            ["-", "--", ":", "-.", "-"],
            strict=True,
        ):
            ax.plot(z, label=name, color=color, ls=ls, lw=2 if name == "GT" else 1.5)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{no}.1   {list(cases)[no - 1]}", loc="left")
        ax.grid(alpha=0.2)
        ax.set_ylabel("jawOpen")
    axes[0].legend(ncol=5, loc="upper right", bbox_to_anchor=(1, 1.22))
    axes[-1].set_xlabel("Frame (0-based)")
    fig.savefig(dest / "curves.pdf")
    fig.savefig(dest / "curves.png", dpi=140)


if __name__ == "__main__":
    main()
