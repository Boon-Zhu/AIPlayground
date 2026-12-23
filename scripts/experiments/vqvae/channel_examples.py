"""重放人工挑选的三例跨权重偏差。"""

from pathlib import Path

import hydra
import numpy as np
import torch
from matplotlib import pyplot as plt
from omegaconf import DictConfig

from scripts.experiments.vqvae.controlled import initial
from src.blendshape import BLENDSHAPE_NAMES
from src.training.train_vqvae import build_model


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_channel_review",
)
@torch.inference_mode()
def main(opt: DictConfig):
    cfg, source = initial(opt)
    dest = Path(opt.report) / "paired"
    dest.mkdir(exist_ok=False, parents=True)
    paths = {
        "E100": source,
        opt.review.compare: Path(opt.checkpoint) / f"{opt.review.compare}.pt",
    }
    fig, axes = plt.subplots(len(opt.cases), 1, figsize=(12, 9), layout="constrained")
    model = build_model(cfg).eval()
    for ax, (clip, ch) in zip(axes, opt.cases.items(), strict=True):
        raw = np.load(Path(cfg.training.data_dir) / clip / f"{clip}_blendshape.npy")
        x = torch.from_numpy(raw[: len(raw) // 3 * 3]).float()[None]
        j = BLENDSHAPE_NAMES.index(ch)
        gt = x[0, :, j].numpy()
        ax.plot(gt, label="GT", color="#192f4a", lw=2)
        for (arm, path), color, style in zip(
            paths.items(), ["#dc581b", "#00867a"], ["--", "-."], strict=True
        ):
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            y = model.decode_from_codes(model.encode(x))[0, :, j].numpy()
            r = np.corrcoef(gt, y)[0, 1]
            ax.plot(y, label=f"{arm}   r={r:.3f}", color=color, ls=style, lw=2)
        ax.set_title(f"{ch}    /    {clip}", loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
        ax.legend(ncol=3, loc="upper right", bbox_to_anchor=(1, 1.2))
    axes[-1].set_xlabel("Frame (0-based)")
    fig.savefig(dest / "curves.pdf")
    fig.savefig(dest / "curves.png", dpi=110)


if __name__ == "__main__":
    main()
