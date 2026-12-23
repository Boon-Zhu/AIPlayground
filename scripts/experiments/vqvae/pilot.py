"""小样本离散码往返对照。在仓库根目录执行 python -m scripts.experiments.vqvae.pilot。"""

import json
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from omegaconf import DictConfig, OmegaConf

from src.blendshape import ACTION_CHANNEL_INDICES, BLENDSHAPE_NAMES
from src.data.fingerprints import file_sha256
from src.data.missing_evidence import (
    EvidenceStatus,
    MissingEvidenceSettings,
    evidence_path,
    load_blendshape_evidence,
)
from src.models.vq_vae import VQVAE


@torch.inference_mode()
def evaluate(cfg: DictConfig):
    root = Path(cfg.root)
    val = json.loads((root / "splits.json").read_text())["val"]
    settings = (
        Path("outputs/runs/vqvae") / cfg.run_id / "control/attempt_1/resolved.yaml"
    )
    model = VQVAE(OmegaConf.load(settings).model).eval()
    folder = Path("checkpoints") / cfg.run_id / "vqvae"
    paths = [folder / "best.pt", folder / "vqvae_final.pt"]
    best = torch.load(paths[0], map_location="cpu", weights_only=True)
    assert best["epoch"] == 91
    states = [
        best["model_state_dict"],
        torch.load(paths[1], map_location="cpu", weights_only=True),
    ]
    for clip, channels in cfg.cases.items():
        assert clip in val
        path = root / clip / f"{clip}_blendshape.npy"
        gt = np.load(path, allow_pickle=False).astype(np.float32)
        record = load_blendshape_evidence(
            path,
            frame_count=len(gt),
            settings=MissingEvidenceSettings(unknown_policy="fail"),
            clip_id=clip,
        )
        assert all(s == EvidenceStatus.RELIABLE for s in record.statuses)
        assert len(gt) % 3 == 0 and gt.shape[1] == 52 and 0 <= gt.min() <= gt.max() <= 1
        x = torch.from_numpy(gt)[None]
        series = [gt]
        for state in states:
            model.load_state_dict(state)
            codes = model.encode(x)
            decoded = model.decode_from_codes(codes)
            torch.testing.assert_close(
                decoded, model(x)["reconstructed"], atol=1e-5, rtol=1e-5
            )
            assert decoded.isfinite().all()
            series.append(decoded[0].numpy())
        hashes = {
            str(p): file_sha256(p)
            for p in [settings, root / "splits.json", *paths, path, evidence_path(path)]
        }
        yield clip, list(channels), np.stack(series), hashes


def render(clip, channels, a, focus, radius):
    n = a.shape[1]
    errors = abs(a[1:] - a[0])
    mae = errors[:, :, list(ACTION_CHANNEL_INDICES)].mean((1, 2))
    colors = ["#152943", "#008982", "#dc4d26"]
    fig = plt.figure(figsize=(15, 18), facecolor="white")
    font = FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )

    def label(x, y, s, size=12):
        fig.text(x, y, s, fontproperties=font, fontsize=size, color=colors[0])

    label(0.035, 0.963, clip + "   /   " + str(n) + " 帧", 21)
    label(
        0.035,
        0.937,
        f"51 个动作通道平均绝对误差     E91   {mae[0]:.5f}       E100   {mae[1]:.5f}      ｜     帧号从 0 开始，纵轴为原始系数",
        13,
    )
    lines = [
        Line2D([], [], color=c, ls=ls, lw=2)
        for c, ls in zip(colors, ["-", "-", "--"], strict=True)
    ]
    fig.legend(
        lines,
        ["GT", "Epoch 91", "Epoch 100"],
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.989),
        frameon=False,
        fontsize=14,
    )
    label(0.035, 0.908, "完整片段    /    竖线标出右侧放大的中心帧", 14)
    label(0.68, 0.908, "局部放大    /    圆点为实际采样帧", 14)
    rows = []
    for i, (ch, t) in enumerate(zip(channels, focus, strict=True)):
        j = BLENDSHAPE_NAMES.index(ch)
        v = a[:, :, j]
        y = 0.79 - i * 0.137
        label(0.035, y + 0.095, ch, 13)
        label(
            0.68,
            y + 0.095,
            f"F{t}     GT {v[0, t]:.4f}     E91 {v[1, t]:.4f}     E100 {v[2, t]:.4f}",
            11,
        )
        rows.append(
            dict(
                channel=ch,
                frame=t,
                values=v[:, t].tolist(),
                signed_error=(v[1:, t] - v[0, t]).tolist(),
            )
        )
        for zoom, (left, w) in enumerate([(0.074, 0.55), (0.71, 0.255)]):
            ax = fig.add_axes([left, y, w, 0.085])
            lo, hi = (
                (max(0, t - radius), min(n - 1, t + radius)) if zoom else (0, n - 1)
            )
            ax.axvline(t, color="#9d8490", lw=1.2)
            for k, line in enumerate(lines):
                ax.plot(
                    v[k],
                    color=line.get_color(),
                    ls=line.get_linestyle(),
                    lw=1.9,
                    marker="o" if zoom else None,
                    ms=4,
                )
            ax.set_xlim(lo, hi)
            ax.set_ylim(0, max(0.01, float(v[:, lo : hi + 1].max()) * 1.1))
            ax.xaxis.set_major_locator(MaxNLocator(7, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(color="#dce5ec", lw=0.65)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, labelsize=10)
    label(
        0.035,
        0.474,
        "逐帧绝对误差   | 重建 − GT |     ·     横轴为帧号，左右共用色标",
        14,
    )
    cmap = LinearSegmentedColormap.from_list(
        "difference",
        [
            (0, "#f4f8fa"),
            (0.05, "#cbe5f1"),
            (0.125, "#579cc4"),
            (0.25, "#224681"),
            (0.5, "#722965"),
            (1, "#d22231"),
        ],
    )
    vmax = float(errors[:, :, list(ACTION_CHANNEL_INDICES)].max())
    for k, x in enumerate([0.15, 0.64]):
        ax = fig.add_axes([x, 0.064, 0.33, 0.37])
        label(x, 0.443, ["Epoch 91", "Epoch 100"][k], 14)
        im = ax.imshow(
            errors[k].T,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=0,
            vmax=vmax,
        )
        ax.set_yticks(range(52), BLENDSHAPE_NAMES, fontsize=9)
        for txt in ax.get_yticklabels():
            if txt.get_text() in channels:
                txt.set_color("#be3d1e")
                txt.set_weight("bold")
        ax.axhline(0.5, color="white")
        ax.xaxis.set_major_locator(MaxNLocator(7, integer=True))
        ax.tick_params(length=0, pad=4)
        ax.spines[:].set_visible(False)
    fig.colorbar(
        im,
        cax=fig.add_axes([0.59, 0.464, 0.37, 0.009]),
        orientation="horizontal",
        extend="max",
    )
    label(
        0.035,
        0.022,
        "首行 _neutral 仅供核查，不计入动作均值。色标上限取本页两组动作误差的最大值，超出显示为红色。曲线各自缩放，请看刻度。",
        12,
    )
    return fig, dict(clip=clip, frames=n, mae=mae.tolist(), focus=rows)


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_pilot",
)
def main(cfg: DictConfig):
    dest = Path(cfg.output)
    dest.mkdir(exist_ok=False, parents=True)
    results = []
    with PdfPages(dest / "comparison.pdf") as pdf:
        for clip, channels, a, hashes in evaluate(cfg):
            fig, row = render(clip, channels, a, cfg.focus[clip], cfg.zoom_radius)
            fig.savefig(dest / f"{clip}.png", dpi=145)
            pdf.savefig(fig)
            plt.close(fig)
            results.append(dict(**row, sha256=hashes))
    (dest / "summary.json").write_text(
        json.dumps(
            dict(
                config=OmegaConf.to_container(cfg),
                order=["GT", "E91", "E100"],
                results=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
