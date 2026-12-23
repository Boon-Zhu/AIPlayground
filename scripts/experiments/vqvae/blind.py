"""按片段抽样，独立保存盲评页与 V1 预测。"""

import csv
import json
import random
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from scripts.experiments.vqvae.pilot import evaluate
from scripts.experiments.vqvae.screen import screen
from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
from src.data.fingerprints import file_sha256


def select(cfg):
    root = Path(cfg.root)
    val = json.loads((root / "splits.json").read_text())["val"]
    rng = random.Random(cfg.seed)
    cases = {}
    excluded = []
    for source in cfg.sources:
        ids = [i for i in val if i.startswith(source)]
        excluded.extend(
            random.Random(cfg.previous_seed).sample(ids, cfg.previous_count)
        )
        rng.shuffle(ids)
        groups = set()
        for clip in ids:
            group = clip.split("_")[2 if source == "cs2" else 1]
            if clip in excluded or group in groups:
                continue
            evidence = json.loads(
                (root / clip / f"{clip}_blendshape_evidence.json").read_text()
            )
            n = evidence["frame_count"]
            if (
                cfg.min_frames <= n <= cfg.max_frames
                and n % 3 == 0
                and evidence["frame_status"] == ["reliable"] * n
            ):
                cases[clip] = list(cfg.panels[len(groups)])
                groups.add(group)
                if len(groups) == len(cfg.panels):
                    break
        if len(groups) != len(cfg.panels):
            raise ValueError(f"{source} 样本不足")
    if set(cases).intersection(excluded) or set(cases).intersection(cfg.labels):
        raise ValueError("重复使用校准片段")
    return cases, excluded


def plot(v):
    n = v.shape[1]
    peak = max(float(v.max()), 0.0001)
    svg = [
        '<svg viewBox="0 0 1000 275" role="img" aria-label="三组曲线和两行误差热力图">'
    ]
    for j in range(5):
        y = 18 + 39 * j
        svg.append(
            f'<path d="M88 {y}h878" stroke="#e1e7ef"/><text x="4" y="{y + 5}">{peak * (4 - j) / 4:.4f}</text>'
        )
    for k, (line, c) in enumerate(
        zip(v, ["#142d48", "#00847b", "#d64c20"], strict=True)
    ):
        pts = " ".join(
            f"{88 + 878 * (i + 0.5) / n:.2f},{174 - 156 * u / peak:.2f}"
            for i, u in enumerate(line)
        )
        svg.append(
            f'<polyline stroke="{c}" stroke-width="2.3" stroke-dasharray="{"6 3" if k == 2 else "none"}" fill="none" points="{pts}"/>'
        )
    for j in range(2):
        y = 188 + 24 * j
        svg.append(f'<text x="4" y="{y + 15}">E{(91, 100)[j]}</text>')
        for i, e in enumerate(abs(v[j + 1] - v[0])):
            svg.append(
                f'<rect x="{88 + 878 * i / n:.2f}" y="{y}" width="{878 / n + 0.04:.2f}" height="20" fill="#b52d14" opacity="{e**0.5:.4f}"/>'
            )
    for i in np.linspace(0, n - 1, 8, dtype=int):
        svg.append(
            f'<text x="{88 + 878 * (i + 0.5) / n}" y="260" text-anchor="middle">F{i}</text>'
        )
    for i, (x, b, c) in enumerate(v.T):
        svg.append(
            f'<rect class="hit" x="{88 + 878 * i / n:.2f}" y="10" width="{878 / n:.2f}" height="225"><title>F{i}　GT {x:.4f}　E91 {b:.4f}　E100 {c:.4f}</title></rect>'
        )
    return "".join(svg) + "</svg>"


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_blind",
)
def main(cfg: DictConfig):
    cases, excluded = select(cfg)
    data = OmegaConf.create(dict(root=cfg.root, run_id=cfg.run_id, cases=cases))
    dest, private = Path(cfg.output), Path(cfg.predictions)
    if dest.exists() or private.exists():
        raise FileExistsError("请使用全新的输出目录")
    sources = {}
    rows = []
    body = []
    for number, (clip, channels, a, hashes) in enumerate(evaluate(data), 1):
        sources[clip] = hashes
        body.append(
            f'<h2 id="s{number}">样例 {number}　<small>{clip} · {a.shape[1]} 帧</small></h2>'
        )
        for idx, ch in enumerate(channels, 1):
            v = a[:, :, BLENDSHAPE_NAMES.index(ch)].astype(float)
            key = f"{number}.{idx} {ch}"
            body.append(
                f'<article data-key="{key}"><h3>{key}</h3>'
                + plot(v)
                + '<label>整体判断 <select><option>待评</option><option>可接受</option><option>勉强通过</option><option>需关注</option><option>优先复核</option><option>不确定</option></select></label> <input placeholder="可选，填写帧段、两轮差异或理由"></article>'
            )
        for ch in ACTION_CHANNEL_NAMES:
            x, b, c = a[:, :, BLENDSHAPE_NAMES.index(ch)].astype(float)
            for epoch, y in [(91, b), (100, c)]:
                rows.append(
                    dict(
                        clip=clip,
                        channel=ch,
                        epoch=epoch,
                        primary=ch in channels,
                        **screen(x, y, cfg.window_frames, cfg.rules),
                    )
                )
    private.mkdir(parents=True)
    dest.mkdir(parents=True)
    path = private / "predictions.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_name("blind.html")
    (dest / "index.html").write_text(
        template.read_text().replace("<!--plots-->", "".join(body))
    )
    files = [
        path,
        Path(__file__),
        Path(__file__).with_name("screen.py"),
        Path(__file__).with_name("dimensions.py"),
        Path(__file__).with_name("pilot.py"),
        template,
        dest / "index.html",
    ]
    config = OmegaConf.to_container(cfg)
    for k in ["labels", "focus", "cases", "split_channel", "split_frame", "split_clip"]:
        config.pop(k, None)
    (private / "manifest.json").write_text(
        json.dumps(
            dict(
                config=config,
                cases=cases,
                excluded=excluded,
                sources=sources,
                sha256={str(p): file_sha256(p) for p in files},
            ),
            indent=2,
        )
    )
    print(list(cases), len(rows), file_sha256(path))


if __name__ == "__main__":
    main()
