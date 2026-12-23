"""三例曲线探索。运行 python -m scripts.experiments.vqvae.dimensions。"""

import csv
import json
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from scripts.experiments.vqvae.pilot import evaluate
from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES


def corr(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def metrics(x, y, w, offset):
    dx, dy = np.diff(x), np.diff(y)
    tv = np.abs(dx).sum()
    err = np.abs(y - x)
    local = np.lib.stride_tricks.sliding_window_view(err, w).mean(axis=1)
    t = int(local.argmax())
    return dict(
        gt_range=np.ptp(x),
        pred_range=np.ptp(y),
        mae=err.mean(),
        max_error=err.max(),
        r=corr(x, y),
        delta_r=corr(dx, dy),
        tv_ratio=np.abs(dy).sum() / tv if tv else None,
        worst_start=offset + t,
        worst_end=offset + t + w - 1,
        worst_mae=local[t],
    )


def display(x):
    return "—" if x is None else f"{x:.4f}"


def chart(a, offset, rows):
    n = a.shape[1]
    top = max(float(a.max()), 1e-8)
    svg = [
        '<svg viewBox="0 0 900 205" role="img" aria-label="原始和重建曲线，底部两行绝对误差">'
    ]
    for y in [10, 75, 140]:
        svg.append(
            f'<path d="M75 {y}h800" stroke="#d9e3ea"/><text x="5" y="{y + 5}">{top * (140 - y) / 130:.4f}</text>'
        )
    for k, (v, color) in enumerate(
        zip(a, ["#142d48", "#00847b", "#d64c20"], strict=True)
    ):
        points = " ".join(
            f"{75 + 800 * (i + 0.5) / n:.2f},{140 - 130 * u / top:.2f}"
            for i, u in enumerate(v)
        )
        svg.append(
            f'<polyline stroke="{color}" stroke-width="2" stroke-dasharray="{"6 3" if k == 2 else "none"}" fill="none" points="{points}"/>'
        )
    for k, row in enumerate(rows):
        y = 148 + k * 17
        svg.append(f'<text x="5" y="{y + 12}">E{row["epoch"]}</text>')
        for i, e in enumerate(abs(a[k + 1] - a[0])):
            svg.append(
                f'<rect x="{75 + 800 * i / n:.2f}" y="{y}" width="{800 / n:.2f}" height="14" fill="#bd321d" opacity="{e**0.5:.4f}"><title>F{i + offset} | {e:.4f}</title></rect>'
            )
        svg.append(
            f'<rect x="{75 + 800 * (row["worst_start"] - offset) / n}" y="{y}" width="{800 * (row["worst_end"] - row["worst_start"] + 1) / n}" height="14" stroke="#213751" fill="none"/>'
        )
    for i in np.linspace(0, n - 1, 7, dtype=int):
        svg.append(
            f'<text x="{75 + 800 * (i + 0.5) / n}" y="199" text-anchor="middle">F{i + offset}</text>'
        )
    return "".join(svg) + "</svg>"


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_dimensions",
)
def main(cfg: DictConfig):
    dest = Path(cfg.output)
    dest.mkdir(parents=True, exist_ok=False)
    w = cfg.window_frames
    html = [
        f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>三例重建复核</title>
<style>body{{font:16px/1.65 system-ui;color:#142d48;max-width:1080px;margin:3vw auto;padding:1em}}summary{{cursor:pointer;padding:10px;background:#eef5f6;margin-top:6px}}table{{width:100%;text-align:right;font-variant-numeric:tabular-nums}}svg{{width:100%;font-size:13px}}h2{{border-top:3px solid #00847b;padding-top:18px}}a{{color:#007168}}</style>
<h1>三例重建复核 · 51 个动作通道</h1>
<p>点击通道查看两轮结果。深蓝为 GT，绿色为 E91，橙色虚线为 E100。纵轴从零到本图最大值。下方两行红色深浅表示绝对误差，透明度取误差平方根，所有图一致。黑框标出各轮平均绝对误差最大的连续 {w} 帧，鼠标悬停色块可读帧号和误差。</p>
<p>先看 GT 和重建的极差、平均和最大绝对误差，再看走势。r 为原曲线相关系数，Δr 为相邻帧变化相关系数。总变差比为重建与 GT 的累计绝对变化量之比。常量导致无法定义时显示 —。比值低可能过平滑，高也可能是抖动。黑框只定位局部偏差，不能单独判断动作质量。</p>
<p>每例先列人工看过的通道，再按两轮中较大的局部 MAE 排列其他通道。仅供复核，不按分数判定通过。 <a href="#s1">样例 1</a>　<a href="#s2">样例 2</a>　<a href="#s3">样例 3</a></p>"""
    ]
    records = []
    sources = {}
    for number, (clip, focus, a, hashes) in enumerate(evaluate(cfg), 1):
        sources[clip] = hashes
        html.append(f'<h2 id="s{number}">{number}　{clip} · {a.shape[1]} 帧</h2>')
        sections = []
        for ch in ACTION_CHANNEL_NAMES:
            spans = [(0, a.shape[1])]
            if clip == cfg.split_clip and ch == cfg.split_channel:
                spans.extend([(0, cfg.split_frame), (cfg.split_frame, a.shape[1])])
            for start, end in spans:
                v = a[:, start:end, BLENDSHAPE_NAMES.index(ch)].astype(float)
                rows = [
                    dict(
                        clip=clip,
                        channel=ch,
                        start=start,
                        end=end - 1,
                        epoch=epoch,
                        **metrics(v[0], pred, w, start),
                    )
                    for epoch, pred in zip((91, 100), v[1:], strict=True)
                ]
                records.extend(rows)
                rank = max(r["worst_mae"] for r in rows)
                priority = focus.index(ch) if ch in focus else len(focus)
                body = f"<details {'open' if ch in focus else ''}><summary><b>{ch}</b>　F{start}–{end - 1}　GT 极差 {np.ptp(v[0]):.4f}　局部 MAE 最高 {rank:.4f}</summary>"
                body += (
                    chart(v, start, rows)
                    + "<table><tr><th>轮次<th>重建极差<th>MAE<th>最大误差<th>r<th>Δr<th>总变差比<th>局部帧段<th>局部 MAE</tr>"
                )
                for r in rows:
                    body += (
                        f"<tr><td>{r['epoch']}"
                        + "".join(
                            "<td>" + display(r[k])
                            for k in (
                                "pred_range",
                                "mae",
                                "max_error",
                                "r",
                                "delta_r",
                                "tv_ratio",
                            )
                        )
                        + f"<td>{r['worst_start']}–{r['worst_end']}<td>{r['worst_mae']:.4f}</tr>"
                    )
                sections.append(
                    (
                        (
                            priority,
                            len(spans) > 1 and end - start < a.shape[1],
                            start if ch in focus else -rank,
                        ),
                        body + "</table></details>",
                    )
                )
        html.extend(s for _, s in sorted(sections))
    (dest / "index.html").write_text("".join(html) + "</html>")
    (dest / "sources.json").write_text(
        json.dumps(dict(config=OmegaConf.to_container(cfg), sources=sources), indent=2)
    )
    with (dest / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
