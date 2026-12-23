"""离线曲线复核排序。仅处理试验样例，不生成训练准入结论。"""

import csv
import json
from collections import Counter
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from scripts.experiments.vqvae.dimensions import chart, corr, metrics
from scripts.experiments.vqvae.pilot import evaluate
from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES

LEVELS = ("优先", "关注", "低优先", "常规")


def classify(m, c):
    if max(m["gt_range"], m["pred_range"], m["max_error"]) <= c.quiet:
        return "常规", "动作和偏差均小"
    if m["max_error"] < c.meaningful_error:
        return "低优先", "绝对偏差较小"
    r, d, t = m["r"], m["delta_r"], m["tv_ratio"]
    if r is None:
        return "关注", "常量曲线存在明显偏差"
    weak = r < c.weak_trend
    mismatch = d is not None and d < c.weak_delta
    if weak and mismatch and (t < c.severe_low_tv or t > c.high_tv):
        return "优先", "变化过少且走势弱" if t < c.severe_low_tv else "变化过多且走势弱"
    if weak or m["mae"] >= c.local_mae:
        return "关注", "走势弱" if weak else "持续大偏差"
    if t < c.low_tv or t > c.high_tv or mismatch or m["worst_mae"] >= c.local_mae:
        return "低优先", "走势保留，幅度或局部变化有偏差"
    return "常规", "走势保留"


def screen(x, y, w, c, offset=0):
    if (
        x.ndim != 1
        or x.shape != y.shape
        or len(x) < w
        or w < 3
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("曲线形状、长度或数值无效")
    m = metrics(x, y, w, offset)
    level, reason = classify(m, c)
    alerts = []
    for i in range(len(x) - w + 1):
        a, b = x[i : i + w], y[i : i + w]
        err = abs(a - b).mean()
        if err < c.meaningful_error or np.ptp(a) < c.local_range:
            continue
        r = corr(a, b)
        d = corr(np.diff(a), np.diff(b))
        if (r is None or r < c.local_r) and (d is None or d < c.local_delta):
            alerts.append((err, i))
    local = ""
    if alerts:
        i = max(alerts)[1] + offset
        local = f"F{i}–{i + w - 1}"
        reason += "，局部失配 " + local
    return dict(level=level, reason=reason, local=local, **m)


@hydra.main(
    version_base=None,
    config_path="../../../configs/training",
    config_name="vqvae_screen",
)
def main(cfg: DictConfig):
    dest = Path(cfg.output)
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    sources = {}
    panels = []
    seen = set()
    for number, (clip, _, a, hashes) in enumerate(evaluate(cfg), 1):
        sources[clip] = hashes
        for ch in ACTION_CHANNEL_NAMES:
            label = cfg.labels.get(clip, {}).get(ch, "")
            spans = [(0, a.shape[1], label if isinstance(label, str) else "")]
            if not isinstance(label, str):
                spans.extend(label)
            for start, stop, human in spans:
                if not 0 <= start < stop <= a.shape[1] or (
                    human and human not in LEVELS
                ):
                    raise ValueError("人工标注无效")
                if human:
                    seen.add((clip, ch))
                v = a[:, start:stop, BLENDSHAPE_NAMES.index(ch)].astype(float)
                pair = []
                for epoch, y in zip((91, 100), v[1:], strict=True):
                    result = screen(v[0], y, cfg.window_frames, cfg.rules, start)
                    pair.append(
                        dict(
                            clip=clip,
                            whole=start == 0 and stop == a.shape[1],
                            channel=ch,
                            start=start,
                            end=stop - 1,
                            epoch=epoch,
                            human=human,
                            **result,
                        )
                    )
                rows.extend(pair)
                title = f"{number} · {ch}　F{start}–{stop - 1}"
                mismatch = human and any(r["level"] != human for r in pair)
                text = " / ".join(r["level"] for r in pair)
                summary = (
                    f"<b>{title}</b>　{text}　"
                    + (f"人工 {human}" if human else "")
                    + ("　◆" if mismatch else "")
                    + ("　局部提醒" if any(r["local"] for r in pair) else "")
                )
                body = "".join(
                    f"<p>E{r['epoch']}　{r['reason']}　最大偏差 {r['max_error']:.3f}　局部最大 MAE {r['worst_mae']:.3f}</p>"
                    for r in pair
                )
                key = (
                    not bool(human),
                    not bool(mismatch),
                    min(LEVELS.index(r["level"]) for r in pair),
                    number,
                    ch,
                    start,
                )
                panels.append(
                    (
                        key,
                        f"<details><summary>{summary}</summary>{body}{chart(v, start, pair)}</details>",
                    )
                )
    if seen != {(clip, ch) for clip in cfg.labels for ch in cfg.labels[clip]}:
        raise ValueError("缺少人工标注对应的曲线")
    with (dest / "screen.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest / "run.json").write_text(
        json.dumps(
            dict(config=OmegaConf.to_container(cfg), sources=sources),
            indent=2,
            ensure_ascii=False,
        )
    )
    report = [
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>曲线复核 v1</title><style>body{font:16px/1.6 system-ui;max-width:1000px;margin:auto;padding:2em;color:#142d48}summary{cursor:pointer;padding:10px;background:#eff5f7;margin:5px}svg{width:100%;font-size:13px}</style><h1>曲线复核 v1</h1><p>两列依次为 E91、E100。本页为三例校准回测，不能推断独立准确率。局部提醒不改变整段分档。先展示人工看过的曲线，◆ 表示分档不同。点击展开。深蓝 GT，绿色 E91，橙色虚线 E100。纵轴随图缩放。红条表示逐帧绝对误差，黑框标记最大平均误差窗口，可能与局部走势失配窗口不同。</p>'
    ]
    for epoch in [91, 100]:
        group = [r for r in rows if r["epoch"] == epoch]
        labeled = [r for r in group if r["human"]]
        agree = sum(r["human"] == r["level"] for r in labeled)
        counts = Counter(r["level"] for r in group if r["whole"])
        info = f"E{epoch}　人工分档一致 {agree}/{len(labeled)}　整段 " + "　".join(
            f"{k} {counts[k]}" for k in LEVELS
        )
        print(info)
        report.append(f"<p>{info}</p>")
    (dest / "index.html").write_text(
        "".join(report) + "".join(s for _, s in sorted(panels)) + "</html>"
    )


if __name__ == "__main__":
    main()
