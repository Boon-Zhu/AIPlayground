"""复用整片 OCR 检测框，以字幕位置和相邻采样共识生成可复核候选。"""

from __future__ import annotations

import html
import json
import os
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

import cv2
import hydra
from omegaconf import DictConfig, OmegaConf

from .probe_subtitle_full import write_json
from src.data.film_expansion.subtitle_cleanup import clean_frame, consensus, learn_band


@hydra.main(
    config_path="../../../configs/pipeline",
    config_name="subtitle_cleanup_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """离线清理实验，不调用 OCR 或 LLM，不覆盖原始识别。"""
    began = time.perf_counter()
    source, output = Path(str(cfg.input_dir)), Path(str(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "candidates.json").exists():
        raise FileExistsError("请指定新的 output_dir，保留已有复核结果")
    samples = [
        json.loads(line) for line in (source / "samples.jsonl").read_text().splitlines()
    ]
    image = cv2.imread(str(source / "crops" / f"{samples[0]['id']}.jpg"))
    if image is None:
        raise ValueError("缺少原始采样截图")
    band = learn_band(samples, image.shape[1], cfg)
    frames = [clean_frame(sample, band, cfg) for sample in samples]
    candidates = consensus(frames, cfg)
    original_events = json.loads((source / "events.json").read_text())
    times = [sample["time"] for sample in samples]
    original_ids = {}
    for event in original_events:
        for sample in samples[
            bisect_left(times, event["first_seen"]) : bisect_right(
                times, event["last_seen"]
            )
        ]:
            original_ids[sample["id"]] = event["id"]
    for candidate in candidates:
        candidate["original_event_ids"] = list(
            dict.fromkeys(
                original_ids[s]
                for s in candidate["source_samples"]
                if s in original_ids
            )
        )
    write_json(output / "band.json", band)
    write_json(output / "candidates.json", candidates)
    # 全部几何排除框保留在逐帧记录中，便于发现字幕位置变化等误排除。
    (output / "frames.jsonl").write_text(
        "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in frames),
        encoding="utf-8",
    )
    queue = [
        {
            **c,
            "previous_text": candidates[i - 1]["text"] if i else "",
            "next_text": candidates[i + 1]["text"] if i + 1 < len(candidates) else "",
        }
        for i, c in enumerate(candidates)
        if c["status"] == "pending"
    ]
    write_json(output / "pending.json", queue)
    rows = []
    for candidate in candidates:
        picture = (source / "crops" / f"{candidate['sample_id']}.jpg").resolve()
        relative = os.path.relpath(picture, output.resolve())
        rows.append(
            f'<tr><td>{candidate["id"]}</td><td>{candidate["status"]}</td><td>{candidate["first_seen"]:.3f}–{candidate["last_seen"]:.3f}</td><td>{html.escape(candidate["text"])}</td><td>{candidate["exact_support"]}/{candidate["samples"]}</td><td>{html.escape(json.dumps(candidate["variants"], ensure_ascii=False))}</td><td><a href="{html.escape(relative, quote=True)}">截图</a></td><td>{html.escape(str(candidate["reasons"]))}</td></tr>'
        )
    (output / "review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>字幕清理候选</title><style>td,th{border:1px solid #ccc;padding:5px}table{border-collapse:collapse}body{font-family:sans-serif}</style><h1>字幕清理候选</h1><p>supported 仅表示规则支持，不代表实际发言或训练准入。pending 包含短台词及识别分歧，均保留待核对。时间是采样显示范围。</p><table><tr><th>编号</th><th>状态</th><th>秒数</th><th>整句投票结果</th><th>支持帧/总帧</th><th>变体</th><th>原始截图</th><th>疑点</th></tr>'
        + "".join(rows)
        + "</table>",
        encoding="utf-8",
    )
    excluded_rows = []
    for frame in frames:
        if not frame["excluded_boxes"]:
            continue
        relative = os.path.relpath(
            (source / "crops" / f"{frame['id']}.jpg").resolve(), output.resolve()
        )
        excluded_rows.append(
            f'<tr><td>{frame["id"]}</td><td>{frame["time"]:.3f}</td><td>{html.escape(frame["raw_text"])}</td><td>{html.escape(frame["text"])}</td><td>{html.escape(json.dumps(frame["excluded_boxes"], ensure_ascii=False))}</td><td><a href="{html.escape(relative, quote=True)}">截图</a></td></tr>'
        )
    (output / "excluded_review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>字幕几何排除复核</title><h1>几何排除复核</h1><p>字幕位置变化、双行字幕等可能被误排除，所有记录保留在此。没有将排除结果当作人工确认的错误。</p><table border="1"><tr><th>采样编号</th><th>秒数</th><th>原文</th><th>保留文本</th><th>排除框及原因</th><th>原始截图</th></tr>'
        + "".join(excluded_rows)
        + "</table>",
        encoding="utf-8",
    )
    summary = {
        "source_samples": len(samples),
        "original_events": len(json.loads((source / "events.json").read_text())),
        "candidates": len(candidates),
        "status_counts": dict(Counter(c["status"] for c in candidates)),
        "frames_with_exclusions": sum(bool(f["excluded_boxes"]) for f in frames),
        "excluded_boxes": sum(len(f["excluded_boxes"]) for f in frames),
        "wall_seconds": time.perf_counter() - began,
    }
    write_json(output / "summary.json", summary)
    OmegaConf.save(cfg, output / "config.yaml")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
