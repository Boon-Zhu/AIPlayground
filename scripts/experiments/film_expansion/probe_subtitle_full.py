"""整片固定间隔 OCR 计时；流式解码，保留原始文本、检测框与复核截图。"""

from __future__ import annotations

import html
import importlib.metadata
import json
import os
import platform
import resource
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from .probe_subtitle_scan import events


def write_json(path: Path, payload: Any) -> None:
    """保存可直接阅读的实验记录。"""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_review(output: Path, merged: list[dict[str, Any]], save_crops: bool) -> None:
    """为每个候选提供带时间位置和代表截图的本地复核表。"""
    rows = []
    for index, event in enumerate(merged, 1):
        picture = (
            f'<a href="crops/{event["sample_id"]}.jpg">截图</a>' if save_crops else ""
        )
        rows.append(
            f"<tr><td>event_{index:05d}</td><td>{event['first_seen']:.3f}</td>"
            f"<td>{event['last_seen']:.3f}</td><td>{event['samples']}</td>"
            f"<td>{html.escape(event['text'])}</td><td>{picture}</td></tr>"
        )
    (output / "review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>整片 OCR 候选复核</title>'
        "<style>body{font-family:sans-serif}td,th{padding:6px;border:1px solid #ccc}"
        "table{border-collapse:collapse}</style><h1>整片 OCR 候选复核</h1>"
        "<p>时间单位为秒，first_seen / last_seen 是采样显示范围，不能作为发音边界。"
        "结果未经背景文字过滤，也未确认是否为实际发言。截图名称对应 samples.jsonl 的 id。</p>"
        "<table><tr><th>候选</th><th>first_seen</th><th>last_seen</th><th>采样数</th>"
        "<th>识别原文</th><th>画面</th></tr>" + "".join(rows) + "</table>",
        encoding="utf-8",
    )


@hydra.main(
    config_path="../../../configs/pipeline",
    config_name="subtitle_full_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """仅运行固定扫描，阶段分别计时，完整结束后才标记 completed。"""
    began = time.perf_counter()
    started_at = datetime.now().astimezone().isoformat()
    output = Path(str(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "samples.jsonl").exists():
        raise FileExistsError(f"保留已有实验，请指定新的 output_dir：{output}")
    OmegaConf.save(cfg, output / "config.yaml")
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    stage = time.perf_counter()
    RapidOCR = __import__("rapidocr_onnxruntime").RapidOCR
    ocr = RapidOCR(
        intra_op_num_threads=int(cfg.ocr_threads),
        inter_op_num_threads=1,
        det_limit_type="max",
        det_limit_side_len=int(cfg.ocr_limit_side_len),
    )
    load_seconds = time.perf_counter() - stage
    stage = time.perf_counter()
    ocr(np.zeros((128, int(cfg.ocr_limit_side_len), 3), np.uint8))
    warm_seconds = time.perf_counter() - stage
    stage = time.perf_counter()
    capture = cv2.VideoCapture(str(cfg.source))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开影片：{cfg.source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    expected_frames = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = expected_frames / fps
    open_seconds = time.perf_counter() - stage
    interval = float(cfg.fixed_interval)
    if interval <= 0:
        raise ValueError("fixed_interval 必须为正数")
    save_crops = bool(cfg.save_crops)
    if save_crops:
        (output / "crops").mkdir(exist_ok=True)
    samples: list[dict[str, Any]] = []
    decoded = 0
    decode_seconds = ocr_seconds = write_seconds = 0.0
    next_progress = time.perf_counter() + float(cfg.progress_interval)
    previous_time = -1.0
    try:
        with (output / "samples.jsonl").open("w", encoding="utf-8") as raw:
            while True:
                stage = time.perf_counter()
                ok, frame = capture.read()
                decode_seconds += time.perf_counter() - stage
                if not ok:
                    break
                frame_index = decoded
                decoded += 1
                position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not np.isfinite(position) or position < previous_time:
                    raise RuntimeError("解码时间坐标异常，不能继续固定间隔采样")
                previous_time = position
                if position + 1e-6 < len(samples) * interval:
                    continue
                stage = time.perf_counter()
                height, width = frame.shape[:2]
                x1, y1, x2, y2 = [
                    int(v * s)
                    for v, s in zip(
                        cfg.roi, [width, height, width, height], strict=True
                    )
                ]
                crop = np.ascontiguousarray(frame[y1:y2, x1:x2])
                decode_seconds += time.perf_counter() - stage
                stage = time.perf_counter()
                result, _ = ocr(crop)
                elapsed = time.perf_counter() - stage
                ocr_seconds += elapsed
                stage = time.perf_counter()
                boxes = [
                    {
                        "box": np.asarray(row[0]).tolist(),
                        "text": row[1],
                        "score": float(row[2]),
                    }
                    for row in sorted(
                        result or [], key=lambda row: (row[0][0][1], row[0][0][0])
                    )
                ]
                sample = {
                    "id": f"sample_{len(samples) + 1:05d}",
                    "frame": frame_index,
                    "time": position,
                    "scheduled_time": len(samples) * interval,
                    "text": "".join(box["text"] for box in boxes),
                    "boxes": boxes,
                    "ocr_seconds": elapsed,
                }
                if save_crops and not cv2.imwrite(
                    str(output / "crops" / f"{sample['id']}.jpg"),
                    crop,
                    [cv2.IMWRITE_JPEG_QUALITY, int(cfg.jpeg_quality)],
                ):
                    raise RuntimeError(f"截图写入失败：{sample['id']}")
                raw.write(json.dumps(sample, ensure_ascii=False) + "\n")
                samples.append(sample)
                write_seconds += time.perf_counter() - stage
                if time.perf_counter() >= next_progress:
                    raw.flush()
                    progress = {
                        "status": "running",
                        "decoded_frames": decoded,
                        "expected_frames": expected_frames,
                        "position_seconds": position,
                        "duration_seconds": duration,
                        "samples": len(samples),
                        "wall_seconds": time.perf_counter() - began,
                        "ocr_seconds": ocr_seconds,
                        "decode_seconds": decode_seconds,
                    }
                    write_json(output / "progress.json", progress)
                    print(json.dumps(progress, ensure_ascii=False), flush=True)
                    next_progress = time.perf_counter() + float(cfg.progress_interval)
    finally:
        capture.release()
    if decoded != expected_frames:
        raise RuntimeError(f"未解码完整影片：{decoded}/{expected_frames}")
    stage = time.perf_counter()
    merged = events(samples, cfg)
    sample_by_time = {sample["time"]: sample["id"] for sample in samples}
    for index, event in enumerate(merged, 1):
        event["id"] = f"event_{index:05d}"
        event["sample_id"] = sample_by_time[event["first_seen"]]
    write_json(output / "events.json", merged)
    write_review(output, merged, save_crops)
    export_seconds = time.perf_counter() - stage
    wall_seconds = time.perf_counter() - began
    summary = {
        "status": "completed",
        "started_at": started_at,
        "finished_at": datetime.now().astimezone().isoformat(),
        "source": str(cfg.source),
        "source_bytes": Path(str(cfg.source)).stat().st_size,
        "duration_seconds": duration,
        "last_frame_seconds": previous_time,
        "fps": fps,
        "decoded_frames": decoded,
        "expected_frames": expected_frames,
        "samples": len(samples),
        "nonempty_samples": sum(bool(sample["text"]) for sample in samples),
        "events": len(merged),
        "fixed_interval": interval,
        "max_sampling_delay_seconds": max(
            s["time"] - s["scheduled_time"] for s in samples
        ),
        "load_seconds": load_seconds,
        "warm_seconds": warm_seconds,
        "open_seconds": open_seconds,
        "decode_seconds": decode_seconds,
        "ocr_seconds": ocr_seconds,
        "sample_write_seconds": write_seconds,
        "event_export_seconds": export_seconds,
        "wall_seconds": wall_seconds,
        "other_seconds": wall_seconds
        - sum(
            [
                load_seconds,
                warm_seconds,
                open_seconds,
                decode_seconds,
                ocr_seconds,
                write_seconds,
                export_seconds,
            ]
        ),
        "real_time_factor": wall_seconds / duration,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "platform": platform.platform(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["rapidocr-onnxruntime", "onnxruntime", "opencv-python"]
        },
        "ort_providers": ocr.text_det.infer.session.get_providers(),
    }
    write_json(output / "summary.json", summary)
    write_json(output / "progress.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
