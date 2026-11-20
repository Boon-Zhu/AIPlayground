"""独立 OCR 实例的有界线程池；支持缓存截图基准与原片流式扫描。"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from .probe_subtitle_full import write_json, write_review
from .probe_subtitle_scan import events

from src.data.film_expansion.subtitle_ocr import Job, open_pool, ordered_results


def benchmark(cfg: DictConfig, output: Path) -> None:
    """同一批 JPEG 预加载后测稳态推理，不将历史原始画面结果当作真值。"""
    source = Path(str(cfg.input_dir))
    rows = [
        json.loads(line) for line in (source / "samples.jsonl").read_text().splitlines()
    ]
    indices = np.linspace(
        0, len(rows) - 1, min(len(rows), int(cfg.benchmark_samples)), dtype=int
    )
    jobs: list[Job] = []
    for index in indices:
        row = rows[int(index)]
        crop = cv2.imread(str(source / "crops" / f"{row['id']}.jpg"))
        if crop is None:
            raise ValueError(f"无法读取截图：{row['id']}")
        jobs.append(({k: row[k] for k in ["id", "time", "frame"]}, crop))
    write_json(output / "sample_ids.json", [j[0]["id"] for j in jobs])
    baseline = None
    summary = []
    for case in cfg.benchmark_cases:
        workers, threads = int(case.workers), int(case.threads)
        began = time.perf_counter()
        pool = open_pool(workers, threads, cfg)
        startup = time.perf_counter() - began
        try:
            for repeat in range(int(cfg.benchmark_repeats)):
                began, cpu_began = time.perf_counter(), time.process_time()
                results = list(
                    ordered_results(pool, jobs, workers * int(cfg.queue_per_worker))
                )
                wall, cpu = time.perf_counter() - began, time.process_time() - cpu_began
                signature = [(r["id"], r["text"], r["boxes"]) for r in results]
                if baseline is None:
                    baseline = signature
                different_text = sum(
                    a[1] != b[1] for a, b in zip(baseline, signature, strict=True)
                )
                different_boxes = sum(
                    a[2] != b[2] for a, b in zip(baseline, signature, strict=True)
                )
                assert [r["id"] for r in results] == [j[0]["id"] for j in jobs]
                record = {
                    "workers": workers,
                    "threads": threads,
                    "repeat": repeat + 1,
                    "samples": len(jobs),
                    "startup_seconds": startup,
                    "wall_seconds": wall,
                    "process_cpu_seconds": cpu,
                    "average_busy_cores": cpu / wall,
                    "text_differences": different_text,
                    "box_or_score_differences": different_boxes,
                }
                summary.append(record)
                write_json(
                    output / f"results_w{workers}_t{threads}_r{repeat + 1}.json",
                    results,
                )
                write_json(output / "summary.json", summary)
                print(json.dumps(record, ensure_ascii=False), flush=True)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


def film_jobs(cfg: DictConfig, output: Path, stats: dict[str, Any]) -> Iterator[Job]:
    """单路解码与裁剪作为生产者，不向线程传递视频解码器。"""
    capture = cv2.VideoCapture(str(cfg.source))
    if not capture.isOpened():
        raise ValueError(f"无法打开：{cfg.source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    stats.update(
        expected_frames=round(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        fps=fps,
        decoded_frames=0,
        samples=0,
        decode_seconds=0.0,
    )
    start, duration, interval = (
        float(cfg.start),
        float(cfg.duration),
        float(cfg.fixed_interval),
    )
    if start < 0 or duration < 0 or interval <= 0:
        raise ValueError("start/duration 必须非负，fixed_interval 必须为正数")
    previous = -1.0
    try:
        while True:
            began = time.perf_counter()
            ok, frame = capture.read()
            stats["decode_seconds"] += time.perf_counter() - began
            if not ok:
                break
            frame_index = stats["decoded_frames"]
            stats["decoded_frames"] += 1
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(position) or position < previous:
                raise ValueError("原片解码时间坐标异常")
            previous = position
            if duration and position >= start + duration:
                break
            if position + 1e-6 < start + stats["samples"] * interval:
                continue
            began = time.perf_counter()
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = [
                int(v * s) for v, s in zip(cfg.roi, [w, h, w, h], strict=True)
            ]
            crop = np.ascontiguousarray(frame[y1:y2, x1:x2])
            stats["decode_seconds"] += time.perf_counter() - began
            metadata = {
                "id": f"sample_{stats['samples'] + 1:05d}",
                "frame": frame_index,
                "time": position,
                "scheduled_time": start + stats["samples"] * interval,
            }
            if cfg.save_crops and not cv2.imwrite(
                str(output / "crops" / f"{metadata['id']}.jpg"),
                crop,
                [cv2.IMWRITE_JPEG_QUALITY, int(cfg.jpeg_quality)],
            ):
                raise RuntimeError("保存采样截图失败")
            stats["samples"] += 1
            yield metadata, crop
    finally:
        capture.release()
    stats["last_frame_seconds"] = previous
    if not duration and stats["decoded_frames"] != stats["expected_frames"]:
        raise RuntimeError("整片解码未完成")


def scan_film(cfg: DictConfig, output: Path) -> None:
    """原片并行扫描；各线程工作耗时之和不作为墙钟阶段耗时相加。"""
    if cfg.save_crops:
        (output / "crops").mkdir()
    began = time.perf_counter()
    workers = int(cfg.workers)
    pool = open_pool(workers, int(cfg.ocr_threads), cfg)
    startup = time.perf_counter() - began
    cpu_began = time.process_time()
    stats: dict[str, Any] = {}
    samples = []
    next_progress = time.perf_counter() + float(cfg.progress_interval)
    try:
        with (output / "samples.jsonl").open("w", encoding="utf-8") as raw:
            for sample in ordered_results(
                pool, film_jobs(cfg, output, stats), workers * int(cfg.queue_per_worker)
            ):
                raw.write(json.dumps(sample, ensure_ascii=False) + "\n")
                samples.append(sample)
                if time.perf_counter() >= next_progress:
                    raw.flush()
                    progress = {
                        "status": "running",
                        "completed_samples": len(samples),
                        "position_seconds": sample["time"],
                        "wall_seconds": time.perf_counter() - began,
                    }
                    write_json(output / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
                    next_progress = time.perf_counter() + float(cfg.progress_interval)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if not samples:
        raise ValueError("指定范围没有可采样画面")
    merged = events(samples, cfg)
    sample_ids = {s["time"]: s["id"] for s in samples}
    for index, event in enumerate(merged, 1):
        event.update(id=f"event_{index:05d}", sample_id=sample_ids[event["first_seen"]])
    write_json(output / "events.json", merged)
    write_review(output, merged, bool(cfg.save_crops))
    wall = time.perf_counter() - began
    summary = {
        **stats,
        "status": "completed",
        "workers": workers,
        "ocr_threads": int(cfg.ocr_threads),
        "startup_seconds": startup,
        "wall_seconds": wall,
        "process_cpu_seconds_after_startup": time.process_time() - cpu_began,
        "sum_worker_ocr_seconds": sum(s["ocr_seconds"] for s in samples),
        "events": len(merged),
        "max_sampling_delay_seconds": max(
            s["time"] - s["scheduled_time"] for s in samples
        ),
    }
    write_json(output / "summary.json", summary)
    write_json(output / "progress.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


@hydra.main(
    config_path="../../../configs/pipeline",
    config_name="subtitle_parallel_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """配置选择缓存基准或原片扫描，保留串行实验与生产默认配置。"""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    output = Path(str(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    if any(
        (output / name).exists()
        for name in ["samples.jsonl", "summary.json", "sample_ids.json"]
    ):
        raise FileExistsError("请指定新的 output_dir，避免覆盖实验")
    OmegaConf.save(cfg, output / "config.yaml")
    if cfg.mode == "benchmark":
        benchmark(cfg, output)
    elif cfg.mode == "film":
        scan_film(cfg, output)
    else:
        raise ValueError(f"未知模式：{cfg.mode}")


if __name__ == "__main__":
    main()
