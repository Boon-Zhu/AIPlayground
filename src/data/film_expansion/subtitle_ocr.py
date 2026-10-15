"""有界并行字幕 OCR；独立工作实例，按原片采样顺序回收。"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from omegaconf import DictConfig

from .records import digest, file_digest, read_json, write_json

_LOCAL = threading.local()
Job = tuple[dict[str, Any], np.ndarray]
logger = logging.getLogger(__name__)


def initialize_worker(threads: int, limit: int, barrier: threading.Barrier) -> None:
    """每个线程独占 OCR 状态；预热完全部线程后才允许测量。"""
    try:
        RapidOCR = __import__("rapidocr_onnxruntime").RapidOCR
        _LOCAL.ocr = RapidOCR(
            intra_op_num_threads=threads,
            inter_op_num_threads=1,
            det_limit_type="max",
            det_limit_side_len=limit,
        )
        _LOCAL.ocr(np.zeros((128, limit, 3), np.uint8))
        barrier.wait()
    except BaseException:
        barrier.abort()
        raise


def worker_ready() -> None:
    """触发所有工作线程的初始化屏障。"""


def recognize(job: Job) -> dict[str, Any]:
    """单帧推理，不共享可变 OCR 实例；结果不携带图像数组。"""
    metadata, crop = job
    metadata = dict(metadata)
    cache_path = metadata.pop("cache_path", None)
    if cache_path and Path(cache_path).is_file():
        try:
            cached = read_json(Path(cache_path))
            result = cached["result"]
            if cached["checksum"] == digest(result) and all(
                result[k] == v for k, v in metadata.items()
            ):
                return result
        except (ValueError, KeyError, TypeError):
            pass
    began = time.perf_counter()
    result, _ = _LOCAL.ocr(crop)
    boxes = [
        {"box": np.asarray(r[0]).tolist(), "text": r[1], "score": float(r[2])}
        for r in sorted(result or [], key=lambda r: (r[0][0][1], r[0][0][0]))
    ]
    output = {
        **metadata,
        "text": "".join(b["text"] for b in boxes),
        "boxes": boxes,
        "ocr_seconds": time.perf_counter() - began,
    }
    if cache_path:
        write_json(Path(cache_path), {"result": output, "checksum": digest(output)})
    return output


def ordered_results(
    pool: ThreadPoolExecutor, jobs: Iterable[Job], capacity: int
) -> Iterator[dict[str, Any]]:
    """限制在途任务及内存；按提交顺序回收，避免并行完成顺序改变字幕时间线。"""
    if capacity < 1:
        raise ValueError("capacity 必须为正数")
    pending: deque[Future[dict[str, Any]]] = deque()
    for job in jobs:
        if len(pending) >= capacity:
            yield pending.popleft().result()
        pending.append(pool.submit(recognize, job))
    while pending:
        yield pending.popleft().result()


def open_pool(workers: int, threads: int, cfg: DictConfig) -> ThreadPoolExecutor:
    """创建并预热有界并发所需的全部独立实例。"""
    if workers < 1 or threads < 1:
        raise ValueError("workers 和 threads 必须为正数")
    barrier = threading.Barrier(workers)
    pool = ThreadPoolExecutor(
        max_workers=workers,
        initializer=initialize_worker,
        initargs=(threads, int(cfg.ocr_limit_side_len), barrier),
    )
    try:
        ready = [pool.submit(worker_ready) for _ in range(workers)]
        for future in ready:
            future.result()
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    return pool


def model_signature() -> dict[str, Any]:
    """只识别本地包及权重，不下载模型，不初始化 ONNX 会话。"""
    package = importlib.metadata.distribution("rapidocr-onnxruntime")
    weights = list(
        Path(str(package.locate_file("rapidocr_onnxruntime"))).rglob("*.onnx")
    )
    if not weights:
        raise ValueError("RapidOCR 包内缺少本地权重")
    return {
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["rapidocr-onnxruntime", "onnxruntime", "opencv-python"]
        },
        "weights": {p.name: file_digest(p) for p in sorted(weights)},
    }


def scan_subtitles(
    source: Path,
    output: Path,
    ranges: list[list[float]],
    roi: list[float],
    cfg: DictConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """连续解码声明范围，成功帧按内容签名逐项缓存，可从中断恢复。"""
    if (
        not isinstance(roi, list)
        or len(roi) != 4
        or not all(math.isfinite(v) for v in roi)
        or not 0 <= roi[0] < roi[2] <= 1
        or not 0 <= roi[1] < roi[3] <= 1
    ):
        raise ValueError("OCR 需在影片清单填写有效 subtitle_roi")
    if not ranges or any(not 0 <= a < b for a, b in ranges):
        raise ValueError("OCR 需有效处理范围")
    interval = float(cfg.fixed_interval)
    if interval <= 0 or int(cfg.queue_per_worker) < 1:
        raise ValueError("OCR 间隔和队列长度必须为正数")
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    output.mkdir(parents=True, exist_ok=True)
    if cfg.save_crops:
        (output / "crops").mkdir(exist_ok=True)
    began = time.perf_counter()
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"无法打开影片：{source}")
    width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    stats: dict[str, Any] = {
        "expected_frames": expected,
        "decoded_frames": 0,
        "crop_width": int(roi[2] * width) - int(roi[0] * width),
        "decode_seconds": 0.0,
    }

    def jobs() -> Iterator[Job]:
        range_index = count_in_range = count = 0
        previous = -1.0
        while True:
            before = time.perf_counter()
            ok, frame = capture.read()
            stats["decode_seconds"] += time.perf_counter() - before
            if not ok:
                if (
                    previous + interval < ranges[-1][1]
                    or stats["decoded_frames"] != expected
                ):
                    raise RuntimeError("OCR 解码提前结束，不能登记为完整扫描")
                break
            frame_index = stats["decoded_frames"]
            stats["decoded_frames"] += 1
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(position) or position < previous:
                raise ValueError("OCR 原片时间坐标异常")
            previous = position
            while range_index < len(ranges) and position >= ranges[range_index][1]:
                range_index += 1
                count_in_range = 0
            if range_index == len(ranges):
                break
            target = ranges[range_index][0] + count_in_range * interval
            if position + 1e-6 < target:
                continue
            if position - target >= interval:
                raise ValueError("OCR 原片存在超出采样间隔的时间跳跃")
            x1, y1, x2, y2 = [
                int(v * s)
                for v, s in zip(roi, [width, height, width, height], strict=True)
            ]
            crop = np.ascontiguousarray(frame[y1:y2, x1:x2])
            count += 1
            metadata = {
                "id": f"sample_{count:05d}",
                "frame": frame_index,
                "time": position,
                "scheduled_time": target,
                "range_index": range_index,
            }
            if cfg.save_crops:
                picture = output / "crops" / f"{metadata['id']}.jpg"
                if not cv2.imwrite(
                    str(picture),
                    crop,
                    [cv2.IMWRITE_JPEG_QUALITY, int(cfg.jpeg_quality)],
                ):
                    raise RuntimeError("OCR 采样截图写入失败")
            metadata["cache_path"] = str(output / "cache" / f"{metadata['id']}.json")
            count_in_range += 1
            yield metadata, crop
        stats["last_frame_seconds"] = previous

    samples = []
    pool = None
    try:
        pool = open_pool(int(cfg.workers), int(cfg.threads), cfg)
        next_progress = time.perf_counter() + float(cfg.progress_interval)
        with (output / "samples.jsonl").open("w", encoding="utf-8") as raw:
            for sample in ordered_results(
                pool, jobs(), int(cfg.workers) * int(cfg.queue_per_worker)
            ):
                raw.write(json.dumps(sample, ensure_ascii=False) + "\n")
                samples.append(sample)
                if time.perf_counter() >= next_progress:
                    raw.flush()
                    logger.info(
                        "OCR 完成 %d 次，原片 %.3f 秒，墙钟 %.2f 秒",
                        len(samples),
                        sample["time"],
                        time.perf_counter() - began,
                    )
                    next_progress = time.perf_counter() + float(cfg.progress_interval)
    finally:
        capture.release()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    stats.update(
        samples=len(samples),
        wall_seconds=time.perf_counter() - began,
        sum_worker_ocr_seconds=sum(s["ocr_seconds"] for s in samples),
    )
    write_json(output / "summary.json", stats)
    return samples, stats
