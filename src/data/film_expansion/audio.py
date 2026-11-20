"""区间媒体处理与流式 VAD；原片坐标贯穿所有阶段。"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf
from omegaconf import DictConfig


def probe(path: Path, timeout: float) -> dict[str, Any]:
    """读取实际音视频流信息。"""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    )
    info = json.loads(result.stdout)
    if not any(s["codec_type"] == "video" for s in info["streams"]):
        raise ValueError("影片缺少视频流")
    if not any(s["codec_type"] == "audio" for s in info["streams"]):
        raise ValueError("影片缺少音轨")
    return info


def extract_audio(
    source: Path,
    target: Path,
    *,
    start: float,
    end: float,
    sample_rate: int,
    timeout: float,
    tolerance: float,
) -> None:
    """取原始混合音轨，转换为模型输入的单声道 PCM。"""
    if not math.isfinite(start + end) or start < 0 or end <= start:
        raise ValueError("无效取音范围")
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-ss",
            str(start),
            "-i",
            str(source),
            "-t",
            str(end - start),
            "-vn",
            "-ac",
            "1",
            "-af",
            f"aresample={sample_rate}:async=1:first_pts=0,atrim=end_sample={round((end - start) * sample_rate)},asetpts=N/SR/TB",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        check=True,
        timeout=timeout,
    )
    info = sf.info(target)
    if abs(info.duration - (end - start)) > tolerance:
        raise ValueError(f"取音实际时长不符: {info.duration}")


def merge_ranges(ranges: list[list[float]]) -> list[list[float]]:
    """合并重叠/相接范围。"""
    merged: list[list[float]] = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def complement(ranges: list[list[float]], duration: float) -> list[list[float]]:
    """计算未覆盖区间，确保补扫不永久遗漏 VAD 阴性区域。"""
    result = []
    cursor = 0.0
    for start, end in merge_ranges(ranges):
        if start > cursor:
            result.append([cursor, start])
        cursor = max(cursor, end)
    if cursor < duration:
        result.append([cursor, duration])
    return result


def windows(
    ranges: list[list[float]], *, limit: float, overlap: float
) -> list[list[float]]:
    """计算分段；带重叠但每个段仍不超 limit。"""
    if limit <= 0 or not 0 <= overlap < limit:
        raise ValueError("分段长度和重叠配置无效")
    result = []
    for start, end in ranges:
        while start < end:
            stop = min(start + limit, end)
            result.append([start, stop])
            if stop == end:
                break
            start = stop - overlap
    return result


def speech_ranges(
    audio: Path, cfg: DictConfig, ranges: list[list[float]] | None = None
) -> tuple[list[list[float]], list[list[float]], str]:
    """逐块 ONNX 推理并保存概率；加载失败回退完整覆盖。"""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    import torch

    try:
        from silero_vad import load_silero_vad

        model = cast(Any, load_silero_vad(onnx=True))
    except (ImportError, OSError, RuntimeError) as exc:
        return [], [], f"VAD 回退固定分段: {exc}"
    probabilities = []
    hit = []
    with sf.SoundFile(audio) as handle:
        sr = handle.samplerate
        if sr != int(cfg.sample_rate) or sr != 16000:
            raise ValueError("Silero ONNX 基线要求 16kHz")
        step = int(cfg.vad_window_samples)
        duration = handle.frames / sr
        for low, high in ranges or [[0.0, duration]]:
            model.reset_states()
            handle.seek(round(low * sr))
            for index, block in enumerate(
                handle.blocks(
                    blocksize=step, frames=round((high - low) * sr), dtype="float32"
                )
            ):
                block = np.pad(block, (0, step - len(block)))
                probability = float(model(torch.from_numpy(block), sr).item())
                start = low + index * step / sr
                end = min(low + (index + 1) * step / sr, high)
                probabilities.append([start, probability])
                if probability >= float(cfg.vad_threshold):
                    hit.append([start, end])
    # 合并短静音；概率仍全量保留，不将 VAD 区间当训练切点。
    grouped: list[list[float]] = []
    for start, end in hit:
        if grouped and start - grouped[-1][1] <= float(cfg.vad_silence):
            grouped[-1][1] = end
        else:
            grouped.append([start, end])
    padded = [
        [
            max(0.0, a - float(cfg.audio_padding)),
            min(duration, b + float(cfg.audio_padding)),
        ]
        for a, b in grouped
    ]
    return merge_ranges(padded), probabilities, ""


def quiet_gap(audio: Path, start: float, end: float, cfg: DictConfig) -> bool:
    """相邻完整词之间的静音证据；不能单独证明切点安全。"""
    if end - start < float(cfg.min_pause):
        return False
    with sf.SoundFile(audio) as handle:
        handle.seek(max(0, round(start * handle.samplerate)))
        block = handle.read(
            max(0, round((end - start) * handle.samplerate)), dtype="float32"
        )
    return bool(len(block)) and float(np.sqrt(np.mean(block * block))) <= float(
        cfg.pause_rms
    )
