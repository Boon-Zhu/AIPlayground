"""有界疑问补充：扩大取音、可选转写策略与原片字幕 OCR。"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from omegaconf import DictConfig, OmegaConf

from .audio import extract_audio, windows
from .records import digest, model_digest, read_json, write_json
from .transcription import Transcriber


class DoubtResolver:
    """一次适用策略最多一次，结果只作证据，不强改实际文本。"""

    def __init__(
        self,
        source: Path,
        root: Path,
        duration: float,
        roi: list[float] | None,
        cfg: DictConfig,
    ) -> None:
        self.source, self.root, self.duration, self.roi, self.cfg = (
            source,
            root,
            duration,
            roi,
            cfg,
        )
        self.models: dict[str, Transcriber] = {}
        self.ocr: Any | None = None

    def retry(self, row: dict[str, Any], strategy: str) -> list[dict[str, Any]]:
        """留存每个重试计算段，扩音仍不突破 ASR 计算上限。"""
        if strategy not in ("expand", "large", "separate"):
            raise ValueError(f"无效重试策略: {strategy}")
        selected = (
            str(self.cfg.asr_large_model)
            if strategy == "large"
            else str(self.cfg.asr_model)
        )
        key = digest(
            [
                row,
                strategy,
                model_digest(selected),
                str(self.cfg.separation_model),
                float(self.cfg.asr_limit),
                float(self.cfg.asr_overlap),
                float(self.cfg.retry_padding),
            ]
        )
        cached = self.root / "transcripts" / "retries" / f"{key}.json"
        if cached.exists():
            return read_json(cached)
        padding = float(self.cfg.retry_padding) if strategy == "expand" else 0.0
        ranges = windows(
            [
                [
                    max(0.0, row["start"] - padding),
                    min(self.duration, row["end"] + padding),
                ]
            ],
            limit=float(self.cfg.asr_limit),
            overlap=float(self.cfg.asr_overlap),
        )
        if selected not in self.models:
            self.close()
            config = OmegaConf.merge(self.cfg, {"asr_model": selected})
            assert isinstance(config, DictConfig)
            self.models[selected] = Transcriber(config)
        output = []
        for i, (start, end) in enumerate(ranges):
            path = self.root / "audio" / "retries" / f"{key}_{i}.wav"
            extract_audio(
                self.source,
                path,
                start=start,
                end=end,
                sample_rate=int(self.cfg.sample_rate),
                timeout=float(self.cfg.media_timeout),
                tolerance=float(self.cfg.audio_extract_tolerance),
            )
            recognition_audio = path
            if strategy == "separate":
                self.close()
                # 只改变识别输入，最终编码仍来自原片。
                target = path.parent / "separated"
                subprocess.run(
                    [
                        str(self.cfg.python_executable),
                        "-m",
                        "demucs",
                        "--two-stems",
                        "vocals",
                        "-n",
                        str(self.cfg.separation_model),
                        "-o",
                        str(target),
                        str(path),
                    ],
                    check=True,
                    timeout=float(self.cfg.media_timeout),
                )
                recognition_audio = (
                    target / str(self.cfg.separation_model) / path.stem / "vocals.wav"
                )
                config = OmegaConf.merge(self.cfg, {"asr_model": selected})
                assert isinstance(config, DictConfig)
                self.models[selected] = Transcriber(config)
            text = self.models[selected].transcribe(recognition_audio)
            output.append(
                {
                    "strategy": strategy,
                    "start": start,
                    "end": end,
                    "text": text,
                    "audio": str(recognition_audio),
                }
            )
        write_json(cached, output)
        return output

    def subtitles(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        """只扫疑问区间；背景误识别保留诊断，不作台词真值。"""
        if self.roi is None:
            raise ValueError("按需 OCR 需先在清单填写并确认 subtitle_roi")
        x, y, right, bottom = self.roi
        if not 0 <= x < right <= 1 or not 0 <= y < bottom <= 1:
            raise ValueError("subtitle_roi 必须为有效归一化矩形")
        key = digest(
            [row, self.roi, float(self.cfg.ocr_interval), "rapidocr-onnxruntime-1.4.4"]
        )
        path = self.root / "transcripts" / "ocr" / f"{key}.json"
        if path.exists():
            return read_json(path)
        if self.ocr is None:
            os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
            from rapidocr_onnxruntime import RapidOCR

            self.ocr = RapidOCR(
                intra_op_num_threads=int(self.cfg.cpu_workers),
                inter_op_num_threads=int(self.cfg.cpu_workers),
            )
        capture = cv2.VideoCapture(str(self.source))
        output = []
        try:
            for time in np.arange(
                row["start"], row["end"], float(self.cfg.ocr_interval)
            ):
                capture.set(cv2.CAP_PROP_POS_MSEC, float(time) * 1000)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("OCR 原片读取失败")
                height, width = frame.shape[:2]
                image = np.ascontiguousarray(
                    frame[
                        round(y * height) : round(bottom * height),
                        round(x * width) : round(right * width),
                    ]
                )
                result, _ = self.ocr(image)
                output.append(
                    {
                        "time": float(time),
                        "text": " ".join(r[1] for r in result or []),
                        "scores": [float(r[2]) for r in result or []],
                    }
                )
        finally:
            capture.release()
        write_json(path, output)
        return output

    def close(self) -> None:
        """不让重试模型与后续对齐模型同时驻留。"""
        for model in self.models.values():
            model.close()
        self.models.clear()
        self.ocr = None
