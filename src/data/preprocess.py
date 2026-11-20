"""预处理批量编排器：原始视频片段 → 训练就绪数据。

串联三个管线脚本（blendshape_extract / asr_align / text_summarize），
提供音视频预处理、批量编排、断点续跑、并发 LLM 调用。

Usage:
    # CLI
    python -m src.data.preprocess data/raw/ -o data/processed/

    # Python API（便捷函数）
    from src.data.preprocess import preprocess_clips
    reports = preprocess_clips("data/raw/", "data/processed/", cfg)

    # Python API（有状态类，复用配置）
    from src.data.preprocess import ClipPreprocessor
    preprocessor = ClipPreprocessor(cfg)
    reports = preprocessor.process("data/raw/", "data/processed/")
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, cast

import numpy as np
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class PreprocessError(Exception):
    """预处理过程中不可恢复的错误。"""


class PreprocessQualityError(PreprocessError):
    """质量门判定的片段级失败（可归类，写入 preprocess_failures.json）。"""

    def __init__(self, step: str, category: str, message: str) -> None:
        super().__init__(message)
        self.step = step
        self.category = category


# preprocess_failures.json 的 category 枚举（音视频失败）
AV_FAILURE_CATEGORIES: tuple[str, ...] = (
    "全帧无人脸",
    "连续缺失超限",
    "多人脸占比超限",
    "时间对齐信号为空",
    "有效帧占比不足",
    "其他",
)
# LLM 文本摘要失败与音视频失败分列，使用独立 category
LLM_FAILURE_CATEGORY = "LLM 文本摘要失败"


def _categorize_av_failure(exc: BaseException) -> tuple[str, str]:
    """把音视频阶段异常映射为 (step, category)，供结构化失败清单归类。"""
    if isinstance(exc, PreprocessQualityError):
        return exc.step, exc.category

    message = str(exc)
    if "未检出人脸" in message:
        return "blendshape", "全帧无人脸"
    if "连续缺失帧" in message:
        return "blendshape", "连续缺失超限"
    if "多人脸帧占比" in message:
        return "blendshape", "多人脸占比超限"
    if "时间对齐信号为空" in message:
        return "asr_align", "时间对齐信号为空"
    if "有效帧占比" in message:
        return "blendshape", "有效帧占比不足"
    return "其他", "其他"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class ClipInfo:
    """单个片段的元数据。

    G-P5: character_overview 为 JSON 字符串，由嵌套对象经 json.dumps() 序列化。
    ADR-0006: audio_path 为可选独立语音源（存在时音频链路优先消费）。
    """

    clip_id: str
    video_path: Path  # video.mp4 路径
    transcript: str  # current_line（来自 transcript.txt）
    dialogue_context: str  # 对话上下文（来自 context.json）
    character_overview: str  # 角色概述 JSON 字符串（来自 context.json）
    audio_path: Path | None = None  # 可选 audio.wav（ADR-0006，E-9）
    transcript_path: Path | None = None
    context_path: Path | None = None


# ---------------------------------------------------------------------------
# 预处理编排器
# ---------------------------------------------------------------------------


class ClipPreprocessor:
    """批量预处理编排器。

    接收已切好的 {clip_id}/ 目录，串行处理音视频（GPU 安全），
    仅文本摘要跨片段并发（G-P3）。

    G-P4: 片段级 checkpoint（完成即追加）。
    G-P8: checkpoint（机读）+ report（人读）分离。
    """

    def __init__(self, cfg: DictConfig) -> None:
        """存储配置，验证关键值。

        Args:
            cfg: pipeline preprocess 配置节。
        """
        # 输入/输出默认值（process() 实参可覆盖）
        self._default_input_dir: str = cfg.get("input_dir", "data/raw")
        self._default_output_dir: str = cfg.get("output_dir", "data/processed")

        # 音视频处理
        self._demucs_model: str = cfg.get("demucs_model", "htdemucs")
        self._skip_demucs: bool = cfg.get("skip_demucs", False)
        self._keep_video: bool = cfg.get("keep_video", False)
        self._target_fps: int = cfg.get("target_fps", 30)
        self._target_sr: int = cfg.get("target_sr", 16000)

        # 批量编排
        self._max_workers: int = cfg.get("max_workers", 4)
        self._requests_per_second: int | None = cfg.get("requests_per_second", 5)
        self._checkpoint_filename: str = cfg.get(
            "checkpoint_file", "preprocess_checkpoint.json"
        )

        # 验证
        if self._max_workers < 1:
            raise ValueError(f"max_workers 必须 >= 1，当前: {self._max_workers}")

        # 懒加载
        self._separator: Any = None  # demucs Separator
        self._aligner: Any = None  # ASRAligner（进程内复用，见 _get_aligner）
        self._pipeline_cfg: DictConfig | None = None

        # 限速状态（线程安全）
        self._rate_limit_lock: Lock = Lock()
        self._last_request_time: float = 0.0

    # ---- 配置懒加载 ---------------------------------------------------------

    def _get_pipeline_cfg(self) -> DictConfig:
        """懒加载完整管线配置，供子脚本使用。"""
        if self._pipeline_cfg is None:
            self._pipeline_cfg = cast(
                DictConfig, OmegaConf.load("configs/pipeline/default.yaml")
            )
        return self._pipeline_cfg

    # ---- 音频管线 -----------------------------------------------------------

    def _extract_audio(self, source_path: Path) -> Path:
        """提取音频为单声道中间 WAV（保持原始采样率，重采样在 demucs 后）。

        ADR-0006/E-9 双分支：已有 WAV 直读（torchaudio，mono 化）；否则
        PyAV 从视频容器提取音频流。

        Args:
            source_path: 输入 WAV 或视频路径。

        Returns:
            提取的 WAV 文件路径（同目录 `{stem}_raw.wav`）。
        """
        if source_path.suffix.lower() == ".wav":
            return self._extract_audio_from_wav(source_path)
        return self._extract_audio_from_video(source_path)

    def _extract_audio_from_video(self, video_path: Path) -> Path:
        """PyAV 从视频容器提取音频流，保存为 WAV 中间文件。

        保持原始采样率，不做重采样（重采样在 demucs 之后统一处理）。

        Args:
            video_path: 输入视频路径。

        Returns:
            提取的 WAV 文件路径。

        Raises:
            FileNotFoundError: 视频文件不存在。
            ValueError: 视频中无音频流。
        """
        import av
        import torch
        import torchaudio

        video_str = str(video_path)
        if not os.path.isfile(video_str):
            raise FileNotFoundError(f"视频文件不存在: {video_str}")

        output_path = video_path.parent / f"{video_path.stem}_raw.wav"
        container = av.open(video_str)

        try:
            audio_stream = container.streams.audio[0]
        except (IndexError, KeyError):
            container.close()
            raise ValueError(f"视频中未找到音频流: {video_str}")

        # 解码所有音频帧
        frames: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()  # (channels, samples)
            frames.append(arr)

        container.close()

        if not frames:
            raise ValueError(f"音频流无有效帧: {video_str}")

        audio = np.concatenate(frames, axis=1)  # (C, total_samples)

        # 转换为单声道
        if audio.shape[0] > 1:
            audio = audio.mean(axis=0, keepdims=True)

        waveform = torch.from_numpy(audio).float()
        torchaudio.save(str(output_path), waveform, audio_stream.rate)

        logger.debug(f"音频提取完成: {output_path} ({waveform.shape[1]} 采样点)")
        return output_path

    def _extract_audio_from_wav(self, wav_path: Path) -> Path:
        """独立 WAV 源直读并 mono 化，保存为中间 WAV（ADR-0006/E-9）。

        与视频分支产物规格一致：单声道、保持原始采样率。直接引用源 WAV
        不可行（调用方 finally 会删除 raw 中间件），必须生成副本。

        Args:
            wav_path: 输入 WAV 路径（如 raw clip 目录的 audio.wav）。

        Returns:
            中间 WAV 路径（同目录 `{stem}_raw.wav`）。

        Raises:
            FileNotFoundError: WAV 文件不存在。
            RuntimeError: WAV 无法解码/为空。
        """
        import torchaudio

        if not os.path.isfile(str(wav_path)):
            raise FileNotFoundError(f"音频文件不存在: {wav_path}")

        output_path = wav_path.parent / f"{wav_path.stem}_raw.wav"
        try:
            waveform, sample_rate = torchaudio.load(str(wav_path))
        except Exception as e:
            raise RuntimeError(f"无法解码 WAV: {wav_path} ({e})") from e
        if waveform.numel() == 0:
            raise RuntimeError(f"WAV 无有效采样: {wav_path}")

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)  # → 单声道
        torchaudio.save(str(output_path), waveform, sample_rate)

        logger.debug(f"WAV 音频提取完成: {output_path} ({waveform.shape[1]} 采样点)")
        return output_path

    def _get_separator(self) -> Any:
        """懒加载 demucs Separator（首次调用触发模型下载 ~80MB）。"""
        if self._separator is None:
            from demucs.api import (  # pyright: ignore[reportMissingImports]
                Separator,
            )

            logger.info(f"加载 demucs 模型: {self._demucs_model}")
            self._separator = Separator(model=self._demucs_model)
        return self._separator

    def _get_aligner(self) -> Any:
        """懒加载并复用 ASRAligner（2026-09-23）。

        原先每个 clip 新建 ASRAligner，导致 0.6B 对齐模型重复加载（实测
        1.23 s/clip）；改为进程内复用后降至 0.10 s/clip。Phase 1 为单线程
        串行执行，不存在并发访问；Phase 2 的线程池只做文本摘要，不触碰本实例。
        """
        if self._aligner is None:
            from src.data.asr_align import ASRAligner

            self._aligner = ASRAligner(self._get_pipeline_cfg().asr_align)
        return self._aligner

    def _separate_vocals(self, audio_path: Path) -> Path:
        """demucs 人声分离，输出人声 WAV。

        Args:
            audio_path: 输入音频 WAV 路径。

        Returns:
            人声 WAV 文件路径（保存在同目录）。
        """
        import torchaudio

        output_path = audio_path.parent / f"{audio_path.stem}_vocals.wav"

        separator = self._get_separator()
        _, separated = separator.separate_audio_file(str(audio_path))

        # demucs 返回: {sources: OrderedDict, model_output: ...}
        # 实际 API: (origin, separated_dict)
        vocals = separated["vocals"]  # (channels, samples) tensor

        torchaudio.save(str(output_path), vocals.cpu(), separator.samplerate)

        logger.debug(f"人声分离完成: {output_path}")
        return output_path

    def _resample_audio(self, audio_path: Path, output_path: Path) -> Path:
        """torchaudio 音频重采样 → 目标采样率。

        Args:
            audio_path: 输入音频 WAV 路径。
            output_path: 输出路径。

        Returns:
            output_path。
        """
        import torchaudio

        waveform, sr = torchaudio.load(str(audio_path))

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)  # → 单声道

        if sr != self._target_sr:
            resampler = torchaudio.transforms.Resample(sr, self._target_sr)
            waveform = resampler(waveform)

        os.makedirs(str(output_path.parent), exist_ok=True)
        torchaudio.save(str(output_path), waveform, self._target_sr)

        logger.debug(f"音频重采样完成: {output_path} ({self._target_sr}Hz)")
        return output_path

    # ---- 视频管线 -----------------------------------------------------------

    def _resample_video(self, video_path: Path) -> Path:
        """OpenCV 帧率重采样 → target_fps。

        逐帧读取原始视频，按时间戳选取最接近的帧写入新视频。

        Args:
            video_path: 输入视频路径。

        Returns:
            重采样后的视频路径（同目录，`{stem}_30fps.mp4`）。
        """
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"视频无法打开: {video_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps <= 0:
            src_fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        output_path = video_path.parent / f"{video_path.stem}_30fps.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        writer = cv2.VideoWriter(
            str(output_path), fourcc, self._target_fps, (width, height)
        )

        src_duration = total_frames / src_fps
        target_frames = int(src_duration * self._target_fps)

        current_frame: np.ndarray | None = None
        src_idx = 0

        for t in range(target_frames):
            target_time = t / self._target_fps
            target_src_idx = min(int(target_time * src_fps), total_frames - 1)

            # 读取到目标帧位置
            while src_idx <= target_src_idx:
                ret, frame = cap.read()
                if not ret:
                    break
                current_frame = frame
                src_idx += 1

            if current_frame is not None:
                writer.write(current_frame)

        cap.release()
        writer.release()

        logger.debug(
            f"帧率重采样完成: {output_path} "
            f"({total_frames}@{src_fps:.1f}fps -> {target_frames}@{self._target_fps}fps)"
        )
        return output_path

    # ---- 片段扫描 -----------------------------------------------------------

    def _scan_clips(self, input_dir: Path) -> list[ClipInfo]:
        """扫描输入目录，收集所有有效片段。

        每个子目录为一个片段，需包含 video.mp4 和 transcript.txt。
        context.json 为可选，缺失时对话上下文和角色概述为空字符串。

        Args:
            input_dir: 数据根目录（含 {clip_id}/ 子目录）。

        Returns:
            ClipInfo 列表（按 clip_id 排序）。

        Raises:
            FileNotFoundError: input_dir 不存在或没有有效片段。
        """
        if (input_dir.parent / ".publishing.json").is_file():
            raise RuntimeError("影片交付事务尚未完成，请先恢复发布再运行 preprocess")
        if not input_dir.is_dir():
            raise FileNotFoundError(f"输入目录不存在: {input_dir}")

        clips: list[ClipInfo] = []

        for entry in sorted(input_dir.iterdir()):
            if not entry.is_dir():
                continue

            clip_id = entry.name
            video_path = entry / "video.mp4"
            transcript_path = entry / "transcript.txt"
            context_path = entry / "context.json"
            audio_path = entry / "audio.wav"

            if not video_path.is_file():
                logger.warning(f"跳过 {clip_id}: 缺少 video.mp4")
                continue

            if not transcript_path.is_file():
                raise FileNotFoundError(
                    f"{clip_id}: 缺少 transcript.txt。"
                    f"每个片段目录必须包含 video.mp4 + transcript.txt"
                )

            transcript = transcript_path.read_text(encoding="utf-8").strip()
            if not transcript:
                # N-9（cn-cvs-import-plan）：空转写只跳过该片段，不中断整批；
                # 与「缺少 video.mp4」的既有行为一致（导入端已过滤，此处兜底）。
                logger.warning(f"跳过 {clip_id}: transcript.txt 为空")
                continue

            # 共享契约只报告历史诊断，不改变本入口既有处置。
            from src.data.contracts import validate_raw_clip

            for issue in validate_raw_clip(entry, mode="legacy"):
                logger.warning("%s: %s", clip_id, issue.message)

            # context.json 可选
            dialogue_context = ""
            character_overview = ""
            if context_path.is_file():
                try:
                    ctx = json.loads(context_path.read_text(encoding="utf-8"))
                    dialogue_context = ctx.get("dialogue_context", "")
                    # G-P5: 嵌套对象 → JSON 字符串
                    char_ov = ctx.get("character_overview", {})
                    if isinstance(char_ov, dict):
                        character_overview = json.dumps(char_ov, ensure_ascii=False)
                    elif isinstance(char_ov, str):
                        character_overview = char_ov
                except json.JSONDecodeError as e:
                    logger.warning(f"{clip_id}: context.json 解析失败: {e}，使用空值")

            clips.append(
                ClipInfo(
                    clip_id=clip_id,
                    video_path=video_path,
                    transcript=transcript,
                    dialogue_context=dialogue_context,
                    character_overview=character_overview,
                    audio_path=audio_path if audio_path.is_file() else None,
                    transcript_path=transcript_path,
                    context_path=context_path if context_path.is_file() else None,
                )
            )

        if not clips:
            raise FileNotFoundError(
                f"输入目录 {input_dir} 中未找到有效片段（需包含 video.mp4 + transcript.txt）"
            )

        logger.info(f"扫描到 {len(clips)} 个片段")
        return clips

    # ---- 单片段处理 ---------------------------------------------------------

    @staticmethod
    def _alignment_word_count(alignment_path: Path) -> int | None:
        """读取时间对齐信号 JSON 的词数；文件缺失或非法时返回 None（无法判定）。"""
        if not alignment_path.is_file():
            return None
        try:
            data = json.loads(alignment_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if isinstance(data, list):
            return len(data)
        return None

    # ---- 质量门阈值与统计序列化 ---------------------------------------------

    def _min_valid_frame_ratio(self) -> float:
        """读取并校验 blendshape_extract.min_valid_frame_ratio（须在 [0, 1]）。"""
        blendshape_cfg = self._get_pipeline_cfg().blendshape_extract
        min_valid_frame_ratio = float(blendshape_cfg.get("min_valid_frame_ratio", 0.5))
        if not 0.0 <= min_valid_frame_ratio <= 1.0:
            raise ValueError(
                f"blendshape_extract.min_valid_frame_ratio 必须在 [0, 1]，"
                f"当前: {min_valid_frame_ratio}"
            )
        return min_valid_frame_ratio

    @staticmethod
    def _stats_to_dict(stats: Any) -> dict[str, Any] | None:
        """把 BlendshapeFrameStats 转成可序列化 dict；None 原样返回。"""
        if stats is None:
            return None
        total = int(stats.total_frames)
        valid = int(stats.valid_frames)
        return {
            "total_frames": total,
            "valid_frames": valid,
            "no_face_frames": int(stats.no_face_frames),
            "multi_face_frames": int(stats.multi_face_frames),
            "letterbox_trimmed_frames": int(
                getattr(stats, "letterbox_trimmed_frames", 0)
            ),
            "tile_rescued_frames": int(getattr(stats, "tile_rescued_frames", 0)),
            "valid_frame_ratio": (valid / total) if total else 0.0,
        }

    # ---- 阶段方法（串行与阶段级并行共用，均不含质量门） --------------------

    def prepare_vocals(
        self,
        clip: ClipInfo,
        output_dir: Path,
        force: bool,
    ) -> Path:
        """音频阶段：提取音轨 → demucs 人声分离 → 16k 单声道 `_vocals.wav`。

        Args:
            clip: 片段元数据。
            output_dir: 输出根目录。
            force: 保留参数以与阶段方法签名一致（本阶段产物恒定覆盖）。

        Returns:
            `{output_dir}/{clip_id}/{clip_id}_vocals.wav` 路径。
        """
        del force  # 音频阶段无"跳过已存在"语义：vocals 恒定重算
        clip_out = output_dir / clip.clip_id
        clip_out.mkdir(parents=True, exist_ok=True)

        audio_source = (
            clip.audio_path if clip.audio_path is not None else clip.video_path
        )
        raw_audio = self._extract_audio(audio_source)
        vocals_out: Path | None = None

        try:
            if self._skip_demucs:
                logger.info(f"{clip.clip_id}: 跳过人声分离（skip_demucs=true）")
                vocals_path = raw_audio
            else:
                vocals_path = self._separate_vocals(raw_audio)

            vocals_out = clip_out / f"{clip.clip_id}_vocals.wav"
            self._resample_audio(vocals_path, vocals_out)
        finally:
            # 清理中间文件
            if raw_audio.exists():
                raw_audio.unlink()
            if not self._skip_demucs:
                vocals_raw = raw_audio.parent / f"{raw_audio.stem}_vocals.wav"
                if (
                    vocals_raw.exists()
                    and vocals_out is not None
                    and vocals_raw != vocals_out
                ):
                    vocals_raw.unlink()

        assert vocals_out is not None, "audio pipeline must produce vocals_out"
        return vocals_out

    def extract_blendshape(
        self,
        clip: ClipInfo,
        output_dir: Path,
        force: bool,
    ) -> dict[str, Any]:
        """视频阶段：帧率重采样 → Blendshape → `_blendshape.npy`。

        不判定质量阈值（有效帧占比门由调用方按配置判定）。

        Returns:
            ``{"steps": {"blendshape": path}, "stats": dict | None}``；
            命中已存在产物时 ``stats`` 为 None（与既有语义一致：门禁无法判定则跳过）。
        """
        clip_out = output_dir / clip.clip_id
        clip_out.mkdir(parents=True, exist_ok=True)

        video_30fps = self._resample_video(clip.video_path)
        try:
            from src.data.blendshape_extract import BlendshapeExtractor

            blendshape_cfg = self._get_pipeline_cfg().blendshape_extract
            blend_out = clip_out / f"{clip.clip_id}_blendshape.npy"
            extractor = BlendshapeExtractor(blendshape_cfg)
            extractor.extract_to_file(str(video_30fps), str(blend_out), force=force)
            return {
                "steps": {"blendshape": str(blend_out)},
                "stats": self._stats_to_dict(extractor.last_frame_stats),
            }
        finally:
            # G-P6: 默认删除重采样视频
            if not self._keep_video and video_30fps.exists():
                video_30fps.unlink()

    def align_transcript(
        self,
        clip: ClipInfo,
        vocals_path: Path,
        output_dir: Path,
        force: bool,
    ) -> dict[str, Any]:
        """ASR 阶段：词级时间对齐 → `_alignment.json`（不判定空值门）。

        Returns:
            ``{"steps": {"alignment": path}, "word_count": int | None}``
        """
        clip_out = output_dir / clip.clip_id
        clip_out.mkdir(parents=True, exist_ok=True)

        alignment_out = clip_out / f"{clip.clip_id}_alignment.json"
        aligner = self._get_aligner()
        aligner.align_to_file(
            str(vocals_path), clip.transcript, str(alignment_out), force=force
        )
        return {
            "steps": {"alignment": str(alignment_out)},
            "word_count": self._alignment_word_count(alignment_out),
        }

    def _process_one(
        self,
        clip: ClipInfo,
        output_dir: Path,
        force: bool,
    ) -> dict[str, Any]:
        """处理单个片段的音视频管线（GPU 安全，不含文本摘要）。

        流程: 音频提取 → 人声分离 → 音频重采样 → 视频重采样 → Blendshape → ASR 对齐

        Args:
            clip: 片段元数据。
            output_dir: 输出根目录。
            force: 是否覆盖已存在的输出文件。

        Returns:
            片段处理报告（不含文本摘要结果）。
        """
        report: dict[str, Any] = {"clip_id": clip.clip_id, "steps": {}}

        # ---- 音频准备 ----
        vocals_out = self.prepare_vocals(clip, output_dir, force)
        report["steps"]["audio"] = str(vocals_out)

        # ---- 视频（Blendshape） ----
        video = self.extract_blendshape(clip, output_dir, force)
        report["steps"].update(video["steps"])

        # 有效帧占比质量门（阈值来自 configs/pipeline/default.yaml；先校验配置合法性）
        min_valid_frame_ratio = self._min_valid_frame_ratio()
        stats = video["stats"]
        if stats is not None and stats["valid_frame_ratio"] < min_valid_frame_ratio:
            raise PreprocessQualityError(
                step="blendshape",
                category="有效帧占比不足",
                message=(
                    f"有效帧占比 {stats['valid_frame_ratio']:.1%} 低于阈值 "
                    f"{min_valid_frame_ratio:.1%}"
                    f"（有效 {stats['valid_frames']}/{stats['total_frames']} 帧，"
                    f"无脸 {stats['no_face_frames']}，"
                    f"多人脸 {stats['multi_face_frames']}）"
                ),
            )

        # ---- ASR 对齐 ----
        asr = self.align_transcript(clip, vocals_out, output_dir, force)
        report["steps"].update(asr["steps"])

        # 时间对齐信号空值门：词数 = 0 视为该 clip 失败
        if asr["word_count"] == 0:
            alignment_path = Path(str(asr["steps"]["alignment"]))
            raise PreprocessQualityError(
                step="asr_align",
                category="时间对齐信号为空",
                message=f"时间对齐信号为空: {alignment_path.name} 词数为 0",
            )

        return report

    # ---- 文本摘要 -----------------------------------------------------------

    def _call_summarize(
        self,
        clip: ClipInfo,
        output_dir: Path,
        force: bool,
    ) -> dict[str, Any]:
        """生成文本摘要（deterministic 装配或 LLM API；线程安全，G14）。

        Args:
            clip: 片段元数据。
            output_dir: 输出根目录。
            force: 是否覆盖已存在的输出。

        Returns:
            {emotion, traits, context} 摘要结果。
        """
        from src.data.text_summarize import build_summarizer
        from src.data.text_provenance import (
            summary_is_current,
            summary_provenance_payload,
            summary_source_fingerprint,
            write_json_atomic,
        )

        summary_out = output_dir / clip.clip_id / f"{clip.clip_id}_summary.json"
        provenance_out = (
            output_dir / clip.clip_id / f"{clip.clip_id}_summary_provenance.json"
        )
        summarize_cfg = self._get_pipeline_cfg().text_summarize
        provenance_enabled = bool(summarize_cfg.get("provenance_enabled", False))
        source_fingerprint: str | None = None
        source_files: dict[str, Path] = {}
        if provenance_enabled:
            summarize_payload = cast(
                dict[str, Any],
                OmegaConf.to_container(summarize_cfg, resolve=True),
            )
            source_files = {
                label: path
                for label, path in (
                    ("transcript", clip.transcript_path),
                    ("context", clip.context_path),
                )
                if path is not None
            }
            source_fingerprint = summary_source_fingerprint(
                current_line=clip.transcript,
                dialogue_context=clip.dialogue_context,
                character_overview=clip.character_overview,
                summarizer_config=summarize_payload,
                source_files=source_files,
            )

        # B2-13: 未启用版本闭环时保持既有跳过语义；启用后只复用仍匹配的摘要。
        if summary_out.is_file() and not force:
            if not provenance_enabled:
                logger.info(f"文本摘要已存在，跳过: {summary_out}")
                return json.loads(summary_out.read_text(encoding="utf-8"))
            assert source_fingerprint is not None
            if summary_is_current(
                summary_path=summary_out,
                provenance_path=provenance_out,
                expected_source_fingerprint=source_fingerprint,
            ):
                logger.info(f"文本摘要及来源版本仍有效，跳过: {summary_out}")
                return json.loads(summary_out.read_text(encoding="utf-8"))
            logger.warning(f"文本摘要来源或派生版本已失效，将重建: {summary_out}")

        summary_mode = str(summarize_cfg.get("summary_mode", "llm"))

        # 限速仅对真实 LLM 调用生效（deterministic 模式无 API 调用）
        if summary_mode == "llm" and self._requests_per_second:
            with self._rate_limit_lock:
                now = time.monotonic()
                min_interval = 1.0 / self._requests_per_second
                elapsed = now - self._last_request_time
                if elapsed < min_interval:
                    time.sleep(min_interval - elapsed)
                self._last_request_time = time.monotonic()

        summarizer = build_summarizer(summarize_cfg)

        result = summarizer.summarize(
            clip.transcript,
            clip.dialogue_context,
            clip.character_overview,
        )

        # 保存
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_bytes = json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8")
        summary_out.write_bytes(summary_bytes)
        if provenance_enabled:
            assert source_fingerprint is not None
            provenance = summary_provenance_payload(
                summary=result,
                source_fingerprint=source_fingerprint,
                summary_bytes=summary_bytes,
                source_files=source_files,
            )
            write_json_atomic(provenance_out, provenance)

        return result

    # ---- 断点续跑 -----------------------------------------------------------

    def _checkpoint_load(self, output_dir: Path) -> set[str]:
        """加载已完成片段集合。

        G-P4: checkpoint 为 clip_id JSON 数组。不存在则返回空集。
        """
        checkpoint_path = output_dir / self._checkpoint_filename
        if not checkpoint_path.is_file():
            return set()

        try:
            data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return {str(cid) for cid in data}
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning(f"checkpoint 文件损坏，忽略: {e}")

        return set()

    def _checkpoint_save(self, clip_id: str, output_dir: Path) -> None:
        """追加 clip_id 到 checkpoint 文件（G-P4）。"""
        checkpoint_path = output_dir / self._checkpoint_filename
        completed = self._checkpoint_load(output_dir)
        completed.add(clip_id)
        checkpoint_path.write_text(
            json.dumps(sorted(completed), ensure_ascii=False),
            encoding="utf-8",
        )

    # ---- 报告 ---------------------------------------------------------------

    def _write_report(self, output_dir: Path, reports: list[dict[str, Any]]) -> None:
        """写入人类可读的处理报告（G-P8: 与 checkpoint 分离）。"""
        report_path = output_dir / "preprocess_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "output_dir": str(output_dir),
                    "total": len(reports),
                    "succeeded": sum(1 for r in reports if r.get("status") == "ok"),
                    "failed": sum(1 for r in reports if r.get("status") == "error"),
                    "clips": reports,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(f"处理报告已保存: {report_path}")

    def _write_refresh_report(
        self, output_dir: Path, reports: list[dict[str, Any]]
    ) -> None:
        """写入已完成片段的派生文本刷新审计。"""
        if not reports:
            return
        report_path = output_dir / "context_version_refresh.json"
        report_path.write_text(
            json.dumps(
                {
                    "total": len(reports),
                    "succeeded": sum(
                        1 for report in reports if report.get("status") == "ok"
                    ),
                    "failed": sum(
                        1 for report in reports if report.get("status") == "error"
                    ),
                    "clips": reports,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(f"Context 派生版本刷新报告已保存: {report_path}")

    def _refresh_completed_summaries(
        self, clips: list[ClipInfo], output_dir: Path
    ) -> list[dict[str, Any]]:
        """对已完成音视频片段复核摘要来源版本；只重建失效派生文本。"""
        reports: list[dict[str, Any]] = []
        for clip in clips:
            summary_path = output_dir / clip.clip_id / f"{clip.clip_id}_summary.json"
            provenance_path = (
                output_dir / clip.clip_id / f"{clip.clip_id}_summary_provenance.json"
            )
            before = (
                summary_path.read_bytes() if summary_path.is_file() else None,
                provenance_path.read_bytes() if provenance_path.is_file() else None,
            )
            try:
                self._call_summarize(clip, output_dir, force=False)
            except Exception as exc:
                logger.exception(f"{clip.clip_id}: Context 派生版本刷新失败")
                reports.append(
                    {
                        "clip_id": clip.clip_id,
                        "status": "error",
                        "step": "summary",
                        "category": LLM_FAILURE_CATEGORY,
                        "error": f"Context 派生版本刷新失败: {exc}",
                    }
                )
                continue
            after = (
                summary_path.read_bytes() if summary_path.is_file() else None,
                provenance_path.read_bytes() if provenance_path.is_file() else None,
            )
            if after == before:
                continue
            provenance = (
                json.loads(provenance_path.read_text(encoding="utf-8"))
                if provenance_path.is_file()
                else {}
            )
            reports.append(
                {
                    "clip_id": clip.clip_id,
                    "status": "ok",
                    "steps": {"summary": str(summary_path)},
                    "summary_refreshed": True,
                    "derived_version": provenance.get("derived_version"),
                }
            )
        return reports

    def _write_failures(
        self,
        output_dir: Path,
        av_failures: list[dict[str, Any]],
        llm_failures: list[dict[str, Any]],
    ) -> None:
        """写入结构化失败清单（与 checkpoint/report 同生命周期）。

        元素为 {clip_id, step, error, category}；音视频失败与 LLM 文本摘要失败分列。
        """
        failures_path = output_dir / "preprocess_failures.json"
        failures_path.write_text(
            json.dumps(
                {
                    "total": len(av_failures) + len(llm_failures),
                    "av_failures": av_failures,
                    "llm_failures": llm_failures,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(f"失败清单已保存: {failures_path}")

    # ---- 主编排 -------------------------------------------------------------

    def process(
        self,
        input_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        force: bool = False,
    ) -> list[dict[str, Any]]:
        """批量预处理主编排方法（G-P3: 串行 GPU + LLM 线程池并发）。

        Args:
            input_dir: 输入目录（含 {clip_id}/ 子目录）。None 时用配置默认值。
            output_dir: 输出目录。None 时用配置默认值。
            force: 覆盖已存在的输出文件（B2-13）。

        Returns:
            所有片段的处理报告列表。
        """
        in_dir = Path(input_dir if input_dir is not None else self._default_input_dir)
        out_dir = Path(
            output_dir if output_dir is not None else self._default_output_dir
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        # 扫描片段
        clips = self._scan_clips(in_dir)

        # 断点续跑
        completed = self._checkpoint_load(out_dir)
        pending = [c for c in clips if c.clip_id not in completed]
        completed_clips = [c for c in clips if c.clip_id in completed]
        refresh_reports = self._refresh_completed_summaries(completed_clips, out_dir)

        if not pending:
            self._write_refresh_report(out_dir, refresh_reports)
            if refresh_reports:
                logger.info(
                    f"所有片段已完成；刷新 {len(refresh_reports)} 个派生文本版本"
                )
            else:
                logger.info("所有片段已完成，无需处理")
            return refresh_reports

        logger.info(f"待处理: {len(pending)}/{len(clips)} 个片段")

        # ---- Phase 1: 音视频管线（逐片段串行，GPU 安全） ----
        phase1_reports: list[dict[str, Any]] = []
        llm_clips: list[ClipInfo] = []
        av_failures: list[dict[str, Any]] = []
        llm_failures: list[dict[str, Any]] = []

        with tqdm(
            total=len(pending),
            desc="音视频处理",
            unit="clip",
            dynamic_ncols=True,
        ) as pbar:
            for clip in pending:
                try:
                    report = self._process_one(clip, out_dir, force)
                    report["status"] = "pending_llm"
                    phase1_reports.append(report)
                    llm_clips.append(clip)
                    logger.info(
                        f"{clip.clip_id}: 音视频处理完成（{len(report['steps'])} 步）"
                    )
                except Exception as exc:
                    logger.exception(f"{clip.clip_id}: 音视频处理失败，跳过")
                    step, category = _categorize_av_failure(exc)
                    phase1_reports.append(
                        {
                            "clip_id": clip.clip_id,
                            "status": "error",
                            "error": f"音视频处理失败: {exc}",
                            "step": step,
                            "category": category,
                        }
                    )
                    av_failures.append(
                        {
                            "clip_id": clip.clip_id,
                            "step": step,
                            "error": str(exc),
                            "category": category,
                        }
                    )
                    # 失败也记 checkpoint（不再重试）
                    self._checkpoint_save(clip.clip_id, out_dir)
                pbar.update(1)

        # ---- Phase 2: 文本摘要（ThreadPoolExecutor 跨片段并发） ----
        if llm_clips:
            logger.info(
                f"开始文本摘要（{len(llm_clips)} 个片段，"
                f"max_workers={self._max_workers}）"
            )

            def _summarize_wrapper(c: ClipInfo) -> tuple[str, dict[str, Any] | None]:
                """包装 _call_summarize 以隔离异常。"""
                try:
                    result = self._call_summarize(c, out_dir, force)
                    return c.clip_id, {"status": "ok", "summary": result}
                except Exception as exc:
                    logger.exception(f"{c.clip_id}: 文本摘要失败")
                    return c.clip_id, {
                        "status": "error",
                        "error": f"文本摘要失败: {exc}",
                    }

            with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
                futures = {
                    executor.submit(_summarize_wrapper, clip): clip
                    for clip in llm_clips
                }

                with tqdm(
                    total=len(llm_clips),
                    desc="文本摘要",
                    unit="clip",
                    dynamic_ncols=True,
                ) as pbar:
                    for future in as_completed(futures):
                        clip_id, llm_result = future.result()
                        # 合并到 phase1 报告
                        for r in phase1_reports:
                            if r["clip_id"] == clip_id:
                                r.pop("status", None)
                                if llm_result and llm_result.get("status") == "ok":
                                    r["status"] = "ok"
                                    r["steps"]["summary"] = (
                                        f"{out_dir}/{clip_id}/{clip_id}_summary.json"
                                    )
                                else:
                                    r["status"] = "error"
                                    llm_error = (
                                        llm_result.get("error")
                                        if llm_result
                                        else "未知错误"
                                    )
                                    r["error"] = llm_error
                                    r["step"] = "summary"
                                    r["category"] = LLM_FAILURE_CATEGORY
                                    llm_failures.append(
                                        {
                                            "clip_id": clip_id,
                                            "step": "summary",
                                            "error": llm_error,
                                            "category": LLM_FAILURE_CATEGORY,
                                        }
                                    )
                                break
                        # 记 checkpoint
                        self._checkpoint_save(clip_id, out_dir)
                        pbar.update(1)

        # 统一写入报告
        self._write_report(out_dir, phase1_reports)
        self._write_failures(out_dir, av_failures, llm_failures)
        self._write_refresh_report(out_dir, refresh_reports)

        succeeded = sum(1 for r in phase1_reports if r.get("status") == "ok")
        failed = len(phase1_reports) - succeeded
        logger.info(f"处理完成: {succeeded} 成功, {failed} 失败")

        return [*phase1_reports, *refresh_reports]


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def preprocess_clips(
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    cfg: DictConfig | None = None,
    force: bool = False,
    manifest_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """批量预处理（无状态便捷函数）。

    Args:
        input_dir: 输入目录（含 {clip_id}/ 子目录）。None 时用配置默认值。
        output_dir: 输出目录。None 时用配置默认值。
        cfg: 管线配置。None 时从 configs/pipeline/default.yaml 加载 preprocess 节。
        force: 覆盖已存在的输出。
        manifest_path: segments.json 路径。提供时先调用 video_splitter 切分视频，
            产出写入 input_dir（或配置默认目录），再执行预处理。

    Returns:
        处理报告列表。
    """
    if cfg is None:
        full_cfg = cast(DictConfig, OmegaConf.load("configs/pipeline/default.yaml"))
        cfg = cast(DictConfig, full_cfg.preprocess)
    else:
        full_cfg = cast(DictConfig, OmegaConf.load("configs/pipeline/default.yaml"))

    # —— manifest → video_splitter（先切分，后处理） ——
    if manifest_path is not None:
        from src.data.video_splitter import VideoSplitter

        in_dir = str(
            input_dir if input_dir is not None else cfg.get("input_dir", "data/raw")
        )

        splitter_cfg_dict: dict[str, object] = OmegaConf.to_container(
            full_cfg.video_splitter, resolve=True
        )  # type: ignore[assignment]
        splitter_cfg_dict["output_dir"] = in_dir
        splitter = VideoSplitter(cast(DictConfig, OmegaConf.create(splitter_cfg_dict)))
        split_reports = splitter.run(manifest_path, force=force)

        ok = sum(1 for r in split_reports if r["status"] == "ok")
        err = sum(1 for r in split_reports if r["status"] == "error")
        skip = sum(1 for r in split_reports if r["status"] == "skipped")
        logger.info(f"视频切分完成: {ok} 成功, {err} 失败, {skip} 跳过")

    return ClipPreprocessor(cfg).process(input_dir, output_dir, force)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI 入口（argparse，G9: CLI 参数覆盖 YAML 默认值）。"""
    parser = argparse.ArgumentParser(
        description="批量预处理：原始视频片段 → 训练就绪数据",
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default=None,
        help="原始数据目录（含 {clip_id}/ 子目录）",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        default=None,
        help="输出目录（默认: data/processed/）",
    )
    parser.add_argument(
        "--cfg",
        default="configs/pipeline/default.yaml",
        help="管线配置文件路径",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖已存在的输出文件（B2-13）",
    )
    parser.add_argument(
        "--keep_video",
        action="store_true",
        default=None,
        help="保留重采样后的视频文件（默认删除，G-P6）",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=None,
        help="文本摘要并发线程数",
    )
    parser.add_argument(
        "--skip_demucs",
        action="store_true",
        default=None,
        help="跳过人声分离（G-P2）",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="segments.json 路径。提供时先调用 video_splitter 切分视频，再执行预处理。",
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=("serial", "split"),
        help="执行模式：serial=逐 clip 串行全管线（默认）；split=视频/音频双角色并发池",
    )
    parser.add_argument(
        "--video-workers",
        type=int,
        default=None,
        help="阶段级并行：视频 worker 数（默认取配置 video_workers，缺省 4）",
    )
    parser.add_argument(
        "--audio-workers",
        type=int,
        default=None,
        help="阶段级并行：音频 worker 数（默认取配置 audio_workers，缺省 1）",
    )
    parser.add_argument(
        "--restart-limit",
        type=int,
        default=None,
        help="阶段级并行：单个 worker 重启上限（默认取配置 worker_restart_limit，缺省 2）",
    )

    args = parser.parse_args()

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # G9: 加载 YAML，CLI 参数覆盖（None 不覆盖）
    if not os.path.isfile(args.cfg):
        print(f"错误: 配置文件不存在: {args.cfg}", file=sys.stderr)
        sys.exit(1)

    full_cfg = OmegaConf.load(args.cfg)
    cfg_dict: dict[str, object] = OmegaConf.to_container(  # type: ignore[assignment]
        full_cfg.preprocess, resolve=True
    )

    cli_overrides: dict[str, Any] = {
        "input_dir": args.input_dir,
        "output_dir": args.output_dir,
        "keep_video": args.keep_video,
        "max_workers": args.max_workers,
        "skip_demucs": args.skip_demucs,
        "mode": args.mode,
        "video_workers": args.video_workers,
        "audio_workers": args.audio_workers,
        "worker_restart_limit": args.restart_limit,
    }
    cfg_dict.update({k: v for k, v in cli_overrides.items() if v is not None})
    final_cfg = cast(DictConfig, OmegaConf.create(cfg_dict))

    # 确定输入目录
    if args.input_dir:
        input_dir = args.input_dir
    else:
        input_dir = final_cfg.get("input_dir", "data/raw")

    # —— --manifest: 先调 video_splitter 切分，再预处理 ——
    if args.manifest:
        from src.data.video_splitter import VideoSplitter

        splitter_cfg_dict: dict[str, object] = OmegaConf.to_container(
            full_cfg.video_splitter, resolve=True
        )  # type: ignore[assignment]
        splitter_cfg_dict["output_dir"] = str(input_dir)
        splitter = VideoSplitter(cast(DictConfig, OmegaConf.create(splitter_cfg_dict)))

        logger.info(f"先执行视频切分: {args.manifest}")
        split_reports = splitter.run(args.manifest, force=args.force)

        split_ok = sum(1 for r in split_reports if r["status"] == "ok")
        split_err = sum(1 for r in split_reports if r["status"] == "error")
        split_skip = sum(1 for r in split_reports if r["status"] == "skipped")
        logger.info(
            f"视频切分完成: {split_ok} 成功, {split_err} 失败, {split_skip} 跳过"
        )
        if split_err > 0:
            logger.warning(f"{split_err} 个片段切分失败，将继续处理成功的片段")

    # 执行：serial（默认）或阶段级并行 split
    mode = str(final_cfg.get("mode", "serial"))
    if mode == "split":
        from src.data.preprocess_split import run_split

        unfinished: list[str] = []
        reports = run_split(
            input_dir,
            args.output_dir,
            final_cfg,
            video_workers=args.video_workers,
            audio_workers=args.audio_workers,
            restart_limit=args.restart_limit,
            force=args.force,
            unfinished_sink=unfinished,
        )
        succeeded = sum(1 for r in reports if r.get("status") == "ok")
        failed = len(reports) - succeeded
        print(f"\n完成（阶段级并行）: {succeeded} 成功, {failed} 失败")
        if unfinished:
            print(
                f"未完成 {len(unfinished)} 个 clip（worker 重启超限），"
                f"重跑同一命令可续跑；样例: {', '.join(unfinished[:10])}"
            )
            sys.exit(1)
    elif mode == "serial":
        preprocessor = ClipPreprocessor(final_cfg)
        reports = preprocessor.process(
            input_dir,
            args.output_dir,
            force=args.force,
        )
        succeeded = sum(1 for r in reports if r.get("status") == "ok")
        failed = len(reports) - succeeded
        print(f"\n完成: {succeeded} 成功, {failed} 失败")
    else:
        print(f"错误: 不支持的 mode: {mode}（可选 serial / split）", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
