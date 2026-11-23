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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, cast

import numpy as np
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.data.preprocess_lifecycle import (
    PreprocessLifecycle,
    categorize_failure,
)


logger = logging.getLogger(__name__)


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

    生命周期判定、持久化与查询统一由 PreprocessLifecycle 管理。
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

        self._cfg = cfg

        # 懒加载
        self._separator: Any = None  # demucs Separator
        self._aligner: Any = None  # ASRAligner（进程内复用，见 _get_aligner）
        self._pipeline_cfg: DictConfig | None = (
            cast(DictConfig, OmegaConf.create(cfg["_pipeline_config"]))
            if cfg.get("_pipeline_config") is not None
            else None
        )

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
            命中已存在产物时 ``stats`` 为 None；生命周期模块将其视为证据不足。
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

    def execute_stage(
        self, clip: ClipInfo, output_dir: Path, role: str
    ) -> dict[str, Any]:
        """执行生命周期模块安排的媒体阶段；质量门由模块判定。

        已获准重建的阶段强制写入新结果，不以旧文件存在跳过。
        """
        try:
            if role == "video":
                result = self.extract_blendshape(clip, output_dir, force=True)
            elif role == "audio":
                vocals = self.prepare_vocals(clip, output_dir, force=True)
                aligned = self.align_transcript(clip, vocals, output_dir, force=True)
                result = {
                    **aligned,
                    "steps": {"audio": str(vocals), **aligned["steps"]},
                }
            else:
                raise ValueError(f"未知角色: {role}")
        except Exception as exc:
            step, category = categorize_failure(exc)
            return {
                "clip_id": clip.clip_id,
                "stage": role,
                "status": "error",
                "step": step,
                "category": category,
                "error": str(exc),
                "steps": {},
            }
        return {"clip_id": clip.clip_id, "stage": role, "status": "ok", **result}

    def execute_summary(self, clip: ClipInfo, output_dir: Path) -> dict[str, Any]:
        """执行获准的文本摘要任务，将执行错误作为结果交回生命周期模块。"""
        try:
            self._call_summarize(clip, output_dir)
        except Exception as exc:
            logger.exception("%s: 文本摘要失败", clip.clip_id)
            return {"status": "error", "error": str(exc)}
        return {
            "status": "ok",
            "steps": {
                "summary": str(
                    output_dir / clip.clip_id / f"{clip.clip_id}_summary.json"
                )
            },
        }

    def lifecycle(self, output_dir: Path) -> PreprocessLifecycle:
        """按 Hydra 配置构造共享生命周期模块，不加载媒体模型。"""
        pipeline = self._get_pipeline_cfg()
        return PreprocessLifecycle(
            output_dir,
            review_root=Path(
                str(
                    self._cfg.get("review_root")
                    or OmegaConf.load(
                        "configs/pipeline/default.yaml"
                    ).preprocess.review_root
                )
            ),
            min_valid_frame_ratio=self._min_valid_frame_ratio(),
            checkpoint_filename=self._checkpoint_filename,
            summary_config=cast(
                dict[str, Any],
                OmegaConf.to_container(pipeline.text_summarize, resolve=True),
            ),
            processing_config={
                "target_fps": self._target_fps,
                "target_sr": self._target_sr,
                "demucs_model": self._demucs_model,
                "skip_demucs": self._skip_demucs,
                "blendshape_extract": {
                    key: value
                    for key, value in cast(
                        dict[str, Any],
                        OmegaConf.to_container(
                            pipeline.blendshape_extract, resolve=True
                        ),
                    ).items()
                    if key != "async_close_workers"
                },
                "asr_align": OmegaConf.to_container(pipeline.asr_align, resolve=True)
                if pipeline.get("asr_align") is not None
                else {},
            },
        )

    # ---- 文本摘要 -----------------------------------------------------------

    def _call_summarize(
        self,
        clip: ClipInfo,
        output_dir: Path,
    ) -> dict[str, Any]:
        """生成获准重建的文本摘要与来源证据；复用判定由生命周期模块负责。

        Args:
            clip: 片段元数据。
            output_dir: 输出根目录。

        Returns:
            {emotion, traits, context} 摘要结果。
        """
        from src.data.text_summarize import build_summarizer
        from src.data.text_provenance import (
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

    def process(
        self,
        input_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        force: bool = False,
        *,
        retry_ids: tuple[str, ...] = (),
        migrate_legacy: bool = False,
    ) -> list[dict[str, Any]]:
        """串行媒体执行与并发文本摘要调度，所有结果交共享生命周期模块。

        migrate_legacy 仅导入旧证据，不执行媒体或文本摘要。
        重试仅由 retry_ids 指定，force 不允许绕过生命周期规则。
        """
        if force:
            raise ValueError(
                "不再支持 --force；核查后使用 --retry-clip，来源变更使用新输出目录"
            )
        in_dir = Path(input_dir if input_dir is not None else self._default_input_dir)
        out_dir = Path(
            output_dir if output_dir is not None else self._default_output_dir
        )
        clips = self._scan_clips(in_dir)
        lifecycle = self.lifecycle(out_dir)
        with lifecycle.batch(clips, retry_ids=retry_ids, migrate_legacy=migrate_legacy):
            if migrate_legacy:
                return lifecycle.reports()
            pending = set(lifecycle.pending_ids())
            selected = [clip for clip in clips if clip.clip_id in pending]
            with (
                ThreadPoolExecutor(max_workers=self._max_workers) as executor,
                ThreadPoolExecutor(max_workers=1) as media_executor,
            ):
                futures = {}
                with tqdm(total=len(selected), desc="预处理", unit="clip") as progress:
                    for clip in selected:
                        roles = [
                            role
                            for role in ("video", "audio")
                            if lifecycle.needs_stage(clip.clip_id, role)
                        ]
                        for role in roles:
                            stage = media_executor.submit(
                                self.execute_stage, clip, out_dir, role
                            )
                            while not stage.done():
                                wait([stage, *futures], return_when=FIRST_COMPLETED)
                                for future in list(futures):
                                    if future.done():
                                        lifecycle.record_summary(
                                            futures.pop(future), future.result()
                                        )
                            lifecycle.record_stage(clip.clip_id, role, stage.result())
                        if lifecycle.ready_for_summary(clip.clip_id):
                            futures[
                                executor.submit(self.execute_summary, clip, out_dir)
                            ] = clip.clip_id
                        # 在继续下个媒体任务前保存已经结束的文本任务。
                        for future in list(futures):
                            if future.done():
                                lifecycle.record_summary(
                                    futures.pop(future), future.result()
                                )
                        progress.update(1)
                for future in as_completed(futures):
                    lifecycle.record_summary(futures[future], future.result())
            reports = lifecycle.reports()
        return reports


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def preprocess_clips(
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    cfg: DictConfig | None = None,
    force: bool = False,
    manifest_path: str | Path | None = None,
    *,
    retry_ids: tuple[str, ...] = (),
    migrate_legacy: bool = False,
) -> list[dict[str, Any]]:
    """批量预处理（无状态便捷函数）。

    Args:
        input_dir: 输入目录（含 {clip_id}/ 子目录）。None 时用配置默认值。
        output_dir: 输出目录。None 时用配置默认值。
        cfg: 管线配置。None 时从 configs/pipeline/default.yaml 加载 preprocess 节。
        force: 已撤销，True 会在任何处理前报错；请指定 retry_ids。
        manifest_path: segments.json 路径。提供时先调用 video_splitter 切分视频，
            产出写入 input_dir（或配置默认目录），再执行预处理。
        retry_ids: 核查后指定重试的片段 ID。
        migrate_legacy: 仅显式导入旧结果，不执行媒体或文本摘要。

    Returns:
        处理报告列表。
    """
    if cfg is None:
        full_cfg = cast(DictConfig, OmegaConf.load("configs/pipeline/default.yaml"))
        cfg = cast(DictConfig, full_cfg.preprocess)
    else:
        full_cfg = cast(DictConfig, OmegaConf.load("configs/pipeline/default.yaml"))

    if force:
        raise ValueError(
            "不再支持 --force；核查后使用 --retry-clip，来源变更使用新输出目录"
        )
    if migrate_legacy and (retry_ids or manifest_path is not None):
        raise ValueError("迁移不能与重试或视频切分同时执行")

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

    return ClipPreprocessor(cfg).process(
        input_dir, output_dir, force, retry_ids=retry_ids, migrate_legacy=migrate_legacy
    )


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
        help="已撤销：请使用 --retry-clip；来源变更请使用新输出目录",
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

    parser.add_argument(
        "--retry-clip",
        action="append",
        default=[],
        metavar="CLIP_ID",
        help="核查后指定重试片段，可重复传入；仅重建无有效成功证据的步骤",
    )
    parser.add_argument(
        "--migrate-legacy",
        action="store_true",
        help="仅依据旧记录显式导入生命周期，不执行媒体或文本摘要",
    )
    args = parser.parse_args()
    if args.force:
        parser.error("--force 已撤销；使用 --retry-clip，来源变更必须使用新输出目录")
    if args.migrate_legacy and (args.retry_clip or args.manifest):
        parser.error("--migrate-legacy 不能与 --retry-clip / --manifest 同用")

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
    cfg_dict["_pipeline_config"] = OmegaConf.to_container(full_cfg, resolve=True)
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
            retry_ids=tuple(args.retry_clip),
            migrate_legacy=args.migrate_legacy,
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
            retry_ids=tuple(args.retry_clip),
            migrate_legacy=args.migrate_legacy,
        )
        succeeded = sum(1 for r in reports if r.get("status") == "ok")
        failed = len(reports) - succeeded
        print(f"\n完成: {succeeded} 成功, {failed} 失败或待核查")
    else:
        print(f"错误: 不支持的 mode: {mode}（可选 serial / split）", file=sys.stderr)
        sys.exit(2)

    from src.data.preprocess_lifecycle import read_batch

    output = Path(str(args.output_dir or final_cfg.output_dir))
    result = read_batch(output)
    review_root = Path(str(final_cfg.review_root))
    print(f"问题清单: {review_root / 'preprocess' / result.batch_id / 'current.json'}")
    if not args.migrate_legacy and not result.complete:
        print(f"仍有 {len(result.unfinished_ids)} 个未完成片段", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
