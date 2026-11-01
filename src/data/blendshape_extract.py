"""Blendshape 提取器：MediaPipe Face Mesh → (T, 52) .npy。

使用 Google MediaPipe FaceLandmarker（Tasks API）从视频帧中逐帧提取
52 维 ARKit Blendshape 参数，支持缺失帧插值和多人脸检测。

Usage:
    # CLI
    python -m src.data.blendshape_extract video.mp4 -o output.npy

    # Python API（便捷函数）
    from src.data.blendshape_extract import extract_blendshapes
    blendshape = extract_blendshapes("clip_0001.mp4", cfg)

    # Python API（有状态类，复用配置）
    from src.data.blendshape_extract import BlendshapeExtractor
    extractor = BlendshapeExtractor(cfg)
    blendshape = extractor.extract("clip_0001.mp4")
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from omegaconf import DictConfig, OmegaConf

from src.data.missing_evidence import (
    EvidenceStatus,
    classify_detection_evidence,
    write_blendshape_evidence,
)

if TYPE_CHECKING:
    import mediapipe as mp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class BlendshapeExtractionError(Exception):
    """Blendshape 提取过程中不可恢复的错误。"""


class _LazyImageLandmarker:
    """惰性创建的 IMAGE 模式 FaceLandmarker（分块回退专用）。

    2026-09-23：普通（非沙箱）环境下原生 ``close()`` 固定阻塞 ~5s，若每次
    ``extract()`` 都预创建 IMAGE 回退实例，会让每个 clip 多付一次关闭开销。
    实测 CN-CVS 仅 6/4,566 帧真正触发分块回退，故改为首次使用时才创建；
    未创建时 ``close()`` 为空操作，行为与「预创建但未使用」等价。
    """

    def __init__(self, extractor: "BlendshapeExtractor") -> None:
        """记录宿主提取器（用于按需创建）。"""
        self._extractor = extractor
        self._landmarker: Any | None = None

    @property
    def created(self) -> bool:
        """IMAGE landmarker 是否已真正创建。"""
        return self._landmarker is not None

    def detect(self, image: Any) -> Any:
        """IMAGE 模式检测；首次调用时创建底层 landmarker。"""
        if self._landmarker is None:
            self._landmarker = self._extractor._create_landmarker("IMAGE")
        landmarker = self._landmarker
        if landmarker is None:
            raise RuntimeError("IMAGE landmarker 创建失败")
        return landmarker.detect(image)

    def close(self) -> None:
        """关闭已创建的 landmarker；未创建时不做任何事。"""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


class _LandmarkerCloseReaper:
    """后台关闭 landmarker 的有界线程池。

    2026-09-23：普通（非沙箱）环境下原生 ``MpFaceLandmarkerClose`` 固定阻塞
    ~5s；把它放到后台线程可与下一 clip 的推理重叠（实测 5.02 → 1.67 s/clip
     @4 线程），同时保留「每 clip 新建实例隔离追踪状态」的 G8 语义——只是把
    销毁延后，不影响任何输出。

    并发上限由信号量控制（= workers），避免待销毁的原生 graph 无界堆积。
    """

    def __init__(self, workers: int) -> None:
        """创建固定并发度的关闭线程池。"""
        self.workers = workers
        self._pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="mp-close"
        )
        self._sem = threading.Semaphore(workers)

    def schedule(self, obj: Any) -> None:
        """提交一次关闭；并发已满时在调用线程等待（背压）。"""
        self._sem.acquire()
        try:
            self._pool.submit(self._run, obj)
        except Exception:
            self._sem.release()
            raise

    def _run(self, obj: Any) -> None:
        """执行关闭并释放并发额度。"""
        try:
            obj.close()
        except Exception:  # pragma: no cover - 原生关闭异常不应影响主流程
            logger.exception("landmarker 后台关闭失败")
        finally:
            self._sem.release()

    def flush(self, timeout: float | None = None) -> bool:
        """等待所有已提交的关闭完成（测试/退出前使用）。

        Returns:
            True 表示已全部完成；False 表示超时。
        """
        acquired = 0
        try:
            for _ in range(self.workers):
                if not self._sem.acquire(timeout=timeout):
                    return False
                acquired += 1
            return True
        finally:
            for _ in range(acquired):
                self._sem.release()


_CLOSE_REAPER: _LandmarkerCloseReaper | None = None
_CLOSE_REAPER_LOCK = threading.Lock()


def _get_close_reaper(workers: int) -> _LandmarkerCloseReaper:
    """获取进程级共享的关闭线程池（按需扩容到请求的并发度）。"""
    global _CLOSE_REAPER
    with _CLOSE_REAPER_LOCK:
        if _CLOSE_REAPER is None or _CLOSE_REAPER.workers < workers:
            _CLOSE_REAPER = _LandmarkerCloseReaper(workers)
        return _CLOSE_REAPER


def flush_landmarker_closes(timeout: float | None = None) -> bool:
    """等待所有待销毁的 landmarker 关闭完成。

    Args:
        timeout: 每个并发额度的等待上限（秒）；None 表示无限等待。

    Returns:
        True 表示已全部完成（或从未提交）；False 表示超时。
    """
    with _CLOSE_REAPER_LOCK:
        reaper = _CLOSE_REAPER
    if reaper is None:
        return True
    return reaper.flush(timeout)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlendshapeFrameStats:
    """单次 extract() 的逐帧人脸统计。

    N1: valid_frames 仅计恰好检出单张人脸的帧；多人脸帧视为缺失，
    因此 valid_frames + no_face_frames + multi_face_frames == total_frames。
    """

    total_frames: int
    valid_frames: int
    no_face_frames: int
    multi_face_frames: int
    # 通过「裁黑边 / 分块回退」救回的帧数（含在 valid_frames 内），用于评估回退效果
    # 应用了黑边裁剪且检测成功的帧数（裁剪收益的上界——其中部分帧不裁也能检出）
    letterbox_trimmed_frames: int = 0
    # 仅靠「横向分块回退」才检出的帧数（严格口径）
    tile_rescued_frames: int = 0

    @property
    def valid_frame_ratio(self) -> float:
        """有效帧占比 = valid_frames / total_frames；无帧时为 0.0。"""
        if self.total_frames <= 0:
            return 0.0
        return self.valid_frames / self.total_frames


# ---------------------------------------------------------------------------
# 检测前预处理：黑边裁剪与分块回退
# ---------------------------------------------------------------------------

# 判定「接近黑」的像素阈值（0-255），以及外扩比例、可信内容面积下限
LETTERBOX_THRESHOLD = 12
LETTERBOX_MARGIN_RATIO = 0.04
LETTERBOX_MIN_AREA_RATIO = 0.05


def crop_letterbox(
    frame: np.ndarray,
    *,
    threshold: int = LETTERBOX_THRESHOLD,
    margin_ratio: float = LETTERBOX_MARGIN_RATIO,
    min_area_ratio: float = LETTERBOX_MIN_AREA_RATIO,
) -> tuple[np.ndarray, bool]:
    """裁掉信箱/柱状黑边，返回 ``(内容区域, 是否发生了裁剪)``。

    为什么需要：cs2_video 的片段大量是**竖屏内容塞进宽画面**（内容只占宽度 12%–41%），
    MediaPipe 会把整帧缩放到很小，人脸随之丢失，表现为「整段检不出人脸」。
    裁掉黑边后人脸占比显著变大，检测即可恢复。

    不做裁剪的两种情况（保守）：
    - 内容几乎铺满整帧（本来就没有黑边）；
    - 非黑区域过小（``min_area_ratio`` 以下）——多半是暗场而非黑边，裁剪反而有害。

    Returns:
        ``(裁剪后的帧, 是否裁剪)``。判定不可信时原样返回且第二项为 ``False``。
    """
    height, width = frame.shape[:2]
    brightness = frame.max(axis=2)  # 逐像素取 BGR 最大值，避免纯黑判定受通道影响
    rows, cols = np.where(brightness > threshold)
    if rows.size == 0:
        return frame, False

    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(cols.min()), int(cols.max()) + 1
    area_ratio = ((bottom - top) * (right - left)) / float(height * width)
    if area_ratio < min_area_ratio:
        return frame, False
    if (bottom - top) >= height * 0.98 and (right - left) >= width * 0.98:
        return frame, False

    margin_y = int((bottom - top) * margin_ratio)
    margin_x = int((right - left) * margin_ratio)
    top, bottom = max(0, top - margin_y), min(height, bottom + margin_y)
    left, right = max(0, left - margin_x), min(width, right + margin_x)
    return frame[top:bottom, left:right], True


def horizontal_tiles(frame: np.ndarray, n_tiles: int) -> list[np.ndarray]:
    """把帧横向等分成 ``n_tiles`` 块；``n_tiles <= 1`` 时返回空列表（表示不启用）。

    注意：**不能**直接用分块替代整帧检测——切块会把恰好跨边界的人脸切成两半。
    它只能作为整帧与裁黑边都失败后的**回退**手段（见 ``_process_frame``）。
    """
    if n_tiles <= 1:
        return []
    width = frame.shape[1]
    return [
        frame[:, int(width * i / n_tiles) : int(width * (i + 1) / n_tiles)]
        for i in range(n_tiles)
    ]


# ---------------------------------------------------------------------------
# 提取器类
# ---------------------------------------------------------------------------


class BlendshapeExtractor:
    """使用 MediaPipe FaceLandmarker 从视频中提取 52 维 ARKit Blendshape。

    G8: 每次 extract() 调用新建 FaceLandmarker 实例，隔离帧间追踪状态。
    G11: max_num_faces=1。多人脸帧视为缺失，占比超过 50% 抛出异常。
    N2: 连续缺失帧超过 max_interpolation_gap 时抛出异常。
    """

    def __init__(self, cfg: DictConfig) -> None:
        """存储配置，不触发模型下载。

        Args:
            cfg: pipeline blendshape_extract 配置节。
        """
        self._model_path: str = cfg.model_path
        self._min_detection_confidence: float = cfg.min_detection_confidence
        self._min_tracking_confidence: float = cfg.min_tracking_confidence
        self._missing_frame_strategy: str = cfg.missing_frame_strategy
        self._max_interpolation_gap: int = cfg.max_interpolation_gap
        self._fps_target: int | None = cfg.get("fps_target", None)
        # 检测前黑边裁剪 + 分块回退（2026-09-15 新增，见 crop_letterbox/horizontal_tiles）
        self._letterbox_threshold: int = int(
            cfg.get("letterbox_threshold", LETTERBOX_THRESHOLD)
        )
        self._fallback_tiles: int = int(cfg.get("fallback_tiles", 3))
        # 后台关闭并发度：>0 时把 landmarker 销毁放到线程池（普通环境原生 close
        # 固定 ~5s，可与下一 clip 推理重叠）；0 = 同步关闭（默认，测试/调试友好）。
        self._async_close_workers: int = int(cfg.get("async_close_workers", 0))
        if self._async_close_workers < 0:
            raise ValueError(
                f"async_close_workers 必须 >= 0，当前: {self._async_close_workers}"
            )
        # 最近一次 extract() 的逐帧统计；extract_to_file 命中已存在文件时为 None。
        self._last_frame_stats: BlendshapeFrameStats | None = None
        self._last_evidence_statuses: tuple[EvidenceStatus, ...] | None = None
        self._last_evidence_reasons: tuple[str, ...] | None = None

        if self._missing_frame_strategy not in ("interpolate", "copy_last", "drop"):
            raise ValueError(
                f"不支持的 missing_frame_strategy: {self._missing_frame_strategy}，"
                f"可选: interpolate, copy_last, drop"
            )

    @property
    def last_frame_stats(self) -> BlendshapeFrameStats | None:
        """最近一次 extract() 的逐帧人脸统计（未提取或跳过时为 None）。"""
        return self._last_frame_stats

    @property
    def last_evidence_statuses(self) -> tuple[EvidenceStatus, ...] | None:
        """最近一次 extract() 的逐帧证据状态。"""
        return self._last_evidence_statuses

    @property
    def last_evidence_reasons(self) -> tuple[str, ...] | None:
        """最近一次 extract() 的逐帧证据原因。"""
        return self._last_evidence_reasons

    def _close_landmarker(self, landmarker: Any) -> None:
        """关闭 landmarker：按配置同步执行或提交到后台关闭线程池。"""
        # 惰性 IMAGE 代理未真正创建时无需关闭，也不能占用后台并发额度
        if getattr(landmarker, "created", True) is False:
            return
        if self._async_close_workers <= 0:
            landmarker.close()
            return
        _get_close_reaper(self._async_close_workers).schedule(landmarker)

    # ---- 模型生命周期 -------------------------------------------------------

    def _ensure_model_loaded(self) -> None:
        """验证 .task 模型文件存在（延迟检查，不加载模型）。"""
        if not os.path.isfile(self._model_path):
            raise FileNotFoundError(
                f"MediaPipe 模型文件不存在: {self._model_path}\n"
                f"请从 Google 模型库下载 face_landmarker_v2_with_blendshapes.task:\n"
                f"  https://developers.google.com/mediapipe/solutions/vision/"
                f"face_landmarker#models"
            )

    def _create_landmarker(self, running_mode: str | None = None) -> Any:
        """创建新的 FaceLandmarker 实例（G8）。N5: RuntimeError 友好包装。

        Args:
            running_mode: ``"VIDEO"``（默认，带帧间追踪）或 ``"IMAGE"``（无状态）。
                回退路径用 IMAGE 模式：对同一帧的多个裁剪变体做检测时，
                VIDEO 模式的单调时间戳约束会不适用。
        """
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )

        self._ensure_model_loaded()
        mode = RunningMode.IMAGE if running_mode == "IMAGE" else RunningMode.VIDEO

        try:
            kwargs: dict[str, Any] = {
                "base_options": BaseOptions(model_asset_path=self._model_path),
                "running_mode": mode,
                "num_faces": 1,  # G11: 仅检测单张人脸
                "min_face_detection_confidence": self._min_detection_confidence,
                "output_face_blendshapes": True,
                "output_facial_transformation_matrixes": False,
            }
            if mode == RunningMode.VIDEO:
                kwargs["min_tracking_confidence"] = self._min_tracking_confidence
            options = FaceLandmarkerOptions(**kwargs)
            return FaceLandmarker.create_from_options(options)
        except RuntimeError as e:
            raise RuntimeError(
                f"MediaPipe FaceLandmarker 初始化失败: {e}\n"
                f"模型文件: {self._model_path}\n"
                f"可能原因: .task 文件损坏、版本不兼容，或 GPU delegate 不兼容\n"
                f"请重新下载:\n"
                f"  https://developers.google.com/mediapipe/solutions/"
                f"vision/face_landmarker#models"
            ) from e

    # ---- 视频 I/O -----------------------------------------------------------

    @staticmethod
    def _open_video(video_path: str | Path):
        """打开视频文件，返回 (VideoCapture, fps, total_frames)。"""
        import cv2

        video_path = str(video_path)

        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"视频无法打开: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        return cap, fps, total_frames

    # ---- 帧处理 -------------------------------------------------------------

    @staticmethod
    def _make_mp_image(frame: np.ndarray) -> "mp.Image":
        """将 OpenCV BGR 帧转换为 MediaPipe Image。"""
        import mediapipe as mp

        # MediaPipe Image 期望 RGB。
        # 必须 ascontiguousarray：裁黑边/分块得到的是**切片视图**，非连续内存会让
        # MediaPipe 静默检不出人脸（2026-09-15 实测：同一帧切片 0 张脸、连续化后 1 张脸）。
        frame_rgb = np.ascontiguousarray(frame[..., ::-1])  # BGR → RGB
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    @staticmethod
    def _read_blendshape(result: Any) -> tuple[np.ndarray | None, int]:
        """从 MediaPipe 结果读 52 维 Blendshape。

        G11: 无人脸返回 ``(None, 0)``；多人脸返回 ``(None, face_count)``（视为缺失）；
        恰好单张脸时返回 ``(52 维数组, 1)``。
        """
        face_blendshapes = result.face_blendshapes
        face_count = len(face_blendshapes) if face_blendshapes else 0
        if face_count == 0:
            return None, 0
        if face_count >= 2:
            return None, face_count
        scores = np.array([b.score for b in face_blendshapes[0]], dtype=np.float32)
        return scores, 1

    def _process_frame(
        self,
        landmarker: Any,
        frame: np.ndarray,
        timestamp_ms: int,
        image_landmarker: Any | None = None,
    ) -> tuple[np.ndarray | None, int, bool, bool]:
        """处理单帧，返回 ``(blendshape, face_count, tile_rescued, letterbox_trimmed)``。

        三级检测（2026-09-15 新增后两级）：
        1. 整帧（但先裁掉信箱黑边——对本来就无黑边的帧是空操作）；
        2. 裁黑边后重试（若第 1 步因黑边占比过大而失败，这里等价于主要路径）；
        3. 对内容区域横向分块逐块检测（``image_landmarker``，IMAGE 模式）。

        ``tile_rescued``：结果来自分块回退（严格口径）；``letterbox_trimmed``：该帧做了黑边裁剪。
        G11: 多人脸帧仍视为缺失。
        """
        content, cropped = crop_letterbox(frame, threshold=self._letterbox_threshold)
        result = landmarker.detect_for_video(self._make_mp_image(content), timestamp_ms)
        scores, face_count = self._read_blendshape(result)
        if face_count != 0:
            return scores, face_count, False, cropped

        if image_landmarker is None:
            return None, 0, False, cropped

        # 回退：分块（不做整帧的替代，只在前两级都失败后使用）
        best_count = 0
        for tile in horizontal_tiles(content, self._fallback_tiles):
            scores, face_count = self._read_blendshape(
                image_landmarker.detect(self._make_mp_image(tile))
            )
            if face_count == 1:
                return scores, 1, True, cropped
            best_count = max(best_count, face_count)
        return None, best_count, False, cropped

    # ---- 缺失帧填充 ---------------------------------------------------------

    def _fill_missing_frames(
        self,
        raw_sequence: list[np.ndarray | None],
    ) -> np.ndarray:
        """按 missing_frame_strategy 填充缺失帧。

        N2: 连续缺失帧超过 max_interpolation_gap 时抛出 ValueError。

        Returns:
            (T, 52) float32 数组，无 None 值。
        """
        n_frames = len(raw_sequence)
        valid_mask = np.array([r is not None for r in raw_sequence], dtype=bool)
        n_valid = int(valid_mask.sum())

        if self._missing_frame_strategy == "drop":
            if n_valid != n_frames:
                raise ValueError(
                    f"missing_frame_strategy='drop' 要求全部 {n_frames} 帧检出人脸，"
                    f"但 {n_frames - n_valid} 帧缺失"
                )

        if n_valid == 0:
            raise ValueError(f"全部 {n_frames} 帧未检出人脸，请检查视频内容")

        # 提取有效帧的索引和值
        valid_indices = np.where(valid_mask)[0]
        valid_values = np.stack(
            [f for f in raw_sequence if f is not None]
        )  # (n_valid, 52)

        # N2: 检查连续缺失长度
        missing_runs = self._compute_missing_runs(valid_mask)
        if missing_runs and max(missing_runs) > self._max_interpolation_gap:
            raise ValueError(
                f"连续缺失帧 {max(missing_runs)} 超过 "
                f"max_interpolation_gap={self._max_interpolation_gap}"
            )

        if self._missing_frame_strategy == "copy_last":
            return self._fill_copy_last(raw_sequence, n_frames)

        # interpolate (default): 线性插值
        return self._fill_interpolate(
            raw_sequence, n_frames, valid_indices, valid_values
        )

    @staticmethod
    def _compute_missing_runs(valid_mask: np.ndarray) -> list[int]:
        """计算连续缺失帧的长度列表。"""
        runs: list[int] = []
        current_run = 0
        for v in valid_mask:
            if v:
                if current_run > 0:
                    runs.append(current_run)
                    current_run = 0
            else:
                current_run += 1
        if current_run > 0:
            runs.append(current_run)
        return runs

    @staticmethod
    def _fill_copy_last(
        raw_sequence: list[np.ndarray | None],
        n_frames: int,
    ) -> np.ndarray:
        """copy_last 策略：用最近的有效帧向后填充。"""
        result = np.zeros((n_frames, 52), dtype=np.float32)
        last_valid: np.ndarray | None = None

        for i in range(n_frames):
            if raw_sequence[i] is not None:
                last_valid = raw_sequence[i]
                result[i] = last_valid
            elif last_valid is not None:
                result[i] = last_valid
            # 开头连续缺失 → 找到第一个有效帧后回填
        # 开头回填
        first_valid_idx = None
        for i in range(n_frames):
            if raw_sequence[i] is not None:
                first_valid_idx = i
                break
        if first_valid_idx and first_valid_idx > 0:
            result[:first_valid_idx] = result[first_valid_idx]
        return result

    @staticmethod
    def _fill_interpolate(
        raw_sequence: list[np.ndarray | None],
        n_frames: int,
        valid_indices: np.ndarray,
        valid_values: np.ndarray,
    ) -> np.ndarray:
        """线性插值填充缺失帧。"""
        n_valid = len(valid_indices)

        # 如果只有一帧有效，复制它
        if n_valid == 1:
            return np.tile(valid_values[0], (n_frames, 1))

        # 对所有帧索引进行线性插值
        all_indices = np.arange(n_frames)
        result = np.zeros((n_frames, 52), dtype=np.float32)
        for ch in range(52):
            result[:, ch] = np.interp(all_indices, valid_indices, valid_values[:, ch])

        return result.astype(np.float32)

    # ---- 主处理 -------------------------------------------------------------

    def extract(self, video_path: str | Path) -> np.ndarray:
        """从视频文件提取 Blendshape 序列。

        Args:
            video_path: 输入视频路径。

        Returns:
            (T, 52) float32 NumPy 数组，值域 [0, 1]。

        Raises:
            FileNotFoundError: 视频文件或模型文件不存在。
            ValueError: 视频无法打开 / 全部帧无人脸 / 多人脸占比过高。
            RuntimeError: MediaPipe 初始化失败。
        """

        video_path = str(video_path)
        logger.info(f"开始提取 Blendshape: {video_path}")
        self._last_frame_stats = None
        self._last_evidence_statuses = None
        self._last_evidence_reasons = None

        cap, fps, total_frames = self._open_video(video_path)
        logger.info(f"视频: {total_frames} 帧, {fps:.2f} FPS")

        # G8: 每次 extract 创建新的 FaceLandmarker
        landmarker = self._create_landmarker()
        # IMAGE 回退 landmarker 惰性创建（见 _LazyImageLandmarker docstring）
        image_landmarker: Any | None = (
            _LazyImageLandmarker(self) if self._fallback_tiles > 1 else None
        )

        try:
            raw: list[np.ndarray | None] = []
            evidence_reasons: list[str] = []
            frames_with_faces = 0  # N1: 分母 = 至少检测到一张脸的帧数
            frames_with_multi_face = 0
            frames_with_no_face = 0
            frames_trimmed = 0
            frames_tile_rescued = 0

            for frame_idx in range(total_frames):
                ret, frame = cap.read()
                if not ret:
                    break  # 视频实际帧数少于报告值

                timestamp_ms = (
                    int(frame_idx / fps * 1000) if fps > 0 else frame_idx * 33
                )

                blendshape, face_count, tile_rescued, trimmed = self._process_frame(
                    landmarker, frame, timestamp_ms, image_landmarker
                )
                if blendshape is not None:
                    if trimmed:
                        frames_trimmed += 1
                    if tile_rescued:
                        frames_tile_rescued += 1

                if face_count == 0:
                    frames_with_no_face += 1
                    evidence_reasons.append("no_face")
                    logger.warning(
                        f"帧 {frame_idx}: 未检测到人脸，按 {self._missing_frame_strategy} 处理"
                    )
                elif face_count >= 2:
                    frames_with_multi_face += 1
                    evidence_reasons.append("multi_face")
                    logger.error(
                        f"帧 {frame_idx}: 检测到 {face_count} 张人脸（G11），视为缺失帧"
                    )
                else:
                    frames_with_faces += 1
                    evidence_reasons.append("ok")

                raw.append(blendshape)

            # 暴露逐帧统计供调用方做质量门（不改变 extract() 返回契约）
            self._last_frame_stats = BlendshapeFrameStats(
                total_frames=len(raw),
                valid_frames=frames_with_faces,
                no_face_frames=frames_with_no_face,
                multi_face_frames=frames_with_multi_face,
                letterbox_trimmed_frames=frames_trimmed,
                tile_rescued_frames=frames_tile_rescued,
            )

            # G11+N1: 多人脸占比校验
            total_with_face = frames_with_faces + frames_with_multi_face  # ≥1 脸
            if total_with_face > 0:
                multi_face_ratio = frames_with_multi_face / total_with_face
                if multi_face_ratio > 0.5:
                    raise ValueError(
                        f"多人脸帧占比 {multi_face_ratio:.1%}，超过 50% 阈值 "
                        f"（{frames_with_multi_face}/{total_with_face}），"
                        f"该视频不适合作为训练数据"
                    )

            result = self._fill_missing_frames(raw)
            statuses, reasons = classify_detection_evidence(
                [value is not None for value in raw],
                strategy=self._missing_frame_strategy,
                reasons=evidence_reasons,
            )
            self._last_evidence_statuses = statuses
            self._last_evidence_reasons = reasons
            logger.info(
                f"提取完成: {result.shape}, "
                f"无脸: {frames_with_no_face}, "
                f"多人脸: {frames_with_multi_face}, "
                f"裁黑边命中: {frames_trimmed}, "
                f"分块救回: {frames_tile_rescued}"
            )
            return result

        finally:
            self._close_landmarker(landmarker)
            if image_landmarker is not None:
                self._close_landmarker(image_landmarker)
            cap.release()

    def extract_to_file(
        self,
        video_path: str | Path,
        output_path: str | Path,
        force: bool = False,
    ) -> np.ndarray:
        """提取 Blendshape 并保存为 .npy 文件。

        Args:
            video_path: 输入视频路径。
            output_path: 输出 .npy 路径。
            force: 如果为 True，覆盖已存在的文件（B2-13）。

        Returns:
            (T, 52) float32 NumPy 数组。
        """
        output_path = str(output_path)

        if os.path.isfile(output_path) and not force:
            logger.info(f"输出文件已存在，跳过: {output_path}（使用 --force 覆盖）")
            return np.load(output_path)

        result = self.extract(video_path)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        # 原子写（2026-09-23）：阶段级并行/断点续跑以「文件存在 = 完整」为前提，
        # 直接 np.save 在进程被杀时会留下半截文件；临时文件 + os.replace 消除该竞态。
        tmp_path = f"{output_path}.tmp"
        with open(tmp_path, "wb") as f:
            np.save(f, result)
        os.replace(tmp_path, output_path)
        if (
            self._last_evidence_statuses is not None
            and self._last_evidence_reasons is not None
        ):
            write_blendshape_evidence(
                output_path,
                statuses=self._last_evidence_statuses,
                reasons=self._last_evidence_reasons,
                metadata={
                    "source": str(video_path),
                    "missing_frame_strategy": self._missing_frame_strategy,
                    "max_interpolation_gap": self._max_interpolation_gap,
                },
            )
        else:
            logger.warning(
                "extract() 未返回逐帧证据（仅可能出现在测试替身），"
                f"不写证据 sidecar: {output_path}"
            )
        logger.info(f"已保存: {output_path}")
        return result


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def extract_blendshapes(
    video_path: str | Path,
    cfg: DictConfig | None = None,
) -> np.ndarray:
    """从视频提取 Blendshape 序列（无状态便捷函数）。

    Args:
        video_path: 输入视频路径。
        cfg: 管线配置。None 时从 configs/pipeline/default.yaml 加载（B2-3）。

    Returns:
        (T, 52) float32 NumPy 数组。
    """
    if cfg is None:
        cfg = cast(DictConfig, OmegaConf.load("configs/pipeline/default.yaml"))
    return BlendshapeExtractor(cfg.blendshape_extract).extract(video_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI 入口（argparse，G9: CLI 参数覆盖 YAML 默认值）。"""
    parser = argparse.ArgumentParser(
        description="从视频提取 52 维 ARKit Blendshape 序列",
    )
    parser.add_argument("video_path", help="输入视频路径 (.mp4)")
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        default=None,
        help="输出 .npy 路径（默认: {video}_blendshape.npy）",
    )
    parser.add_argument(
        "--cfg", default="configs/pipeline/default.yaml", help="管线配置文件路径"
    )
    parser.add_argument("--model_path", default=None, help="MediaPipe .task 模型路径")
    parser.add_argument("--min_detection_confidence", type=float, default=None)
    parser.add_argument("--min_tracking_confidence", type=float, default=None)
    parser.add_argument(
        "--missing_frame_strategy",
        default=None,
        choices=["interpolate", "copy_last", "drop"],
    )
    parser.add_argument("--max_interpolation_gap", type=int, default=None)
    parser.add_argument(
        "--force", action="store_true", help="覆盖已存在的输出文件（B2-13）"
    )

    args = parser.parse_args()

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # G9: 加载 YAML，CLI 参数覆盖（None 不覆盖）
    cfg_path = args.cfg
    if not os.path.isfile(cfg_path):
        print(f"错误: 配置文件不存在: {cfg_path}", file=sys.stderr)
        sys.exit(1)

    cfg = OmegaConf.load(cfg_path)
    cfg_dict: dict[str, object] = OmegaConf.to_container(  # type: ignore[assignment]
        cfg.blendshape_extract, resolve=True
    )

    cli_overrides = {
        "model_path": args.model_path,
        "min_detection_confidence": args.min_detection_confidence,
        "min_tracking_confidence": args.min_tracking_confidence,
        "missing_frame_strategy": args.missing_frame_strategy,
        "max_interpolation_gap": args.max_interpolation_gap,
    }
    cfg_dict.update({k: v for k, v in cli_overrides.items() if v is not None})
    final_cfg = cast(DictConfig, OmegaConf.create(cfg_dict))

    # 输出路径
    if args.output_path:
        output_path = args.output_path
    else:
        video_stem = Path(args.video_path).stem
        output_path = f"{video_stem}_blendshape.npy"

    # 执行
    extractor = BlendshapeExtractor(final_cfg)
    extractor.extract_to_file(args.video_path, output_path, force=args.force)


if __name__ == "__main__":
    main()
