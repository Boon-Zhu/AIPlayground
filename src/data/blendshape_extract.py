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
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from omegaconf import DictConfig, OmegaConf

if TYPE_CHECKING:
    import mediapipe as mp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class BlendshapeExtractionError(Exception):
    """Blendshape 提取过程中不可恢复的错误。"""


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

    @property
    def valid_frame_ratio(self) -> float:
        """有效帧占比 = valid_frames / total_frames；无帧时为 0.0。"""
        if self.total_frames <= 0:
            return 0.0
        return self.valid_frames / self.total_frames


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
        # 最近一次 extract() 的逐帧统计；extract_to_file 命中已存在文件时为 None。
        self._last_frame_stats: BlendshapeFrameStats | None = None

        if self._missing_frame_strategy not in ("interpolate", "copy_last", "drop"):
            raise ValueError(
                f"不支持的 missing_frame_strategy: {self._missing_frame_strategy}，"
                f"可选: interpolate, copy_last, drop"
            )

    @property
    def last_frame_stats(self) -> BlendshapeFrameStats | None:
        """最近一次 extract() 的逐帧人脸统计（未提取或跳过时为 None）。"""
        return self._last_frame_stats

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

    def _create_landmarker(self) -> Any:
        """创建新的 FaceLandmarker 实例（G8）。N5: RuntimeError 友好包装。"""
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )

        self._ensure_model_loaded()

        try:
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self._model_path),
                running_mode=RunningMode.VIDEO,
                num_faces=1,  # G11: 仅检测单张人脸
                min_face_detection_confidence=self._min_detection_confidence,
                min_tracking_confidence=self._min_tracking_confidence,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
            )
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

        # MediaPipe Image 期望 RGB
        frame_rgb = frame[..., ::-1]  # BGR → RGB
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    def _process_frame(
        self,
        landmarker: Any,
        frame: np.ndarray,
        timestamp_ms: int,
    ) -> tuple[np.ndarray | None, int]:
        """处理单帧，返回 (blendshape (52,) | None, face_count)。

        G11: face_count 用于后续多人脸占比统计。
        返回 None 表示该帧应视为缺失（无人脸或多于一张脸）。
        """
        mp_image = self._make_mp_image(frame)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        face_blendshapes = result.face_blendshapes
        face_count = len(face_blendshapes) if face_blendshapes else 0

        if face_count == 0:
            return None, 0

        if face_count >= 2:
            # G11: 多人脸 → 视为缺失
            return None, face_count

        # 单张人脸：提取 52 维 Blendshape score
        bs = np.array([bs.score for bs in face_blendshapes[0]], dtype=np.float32)
        return bs, 1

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

        cap, fps, total_frames = self._open_video(video_path)
        logger.info(f"视频: {total_frames} 帧, {fps:.2f} FPS")

        # G8: 每次 extract 创建新的 FaceLandmarker
        landmarker = self._create_landmarker()

        try:
            raw: list[np.ndarray | None] = []
            frames_with_faces = 0  # N1: 分母 = 至少检测到一张脸的帧数
            frames_with_multi_face = 0
            frames_with_no_face = 0

            for frame_idx in range(total_frames):
                ret, frame = cap.read()
                if not ret:
                    break  # 视频实际帧数少于报告值

                timestamp_ms = (
                    int(frame_idx / fps * 1000) if fps > 0 else frame_idx * 33
                )

                blendshape, face_count = self._process_frame(
                    landmarker, frame, timestamp_ms
                )

                if face_count == 0:
                    frames_with_no_face += 1
                    logger.warning(
                        f"帧 {frame_idx}: 未检测到人脸，按 {self._missing_frame_strategy} 处理"
                    )
                elif face_count >= 2:
                    frames_with_multi_face += 1
                    logger.error(
                        f"帧 {frame_idx}: 检测到 {face_count} 张人脸（G11），视为缺失帧"
                    )
                else:
                    frames_with_faces += 1

                raw.append(blendshape)

            # 暴露逐帧统计供调用方做质量门（不改变 extract() 返回契约）
            self._last_frame_stats = BlendshapeFrameStats(
                total_frames=len(raw),
                valid_frames=frames_with_faces,
                no_face_frames=frames_with_no_face,
                multi_face_frames=frames_with_multi_face,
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
            logger.info(
                f"提取完成: {result.shape}, "
                f"无脸: {frames_with_no_face}, "
                f"多人脸: {frames_with_multi_face}"
            )
            return result

        finally:
            landmarker.close()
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
        np.save(output_path, result)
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
