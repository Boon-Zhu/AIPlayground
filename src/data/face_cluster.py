"""cs2_video 身份聚类：画面最大人脸 → ArcFace 嵌入 → 平均链接层次聚类 + 拼图。

背景（计划 §12.19）：第 2 层原以「±2 句对白 + 卡司表」**推断**说话人，人工复核 22 条
正例 **0 条正确**，该路线已废弃。改为先把身份**聚类**（自动，本模块），再由人工看簇
拼图**命名**——聚类只回答「这几张脸是同一个人」，不回答「这个人是谁」；
身份 = 聚类（自动）+ 命名（人工）。

三个子命令：

- ``embed``：逐片段抽 ``frames_per_clip`` 帧，做「整帧 → 裁黑边 → 横向分块」级联检测
  （复用 :mod:`src.data.blendshape_extract` 的同一套预裁剪），取**面积最大**的人脸，
  5 点对齐到 ArcFace 模板后算 512 维嵌入，落缓存 ``embeddings/{family}.npz``。
- ``cluster``：按余弦阈值做平均链接层次聚类（见 :func:`average_linkage_clusters`），
  写 ``character_clusters.json``（``name`` 留空待人工填）与簇拼图。
- ``evaluate``：有标注时算「混人簇 / 碎片化 / 命名后准确率上限」。

落盘契约（均在 ``data/context/cs2_video/`` 下，``embeddings/`` 与 ``clusters/`` 不进 git）：

```
embeddings/{family}.npz              每片段的对齐人脸裁剪 + 512 维嵌入 + 元数据
character_clusters.json              每家族簇清单（name 由人工填写）
clusters/{family}/cluster_NN.jpg     簇内人脸拼图（人工命名用）
cluster_report.json                  运行统计（嵌入率 / 无脸片段 / 变体命中 / 簇数）
```

Usage:
    python -m src.data.face_cluster embed --families cs2_video_0014
    python -m src.data.face_cluster cluster --cos-threshold 0.4
    python -m src.data.face_cluster evaluate --labels /tmp/labels.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from src.data.blendshape_extract import crop_letterbox, horizontal_tiles

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

EMBEDDINGS_DIRNAME = "embeddings"
CLUSTERS_DIRNAME = "clusters"
CLUSTER_JSON_FILENAME = "character_clusters.json"
CLUSTER_REPORT_FILENAME = "cluster_report.json"

FACE_SIZE = 112
EMBEDDING_DIM = 512

# ArcFace 标准 5 点模板（112×112，左眼中心/右眼中心/鼻尖/左嘴角/右嘴角）
FACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# FaceLandmarker 关键点下标：左眼(33,133) 右眼(362,263) 鼻尖(1) 左嘴角(61) 右嘴角(291)
EYE_LEFT_INDICES = (33, 133)
EYE_RIGHT_INDICES = (362, 263)
NOSE_INDEX = 1
MOUTH_LEFT_INDEX = 61
MOUTH_RIGHT_INDEX = 291

# 人脸来源变体，用于审计「这张脸是从整帧还是裁剪/分块里检出的」
VARIANT_FULL = "full"
VARIANT_LETTERBOX = "letterbox"
VARIANT_TILE = "tile"

# 标注里未命名的身份前缀（``未知1``/``未知A`` 等）
UNKNOWN_LABEL_PREFIX = "未知"


class FaceClusterError(Exception):
    """身份聚类过程中的可预期错误（模型缺失、视频不可读等）。"""


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipFace:
    """一个片段选出的「画面最大人脸」。"""

    clip_id: str
    frame_index: int
    n_faces: int
    variant: str
    face: np.ndarray  # (112, 112, 3) uint8 BGR，对齐后
    embedding: np.ndarray  # (512,) float32，L2 归一化

    @property
    def suffix(self) -> str:
        """片段序号（如 ``0014``），拼图标注与人工标注都用它。"""
        return self.clip_id.rsplit("_", 1)[-1]


@dataclass(frozen=True)
class FamilyEmbeddings:
    """一个家族全部片段的嵌入结果。"""

    family_id: str
    faces: tuple[ClipFace, ...]
    unembedded: tuple[str, ...]  # 全部抽帧都检不出人脸的片段

    @property
    def n_clips(self) -> int:
        return len(self.faces) + len(self.unembedded)

    @property
    def embeddings(self) -> np.ndarray:
        """(N, 512) 嵌入矩阵；无片段时返回 (0, 512)。"""
        if not self.faces:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        return np.stack([item.embedding for item in self.faces])


@dataclass(frozen=True)
class Cluster:
    """一个身份簇（待人工命名）。"""

    cluster_id: int
    clip_ids: tuple[str, ...]


@dataclass(frozen=True)
class ClusterEvaluation:
    """有标注时的聚类质量指标。"""

    n_labeled: int
    n_embedded: int
    n_clusters: int
    n_mixed_clusters: int
    n_mixed_clips: int
    naming_ceiling: float
    fragmentation_mean: float
    mixed_detail: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        """转成可 JSON 序列化的字典。"""
        return {
            "n_labeled": self.n_labeled,
            "n_embedded": self.n_embedded,
            "n_clusters": self.n_clusters,
            "n_mixed_clusters": self.n_mixed_clusters,
            "n_mixed_clips": self.n_mixed_clips,
            "naming_ceiling": self.naming_ceiling,
            "fragmentation_mean": self.fragmentation_mean,
            "mixed_detail": list(self.mixed_detail),
        }


# ---------------------------------------------------------------------------
# 抽帧与检测
# ---------------------------------------------------------------------------


def sample_frame_indices(total_frames: int, n_samples: int) -> list[int]:
    """在 ``[0, total_frames)`` 上均匀取 ``n_samples`` 个帧下标（含首尾）。

    Returns:
        升序且去重的下标列表；``total_frames <= 0`` 或 ``n_samples <= 0`` 时为空。
    """
    if total_frames <= 0 or n_samples <= 0:
        return []
    if n_samples == 1:
        return [0]
    return sorted({int(index) for index in np.linspace(0, total_frames - 1, n_samples)})


def landmarks_to_points(
    landmarks: Sequence[Any], width: int, height: int
) -> np.ndarray:
    """把 MediaPipe 归一化关键点转成 5×2 像素坐标（眼中心取左右两角平均）。"""

    def center(indices: tuple[int, int]) -> list[float]:
        points = [landmarks[index] for index in indices]
        return [
            sum(point.x for point in points) / len(points) * width,
            sum(point.y for point in points) / len(points) * height,
        ]

    return np.array(
        [
            center(EYE_LEFT_INDICES),
            center(EYE_RIGHT_INDICES),
            [landmarks[NOSE_INDEX].x * width, landmarks[NOSE_INDEX].y * height],
            [
                landmarks[MOUTH_LEFT_INDEX].x * width,
                landmarks[MOUTH_LEFT_INDEX].y * height,
            ],
            [
                landmarks[MOUTH_RIGHT_INDEX].x * width,
                landmarks[MOUTH_RIGHT_INDEX].y * height,
            ],
        ],
        dtype=np.float32,
    )


def face_area(landmarks: Sequence[Any]) -> float:
    """人脸外接矩形面积（归一化坐标，范围 0–1）。"""
    xs = [point.x for point in landmarks]
    ys = [point.y for point in landmarks]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def face_area_pixels(landmarks: Sequence[Any], width: int, height: int) -> float:
    """人脸外接矩形面积（像素）。跨帧/跨裁剪变体比较「谁的脸更大」只用它。"""
    return face_area(landmarks) * float(width) * float(height)


def align_face(image: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    """按 5 点相似变换把 ``image`` 对齐成 112×112 人脸（ArcFace 输入）。"""
    import cv2

    matrix, _ = cv2.estimateAffinePartial2D(points, FACE_TEMPLATE, method=cv2.LMEDS)
    if matrix is None:
        return None
    return cv2.warpAffine(image, matrix, (FACE_SIZE, FACE_SIZE), borderValue=0.0)


def _detect_on_image(
    landmarker: Any, image: np.ndarray, *, max_num_faces: int
) -> tuple[Any, int, np.ndarray] | None:
    """在单张图上检测，返回 ``(landmarks, 人脸数, 实际使用的图)``；无脸返回 ``None``。"""
    import cv2
    import mediapipe as mp

    result = landmarker.detect(
        mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
        )
    )
    faces = getattr(result, "face_landmarks", None) or []
    if not faces:
        return None
    largest = max(faces, key=face_area)
    return largest, len(faces), image


def detect_largest_face(
    landmarker: Any,
    frame: np.ndarray,
    *,
    max_num_faces: int = 5,
    letterbox_threshold: int = 12,
    fallback_tiles: int = 3,
    upscale_below_height: int = 480,
) -> tuple[Any, int, np.ndarray, str] | None:
    """级联检测「画面最大人脸」，返回 ``(landmarks, 人脸数, 图, 变体)``。

    顺序**不能颠倒**（与 blendshape 提取一致）：
    整帧 → 裁黑边 → 横向分块。裁黑边解决「竖屏内容塞进宽画面、人脸太小」，
    分块解决「人脸在 1920 宽里仍太小」；直接分块替代整帧会切坏本来可检出的人脸。
    """
    import cv2

    cropped, was_cropped = crop_letterbox(frame, threshold=letterbox_threshold)
    candidates: list[tuple[np.ndarray, str]] = [(frame, VARIANT_FULL)]
    if was_cropped:
        candidates.append((cropped, VARIANT_LETTERBOX))

    for image, variant in candidates:
        scaled = image
        if image.shape[0] < upscale_below_height:
            scaled = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        hit = _detect_on_image(landmarker, scaled, max_num_faces=max_num_faces)
        if hit is not None:
            landmarks, n_faces, _ = hit
            return landmarks, n_faces, scaled, variant

    for tile in horizontal_tiles(cropped, fallback_tiles):
        scaled = tile
        if tile.shape[0] < upscale_below_height:
            scaled = cv2.resize(tile, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        hit = _detect_on_image(landmarker, scaled, max_num_faces=max_num_faces)
        if hit is not None:
            landmarks, n_faces, _ = hit
            return landmarks, n_faces, scaled, VARIANT_TILE
    return None


# ---------------------------------------------------------------------------
# 模型加载
# ---------------------------------------------------------------------------


def create_landmarker(cfg: DictConfig) -> Any:
    """创建 MediaPipe FaceLandmarker（IMAGE 模式，无状态）。"""
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceLandmarker,
        FaceLandmarkerOptions,
        RunningMode,
    )

    model_path = str(cfg.landmarker_model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"MediaPipe 人脸检测模型不存在: {model_path}\n"
            f"下载 : https://developers.google.com/mediapipe/solutions/vision/"
            f"face_landmarker#models"
        )
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        num_faces=int(cfg.get("max_num_faces", 5)),
        min_face_detection_confidence=float(
            cfg.get("min_face_detection_confidence", 0.4)
        ),
    )
    return FaceLandmarker.create_from_options(options)


def create_embedding_session(cfg: DictConfig) -> Any:
    """创建 ArcFace 识别模型会话（onnxruntime，CPU）。

    ⚠️ 必须在 ``import onnxruntime`` **之前**关闭遥测：否则创建会话会在进程 CWD
    写入 ``:memory:.ses``（见 ``.codex/rules/development-environment.md``）。
    """
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    import onnxruntime as ort

    model_path = str(cfg.recognition_model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"ArcFace 识别模型不存在: {model_path}\n"
            f"来源与许可见 models/README.md（insightface 权重为非商业研究用途）"
        )
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def arcface_embedding(session: Any, aligned: np.ndarray) -> np.ndarray:
    """对齐人脸 → 512 维 L2 归一化嵌入。"""
    import cv2

    blob = cv2.dnn.blobFromImage(
        aligned, 1 / 128.0, (FACE_SIZE, FACE_SIZE), (127.5, 127.5, 127.5), swapRB=True
    )
    input_name = session.get_inputs()[0].name
    vector = np.asarray(session.run(None, {input_name: blob})[0][0], dtype=np.float32)
    return vector / (float(np.linalg.norm(vector)) + 1e-9)


# ---------------------------------------------------------------------------
# 嵌入提取
# ---------------------------------------------------------------------------


def embed_clip(
    clip_dir: Path,
    *,
    landmarker: Any,
    session: Any,
    frames_per_clip: int,
    cfg: DictConfig,
) -> ClipFace | None:
    """抽取一个片段的「最大人脸」嵌入；全过程检不出人脸时返回 ``None``。"""
    import cv2

    video_path = clip_dir / "video.mp4"
    if not video_path.is_file():
        raise FaceClusterError(f"视频不存在: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FaceClusterError(f"视频无法打开: {video_path}")

    best: tuple[float, Any, int, np.ndarray, str, int] | None = None
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        for index in sample_frame_indices(total, frames_per_clip):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            hit = detect_largest_face(
                landmarker,
                frame,
                max_num_faces=int(cfg.get("max_num_faces", 5)),
                letterbox_threshold=int(cfg.get("letterbox_threshold", 12)),
                fallback_tiles=int(cfg.get("fallback_tiles", 3)),
                upscale_below_height=int(cfg.get("upscale_below_height", 480)),
            )
            if hit is None:
                continue
            landmarks, n_faces, image, variant = hit
            height, width = image.shape[:2]
            area = face_area_pixels(landmarks, width, height)
            if best is None or area > best[0]:
                best = (area, landmarks, n_faces, image, variant, index)
    finally:
        capture.release()

    if best is None:
        return None
    _, landmarks, n_faces, image, variant, frame_index = best
    height, width = image.shape[:2]
    aligned = align_face(image, landmarks_to_points(landmarks, width, height))
    if aligned is None:
        return None
    return ClipFace(
        clip_id=clip_dir.name,
        frame_index=frame_index,
        n_faces=n_faces,
        variant=variant,
        face=aligned,
        embedding=arcface_embedding(session, aligned),
    )


def save_embeddings(path: Path, family: FamilyEmbeddings) -> None:
    """把家族嵌入结果写入 ``.npz`` 缓存。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        clip_ids=np.array([item.clip_id for item in family.faces], dtype=object),
        frame_indices=np.array(
            [item.frame_index for item in family.faces], dtype=np.int32
        ),
        n_faces=np.array([item.n_faces for item in family.faces], dtype=np.int32),
        variants=np.array([item.variant for item in family.faces], dtype=object),
        faces=(
            np.stack([item.face for item in family.faces])
            if family.faces
            else np.zeros((0, FACE_SIZE, FACE_SIZE, 3), dtype=np.uint8)
        ),
        embeddings=family.embeddings,
        unembedded=np.array(list(family.unembedded), dtype=object),
    )


def load_embeddings(path: Path, family_id: str) -> FamilyEmbeddings:
    """读取 ``.npz`` 缓存（不重新解码视频）。"""
    data = np.load(path, allow_pickle=True)
    faces = tuple(
        ClipFace(
            clip_id=str(clip_id),
            frame_index=int(frame_index),
            n_faces=int(n_faces),
            variant=str(variant),
            face=np.asarray(face, dtype=np.uint8),
            embedding=np.asarray(embedding, dtype=np.float32),
        )
        for clip_id, frame_index, n_faces, variant, face, embedding in zip(
            data["clip_ids"],
            data["frame_indices"],
            data["n_faces"],
            data["variants"],
            data["faces"],
            data["embeddings"],
            strict=True,
        )
    )
    return FamilyEmbeddings(
        family_id=family_id,
        faces=faces,
        unembedded=tuple(str(item) for item in data["unembedded"]),
    )


def scan_clip_dirs(raw_root: Path, family_id: str) -> list[Path]:
    """列出家族下按序号升序的片段目录。"""

    def key(path: Path) -> tuple[int, str]:
        suffix = path.name.rsplit("_", 1)[-1]
        return (int(suffix), path.name) if suffix.isdigit() else (10**9, path.name)

    return sorted(
        (entry for entry in raw_root.glob(f"{family_id}_*") if entry.is_dir()),
        key=key,
    )


def embed_family(
    family_id: str,
    *,
    raw_root: Path,
    landmarker: Any,
    session: Any,
    cfg: DictConfig,
) -> FamilyEmbeddings:
    """逐片段抽嵌入，返回 :class:`FamilyEmbeddings`。"""
    frames_per_clip = int(cfg.get("frames_per_clip", 7))
    faces: list[ClipFace] = []
    unembedded: list[str] = []
    for clip_dir in scan_clip_dirs(raw_root, family_id):
        result = embed_clip(
            clip_dir,
            landmarker=landmarker,
            session=session,
            frames_per_clip=frames_per_clip,
            cfg=cfg,
        )
        if result is None:
            unembedded.append(clip_dir.name)
        else:
            faces.append(result)
    logger.info(
        "[embed] %s: 嵌入 %d/%d，无人脸 %d%s",
        family_id,
        len(faces),
        len(faces) + len(unembedded),
        len(unembedded),
        f" {unembedded}" if unembedded else "",
    )
    return FamilyEmbeddings(
        family_id=family_id, faces=tuple(faces), unembedded=tuple(unembedded)
    )


# ---------------------------------------------------------------------------
# 聚类
# ---------------------------------------------------------------------------


def cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """L2 归一化嵌入的两两余弦距离（``1 - cos``），对角线置 0。"""
    if embeddings.size == 0:
        return np.zeros((0, 0), dtype=np.float64)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9
    unit = embeddings / norms
    distance = 1.0 - unit @ unit.T
    np.fill_diagonal(distance, 0.0)
    return np.clip(distance, 0.0, 2.0).astype(np.float64)


def average_linkage_clusters(
    embeddings: np.ndarray, *, cos_threshold: float
) -> list[int]:
    """平均链接（average linkage）层次聚类，余弦距离阈值切分。

    语义与 ``sklearn.cluster.AgglomerativeClustering(linkage="average",
    metric="cosine", distance_threshold=1-cos_threshold)`` 一致：
    **距离严格小于阈值时合并**（阈值即「不再合并」的下界）。
    自己实现是为了不引入 scikit-learn 直接依赖（它当前只是其他包的传递依赖），
    并让阈值语义在本模块内可见、可测。

    Args:
        embeddings: ``(N, D)`` 嵌入矩阵。
        cos_threshold: 余弦相似度作业点（越大越保守，簇越碎）。

    Returns:
        长度 N 的簇标号（从 0 起，按首次出现顺序编号）；``N == 0`` 时返回 ``[]``。
    """
    n = len(embeddings)
    if n == 0:
        return []

    distances = cosine_distance_matrix(embeddings)
    sizes = [1] * n
    active = list(range(n))  # 活跃簇的代表下标
    of: dict[int, int] = {index: index for index in range(n)}  # 点下标 → 代表下标

    while len(active) > 1:
        best: tuple[float, int, int] | None = None
        for position, left in enumerate(active):
            for right in active[position + 1 :]:
                value = float(distances[left, right])
                if best is None or value < best[0]:
                    best = (value, left, right)
        assert best is not None
        value, left, right = best
        if value >= 1.0 - cos_threshold:
            break
        total = sizes[left] + sizes[right]
        for other in active:
            if other in (left, right):
                continue
            merged = (
                sizes[left] * distances[left, other]
                + sizes[right] * distances[right, other]
            ) / total
            distances[left, other] = distances[other, left] = merged
        sizes[left] = total
        active.remove(right)
        for point, representative in of.items():
            if representative == right:
                of[point] = left

    order: dict[int, int] = {}
    labels: list[int] = []
    for point in range(n):
        representative = of[point]
        order.setdefault(representative, len(order))
        labels.append(order[representative])
    return labels


def build_clusters(family: FamilyEmbeddings, *, cos_threshold: float) -> list[Cluster]:
    """对家族嵌入聚类，返回按（簇大小降序、最小片段序号升序）排序的簇列表。"""
    labels = average_linkage_clusters(family.embeddings, cos_threshold=cos_threshold)
    grouped: dict[int, list[str]] = defaultdict(list)
    for item, label in zip(family.faces, labels, strict=True):
        grouped[label].append(item.clip_id)

    clusters = [
        Cluster(cluster_id=index, clip_ids=tuple(sorted(clip_ids)))
        for index, (_, clip_ids) in enumerate(
            sorted(grouped.items(), key=lambda pair: (-len(pair[1]), pair[1][0]))
        )
    ]
    return clusters


# ---------------------------------------------------------------------------
# 拼图（人工命名用）
# ---------------------------------------------------------------------------


def write_montage(
    faces: Sequence[ClipFace],
    path: Path,
    *,
    title: str,
    tile_px: int = 160,
    columns: int = 8,
    labels: Mapping[str, str] | None = None,
    header_px: int = 34,
) -> Path:
    """把一个簇的人脸裁剪拼成一张图，每格标注片段序号（可选叠加标注名）。

    Args:
        faces: 该簇的片段人脸，顺序即画图顺序。
        path: 输出 JPEG 路径。
        title: 顶部标题（家族 + 簇号 + 片段数）。
        tile_px: 单格边长（像素）。
        columns: 每行格数。
        labels: 可选「片段序号 → 标注名」，用于人工核对。
        header_px: 标题栏高度。
    """
    import cv2

    if not faces:
        raise FaceClusterError("拼图需要至少一张人脸")
    rows = (len(faces) + columns - 1) // columns
    canvas = np.full(
        (header_px + rows * tile_px, columns * tile_px, 3), 32, dtype=np.uint8
    )
    for index, item in enumerate(faces):
        row, column = divmod(index, columns)
        tile = cv2.resize(item.face, (tile_px, tile_px), interpolation=cv2.INTER_AREA)
        top = header_px + row * tile_px
        left = column * tile_px
        canvas[top : top + tile_px, left : left + tile_px] = tile
        text = item.suffix
        if labels and item.suffix in labels:
            text = f"{item.suffix} {labels[item.suffix]}"
        cv2.putText(
            canvas,
            text,
            (left + 3, top + tile_px - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        title,
        (6, header_px - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)
    return path


# ---------------------------------------------------------------------------
# 评估（有标注时）
# ---------------------------------------------------------------------------


def collapse_label(raw: str, *, collapse_unknown: bool) -> str:
    """把所有「未知N」折叠为同一个身份。

    标注里的 ``未知1``/``未知2`` 往往是同一个没认出来的角色，逐片看画面更难分辨；
    折叠后评估的是「未知名角色是否也被聚到一起」，比严格口径更贴近真实可用性。
    """
    if collapse_unknown and raw.startswith(UNKNOWN_LABEL_PREFIX):
        return UNKNOWN_LABEL_PREFIX
    return raw


def label_for(
    clip_id: str, labels: Mapping[str, str], *, collapse_unknown: bool
) -> str:
    """按「全 id → 纯序号」匹配标注键；未标注返回空串。"""
    for key in (clip_id, clip_id.rsplit("_", 1)[-1]):
        if key in labels:
            return collapse_label(str(labels[key]), collapse_unknown=collapse_unknown)
    return ""


def evaluate_clusters(
    cluster_labels: Sequence[int],
    clip_ids: Sequence[str],
    labels: Mapping[str, str],
    *,
    collapse_unknown: bool = True,
) -> ClusterEvaluation:
    """按人工标注评估聚类质量。

    口径（计划 §12.19 五）：

    - **致命错误 = 混人簇**：一个簇里出现 ≥2 个不同身份（不可靠命名修复）；
    - **可容忍 = 碎片化**：同一个人被拆到多个簇（人工命名成同一个名字即可合并）；
    - **命名后准确率上限**：人工按簇内多数标注命名后，各片段能对上的比例
      （即这套聚类＋人工命名所能达到的上限）。

    Args:
        cluster_labels: 与 ``clip_ids`` 对齐的簇标号。
        clip_ids: 片段 id（支持全 id 或纯序号，标注键两者都能匹配）。
        labels: 「片段 → 身份名」，键为全 id 或纯序号。
        collapse_unknown: 是否把所有「未知N」视为同一身份（默认 True，更贴近真实
            「这几段是同一个未知名角色」的判断）。
    """
    members: dict[int, list[str]] = defaultdict(list)
    for label, clip_id in zip(cluster_labels, clip_ids, strict=True):
        members[label].append(clip_id)

    identity_clusters: dict[str, set[int]] = defaultdict(set)
    mixed_detail: list[dict[str, Any]] = []
    n_mixed_clips = 0
    n_correct = 0
    n_labeled = 0
    for cluster_id, clip_ids_in_cluster in members.items():
        names = [
            label_for(clip_id, labels, collapse_unknown=collapse_unknown)
            for clip_id in clip_ids_in_cluster
        ]
        known = [name for name in names if name]
        if not known:
            continue
        n_labeled += len(known)
        counts = Counter(known)
        majority, count = counts.most_common(1)[0]
        n_correct += count
        for name in set(known):
            identity_clusters[name].add(cluster_id)
        if len(counts) > 1:
            n_mixed_clips += len(known)
            mixed_detail.append({"cluster_id": cluster_id, "composition": dict(counts)})

    fragmentation = (
        sum(len(value) for value in identity_clusters.values()) / len(identity_clusters)
        if identity_clusters
        else 0.0
    )
    return ClusterEvaluation(
        n_labeled=n_labeled,
        n_embedded=len(clip_ids),
        n_clusters=len(members),
        n_mixed_clusters=len(mixed_detail),
        n_mixed_clips=n_mixed_clips,
        naming_ceiling=n_correct / n_labeled if n_labeled else 0.0,
        fragmentation_mean=fragmentation,
        mixed_detail=tuple(mixed_detail),
    )


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------


def load_labels(path: Path) -> dict[str, dict[str, str]]:
    """读标注文件：``{family_id: {片段: 身份名}}``（片段可为全 id 或纯序号）。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise FaceClusterError(f"标注文件格式应为对象: {path}")
    return {str(family): dict(items) for family, items in payload.items()}


def merge_json(path: Path, updates: dict[str, Any]) -> dict[str, Any]:
    """按家族**合并**写回 JSON，绝不整文件覆盖。

    为什么：`cluster` 可能只处理一个家族（`--families`），而产物文件是**全家族共用**的。
    2026-09-13 `verify` 已犯过同类事故（61 条记录被子集冲成 8 条），
    2026-09-16 `run_cluster` 又踩了一次（0047 覆盖掉 0014/0002/0015）。凡是「按子集处理」
    的步骤，写回磁盘都必须走本函数。
    """
    existing: dict[str, Any] = {}
    if path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing = loaded
    existing.update(updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return existing


def run_embed(
    family_ids: Sequence[str],
    *,
    cfg: DictConfig,
    raw_root: Path,
    out_root: Path,
    force: bool = False,
) -> dict[str, FamilyEmbeddings]:
    """``embed`` 子命令：逐家族抽嵌入并落缓存。"""
    cache_dir = out_root / EMBEDDINGS_DIRNAME
    landmarker: Any = None
    session: Any = None
    results: dict[str, FamilyEmbeddings] = {}
    try:
        for family_id in family_ids:
            cache_path = cache_dir / f"{family_id}.npz"
            if cache_path.is_file() and not force:
                results[family_id] = load_embeddings(cache_path, family_id)
                logger.info("[embed] %s: 命中缓存，跳过", family_id)
                continue
            if landmarker is None:
                landmarker = create_landmarker(cfg)
            if session is None:
                session = create_embedding_session(cfg)
            family = embed_family(
                family_id,
                raw_root=raw_root,
                landmarker=landmarker,
                session=session,
                cfg=cfg,
            )
            save_embeddings(cache_path, family)
            results[family_id] = family
    finally:
        # 显式 close：否则解释器退出时 FaceLandmarker.__del__ 会打印一段无意义的
        # TypeError 回溯（MediaPipe 在 finalize 阶段关闭自身 dispatcher 的顺序问题）。
        if landmarker is not None:
            landmarker.close()
    return results


def run_cluster(
    family_ids: Sequence[str],
    *,
    cfg: DictConfig,
    out_root: Path,
    cos_threshold: float,
    write_montages: bool = True,
    labels: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """``cluster`` 子命令：读缓存嵌入 → 聚类 → 写清单与拼图。"""
    cache_dir = out_root / EMBEDDINGS_DIRNAME
    entries: dict[str, Any] = {}
    report: dict[str, Any] = {}
    for family_id in family_ids:
        cache_path = cache_dir / f"{family_id}.npz"
        if not cache_path.is_file():
            logger.warning("[cluster] %s: 缺少嵌入缓存，先跑 embed", family_id)
            continue
        family = load_embeddings(cache_path, family_id)
        clusters = build_clusters(family, cos_threshold=cos_threshold)
        by_id = {item.clip_id: item for item in family.faces}
        family_labels = dict(labels.get(family_id, {})) if labels else None
        cluster_entries = []
        for cluster in clusters:
            entry: dict[str, Any] = {
                "cluster_id": cluster.cluster_id,
                "n_clips": len(cluster.clip_ids),
                "clips": list(cluster.clip_ids),
                "name": "",  # 人工命名（P6 下一步）
                "montage": None,
            }
            if write_montages:
                montage_path = (
                    out_root
                    / CLUSTERS_DIRNAME
                    / family_id
                    / f"cluster_{cluster.cluster_id:02d}.jpg"
                )
                write_montage(
                    [by_id[clip_id] for clip_id in cluster.clip_ids],
                    montage_path,
                    title=f"{family_id} cluster {cluster.cluster_id} ({len(cluster.clip_ids)})",
                    tile_px=int(cfg.get("montage_tile_px", 160)),
                    columns=int(cfg.get("montage_columns", 8)),
                    labels=family_labels if isinstance(family_labels, dict) else None,
                )
                entry["montage"] = str(montage_path.relative_to(out_root))
            cluster_entries.append(entry)
        entries[family_id] = {
            "cos_threshold": cos_threshold,
            "n_clips": family.n_clips,
            "n_embedded": len(family.faces),
            "n_clusters": len(clusters),
            "clusters": cluster_entries,
            "unembedded_clips": list(family.unembedded),
        }
        variant_counts = Counter(item.variant for item in family.faces)
        report[family_id] = {
            "n_clips": family.n_clips,
            "n_embedded": len(family.faces),
            "n_clusters": len(clusters),
            "cluster_sizes": [len(cluster.clip_ids) for cluster in clusters],
            "variants": dict(variant_counts),
            "unembedded_clips": list(family.unembedded),
        }
        logger.info(
            "[cluster] %s（cos≥%.2f）: %d 簇 / %d 嵌入 / %d 无脸",
            family_id,
            cos_threshold,
            len(clusters),
            len(family.faces),
            len(family.unembedded),
        )
    merged = merge_json(out_root / CLUSTER_JSON_FILENAME, entries)
    merge_json(out_root / CLUSTER_REPORT_FILENAME, report)
    return merged


def run_evaluate(
    family_ids: Sequence[str],
    *,
    out_root: Path,
    cos_thresholds: Sequence[float],
    labels: Mapping[str, Mapping[str, str]],
    collapse_unknown: bool = True,
) -> dict[str, Any]:
    """``evaluate`` 子命令：用人工标注扫多个余弦阈值评估聚类（不写文件）。

    作业点需要在「混人率」与「人工命名量」之间权衡，因此一次算多个阈值，
    便于看清整条曲线而不是只看单点。
    """
    cache_dir = out_root / EMBEDDINGS_DIRNAME
    results: dict[str, Any] = {}
    for family_id in family_ids:
        cache_path = cache_dir / f"{family_id}.npz"
        if not cache_path.is_file():
            logger.warning("[evaluate] %s: 缺少嵌入缓存，先跑 embed", family_id)
            continue
        if family_id not in labels:
            logger.warning("[evaluate] %s: 缺少标注，跳过", family_id)
            continue
        family = load_embeddings(cache_path, family_id)
        labels_for_family = labels[family_id]
        per_threshold: dict[str, Any] = {}
        for threshold in cos_thresholds:
            clusters = build_clusters(family, cos_threshold=threshold)
            assignment: dict[str, int] = {}
            for cluster in clusters:
                for clip_id in cluster.clip_ids:
                    assignment[clip_id] = cluster.cluster_id
            clip_ids = [item.clip_id for item in family.faces]
            evaluation = evaluate_clusters(
                [assignment[clip_id] for clip_id in clip_ids],
                clip_ids,
                labels_for_family,
                collapse_unknown=collapse_unknown,
            )
            per_threshold[f"{threshold:.2f}"] = evaluation.to_dict()
            logger.info(
                "[evaluate] %s（cos≥%.2f）: %d 簇 / 混人簇 %d / 命名后上限 %.0f%%"
                " / 碎片化 %.2f",
                family_id,
                threshold,
                evaluation.n_clusters,
                evaluation.n_mixed_clusters,
                evaluation.naming_ceiling * 100,
                evaluation.fragmentation_mean,
            )
        results[family_id] = {
            "n_label_identities": len(set(labels_for_family.values())),
            "thresholds": per_threshold,
        }
    return results


# ---------------------------------------------------------------------------
# 截图导出（第 2 层「无剧本家族 → 网页端 AI」路线的输入素材）
# ---------------------------------------------------------------------------

STILLS_DIRNAME = "layer2_identify"
STILLS_MANIFEST_FILENAME = "manifest.json"
STILLS_FALLBACK_RATIO = 0.9
VIDEO_FILENAME = "video.mp4"


def extract_still_by_index(
    video_path: Path,
    out_path: Path,
    frame_index: int,
    *,
    crop: bool = True,
    timeout: float = 60.0,
) -> Path:
    """按**绝对帧号**抽 1 帧（`select=eq(n,idx)`，帧号与 OpenCV 解码一致）。

    ``crop``：裁掉信箱/柱状黑边（cs2 大量片段内容只占宽度 12%–41%）。
    截图要给网页端 AI 看「这张脸是谁」，裁黑边能让脸占更大比例、细节更清楚。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"select=eq(n\\,{frame_index})",
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-y",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    if crop:
        _crop_still_in_place(out_path)
    return out_path


def extract_still_at_ratio(
    video_path: Path,
    out_path: Path,
    *,
    at_ratio: float = STILLS_FALLBACK_RATIO,
    crop: bool = True,
    timeout: float = 60.0,
) -> Path:
    """按**时长比例**抽 1 帧（片段很短，用于「没有主脸帧」时的兜底）。"""
    duration = probe_duration_seconds(video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            f"{max(0.0, duration * at_ratio):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-y",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    if crop:
        _crop_still_in_place(out_path)
    return out_path


def _crop_still_in_place(path: Path) -> None:
    """就地把截图里的信箱黑边裁掉（判定不可信时保持原样）。"""
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        return
    content, cropped = crop_letterbox(image)
    if cropped:
        cv2.imwrite(str(path), content, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def probe_duration_seconds(video_path: Path, *, timeout: float = 30.0) -> float:
    """用 ffprobe 读时长（秒）。"""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return float(result.stdout.strip() or 0.0)


def export_stills(
    family_ids: Sequence[str],
    *,
    raw_root: Path,
    out_root: Path,
    into: Path,
    force: bool = False,
    crop: bool = True,
) -> dict[str, Any]:
    """为「无剧本家族 → 网页端 AI」路线导出**每片段一张截图**。

    取帧策略（为什么不是「片段中点」）：

    1. **优先用该片段在 :mod:`face_cluster` 里被选中的「画面主脸帧」**
       （``embeddings/{family}.npz`` 里记着帧号）——网页端 AI 的核心任务是
       「**这张脸是谁**」，主脸帧能给出最大、最清晰的人脸；
    2. 该片段没有被嵌入（全抽帧都检不出人脸）→ 退化为**时长 90%** 处的一帧
       （越靠后越可能有硬字幕，便于人工核对）。

    产物：``{into}/{family}/{clip_id}.jpg`` + ``{into}/manifest.json``
    （记录每片段的文件、帧号与取帧来源，供后续回收与审计）。
    ``crop`` 控制是否裁掉信箱黑边（默认裁，理由见 :func:`extract_still_by_index`）。
    """
    manifest: dict[str, Any] = {}
    for family_id in family_ids:
        cache = out_root / EMBEDDINGS_DIRNAME / f"{family_id}.npz"
        frames: dict[str, int] = {}
        if cache.is_file():
            family = load_embeddings(cache, family_id)
            frames = {item.clip_id: item.frame_index for item in family.faces}
        entries: dict[str, Any] = {}
        for clip_dir in scan_clip_dirs(raw_root, family_id):
            video = clip_dir / VIDEO_FILENAME
            still = into / family_id / f"{clip_dir.name}.jpg"
            index = frames.get(clip_dir.name)
            if still.is_file() and not force:
                entries[clip_dir.name] = {
                    "file": str(still),
                    "frame_index": index,
                    "source": "face" if index is not None else "tail",
                    "cached": True,
                }
                continue
            if index is not None and index >= 0:
                extract_still_by_index(video, still, index, crop=crop)
                source = "face"
            else:
                extract_still_at_ratio(video, still, crop=crop)
                source = "tail"
            entries[clip_dir.name] = {
                "file": str(still),
                "frame_index": index,
                "source": source,
                "cached": False,
            }
        manifest[family_id] = {
            "n_clips": len(entries),
            "letterbox_cropped": crop,
            "from_face_frame": sum(
                1 for e in entries.values() if e["source"] == "face"
            ),
            "clips": entries,
        }
        logger.info(
            "[stills] %s: %d 张（主脸帧 %d / 兜底 %d）",
            family_id,
            len(entries),
            manifest[family_id]["from_face_frame"],
            len(entries) - manifest[family_id]["from_face_frame"],
        )
    into.mkdir(parents=True, exist_ok=True)
    (into / STILLS_MANIFEST_FILENAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--cfg", default="configs/pipeline/default.yaml", help="管线配置文件路径"
    )
    common.add_argument("--raw-root", default=None, help="片段根目录（默认取配置）")
    common.add_argument("--out-root", default=None, help="产物目录（默认取配置）")
    common.add_argument(
        "--families", default=None, help="逗号分隔的家族 id；缺省则取全部家族"
    )
    common.add_argument("--limit", type=int, default=None, help="最多处理多少个家族")
    common.add_argument(
        "--cos-threshold",
        type=float,
        default=None,
        help="cluster：余弦相似度作业点（默认取配置；越大越保守）",
    )
    common.add_argument(
        "--cos-thresholds",
        default=None,
        help="evaluate：逗号分隔的阈值扫描列表（默认取配置 eval_cos_thresholds）",
    )
    common.add_argument("--labels", default=None, help="evaluate：人工标注 JSON 路径")
    common.add_argument(
        "--into",
        default=None,
        help=f"stills：截图输出目录（默认 {{output_root}}/{STILLS_DIRNAME}）",
    )
    common.add_argument(
        "--no-strict-unknown",
        action="store_true",
        help="evaluate：把每个「未知N」当作不同身份（默认折叠为同一个）",
    )
    common.add_argument("--force", action="store_true", help="忽略缓存重算")
    common.add_argument("--no-montage", action="store_true", help="cluster：不写簇拼图")
    common.add_argument(
        "--no-crop", action="store_true", help="stills：不裁信箱黑边（默认裁）"
    )

    parser = argparse.ArgumentParser(
        description="cs2_video 身份聚类（ArcFace 嵌入 + 平均链接层次聚类 + 拼图）",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("embed", "抽帧 → 检测 → 对齐 → 嵌入，落 npz 缓存"),
        ("cluster", "按余弦阈值聚类，写 character_clusters.json + 拼图"),
        ("evaluate", "用人工标注评估聚类质量"),
        ("stills", "为「无剧本家族 → 网页端 AI」导出每片段一张截图"),
    ):
        sub.add_parser(name, parents=[common], help=help_text)
    return parser


def _all_family_ids(raw_root: Path, prefix: str) -> list[str]:
    """扫描全部家族 id（按名字排序）。"""
    return sorted(
        {
            entry.name.rsplit("_", 1)[0]
            for entry in raw_root.glob(f"{prefix}_*")
            if entry.is_dir() and entry.name.rsplit("_", 1)[-1].isdigit()
        }
    )


def main() -> None:
    """CLI 入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_parser().parse_args()
    if not os.path.isfile(args.cfg):
        print(f"错误: 配置文件不存在: {args.cfg}", file=sys.stderr)
        sys.exit(1)

    cfg = OmegaConf.load(args.cfg).face_cluster
    raw_root = Path(args.raw_root or cfg.raw_root)
    out_root = Path(args.out_root or cfg.output_root)
    cos_threshold = (
        float(args.cos_threshold)
        if args.cos_threshold is not None
        else float(cfg.cos_threshold)
    )
    families = (
        [item.strip() for item in args.families.split(",") if item.strip()]
        if args.families
        else _all_family_ids(raw_root, str(cfg.get("family_prefix", "cs2_video")))
    )
    if args.limit is not None:
        families = families[: args.limit]
    logger.info("处理 %d 个家族（cos≥%.2f）", len(families), cos_threshold)

    if args.command == "embed":
        run_embed(
            families, cfg=cfg, raw_root=raw_root, out_root=out_root, force=args.force
        )
    elif args.command == "cluster":
        labels = load_labels(Path(args.labels)) if args.labels else None
        run_cluster(
            families,
            cfg=cfg,
            out_root=out_root,
            cos_threshold=cos_threshold,
            write_montages=not args.no_montage,
            labels=labels,
        )
    elif args.command == "evaluate":
        if not args.labels:
            print("错误: evaluate 需要 --labels", file=sys.stderr)
            sys.exit(1)
        raw_thresholds = str(
            args.cos_thresholds or cfg.get("eval_cos_thresholds", "0.3,0.4,0.5,0.6")
        )
        thresholds = [float(item) for item in raw_thresholds.split(",") if item.strip()]
        results = run_evaluate(
            families,
            out_root=out_root,
            cos_thresholds=thresholds,
            labels=load_labels(Path(args.labels)),
            collapse_unknown=not args.no_strict_unknown,
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
    elif args.command == "stills":
        into = Path(args.into) if args.into else out_root / STILLS_DIRNAME
        manifest = export_stills(
            families,
            raw_root=raw_root,
            out_root=out_root,
            into=into,
            force=args.force,
            crop=not args.no_crop,
        )
        total = sum(item["n_clips"] for item in manifest.values())
        from_face = sum(item["from_face_frame"] for item in manifest.values())
        print(
            f"[stills] {len(manifest)} 家族 / {total} 张截图（主脸帧 {from_face}、"
            f"兜底 {total - from_face}）→ {into}"
        )


if __name__ == "__main__":
    main()
