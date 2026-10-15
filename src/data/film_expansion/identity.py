"""单人候选的 ArcFace 嵌入、平均链接聚类和独立发言投票。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from omegaconf import DictConfig
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from src.data.face_cluster import (
    align_face,
    arcface_embedding,
    detect_largest_face,
    landmarks_to_points,
    sample_frame_indices,
)
from src.data.script_context import name_clusters


def embed_candidate(
    source: Path,
    candidate: dict[str, Any],
    detector: Any,
    session: Any,
    cfg: DictConfig,
) -> tuple[np.ndarray, np.ndarray] | None:
    """仅在单人裁剪内取代表脸，不在多人原片选最大脸。"""
    capture = cv2.VideoCapture(str(source))
    best: tuple[float, np.ndarray] | None = None
    try:
        frames = candidate["frames"]
        for i in sample_frame_indices(len(frames), int(cfg.frames_per_clip)):
            capture.set(cv2.CAP_PROP_POS_MSEC, frames[i]["time"] * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            x1, y1, x2, y2 = [
                round(v * s)
                for v, s in zip(
                    candidate["crop_box"], (width, height, width, height), strict=True
                )
            ]
            image = np.ascontiguousarray(frame[y1:y2, x1:x2])
            if not image.size:
                continue
            hit = detect_largest_face(
                detector,
                image,
                max_num_faces=int(cfg.max_num_faces),
                letterbox_threshold=int(cfg.letterbox_threshold),
                fallback_tiles=int(cfg.fallback_tiles),
                upscale_below_height=int(cfg.upscale_below_height),
            )
            if hit is None:
                continue
            landmarks, count, image, _ = hit
            if count != 1:
                continue
            h, w = image.shape[:2]
            face = align_face(image, landmarks_to_points(landmarks, w, h))
            area = (
                (max(p.x for p in landmarks) - min(p.x for p in landmarks))
                * (max(p.y for p in landmarks) - min(p.y for p in landmarks))
                * w
                * h
            )
            if face is not None and (best is None or area > best[0]):
                best = area, face
    finally:
        capture.release()
    if best is None:
        return None
    return arcface_embedding(session, best[1]), best[1]


def cluster_embeddings(
    embeddings: np.ndarray, *, threshold: float, max_matrix_bytes: int
) -> list[int]:
    """与既有平均链接余弦距离语义一致，避免 Python 三次方扫描。"""
    n = len(embeddings)
    if n < 2:
        return [0] * n
    if n * (n - 1) // 2 * 8 > max_matrix_bytes:
        raise MemoryError("聚类距离矩阵超过配置预算；请调整资源预算或减少候选后恢复")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("无效零嵌入")
    distances = np.clip(pdist(embeddings / norms, metric="cosine"), 0.0, 2.0)
    labels = fcluster(
        linkage(distances, method="average"),
        t=np.nextafter(1 - threshold, -np.inf),
        criterion="distance",
    )
    mapping: dict[int, int] = {}
    return [mapping.setdefault(int(label), len(mapping)) for label in labels]


def vote_names(
    evidence: list[dict[str, Any]], cfg: DictConfig, roster: list[str]
) -> tuple[dict[int, str], dict[str, Any]]:
    """同一次发言在同簇只投一票，疑问/多脸/循环证据均不投。"""
    selected: dict[tuple[str, int], dict[str, Any]] = {}
    for row in evidence:
        if (
            row.get("doubts")
            or not row.get("original_single_face")
            or not row.get("speaking_verified")
        ):
            continue
        key = (row["utterance_id"], row["cluster"])
        if key not in selected or selected[key]["score"] < row["score"]:
            selected[key] = row
    rows = list(selected.values())
    return name_clusters(
        {str(i): row["cluster"] for i, row in enumerate(rows)},
        {str(i): row["speaker"] for i, row in enumerate(rows)},
        {str(i): row["score"] for i, row in enumerate(rows)},
        threshold=float(cfg.naming_threshold),
        consistency=float(cfg.naming_consistency),
        roster=roster,
    )
