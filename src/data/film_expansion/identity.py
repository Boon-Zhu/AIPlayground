"""单人候选的 ArcFace 嵌入、平均链接聚类和独立人脸参照命名。"""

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
    """仅接收显式音画验证证据；正式管线身份命名使用独立人脸参照。"""
    selected: dict[tuple[str, int], dict[str, Any]] = {}
    for row in evidence:
        if (
            row.get("doubts")
            or not row.get("original_single_face")
            or not row.get("speaking_verified")
            or row.get("basis") != "verified_audio_visual"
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


def load_references(
    references: list[dict[str, Any]], detector: Any, session: Any, cfg: DictConfig
) -> tuple[np.ndarray, list[str], list[dict[str, Any]]]:
    """读取人工确认的独立人脸参照；可复用已确认旧素材的同模型嵌入。"""
    vectors, names, evidence = [], [], []
    for row in references:
        if (
            row.get("confirmed") is not True
            or not str(row.get("character_name", "")).strip()
        ):
            raise ValueError("人脸参照必须明确确认角色名")
        if row.get("embedding_path"):
            with np.load(Path(row["embedding_path"])) as data:
                vector = data["embedding"].copy()
        else:
            image = cv2.imread(str(row["image_path"]))
            if image is None:
                raise ValueError("无法读取人脸参照图片")
            hit = detect_largest_face(
                detector,
                image,
                max_num_faces=int(cfg.max_num_faces),
                letterbox_threshold=int(cfg.letterbox_threshold),
                fallback_tiles=int(cfg.fallback_tiles),
                upscale_below_height=int(cfg.upscale_below_height),
            )
            if hit is None or hit[1] != 1:
                raise ValueError("参照图片必须能定位单张人脸")
            landmarks, _, image, _ = hit
            height, width = image.shape[:2]
            face = align_face(image, landmarks_to_points(landmarks, width, height))
            if face is None:
                raise ValueError("参照人脸无法对齐")
            vector = arcface_embedding(session, face)
        if (
            vector.ndim != 1
            or not np.all(np.isfinite(vector))
            or np.linalg.norm(vector) == 0
        ):
            raise ValueError("参照嵌入无效")
        vectors.append(vector)
        names.append(row["character_name"])
        evidence.append(row)
    return np.asarray(vectors), names, evidence


def match_references(
    vectors: np.ndarray,
    labels: list[int],
    reference_vectors: np.ndarray,
    reference_names: list[str],
    cfg: DictConfig,
) -> tuple[dict[int, str], dict[str, Any]]:
    """逐候选对照独立参照，允许同一角色命中多个簇；冲突簇保留未知。"""
    if not len(vectors):
        return {}, {}
    diagnostics: dict[str, Any] = {}
    names = {}
    for label in sorted(set(labels)):
        members = []
        for i, member_label in enumerate(labels):
            if member_label != label:
                continue
            scores = {}
            for ref, name in zip(reference_vectors, reference_names, strict=True):
                score = float(
                    np.dot(vectors[i], ref)
                    / (np.linalg.norm(vectors[i]) * np.linalg.norm(ref))
                )
                scores[name] = max(scores.get(name, -1.0), score)
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
            matched = (
                ranked[0][0]
                if ranked
                and ranked[0][1] >= float(cfg.reference_threshold)
                and (
                    len(ranked) == 1
                    or ranked[0][1] - ranked[1][1] >= float(cfg.reference_margin)
                )
                else ""
            )
            members.append(
                {"vector_index": i, "scores": scores, "reference_name": matched}
            )
        matched_names = {m["reference_name"] for m in members if m["reference_name"]}
        if len(matched_names) == 1:
            names[label] = next(iter(matched_names))
        diagnostics[str(label)] = {
            "basis": "independent_face_references",
            "members": members,
            "conflict": len(matched_names) > 1,
        }
    return names, diagnostics
