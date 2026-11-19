"""多人同框逐帧身份匹配、相邻帧关联及有限光流延续实验。"""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from src.data.face_cluster import (
    align_face,
    arcface_embedding,
    create_embedding_session,
    create_landmarker,
    landmarks_to_points,
)


def overlap(a: list[float], b: list[float]) -> float:
    """归一化人脸框交并比。"""
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def detect_faces(
    frame: np.ndarray,
    detector: Any,
    session: Any,
    references: np.ndarray,
    cfg: DictConfig,
) -> list[dict[str, Any]]:
    """整帧及重叠窗口检测，坐标映回原图后识别全部人脸。"""
    import mediapipe as mp

    image = cv2.resize(
        frame, None, fx=float(cfg.upscale_factor), fy=float(cfg.upscale_factor)
    )
    height, width = image.shape[:2]
    tile_width = int(width * float(cfg.tile_width_fraction))
    windows = [(0, width)] + [
        (int(x), int(x) + tile_width)
        for x in np.linspace(0, width - tile_width, int(cfg.tile_count))
    ]
    found: list[dict[str, Any]] = []
    for left, right in windows:
        result = detector.detect(
            mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(
                    cv2.cvtColor(image[:, left:right], cv2.COLOR_BGR2RGB)
                ),
            )
        )
        for face in result.face_landmarks:
            for point in face:
                point.x = (point.x * (right - left) + left) / width
            bbox = [
                min(p.x for p in face),
                min(p.y for p in face),
                max(p.x for p in face),
                max(p.y for p in face),
            ]
            if any(
                overlap(bbox, previous["bbox"]) > float(cfg.dedup_iou)
                for previous in found
            ):
                continue
            aligned = align_face(image, landmarks_to_points(face, width, height))
            if aligned is not None:
                scores = arcface_embedding(session, aligned) @ references.T
                found.append({"bbox": bbox, "scores": scores.tolist()})
    return found


def flow_box(
    previous: np.ndarray, current: np.ndarray, bbox: list[float], cfg: DictConfig
) -> list[float] | None:
    """前后向光流检查后仅平移人脸框；失败则拒绝延续。"""
    mask = np.zeros(previous.shape, dtype=np.uint8)
    height, width = previous.shape
    x1, y1, x2, y2 = [
        int(v * s) for v, s in zip(bbox, [width, height, width, height], strict=True)
    ]
    mask[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)] = 255
    points = cv2.goodFeaturesToTrack(
        previous,
        maxCorners=int(cfg.flow_max_corners),
        qualityLevel=float(cfg.flow_quality),
        minDistance=float(cfg.flow_min_distance),
        mask=mask,
    )
    if points is None:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        previous,
        current,
        points,
        points.copy(),
        winSize=(int(cfg.flow_window), int(cfg.flow_window)),
        maxLevel=int(cfg.flow_levels),
    )
    if moved is None:
        return None
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(
        current,
        previous,
        moved,
        moved.copy(),
        winSize=(int(cfg.flow_window), int(cfg.flow_window)),
        maxLevel=int(cfg.flow_levels),
    )
    if back is None:
        return None
    valid = (
        (status.ravel() == 1)
        & (back_status.ravel() == 1)
        & (np.linalg.norm(back - points, axis=2).ravel() < float(cfg.flow_fb_error))
    )
    if int(valid.sum()) < int(cfg.flow_min_points):
        return None
    dx, dy = np.median((moved - points)[valid, 0], axis=0) / np.array([width, height])
    box = [
        bbox[0] + float(dx),
        bbox[1] + float(dy),
        bbox[2] + float(dx),
        bbox[3] + float(dy),
    ]
    return box if all(0 <= x <= 1 for x in box) else None


def identity(
    face: dict[str, Any], cfg: DictConfig, threshold: float, margin: float
) -> bool:
    """要求目标身份分数及其领先其他参考的幅度同时满足条件。"""
    scores = face["scores"]
    target = int(cfg.target_index)
    return (
        scores[target] >= threshold
        and scores[target] - max(s for i, s in enumerate(scores) if i != target)
        >= margin
    )


def source_path(name: str, cfg: DictConfig) -> Path:
    """对照视频存放在实验目录，真实片段保持只读。"""
    directory = (
        cfg.output_dir
        if name in {"control_cut", "control_occlusion"}
        else cfg.source_dir
    )
    return Path(str(directory)) / f"{name}.mp4"


def make_control(name: str, cfg: DictConfig) -> None:
    """构造有已知边界的硬切和完全遮脸对照；不作为训练素材。"""
    segments = (
        cfg.control_segments
        if name == "control_cut"
        else [[str(cfg.occlusion_source), 0, None]]
    )
    writer = None
    try:
        for clip, start, stop in segments:
            capture = cv2.VideoCapture(str(Path(str(cfg.source_dir)) / f"{clip}.mp4"))
            if writer is None:
                writer = cv2.VideoWriter(
                    str(source_path(name, cfg)),
                    getattr(cv2, "VideoWriter_fourcc")(*"mp4v"),
                    capture.get(cv2.CAP_PROP_FPS),
                    (
                        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    ),
                )
                if not writer.isOpened():
                    raise RuntimeError("对照视频写入失败")
            end = (
                int(stop)
                if stop is not None
                else int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            )
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(start))
            for index in range(int(start), end):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("对照源读取失败")
                if name == "control_occlusion" and int(
                    cfg.occlusion_frames[0]
                ) <= index < int(cfg.occlusion_frames[1]):
                    h, w = frame.shape[:2]
                    x1, y1, x2, y2 = [
                        int(v * s)
                        for v, s in zip(cfg.occlusion_box, [w, h, w, h], strict=True)
                    ]
                    frame[y1:y2, x1:x2] = 0
                writer.write(frame)
            capture.release()
    finally:
        if writer is not None:
            writer.release()


def render(name: str, rows: list[dict[str, Any]], cfg: DictConfig) -> None:
    """标记身份确认、弱关联与未确认光流框，生成带原音轨视频和抽帧拼图。"""
    root = Path(str(cfg.output_dir))
    source = source_path(name, cfg)
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(cfg.review_width)
    height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        * width
        / capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )
    temporary = root / f"{name}_silent.mp4"
    writer = cv2.VideoWriter(
        str(temporary),
        getattr(cv2, "VideoWriter_fourcc")(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("复核视频写入失败")
    tiles = []
    for row in rows:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("复核视频读取失败")
        frame = cv2.resize(frame, (width, height))
        for key, color in [
            ("baseline_bbox", (255, 100, 0)),
            ("bbox", (0, 255, 0) if row["state"] == "identity" else (0, 200, 255)),
        ]:
            box = row[key]
            if box is not None:
                x1, y1, x2, y2 = [
                    int(v * s)
                    for v, s in zip(box, [width, height, width, height], strict=True)
                ]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{name} f={row['frame']} {row['state']} cut={row['cut']}",
            (5, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        writer.write(frame)
        if row["frame"] % int(cfg.review_stride) == 0:
            tiles.append(frame.copy())
    capture.release()
    writer.release()
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(temporary),
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(root / f"{name}_review.mp4"),
        ],
        check=True,
    )
    columns = int(cfg.review_columns)
    canvas = np.zeros(
        (((len(tiles) + columns - 1) // columns) * height, columns * width, 3), np.uint8
    )
    for i, tile in enumerate(tiles):
        r, c = divmod(i, columns)
        canvas[r * height : (r + 1) * height, c * width : (c + 1) * width] = tile
    cv2.imwrite(str(root / f"{name}_montage.jpg"), canvas)


@hydra.main(
    config_path="../configs/pipeline",
    config_name="face_tracking_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """逐帧求证，独立运行各片段，在镜头变化处重置关联。"""
    root = Path(str(cfg.output_dir))
    root.mkdir(parents=True, exist_ok=True)
    if cfg.render_only:
        for name in cfg.clip_names:
            render(str(name), json.loads((root / f"{name}.json").read_text()), cfg)
        return
    reference_root = Path(str(cfg.reference_dir))
    ids = [
        r["id"] for r in json.loads((reference_root / "detections.json").read_text())
    ]
    vectors = np.load(reference_root / "embeddings.npz")["embeddings"]
    references = vectors[[ids.index(str(x)) for x in cfg.reference_ids]]
    face_cfg = OmegaConf.load("configs/pipeline/default.yaml").face_cluster
    session = create_embedding_session(face_cfg)
    summary = {}
    with create_landmarker(face_cfg) as detector:
        for name in cfg.clip_names:
            started = time.perf_counter()
            if str(name) in {"control_cut", "control_occlusion"}:
                make_control(str(name), cfg)
            capture = cv2.VideoCapture(str(source_path(str(name), cfg)))
            rows = []
            bbox = None
            age = 0
            previous = None
            previous_scene = None
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                scene = cv2.resize(gray, tuple(cfg.scene_size)).astype(np.float32) / 255
                difference = (
                    float(np.mean(np.abs(scene - previous_scene)))
                    if previous_scene is not None
                    else 0.0
                )
                cut = difference > float(cfg.scene_difference)
                flow_gray = cv2.resize(
                    gray,
                    (
                        int(cfg.flow_width),
                        int(gray.shape[0] * int(cfg.flow_width) / gray.shape[1]),
                    ),
                )
                if cut:
                    bbox = None
                    age = 0
                faces = detect_faces(frame, detector, session, references, cfg)
                confirmed = [
                    f
                    for f in faces
                    if identity(
                        f, cfg, float(cfg.match_threshold), float(cfg.match_margin)
                    )
                ]
                chosen = (
                    max(confirmed, key=lambda f: f["scores"][int(cfg.target_index)])
                    if confirmed
                    else None
                )
                baseline = chosen["bbox"] if chosen else None
                state = "lost"
                if chosen:
                    bbox = chosen["bbox"]
                    age = 0
                    state = "identity"
                elif (
                    bbox is not None
                    and not cut
                    and age < int(cfg.max_unverified_frames)
                ):
                    projected = (
                        flow_box(previous, flow_gray, bbox, cfg)
                        if previous is not None
                        else None
                    )
                    predicted_box = projected if projected is not None else bbox
                    candidates = [
                        f
                        for f in faces
                        if overlap(predicted_box, f["bbox"])
                        >= float(cfg.association_iou)
                        and identity(
                            f,
                            cfg,
                            float(cfg.association_threshold),
                            float(cfg.association_margin),
                        )
                    ]
                    if candidates:
                        bbox = max(
                            candidates, key=lambda f: overlap(predicted_box, f["bbox"])
                        )["bbox"]
                        state = "association"
                        age += 1
                    elif projected is not None:
                        bbox = projected
                        state = "flow_unverified"
                        age += 1
                    else:
                        bbox = None
                else:
                    bbox = None
                rows.append(
                    dict(
                        frame=frame_index,
                        cut=cut,
                        scene_difference=difference,
                        state=state,
                        age=age,
                        bbox=bbox,
                        baseline_bbox=baseline,
                        faces=faces,
                    )
                )
                previous = flow_gray
                previous_scene = scene
                frame_index += 1
                if frame_index % 25 == 0:
                    print(f"{name}: {frame_index}帧", flush=True)
            capture.release()
            (root / f"{name}.json").write_text(json.dumps(rows, indent=2))
            summary[str(name)] = dict(
                frames=len(rows),
                baseline_frames=sum(r["baseline_bbox"] is not None for r in rows),
                states=dict(Counter(r["state"] for r in rows)),
                cuts=[r["frame"] for r in rows if r["cut"]],
                seconds=time.perf_counter() - started,
            )
            print(summary[str(name)], flush=True)
            render(str(name), rows, cfg)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    OmegaConf.save(cfg, root / "config.yaml")


if __name__ == "__main__":
    main()
