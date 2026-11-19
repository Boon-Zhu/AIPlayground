"""先几何逐脸关联与单人裁剪，后复用 ArcFace 聚类的独立实验。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
from scipy.optimize import linear_sum_assignment

from scripts.probe_face_tracking import overlap
from src.data.face_cluster import (
    average_linkage_clusters,
    create_embedding_session,
    create_landmarker,
    embed_clip,
)


def source_path(name: str, cfg: DictConfig) -> Path:
    """返回真实素材或已生成的人工对照。"""
    root = cfg.control_dir if name.startswith("control_") else cfg.source_dir
    return Path(str(root)) / f"{name}.mp4"


def detect_boxes(
    frame: np.ndarray, detector: Any, cfg: DictConfig
) -> list[list[float]]:
    """仅检测与关键点定位，不加载或调用身份模型。"""
    import mediapipe as mp

    image = cv2.resize(
        frame, None, fx=float(cfg.upscale_factor), fy=float(cfg.upscale_factor)
    )
    width = image.shape[1]
    tile_width = int(width * float(cfg.tile_width_fraction))
    windows = [(0, width)] + [
        (int(x), int(x) + tile_width)
        for x in np.linspace(0, width - tile_width, int(cfg.tile_count))
    ]
    boxes = []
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
            box = [
                (min(p.x for p in face) * (right - left) + left) / width,
                min(p.y for p in face),
                (max(p.x for p in face) * (right - left) + left) / width,
                max(p.y for p in face),
            ]
            if not any(overlap(box, b) > float(cfg.dedup_iou) for b in boxes):
                boxes.append(box)
    return boxes


def associate(
    previous: dict[int, list[float]], boxes: list[list[float]], cfg: DictConfig
) -> dict[int, int]:
    """只关联相邻帧；低重叠或近似并列候选均结束旧轨迹。"""
    if not previous or not boxes:
        return {}
    ids = list(previous)
    scores = np.array([[overlap(previous[i], b) for b in boxes] for i in ids])
    rows, cols = linear_sum_assignment(-scores)
    matches = {}
    for row, col in zip(rows, cols, strict=True):
        value = scores[row, col]
        rivals = [float(s) for j, s in enumerate(scores[row]) if j != col] + [
            float(s) for i, s in enumerate(scores[:, col]) if i != row
        ]
        if value >= float(cfg.association_iou) and value - max(
            rivals, default=0.0
        ) >= float(cfg.ambiguity_margin):
            matches[int(col)] = ids[int(row)]
    return matches


def locate(
    name: str, detector: Any, cfg: DictConfig
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """逐帧建立匿名轨迹，丢失、重叠或硬切时停止，不跨失效恢复。"""
    capture = cv2.VideoCapture(str(source_path(name, cfg)))
    rows = []
    tracks: dict[int, list[dict[str, Any]]] = {}
    active = {}
    next_id = 0
    previous_scene = None
    index = 0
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
        if cut:
            active = {}
        boxes = detect_boxes(frame, detector, cfg)
        blocked = {
            i
            for i, a in enumerate(boxes)
            if any(
                i != j and overlap(a, b) > float(cfg.overlap_iou)
                for j, b in enumerate(boxes)
            )
        }
        valid = [b for i, b in enumerate(boxes) if i not in blocked]
        matches = associate(active, valid, cfg)
        current = {}
        for i, box in enumerate(valid):
            if i in matches:
                track_id = matches[i]
            else:
                track_id = next_id
                next_id += 1
                tracks[track_id] = []
            current[track_id] = box
            tracks[track_id].append(dict(frame=index, bbox=box))
        rows.append(
            dict(
                frame=index,
                boxes=boxes,
                blocked=list(sorted(blocked)),
                cut=cut,
                tracks={str(i): b for i, b in current.items()},
            )
        )
        active = current
        previous_scene = scene
        index += 1
        if index % 25 == 0:
            print(f"定位 {name}: {index}帧", flush=True)
    capture.release()
    return rows, tracks


def crop_tracks(
    name: str,
    rows: list[dict[str, Any]],
    tracks: dict[int, list[dict[str, Any]]],
    cfg: DictConfig,
) -> list[dict[str, Any]]:
    """固定裁剪框覆盖整条轨迹；包含其他检测脸的候选暂缓。"""
    root = Path(str(cfg.output_dir))
    capture = cv2.VideoCapture(str(source_path(name, cfg)))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    candidates = []
    for track_id, track in tracks.items():
        if len(track) < int(cfg.min_track_frames):
            continue
        boxes = np.array([r["bbox"] for r in track])
        low = boxes[:, :2].min(axis=0)
        high = boxes[:, 2:].max(axis=0)
        padding = (high - low) * float(cfg.crop_padding)
        box = [
            max(0.0, float(low[0] - padding[0])),
            max(0.0, float(low[1] - padding[1])),
            min(1.0, float(high[0] + padding[0])),
            min(1.0, float(high[1] + padding[1])),
        ]
        collision = False
        for entry in track:
            for other in rows[entry["frame"]]["boxes"]:
                if overlap(other, entry["bbox"]) > float(cfg.dedup_iou):
                    continue
                if overlap(box, other) > 0:
                    collision = True
        candidate: dict[str, Any] = dict(
            id=f"{name}_t{track_id}",
            clip=name,
            track_id=track_id,
            start_frame=track[0]["frame"],
            end_frame=track[-1]["frame"],
            frames=len(track),
            crop_box=box,
            status="crop_collision" if collision else "cropped",
        )
        candidates.append(candidate)
        if collision:
            continue
        directory = root / "candidates" / candidate["id"]
        directory.mkdir(parents=True, exist_ok=True)
        x1, y1, x2, y2 = [
            int(v * s) for v, s in zip(box, [width, height, width, height], strict=True)
        ]
        writer = cv2.VideoWriter(
            str(directory / "video.mp4"),
            getattr(cv2, "VideoWriter_fourcc")(*"mp4v"),
            fps,
            (int(cfg.crop_size), int(cfg.crop_size)),
        )
        if not writer.isOpened():
            raise RuntimeError("候选视频写入失败")
        capture.set(cv2.CAP_PROP_POS_FRAMES, track[0]["frame"])
        for _ in track:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("裁剪源读取失败")
            # 保持比例，黑边填充，不将矩形脸拉伸为正方形。
            crop = frame[y1:y2, x1:x2]
            scale = int(cfg.crop_size) / max(crop.shape[:2])
            resized = cv2.resize(
                crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale))
            )
            canvas = np.zeros((int(cfg.crop_size), int(cfg.crop_size), 3), np.uint8)
            h, w = resized.shape[:2]
            top = (canvas.shape[0] - h) // 2
            left = (canvas.shape[1] - w) // 2
            canvas[top : top + h, left : left + w] = resized
            writer.write(canvas)
        writer.release()
    capture.release()
    return candidates


def audit_candidates(cfg: DictConfig) -> None:
    """逐帧检查裁剪后的检测人脸数，并输出每段三个时间点的复核拼图。"""
    import mediapipe as mp

    root = Path(str(cfg.output_dir))
    candidates = json.loads((root / "candidates.json").read_text())
    face_cfg = OmegaConf.load("configs/pipeline/default.yaml").face_cluster
    audit = []
    tiles = []
    with create_landmarker(face_cfg) as detector:
        for candidate in candidates:
            path = root / "candidates" / candidate["id"] / "video.mp4"
            if not path.exists():
                continue
            capture = cv2.VideoCapture(str(path))
            counts = []
            index = 0
            samples = {0, candidate["frames"] // 2, candidate["frames"] - 1}
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                result = detector.detect(
                    mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(
                            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        ),
                    )
                )
                counts.append(len(result.face_landmarks))
                if index in samples:
                    tile = frame.copy()
                    cv2.putText(
                        tile,
                        f"{candidate['id']}/{index}",
                        (2, 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 0),
                        1,
                    )
                    tiles.append(tile)
                index += 1
            capture.release()
            audit.append(
                dict(
                    id=candidate["id"],
                    frames=len(counts),
                    zero=sum(n == 0 for n in counts),
                    one=sum(n == 1 for n in counts),
                    multiple=sum(n > 1 for n in counts),
                )
            )
    (root / "crop_audit.json").write_text(json.dumps(audit, indent=2))
    size = int(cfg.crop_size)
    columns = int(cfg.review_columns)
    canvas = np.zeros(
        (((len(tiles) + columns - 1) // columns) * size, columns * size, 3), np.uint8
    )
    for i, tile in enumerate(tiles):
        r, c = divmod(i, columns)
        canvas[r * size : (r + 1) * size, c * size : (c + 1) * size] = tile
    if tiles:
        cv2.imwrite(str(root / "crop_samples.jpg"), canvas)
    print(
        "逐帧裁剪核验",
        {
            key: sum(row[key] for row in audit)
            for key in ["frames", "zero", "one", "multiple"]
        },
        flush=True,
    )


def compare_clusters(cfg: DictConfig) -> None:
    """对既有裁剪提取一次嵌入，用同一矩阵比较聚类阈值。"""
    root = Path(str(cfg.output_dir))
    candidates = json.loads((root / "candidates.json").read_text())
    face_cfg = OmegaConf.load("configs/pipeline/default.yaml").face_cluster
    session = create_embedding_session(face_cfg)
    ids = []
    faces = []
    with create_landmarker(face_cfg) as detector:
        for candidate in candidates:
            if candidate["status"] != "embedded":
                continue
            face = embed_clip(
                root / "candidates" / candidate["id"],
                landmarker=detector,
                session=session,
                frames_per_clip=int(cfg.identity_samples),
                cfg=face_cfg,
            )
            if face is None:
                raise RuntimeError(f"既有候选无法提取身份：{candidate['id']}")
            ids.append(candidate["id"])
            faces.append(face)
    vectors = np.stack([f.embedding for f in faces])
    np.savez(
        root / "cluster_comparison_embeddings.npz",
        ids=np.array(ids),
        embeddings=vectors,
    )
    comparisons = {}
    for threshold in cfg.cluster_thresholds:
        labels = average_linkage_clusters(vectors, cos_threshold=float(threshold))
        groups = {
            str(label): [
                face_id
                for face_id, lab in zip(ids, labels, strict=True)
                if lab == label
            ]
            for label in sorted(set(labels))
        }
        comparisons[str(threshold)] = dict(clusters=len(groups), groups=groups)
        size = int(cfg.crop_size)
        columns = int(cfg.review_columns)
        montage = np.zeros(
            (((len(faces) + columns - 1) // columns) * size, columns * size, 3),
            np.uint8,
        )
        for i, (face_id, face, label) in enumerate(
            zip(ids, faces, labels, strict=True)
        ):
            tile = cv2.resize(face.face, (size, size))
            cv2.putText(
                tile,
                f"{face_id} c={label}",
                (2, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
            )
            r, c = divmod(i, columns)
            montage[r * size : (r + 1) * size, c * size : (c + 1) * size] = tile
        cv2.imwrite(str(root / f"identities_cos_{threshold}.jpg"), montage)
        print(f"cos={threshold}: {len(groups)}簇", flush=True)
    (root / "cluster_comparison.json").write_text(json.dumps(comparisons, indent=2))


@hydra.main(
    config_path="../configs/pipeline",
    config_name="face_tracks_first_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """先完成全部匿名轨迹与裁剪，再加载 ArcFace 聚类。"""
    root = Path(str(cfg.output_dir))
    root.mkdir(parents=True, exist_ok=True)
    if cfg.recluster_only:
        compare_clusters(cfg)
        return
    if cfg.audit_only:
        audit_candidates(cfg)
        return
    face_cfg = OmegaConf.load("configs/pipeline/default.yaml").face_cluster
    candidates = []
    summary = {}
    with create_landmarker(face_cfg) as detector:
        for name in cfg.clip_names:
            rows, tracks = locate(str(name), detector, cfg)
            (root / f"{name}_tracks.json").write_text(json.dumps(rows, indent=2))
            clips = crop_tracks(str(name), rows, tracks, cfg)
            candidates.extend(clips)
            summary[str(name)] = dict(
                frames=len(rows),
                tracks=len(tracks),
                candidates=len(clips),
                cropped=sum(c["status"] == "cropped" for c in clips),
                cuts=[r["frame"] for r in rows if r["cut"]],
            )
            print(summary[str(name)], flush=True)
    # 定位阶段不创建身份会话，身份仅处理已生成的单人候选。
    session = create_embedding_session(face_cfg)
    embedded = []
    faces = []
    with create_landmarker(face_cfg) as detector:
        for candidate in candidates:
            if candidate["status"] != "cropped":
                continue
            result = embed_clip(
                root / "candidates" / candidate["id"],
                landmarker=detector,
                session=session,
                frames_per_clip=int(cfg.identity_samples),
                cfg=face_cfg,
            )
            if result is None:
                candidate["status"] = "identity_no_face"
            elif result.n_faces != 1:
                candidate["status"] = "identity_multiple_faces"
            else:
                candidate["status"] = "embedded"
                embedded.append(candidate)
                faces.append(result)
    labels = average_linkage_clusters(
        np.stack([f.embedding for f in faces]) if faces else np.empty((0, 512)),
        cos_threshold=float(cfg.cluster_threshold),
    )
    montage = np.zeros(
        (
            ((len(faces) + int(cfg.review_columns) - 1) // int(cfg.review_columns))
            * int(cfg.crop_size),
            int(cfg.review_columns) * int(cfg.crop_size),
            3,
        ),
        np.uint8,
    )
    for i, (candidate, face, label) in enumerate(
        zip(embedded, faces, labels, strict=True)
    ):
        candidate["cluster"] = label
        tile = cv2.resize(face.face, (int(cfg.crop_size), int(cfg.crop_size)))
        cv2.putText(
            tile,
            f"{candidate['id']} c={label}",
            (2, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
        )
        r, c = divmod(i, int(cfg.review_columns))
        montage[
            r * int(cfg.crop_size) : (r + 1) * int(cfg.crop_size),
            c * int(cfg.crop_size) : (c + 1) * int(cfg.crop_size),
        ] = tile
    if faces:
        cv2.imwrite(str(root / "identities.jpg"), montage)
    (root / "candidates.json").write_text(json.dumps(candidates, indent=2))
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    OmegaConf.save(cfg, root / "config.yaml")
    print(
        f"结束：{len(candidates)}候选，{len(faces)}身份嵌入，{len(set(labels))}簇",
        flush=True,
    )
    audit_candidates(cfg)


if __name__ == "__main__":
    main()
