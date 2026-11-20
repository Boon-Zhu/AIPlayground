"""保留所有人脸，复用 face_cluster 的 ArcFace，输出可人工复核的身份证据。"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from src.data.face_cluster import (
    align_face,
    arcface_embedding,
    create_embedding_session,
    create_landmarker,
    face_area,
    landmarks_to_points,
    sample_frame_indices,
)


@hydra.main(
    config_path="../configs/pipeline",
    config_name="face_identity_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """运行抽帧求证，所有检测结果保存于实验目录。"""
    import mediapipe as mp

    output = Path(str(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    vectors: list[np.ndarray] = []
    tiles: list[np.ndarray] = []
    face_cfg = OmegaConf.load("configs/pipeline/default.yaml").face_cluster
    session = create_embedding_session(face_cfg)
    with create_landmarker(face_cfg) as detector:
        for name in cfg.clip_names:
            capture = cv2.VideoCapture(str(Path(str(cfg.source_dir)) / f"{name}.mp4"))
            try:
                total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = capture.get(cv2.CAP_PROP_FPS)
                for index in sample_frame_indices(total, int(cfg.frames_per_clip)):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, original = capture.read()
                    if not ok:
                        raise RuntimeError(f"读取失败: {name}/{index}")
                    frame = cv2.resize(
                        original,
                        None,
                        fx=float(cfg.upscale_factor),
                        fy=float(cfg.upscale_factor),
                    )
                    windows = [(0, frame.shape[1])]
                    tile_width = int(frame.shape[1] * float(cfg.tile_width_fraction))
                    windows.extend(
                        (int(x), int(x) + tile_width)
                        for x in np.linspace(
                            0, frame.shape[1] - tile_width, int(cfg.tile_count)
                        )
                    )
                    faces = []
                    for left, right in windows:
                        result = detector.detect(
                            mp.Image(
                                image_format=mp.ImageFormat.SRGB,
                                data=np.ascontiguousarray(
                                    cv2.cvtColor(
                                        frame[:, left:right], cv2.COLOR_BGR2RGB
                                    )
                                ),
                            )
                        )
                        for face in result.face_landmarks:
                            for point in face:
                                point.x = (
                                    point.x * (right - left) + left
                                ) / frame.shape[1]
                            box = [
                                min(p.x for p in face),
                                min(p.y for p in face),
                                max(p.x for p in face),
                                max(p.y for p in face),
                            ]
                            duplicate = False
                            for previous in faces:
                                other = [
                                    min(p.x for p in previous),
                                    min(p.y for p in previous),
                                    max(p.x for p in previous),
                                    max(p.y for p in previous),
                                ]
                                intersection = max(
                                    0, min(box[2], other[2]) - max(box[0], other[0])
                                ) * max(
                                    0, min(box[3], other[3]) - max(box[1], other[1])
                                )
                                union = (
                                    (box[2] - box[0]) * (box[3] - box[1])
                                    + (other[2] - other[0]) * (other[3] - other[1])
                                    - intersection
                                )
                                if intersection / union > float(cfg.dedup_iou):
                                    duplicate = True
                                    break
                            if not duplicate:
                                faces.append(face)
                    areas = [face_area(face) for face in faces]
                    annotated = original.copy()
                    for face_index, face in enumerate(faces):
                        height, width = frame.shape[:2]
                        aligned = align_face(
                            frame, landmarks_to_points(face, width, height)
                        )
                        if aligned is None:
                            continue
                        face_id = f"{name}_{index}_{face_index}"
                        bbox = [
                            min(p.x for p in face),
                            min(p.y for p in face),
                            max(p.x for p in face),
                            max(p.y for p in face),
                        ]
                        records.append(
                            dict(
                                id=face_id,
                                clip=str(name),
                                frame=index,
                                time=index / fps,
                                face_index=face_index,
                                n_faces=len(faces),
                                largest=face_index == int(np.argmax(areas)),
                                bbox=bbox,
                            )
                        )
                        vectors.append(arcface_embedding(session, aligned))
                        tile = cv2.resize(
                            aligned, (int(cfg.tile_size), int(cfg.tile_size))
                        )
                        cv2.putText(
                            tile,
                            face_id,
                            (2, 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.35,
                            (0, 255, 0),
                            1,
                        )
                        tiles.append(tile)
                        h, w = original.shape[:2]
                        x1, y1, x2, y2 = [
                            int(v * scale)
                            for v, scale in zip(bbox, [w, h, w, h], strict=True)
                        ]
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 1)
                        cv2.putText(
                            annotated,
                            str(face_index),
                            (x1, y1),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            1,
                        )
                    cv2.imwrite(str(output / f"frame_{name}_{index}.jpg"), annotated)
                print(f"完成 {name}", flush=True)
            finally:
                capture.release()
    (output / "detections.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2)
    )
    np.savez(output / "embeddings.npz", embeddings=np.stack(vectors))
    columns = int(cfg.montage_columns)
    size = int(cfg.tile_size)
    montage = np.zeros(
        ((len(tiles) + columns - 1) // columns * size, columns * size, 3),
        dtype=np.uint8,
    )
    for index, tile in enumerate(tiles):
        row, col = divmod(index, columns)
        montage[row * size : (row + 1) * size, col * size : (col + 1) * size] = tile
    cv2.imwrite(str(output / "faces.jpg"), montage)
    ids = [record["id"] for record in records]
    references = np.stack(
        [vectors[ids.index(str(face_id))] for face_id in cfg.reference_ids]
    )
    evaluation = []
    labels = iter(cfg.evaluation_labels)
    for record, vector in zip(records, vectors, strict=True):
        if record["clip"] != str(cfg.evaluation_clip):
            continue
        scores = vector @ references.T
        order = np.argsort(scores)[::-1]
        accepted = float(scores[order[0]]) >= float(cfg.match_threshold) and float(
            scores[order[0]] - scores[order[1]]
        ) >= float(cfg.match_margin)
        evaluation.append(
            {
                **record,
                "truth": str(next(labels)),
                "predicted": str(cfg.reference_labels[int(order[0])])
                if accepted
                else "unknown",
                "scores": dict(zip(cfg.reference_labels, scores.tolist(), strict=True)),
            }
        )
    (output / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2)
    )
    print(f"共 {len(records)} 张人脸；产物：{output}")


if __name__ == "__main__":
    main()
