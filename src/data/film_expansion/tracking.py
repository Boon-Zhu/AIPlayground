"""匿名全脸检测、相邻帧关联与有界固定裁剪拆分。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from omegaconf import DictConfig
from scipy.optimize import linear_sum_assignment


def iou(left: list[float], right: list[float]) -> float:
    """归一化矩形交并比。"""
    w = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    h = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = w * h
    area = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (
        right[3] - right[1]
    )
    return intersection / (area - intersection) if area > intersection else 0.0


def associate(
    previous: dict[str, list[float]], boxes: list[list[float]], cfg: DictConfig
) -> dict[int, str]:
    """一对一几何关联；有竞争近似解时不延续。"""
    if not previous or not boxes:
        return {}
    keys = list(previous)
    scores = np.array([[iou(previous[key], box) for box in boxes] for key in keys])
    rows, cols = linear_sum_assignment(-scores)
    result = {}
    for row, col in zip(rows, cols, strict=True):
        rivals = [float(s) for j, s in enumerate(scores[row]) if j != col] + [
            float(s) for i, s in enumerate(scores[:, col]) if i != row
        ]
        score = float(scores[row, col])
        if score >= float(cfg.association_iou) and score - max(
            rivals, default=0.0
        ) >= float(cfg.ambiguity_margin):
            result[int(col)] = keys[int(row)]
    return result


def detect_faces(
    frame: np.ndarray, detector: Any, cfg: DictConfig
) -> list[dict[str, Any]]:
    """整帧、黑边内容与重叠分块均检测，保留所有去重后的脸。"""
    import mediapipe as mp

    height, width = frame.shape[:2]
    views = [(0, 0, width, height, "full")]
    ys, xs = np.where(frame.max(axis=2) > int(cfg.letterbox_threshold))
    if len(xs):
        x, y, right, bottom = (
            int(xs.min()),
            int(ys.min()),
            int(xs.max()) + 1,
            int(ys.max()) + 1,
        )
        if (right - x) * (bottom - y) >= width * height * float(
            cfg.letterbox_min_area
        ) and (
            right - x < width * float(cfg.letterbox_full_ratio)
            or bottom - y < height * float(cfg.letterbox_full_ratio)
        ):
            views.append((x, y, right, bottom, "letterbox"))
        else:
            x, y, right, bottom = 0, 0, width, height
    else:
        x, y, right, bottom = 0, 0, width, height
    tile_width = max(1, round((right - x) * float(cfg.tile_width_fraction)))
    for offset in np.linspace(x, right - tile_width, int(cfg.tile_count)):
        views.append((int(offset), y, int(offset) + tile_width, bottom, "tile"))
    detections: list[dict[str, Any]] = []
    for x1, y1, x2, y2, variant in views:
        image = frame[y1:y2, x1:x2]
        if image.shape[0] < int(cfg.upscale_below_height):
            image = cv2.resize(
                image, None, fx=float(cfg.upscale_factor), fy=float(cfg.upscale_factor)
            )
        result = detector.detect(
            mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
            )
        )
        for landmarks in result.face_landmarks:
            box = [
                max(0.0, (min(p.x for p in landmarks) * (x2 - x1) + x1) / width),
                max(0.0, (min(p.y for p in landmarks) * (y2 - y1) + y1) / height),
                min(1.0, (max(p.x for p in landmarks) * (x2 - x1) + x1) / width),
                min(1.0, (max(p.y for p in landmarks) * (y2 - y1) + y1) / height),
            ]
            if (
                box[2] > box[0]
                and box[3] > box[1]
                and not any(
                    iou(box, hit["bbox"]) >= float(cfg.dedup_iou) for hit in detections
                )
            ):
                detections.append({"bbox": box, "variant": variant})
    return detections


class Tracker:
    """只延续相邻有效帧，不根据身份或光流跨失效恢复。"""

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.previous: dict[str, list[float]] = {}
        self.scene: np.ndarray | None = None
        self.tracks: dict[str, dict[str, Any]] = {}
        self.counter = 0

    def step(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
        *,
        time: float,
        end: float,
    ) -> dict[str, Any]:
        """返回带全脸框的帧记录，登记中止原因。"""
        scene = (
            cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), tuple(self.cfg.scene_size)
            ).astype(np.float32)
            / 255
        )
        cut = False
        if self.scene is not None:
            delta = np.abs(scene - self.scene)
            threshold = float(self.cfg.scene_difference)
            cut = float(delta.mean()) > threshold
            changed_fraction = self.cfg.get("scene_changed_fraction")
            if (
                not cut
                and changed_fraction is not None
                and np.mean(delta > threshold) >= float(changed_fraction)
            ):
                # 暗场反打可保持相近的平均亮度和脸框位置，但明暗布局已互换。
                covariance = np.mean(
                    (scene - scene.mean()) * (self.scene - self.scene.mean())
                )
                cut = bool(covariance < 0)
        boxes = [r["bbox"] for r in detections]
        blocked = {
            i
            for i, box in enumerate(boxes)
            if any(
                i != j and iou(box, other) > float(self.cfg.overlap_iou)
                for j, other in enumerate(boxes)
            )
        }
        valid_indices = [i for i in range(len(boxes)) if i not in blocked]
        matches = associate(
            {} if cut else self.previous, [boxes[i] for i in valid_indices], self.cfg
        )
        current = {}
        row: dict[str, Any] = {
            "time": time,
            "end": end,
            "faces": detections,
            "blocked": sorted(blocked),
            "cut": cut,
            "tracks": {},
        }
        for position, detection_index in enumerate(valid_indices):
            key = matches.get(position)
            if key is None:
                self.counter += 1
                key = f"local_{self.counter}"
                self.tracks[key] = {"frames": [], "termination": "range_end"}
            current[key] = boxes[detection_index]
            entry = {
                "time": time,
                "end": end,
                "bbox": boxes[detection_index],
                "detection_index": detection_index,
                "frame": row,
            }
            self.tracks[key]["frames"].append(entry)
            row["tracks"][key] = detection_index
        for key in self.previous.keys() - current.keys():
            self.tracks[key]["termination"] = (
                "shot_cut" if cut else "missing_overlap_or_ambiguous"
            )
        self.previous, self.scene = current, scene
        return row


def fixed_crop(frames: list[dict[str, Any]], padding: float) -> list[float]:
    """轨迹框包络与固定边距，保持原始坐标。"""
    boxes = np.array([r["bbox"] for r in frames])
    low, high = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
    margin = (high - low) * padding
    return [
        max(0.0, float(low[0] - margin[0])),
        max(0.0, float(low[1] - margin[1])),
        min(1.0, float(high[0] + margin[0])),
        min(1.0, float(high[1] + margin[1])),
    ]


def crop_for_interval(
    candidate: dict[str, Any], start: float, end: float, cfg: DictConfig
) -> list[float]:
    """安全音频切点确定或修改后重算固定框，并再次排除其他脸。"""
    frames = [r for r in candidate["frames"] if r["end"] > start and r["time"] < end]
    if not frames or start < candidate["start"] or end > candidate["end"]:
        raise ValueError("最终切片超出连续视觉轨迹")
    box, conflicts = _crop_geometry(frames, cfg)
    if conflicts:
        raise ValueError("最终裁剪范围混入其他脸")
    return box


def _crop_geometry(
    frames: list[dict[str, Any]], cfg: DictConfig
) -> tuple[list[float], list[int]]:
    """轨迹定位和最终切片共用同一套固定框与逐帧排他检查。"""

    def geometry(padding: float) -> tuple[list[float], list[int]]:
        box = fixed_crop(frames, padding)
        conflicts = [
            i
            for i, row in enumerate(frames)
            if any(
                j != row["detection_index"] and iou(box, other["bbox"]) > 0
                for j, other in enumerate(row["frame"]["faces"])
            )
        ]
        return box, conflicts

    padding = float(cfg.crop_padding)
    box, conflicts = geometry(padding)
    for fallback in cfg.get("crop_padding_fallbacks", []):
        if not conflicts:
            break
        if 0 <= float(fallback) < padding:
            box, conflicts = geometry(float(fallback))
    return box, conflicts


def split_crops(
    frames: list[dict[str, Any]], cfg: DictConfig, depth: int = 0
) -> list[dict[str, Any]]:
    """集中按冲突范围有界拆分；不编码试错、不重复微切。"""
    if not frames:
        return []
    box, conflicts = _crop_geometry(frames, cfg)
    record = {
        "start": frames[0]["time"],
        "end": frames[-1]["end"],
        "crop_box": box,
        "frames": frames,
        "status": "usable",
    }
    if not conflicts:
        return [record]
    if depth >= int(cfg.max_split_depth) or len(frames) < 2 * int(cfg.min_track_frames):
        return [{**record, "status": "crop_collision"}]
    middle = conflicts[len(conflicts) // 2]
    if middle == 0:
        middle = len(frames) // 2
    return split_crops(frames[:middle], cfg, depth + 1) + split_crops(
        frames[middle:], cfg, depth + 1
    )


def selection_candidates(
    candidates: list[dict[str, Any]], cfg: DictConfig
) -> list[dict[str, Any]]:
    """同一匿名连续轨迹的几何拆分可重组，身份冲突或真实缺帧不跨越。"""
    tolerance = cfg.get("visual_join_tolerance")
    if tolerance is None:
        # 早期配置尚未启用连续轨迹重组，几何拆分的候选分别进入切片。
        return sorted(candidates, key=lambda row: row["start"])
    tracks: dict[str, list[dict[str, Any]]] = {}
    result = []
    for row in candidates:
        if not row.get("track_id"):
            result.append(row)
        else:
            tracks.setdefault(row["track_id"], []).append(row)
    for rows in tracks.values():
        rows.sort(key=lambda row: row["start"])
        runs: list[list[dict[str, Any]]] = []
        for row in rows:
            if not runs or abs(row["start"] - runs[-1][-1]["end"]) > float(tolerance):
                runs.append([])
            runs[-1].append(row)
        for run in runs:
            named = [
                r
                for r in run
                if r.get("character_name")
                or (cfg.allow_unreviewed_drafts and r.get("reference_name"))
            ]
            names = {r.get("character_name") or r.get("reference_name") for r in named}
            if len(run) == 1 or len(names) != 1:
                result.extend(run)
                continue
            frames = sorted(
                [f for r in run for f in r["frames"]], key=lambda f: f["time"]
            )
            name = next(iter(names))
            result.append(
                {
                    **run[0],
                    "start": frames[0]["time"],
                    "end": frames[-1]["end"],
                    "frames": frames,
                    "status": "usable",
                    "source_candidate_ids": [r["id"] for r in run],
                    "character_name": name,
                    "reference_name": name,
                    "naming_status": "pending"
                    if any(r.get("naming_status") == "pending" for r in named)
                    else named[0]["naming_status"],
                }
            )
    return sorted(result, key=lambda row: row["start"])
