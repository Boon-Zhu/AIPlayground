"""字幕检测框分离与相邻采样整句投票；不判定音频真值。"""

from __future__ import annotations

import math
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

import numpy as np
from omegaconf import DictConfig


def normalize(text: str) -> str:
    """仅为匹配去除空白和标点，不改写最终当前台词。"""
    return "".join(c for c in text if c.isalnum())


def han_count(text: str) -> int:
    """统计汉字，仅供证据分类，不删除数字、英文或单字。"""
    return sum("\u4e00" <= char <= "\u9fff" for char in text)


def geometry(box: dict[str, Any]) -> dict[str, float]:
    """读取四边形的中心、平均侧高与上边倾角。"""
    points = np.asarray(box["box"], dtype=float)
    return {
        "x": float(points[:, 0].mean()),
        "y": float(points[:, 1].mean()),
        "height": float(
            (
                np.linalg.norm(points[0] - points[3])
                + np.linalg.norm(points[1] - points[2])
            )
            / 2
        ),
        "angle": abs(
            math.degrees(
                math.atan2(points[1, 1] - points[0, 1], points[1, 0] - points[0, 0])
            )
        ),
    }


def learn_band(
    samples: list[dict[str, Any]], width: int, cfg: DictConfig
) -> dict[str, Any]:
    """从较长、高置信度、近水平的中文框估计固定字幕带。"""
    anchors = [
        geometry(box)
        for sample in samples
        for box in sample["boxes"]
        if han_count(box["text"]) >= int(cfg.anchor_min_han)
        and box["score"] >= float(cfg.anchor_min_score)
        and geometry(box)["angle"] <= float(cfg.max_angle_degrees)
    ]
    if not anchors:
        raise ValueError("没有足够的字幕位置锚点，不能自动清理")
    return {
        "anchor_boxes": len(anchors),
        "x": float(np.median([a["x"] for a in anchors])),
        "y": float(np.median([a["y"] for a in anchors])),
        "height": float(np.median([a["height"] for a in anchors])),
        "crop_width": width,
    }


def clean_frame(
    sample: dict[str, Any], band: dict[str, Any], cfg: DictConfig
) -> dict[str, Any]:
    """按框分离背景；框内文字整体保留，所有排除项仍可追溯。"""
    kept, excluded = [], []
    for box in sample["boxes"]:
        g = geometry(box)
        reasons = []
        if g["angle"] > float(cfg.max_angle_degrees):
            reasons.append("tilted_box")
        if abs(g["y"] - band["y"]) > band["height"] * float(
            cfg.center_y_height_tolerance
        ):
            reasons.append("outside_subtitle_band")
        if (
            not float(cfg.height_ratio[0])
            <= g["height"] / band["height"]
            <= float(cfg.height_ratio[1])
        ):
            reasons.append("different_text_height")
        if reasons:
            excluded.append({**box, "reasons": reasons})
        else:
            kept.append(box)
    kept.sort(key=lambda box: geometry(box)["x"])
    lines: list[list[dict[str, Any]]] = []
    for box in kept:
        points = np.asarray(box["box"])
        current = lines[-1] if lines else []
        close = current and (
            float(points[:, 0].min())
            - max(float(np.asarray(b["box"])[:, 0].max()) for b in current)
            <= band["height"] * float(cfg.line_gap_height_ratio)
            and abs(geometry(box)["y"] - geometry(current[-1])["y"])
            <= band["height"] * float(cfg.line_y_height_tolerance)
        )
        if not close:
            current = []
            lines.append(current)
        current.append(box)
    kept = []
    for line in lines:
        points = np.concatenate([np.asarray(b["box"]) for b in line])
        center = float((points[:, 0].min() + points[:, 0].max()) / 2)
        if abs(center - band["x"]) > band["crop_width"] * float(cfg.center_x_tolerance):
            excluded.extend({**box, "reasons": ["off_center_line"]} for box in line)
        else:
            kept.extend(line)
    return {
        "id": sample["id"],
        "time": sample["time"],
        "raw_text": sample["text"],
        "text": "".join(box["text"] for box in kept),
        "boxes": kept,
        "excluded_boxes": excluded,
    }


def similar(left: str, right: str, cfg: DictConfig) -> bool:
    """短句只允许完全匹配，避免将短否定句误并到肯定句。"""
    left, right = normalize(left), normalize(right)
    if left == right:
        return True
    if any(left.count(char) != right.count(char) for char in cfg.protected_chars):
        return False
    return min(len(left), len(right)) >= int(cfg.fuzzy_min_length) and SequenceMatcher(
        None, left, right
    ).ratio() >= float(cfg.similarity_threshold)


def consensus(frames: list[dict[str, Any]], cfg: DictConfig) -> list[dict[str, Any]]:
    """只在连续非空采样间投整句票；不拼造原采样里不存在的句子。"""
    groups: list[list[dict[str, Any]]] = []
    active: list[dict[str, Any]] = []
    for frame in frames:
        if not frame["text"]:
            active = []
            continue
        reference = (
            Counter(f["text"] for f in active).most_common(1)[0][0] if active else ""
        )
        if (
            not active
            or frame["time"] - active[-1]["time"] > float(cfg.max_sample_gap)
            or not similar(reference, frame["text"], cfg)
        ):
            active = []
            groups.append(active)
        active.append(frame)
    candidates = []
    for index, group in enumerate(groups, 1):
        votes = Counter(f["text"] for f in group)
        ranked = votes.most_common()
        winner, support = ranked[0]
        reasons = []
        if support < int(cfg.min_support):
            reasons.append("insufficient_repeated_text")
        if support / len(group) < float(cfg.min_winner_ratio) or (
            len(ranked) > 1 and ranked[1][1] == support
        ):
            reasons.append("text_variant_conflict")
        if any(
            count >= int(cfg.min_support) and normalize(text) != normalize(winner)
            for text, count in ranked[1:]
        ):
            reasons.append("multiple_repeated_variants")
        if han_count(winner) < int(cfg.min_han_supported):
            reasons.append("short_or_non_chinese_text")
        representative = next(f for f in group if f["text"] == winner)
        candidates.append(
            {
                "id": f"candidate_{index:05d}",
                "text": winner,
                "status": "pending" if reasons else "supported",
                "reasons": reasons,
                "first_seen": group[0]["time"],
                "last_seen": group[-1]["time"],
                "samples": len(group),
                "exact_support": support,
                "variants": dict(votes),
                "sample_id": representative["id"],
                "source_samples": [f["id"] for f in group],
                "raw_texts": list(dict.fromkeys(f["raw_text"] for f in group)),
            }
        )
    return candidates
