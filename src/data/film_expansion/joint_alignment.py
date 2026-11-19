"""相邻字幕联合音频定位，按原文本字符范围分配时间对齐信号。"""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig

from .cutting import normalized


def alignment_groups(
    rows: list[dict[str, Any]], cfg: DictConfig
) -> list[list[dict[str, Any]]]:
    """同场次、同处理区间的相邻字幕共用音频窗口，保持观察顺序。"""
    groups: list[list[dict[str, Any]]] = []
    active: list[dict[str, Any]] = []
    for row in rows:
        if row["status"] != "ready":
            active = []
            continue
        if active and (
            row.get("scene_id") != active[-1].get("scene_id")
            or row.get("range_index") != active[-1].get("range_index")
            or row["start"] - max(r["end"] for r in active)
            > float(cfg.joint_alignment_gap)
            or max(row["end"], max(r["end"] for r in active)) - active[0]["start"]
            > float(cfg.asr_limit)
        ):
            active = []
        if not active:
            groups.append(active)
        active.append(row)
    return groups


def distribute_alignment(
    rows: list[dict[str, Any]], result: list[dict[str, Any]], start: float, end: float
) -> None:
    """必须逐字对应且全组单调；不猜跨字幕对齐单元内部的边界。"""
    expected = "".join(normalized(row["text"]) for row in rows)
    if "".join(normalized(str(w["text"])) for w in result) != expected:
        raise ValueError("联合对齐文字与观察台词不一致")
    counts = [len(normalized(r["text"])) for r in rows]
    allocated: list[list[dict[str, Any]]] = [[] for _ in rows]
    row_index = offset = 0
    previous = start
    for word in result:
        text = normalized(str(word["text"]))
        if not text:
            continue
        while row_index < len(rows) and offset == counts[row_index]:
            row_index += 1
            offset = 0
        if row_index >= len(rows) or offset + len(text) > counts[row_index]:
            raise ValueError("对齐单元跨字幕边界，需人工复核")
        a, b = start + float(word["start"]), start + float(word["end"])
        if not start <= a <= b <= end or a < previous:
            raise ValueError("联合对齐范围越界或发音顺序重叠")
        allocated[row_index].append({**word, "start": a, "end": b})
        offset += len(text)
        previous = b
    if any(not items for items in allocated):
        raise ValueError("联合对齐缺少有效台词")
    for row, items in zip(rows, allocated, strict=True):
        row["alignment"] = items
