"""唯一长锚点与有界局部剧本匹配；歧义保持待定。"""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig

from src.data.script_parse import (
    ScriptLine,
    normalize_speaker,
    normalize_text,
    similarity,
    speaker_roster,
)


def match_lines(
    rows: list[dict[str, Any]], lines: list[ScriptLine], cfg: DictConfig
) -> list[dict[str, Any]]:
    """先找长且唯一锚点，再在邻接锚点限制范围内按顺序匹配。"""
    anchors: dict[int, int] = {}
    roster = speaker_roster(lines)
    for i, row in enumerate(rows):
        text = normalize_text(row["text"])
        if len(text) < int(cfg.anchor_min_chars):
            continue
        ranked = sorted(
            ((similarity(text, line.text), j) for j, line in enumerate(lines)),
            reverse=True,
        )
        if (
            ranked
            and ranked[0][0] >= float(cfg.anchor_threshold)
            and (
                len(ranked) == 1
                or ranked[0][0] - ranked[1][0] >= float(cfg.match_margin)
            )
        ):
            anchors[i] = ranked[0][1]
    # 调序锚点不强制单调，交由复核；不借它继承场次。
    ordered: dict[int, int] = {}
    last = -1
    for i, j in anchors.items():
        if j > last:
            ordered[i] = j
            last = j
    result = []
    cursor = 0
    for i, row in enumerate(rows):
        doubts = list(row.get("doubts", []))
        if i in anchors and i not in ordered:
            doubts.append("script_reordered")
        next_j = next((j for k, j in ordered.items() if k > i), len(lines) - 1)
        stop = min(len(lines), next_j + 1, cursor + int(cfg.match_window))
        candidates = [
            (similarity(row["text"], lines[j].text), j) for j in range(cursor, stop)
        ]
        ranked = sorted(candidates, reverse=True)
        if not ranked or ranked[0][0] < float(cfg.match_threshold):
            # 扩大搜索只找新的唯一锚点，不全局强配短句。
            if i in ordered:
                ranked = [(similarity(row["text"], lines[ordered[i]].text), ordered[i])]
            else:
                doubts.append("script_unmatched")
        if ranked and ranked[0][0] >= float(cfg.match_threshold):
            score, j = ranked[0]
            if len(ranked) > 1 and score - ranked[1][0] < float(cfg.match_margin):
                doubts.append("script_ambiguous")
            line = lines[j]
            if (
                len(normalize_text(row["text"])) < int(cfg.short_min_chars)
                and len(lines) > 1
            ):
                prior_anchor = [(k, pos) for k, pos in ordered.items() if k < i]
                after_anchor = [(k, pos) for k, pos in ordered.items() if k > i]
                if (
                    not prior_anchor
                    or not after_anchor
                    or after_anchor[0][1] - prior_anchor[-1][1]
                    > int(cfg.short_context_window)
                ):
                    doubts.append("short_requires_neighbors")
            output = {
                **row,
                "script_index": line.index,
                "scene_id": line.scene_id,
                "speaker": normalize_speaker(line.speaker, roster),
                "script_text": line.text,
                "score": score,
                "doubts": doubts,
            }
            if not doubts:
                cursor = j + 1
        else:
            output = {
                **row,
                "script_index": None,
                "scene_id": None,
                "speaker": "",
                "score": 0.0,
                "doubts": doubts,
            }
        result.append(output)
    return result
