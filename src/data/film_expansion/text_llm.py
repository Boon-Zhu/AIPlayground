"""OCR 疑点与连续台词的有界语义核对，保留规则结果和引用证据。"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from src.data.script_parse import (
    ScriptLine,
    normalize_speaker,
    normalize_text,
    similarity,
    speaker_roster,
)

from .annotation import AnnotationConfigurationError, AnnotationInputTooLarge, Annotator
from .records import write_json


def validate_matches(
    payload: dict[str, Any],
    observed: list[dict[str, Any]],
    supplied: list[dict[str, Any]],
    raw_lines: list[dict[str, Any]] | None = None,
    known_speakers: list[str] | None = None,
) -> list[str]:
    """验证引用和覆盖，不把格式通过当作语义正确。"""
    allowed = {r["id"] for r in observed}
    index = {r["index"]: r for r in supplied}
    raw_index = {r["id"]: r for r in raw_lines or []}
    returned = payload.get("matches", [])
    if not isinstance(returned, list) or any(
        not isinstance(r, dict)
        or not isinstance(r.get("id"), str)
        or not isinstance(r.get("script_indices"), list)
        or any(type(i) is not int for i in r["script_indices"])
        or not isinstance(r.get("raw_line_ids"), list)
        or any(not isinstance(i, str) for i in r["raw_line_ids"])
        or not isinstance(r.get("evidence_quote"), str)
        or not isinstance(r.get("speaker"), str)
        for r in returned
    ):
        return ["匹配返回结构无效"]
    errors = []
    ids = [r.get("id") for r in returned]
    if set(ids) != allowed or len(ids) != len(allowed):
        errors.append("观察条目缺失、重复或出现输入外编号")
    for row in returned:
        refs = row.get("script_indices", [])
        raw_refs = row.get("raw_line_ids", [])
        if any(i not in raw_index for i in raw_refs):
            errors.append(f"{row.get('id')}: 引用了输入外原文行")
            continue
        if raw_refs:
            if any(raw_index[i]["scene_id"] != row.get("scene_id") for i in raw_refs):
                errors.append(f"{row.get('id')}: 原文场次不一致")
            quote = row.get("evidence_quote", "")
            if not quote or quote not in "\n".join(
                raw_index[i]["text"] for i in raw_refs
            ):
                errors.append(f"{row.get('id')}: 原文引用不是逐字证据")
        if any(i not in index for i in refs):
            errors.append(f"{row.get('id')}: 引用了输入外剧本行")
            continue
        if any(
            key in row for key in ["start", "end", "current_line", "corrected_text"]
        ):
            errors.append(f"{row.get('id')}: 不得生成音频切点或改写观察文本")
        if row.get("kind") == "dialogue":
            if not refs and raw_refs:
                quote = row.get("evidence_quote", "")
                material = "\n".join(raw_index[i]["text"] for i in raw_refs)
                if (
                    not quote
                    or quote not in material
                    or not row.get("speaker")
                    or row["speaker"] not in quote
                    or row["speaker"] not in (known_speakers or [])
                ):
                    errors.append(f"{row.get('id')}: 原文引用缺少可核验的角色及原句")
                if any(
                    raw_index[i]["scene_id"] != row.get("scene_id") for i in raw_refs
                ):
                    errors.append(f"{row.get('id')}: 原文场次不一致")
            elif not refs or any(
                index[i]["scene_id"] != row.get("scene_id") for i in refs
            ):
                errors.append(f"{row.get('id')}: 场次引用不一致")
            if refs and {row.get("speaker")} != {index[i]["speaker"] for i in refs}:
                errors.append(f"{row.get('id')}: 引用剧本包含不同说话人")
        elif row.get("kind") == "non_dialogue":
            quote = row.get("evidence_quote", "")
            if (
                not raw_refs
                or not quote
                or quote not in "\n".join(raw_index[i]["text"] for i in raw_refs)
            ):
                errors.append(f"{row.get('id')}: 说明文字缺少原文引用")
        elif row.get("kind") == "multi_speaker":
            if len({index[i]["speaker"] for i in refs}) < 2:
                errors.append(f"{row.get('id')}: 多说话人缺少两个剧本角色的引用")
        elif row.get("kind") != "uncertain":
            errors.append(f"{row.get('id')}: 无效 kind")
    return errors


def batches(
    rows: list[dict[str, Any]], cfg: DictConfig
) -> Iterator[list[dict[str, Any]]]:
    """按处理区间、时间间隔和条数分批，不把远隔的台词混为连续对话。"""
    current: list[dict[str, Any]] = []
    for row in rows:
        if current and (
            len(current) >= int(cfg.batch_size)
            or row.get("range_index") != current[-1].get("range_index")
            or row["start"] - current[-1]["end"] > float(cfg.max_gap)
        ):
            yield current
            current = []
        current.append(row)
    if current:
        yield current


def cleanup_ocr(
    rows: list[dict[str, Any]],
    annotator: Annotator,
    cfg: DictConfig,
    root: Path,
    scenes: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """只处理规则疑点，结构或文字依据不成立时保持待定。"""
    result = copy.deepcopy(rows)
    reports = []
    for batch in batches(result, cfg):
        targets = [
            r
            for r in batch
            if r.get("status") != "excluded"
            and set(r.get("reasons", [])) & set(r.get("doubts", []))
        ]
        if not targets:
            continue
        evidence = {
            "targets": [
                {k: r[k] for k in ("id", "text", "variants", "raw_texts", "reasons")}
                for r in targets
            ],
            "neighbors": [{"id": r["id"], "text": r["text"]} for r in batch],
        }
        if scenes is not None:
            scene_ids = {
                str(r["scene_id"]) for r in batch if r.get("scene_id") is not None
            }
            evidence["script_scenes"] = [
                {"scene_id": key, "raw_text": scenes[key]}
                for key in sorted(scene_ids)
                if key in scenes
            ]
            evidence["match_suggestions"] = [
                {"id": r["id"], "match": r.get("semantic_match")} for r in batch
            ]
        report: dict[str, Any] = {"evidence": evidence}
        try:
            payload = annotator.generate("ocr_cleanup", evidence)
            report["result"] = payload
            decisions = payload.get("decisions", [])
            if not isinstance(decisions, list) or any(
                not isinstance(d, dict) for d in decisions
            ):
                raise ValueError("OCR 返回结构无效")
            ids = [d.get("id") for d in decisions]
            if sorted(ids) != sorted(r["id"] for r in targets):
                raise ValueError("OCR 目标缺失、重复或出现输入外编号")
            by_id = {r["id"]: r for r in targets}
            # 整批校验完成前不改变任何条目。
            for d in decisions:
                row = by_id[d["id"]]
                if d.get("action") not in ("keep", "drop", "uncertain"):
                    raise ValueError("无效 OCR action")
                if any(k in d for k in ("start", "end", "speaker", "scene_id")):
                    raise ValueError("OCR 清理不得生成时间或身份")
                if d["action"] == "keep":
                    text, quote = d.get("text"), d.get("evidence_text")
                    versions = [*row["variants"], *row["raw_texts"]]
                    if (
                        not isinstance(text, str)
                        or not text.strip()
                        or quote not in versions
                        or text not in quote
                    ):
                        raise ValueError("OCR 文字缺少逐字识别依据")
                    if any(
                        text.count(c) != quote.count(c) for c in cfg.protected_chars
                    ):
                        raise ValueError("OCR 清理改变否定词，保持待定")
            for d in decisions:
                row = by_id[d["id"]]
                row["ocr_llm"] = d
                row["rule_text"] = row["text"]
                row["rule_doubts"] = list(row["doubts"])
                if (
                    d["action"] == "keep"
                    and "subtitle_band_unknown" not in row["doubts"]
                ):
                    row.update(
                        text=d["text"],
                        doubts=[
                            reason
                            for reason in row["doubts"]
                            if reason not in row.get("reasons", [])
                        ],
                        status="supported",
                    )
                elif d["action"] == "drop":
                    row.update(status="excluded", doubts=["llm_background_text"])
        except AnnotationConfigurationError:
            raise
        except Exception as exc:
            report["error"] = str(exc)
        reports.append(report)
    write_json(root / "transcripts/ocr/llm_review.json", reports)
    return result


def semantic_match(
    rows: list[dict[str, Any]],
    lines: list[ScriptLine],
    scenes: dict[str, str],
    annotator: Annotator,
    cfg: DictConfig,
    root: Path,
) -> list[dict[str, Any]]:
    """联合检索并匹配连续台词，逐条保留通过引用核验的结果。"""
    roster = speaker_roster(lines)
    result = copy.deepcopy(rows)
    reports = []
    active = [r for r in result if r.get("status") != "excluded"]
    # 每次拆分仍携带相邻观察，不跨原处理区间或时间间隔。
    queue: deque[
        tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]
    ] = deque((batch, None, None) for batch in batches(active, cfg))
    while queue:
        batch, before, after = queue.popleft()
        scores = []
        for scene_id, text in scenes.items():
            material = [line.text for line in lines if line.scene_id == int(scene_id)]
            score = sum(
                max(
                    [similarity(row["text"], line) for line in material]
                    + [
                        1.0
                        if normalize_text(row["text"])
                        and normalize_text(row["text"]) in normalize_text(text)
                        else 0.0
                    ]
                )
                for row in batch
            )
            scores.append((score, int(scene_id)))
        selected = [
            scene for _, scene in sorted(scores, reverse=True)[: int(cfg.scene_count)]
        ]
        anchors = sorted(
            {
                int(scene_id)
                for scene_id, text in scenes.items()
                if any(
                    len(normalize_text(row["text"]))
                    >= int(cfg.get("anchor_min_chars", 4))
                    and normalize_text(row["text"]) in normalize_text(text)
                    for row in batch
                )
            }
        )
        ordered_scenes = sorted(int(key) for key in scenes)
        radius = int(cfg.get("scene_neighbor_radius", 1))
        for scene in anchors:
            position = ordered_scenes.index(scene)
            for neighbor in ordered_scenes[
                max(0, position - radius) : position + radius + 1
            ]:
                if neighbor not in selected:
                    selected.append(neighbor)
        supplied = [
            {
                "index": line.index,
                "scene_id": line.scene_id,
                "speaker": normalize_speaker(line.speaker, roster),
                "text": line.text,
            }
            for line in lines
            if line.scene_id in selected
        ]
        raw = [
            {"id": f"scene_{scene}_line_{i + 1:03d}", "scene_id": scene, "text": text}
            for scene in selected
            for i, text in enumerate(scenes[str(scene)].splitlines())
        ]
        evidence = {
            "observed": [{"id": r["id"], "text": r["text"]} for r in batch],
            "script_lines": supplied,
            "raw_script_lines": raw,
            "known_speakers": roster,
            "scene_anchors": anchors,
            "repeated_locations": {
                row["id"]: [
                    line.index
                    for line in lines
                    if normalize_text(line.text) == normalize_text(row["text"])
                ]
                for row in batch
                if len(normalize_text(row["text"]))
                < int(cfg.get("anchor_min_chars", 4))
            },
        }
        if before is not None or after is not None:
            evidence["neighboring_observations_for_context_only"] = [
                {"id": neighbor["id"], "text": neighbor["text"]}
                for neighbor in (before, after)
                if neighbor is not None
            ]
        report: dict[str, Any] = {"candidate_scenes": selected, "evidence": evidence}
        try:
            payload = annotator.generate("script_match", evidence)
            report["result"] = payload
            decisions: dict[str, list[dict[str, Any]]] = {
                row["id"]: [] for row in batch
            }
            returned = payload.get("matches")
            if not isinstance(returned, list):
                raise ValueError("匹配返回结构无效")
            for d in returned:
                if (
                    not isinstance(d, dict)
                    or not isinstance(d.get("id"), str)
                    or d["id"] not in decisions
                ):
                    raise ValueError("匹配返回包含无法归属的条目")
                decisions[d["id"]].append(d)
            index = {r["index"]: r for r in supplied}
            report["validation_errors"] = []
            for row in batch:
                items = decisions[row["id"]]
                errors = validate_matches(
                    {"matches": items}, [row], supplied, raw, roster
                )
                if errors:
                    report.setdefault("row_errors", {})[row["id"]] = errors
                    report["validation_errors"].extend(errors)
                    row["doubts"] = list(
                        dict.fromkeys([*row["doubts"], "semantic_review_failed"])
                    )
                    continue
                d = items[0]
                row["rule_match"] = {
                    k: row.get(k)
                    for k in ("speaker", "scene_id", "script_index", "score", "doubts")
                }
                row["semantic_match"] = d
                if d["kind"] == "dialogue":
                    row.update(
                        speaker=d["speaker"],
                        scene_id=d["scene_id"],
                        script_indices=d["script_indices"],
                        script_index=d["script_indices"][0]
                        if d["script_indices"]
                        else None,
                        script_text="\n".join(
                            index[i]["text"] for i in d["script_indices"]
                        )
                        or d["evidence_quote"],
                        # 引用通过不是相似度 1.0；命名证据仍沿用实际文本相似度。
                        score=max(
                            [
                                similarity(row["text"], index[i]["text"])
                                for i in d["script_indices"]
                            ]
                            + [similarity(row["text"], d["evidence_quote"])]
                        ),
                        doubts=[
                            reason
                            for reason in row["doubts"]
                            if reason
                            not in (
                                "script_unmatched",
                                "script_ambiguous",
                                "script_reordered",
                                "short_requires_neighbors",
                                "semantic_uncertain",
                                "semantic_multi_speaker",
                                "semantic_review_failed",
                            )
                        ],
                    )
                elif d["kind"] == "non_dialogue":
                    row.update(status="excluded", doubts=["non_dialogue"])
                else:
                    row["doubts"] = list(
                        dict.fromkeys([*row["doubts"], "semantic_" + d["kind"]])
                    )
        except AnnotationConfigurationError:
            raise
        except Exception as exc:
            if isinstance(exc, AnnotationInputTooLarge) and len(batch) > 1:
                middle = len(batch) // 2
                queue.appendleft((batch[middle:], batch[middle - 1], after))
                queue.appendleft((batch[:middle], before, batch[middle]))
                continue
            report["error"] = str(exc)
            for row in batch:
                row["doubts"] = list(
                    dict.fromkeys([*row["doubts"], "semantic_review_failed"])
                )
        reports.append(report)
    write_json(root / "script/semantic_review.json", reports)
    return result
