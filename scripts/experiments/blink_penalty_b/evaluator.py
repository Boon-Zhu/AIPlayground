"""方案 B：固定 GT 可靠原时间 Huber 质量与独立结构核查。"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from scripts.experiments.blink_penalty_b.geometry import (
    Event,
    audit_count,
    detect_events,
)
from src.blendshape import BLENDSHAPE_NAMES, N_BLENDSHAPE
from src.data.missing_evidence import EvidenceStatus


def _validate_settings(settings: Mapping[str, Any]) -> None:
    positive = (
        "huber_delta",
        "event_weight",
        "background_weight",
        "miss_severity",
    )
    nonnegative = (
        "plateau_atol",
        "pair_tolerance_frames",
        "count_shift_radius",
        "duration_absolute_frames",
        "duration_relative",
    )
    for key in (*positive, *nonnegative):
        value = settings[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or (value <= 0 if key in positive else value < 0)
        ):
            raise ValueError(f"invalid setting: {key}")
    for key in ("background_block_frames", "max_joint_states"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"invalid positive integer: {key}")
    for key in ("source_start_known", "source_end_known"):
        if not isinstance(settings[key], bool):
            raise ValueError(f"invalid boolean: {key}")
    threshold = settings["close_threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0 < threshold < 1
    ):
        raise ValueError("close_threshold must lie strictly between zero and one")
    base = settings["count_base"]
    if (
        isinstance(base, bool)
        or not isinstance(base, (int, float))
        or not math.isfinite(base)
        or base <= 1
    ):
        raise ValueError("count_base must exceed one")
    # Extra 1 < miss 1 < extra 2 at otherwise equal quality.
    if not float(settings["miss_severity"]) < base**2 - base:
        raise ValueError("miss_severity violates conditional count severity order")


def _eyes(curve: np.ndarray) -> np.ndarray:
    array = np.asarray(curve, dtype=np.float64)
    if array.ndim != 2 or not len(array) or array.shape[1] not in (2, N_BLENDSHAPE):
        raise ValueError("curve must have shape (T,2) or (T,52), T > 0")
    if array.shape[1] == N_BLENDSHAPE:
        indices = [
            BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")
        ]
        array = array[:, indices]
    return array.copy()


def _huber(residual: np.ndarray, delta: float) -> np.ndarray:
    absolute = np.abs(residual)
    return np.where(
        absolute <= delta,
        0.5 * absolute**2,
        delta * (absolute - 0.5 * delta),
    )


def _quality(
    gt: np.ndarray,
    pred: np.ndarray,
    reliable: np.ndarray,
    events: tuple[Event, ...],
    settings: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    residual = pred - gt
    delta = float(settings["huber_delta"])
    errors = _huber(residual, delta)
    changes = residual[1:] - residual[:-1]

    def change_record(
        mask: np.ndarray, eye: int | None = None, *, boundary: bool = False
    ) -> dict[str, Any]:
        pairs = (mask[1:] ^ mask[:-1]) if boundary else (mask[1:] & mask[:-1])
        pairs &= reliable[1:] & reliable[:-1]
        selected = changes[pairs] if eye is None else changes[pairs, eye]
        return {
            "adjacent_change_pairs": int(pairs.sum()) * (2 if eye is None else 1),
            "adjacent_change_mse": float(np.mean(selected**2))
            if selected.size
            else None,
            "adjacent_change_huber": float(_huber(selected, delta).mean())
            if selected.size
            else None,
        }

    weights = np.zeros_like(errors)
    occupied = np.zeros(len(gt), dtype=bool)
    rows: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        mask = np.zeros(len(gt), dtype=bool)
        mask[event.start : event.end] = reliable[event.start : event.end]
        occupied |= mask
        count = 2 * int(mask.sum())
        value = float(errors[mask].mean()) if count else None
        if count:
            weights[mask] += float(settings["event_weight"]) / count
        rows.append(
            {
                "event_id": f"gt:{index}",
                "start_frame": event.start,
                "end_frame": event.end,
                "valid_points": count,
                "value": value,
                **change_record(mask),
                "per_eye": [float(errors[mask, eye].mean()) for eye in range(2)]
                if count
                else [None, None],
                "per_eye_changes": [change_record(mask, eye) for eye in range(2)],
                "boundary_changes": change_record(mask, boundary=True),
                "per_eye_boundary_changes": [
                    change_record(mask, eye, boundary=True) for eye in range(2)
                ],
            }
        )
    background = reliable & ~occupied
    block_length = int(settings["background_block_frames"])
    blocks: list[dict[str, Any]] = []
    for start in range(0, len(gt), block_length):
        end = min(start + block_length, len(gt))
        mask = background[start:end]
        count = 2 * int(mask.sum())
        if not count:
            continue
        value = float(errors[start:end][mask].sum()) / (2 * block_length)
        local_weights = weights[start:end]
        local_weights[mask] += float(settings["background_weight"]) / (2 * block_length)
        source_mask = np.zeros(len(gt), dtype=bool)
        source_mask[start:end] = mask
        blocks.append(
            {
                "start_frame": start,
                "end_frame": end,
                "valid_points": count,
                "fixed_denominator": 2 * block_length,
                "value": value,
                **change_record(source_mask),
                "per_eye_changes": [
                    change_record(source_mask, eye) for eye in range(2)
                ],
            }
        )
    available = bool(reliable.any())
    event_total = sum(row["value"] for row in rows if row["value"] is not None)
    background_total = sum(block["value"] for block in blocks)
    total = float((errors * weights).sum()) if available else None
    pair_mask = reliable[1:] & reliable[:-1]
    quality = {
        "status": "evaluated" if available else "insufficient_evidence",
        "total": total,
        "event_total": float(event_total) if available else None,
        "event_mean": float(event_total / len(rows)) if rows else None,
        "background_total": float(background_total) if available else None,
        "events": rows,
        "background_blocks": blocks,
        "total_point_weight": float(weights.sum()),
        "lipschitz_constant_linf": float(delta * weights.sum()),
        "huber_delta": delta,
        "quality_gate_calibrated": False,
    }
    diagnostics = {
        "adjacent_change_mse": float(np.mean(changes[pair_mask] ** 2))
        if pair_mask.any()
        else None,
        "adjacent_change_huber": float(_huber(changes[pair_mask], delta).mean())
        if pair_mask.any()
        else None,
        "per_eye": [
            {
                "eye": eye,
                "amplitude_huber": float(errors[reliable, eye].mean())
                if available
                else None,
                "amplitude_mse": float((residual[reliable, eye] ** 2).mean())
                if available
                else None,
                **change_record(reliable, eye),
            }
            for eye in range(2)
        ],
    }
    return quality, diagnostics


def _match(
    truth: tuple[Event, ...], predicted: tuple[Event, ...], frame_count: int
) -> tuple[
    list[tuple[int, int]], list[int], list[int], list[int], list[tuple[float, float]]
]:
    windows: list[tuple[float, float]] = []
    matches: list[tuple[int, int]] = []
    misses: list[int] = []
    ties: list[int] = []
    used: set[int] = set()
    for index, event in enumerate(truth):
        start = (
            (truth[index - 1].representative + event.representative) / 2
            if index
            else 0.0
        )
        end = (
            (event.representative + truth[index + 1].representative) / 2
            if index + 1 < len(truth)
            else float(frame_count)
        )
        windows.append((start, end))
        candidates = sorted(
            (abs(other.representative - event.representative), other_index)
            for other_index, other in enumerate(predicted)
            if other_index not in used and start <= other.representative < end
        )
        if candidates:
            if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
                ties.append(index)
            target = candidates[0][1]
            used.add(target)
            matches.append((index, target))
        else:
            misses.append(index)
    extras = [index for index in range(len(predicted)) if index not in used]
    return matches, misses, extras, ties, windows


def _structure(
    gt: np.ndarray,
    pred: np.ndarray,
    reliable: np.ndarray,
    truth: tuple[Event, ...],
    predicted: tuple[Event, ...],
    gt_pairing_ambiguous: bool,
    pred_pairing_ambiguous: bool,
    fps: int,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    full_evidence = (
        bool(reliable.all())
        and bool(settings["source_start_known"])
        and bool(settings["source_end_known"])
    )
    count_domain_known = full_evidence and all(event.complete for event in truth)
    count = audit_count(
        pred,
        reliable,
        len(truth),
        len(predicted),
        settings,
        evidence_complete=count_domain_known,
        original_pairing_ambiguous=gt_pairing_ambiguous or pred_pairing_ambiguous,
    )
    failures: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    target = {
        "fail": failures,
        "pending_review": pending,
        "insufficient_evidence": unknown,
    }
    if count["status"] != "pass":
        target[count["status"]].append({"kind": "count", "reason": count["reason"]})
    if gt_pairing_ambiguous or pred_pairing_ambiguous:
        pending.append({"kind": "binocular_pairing_tie"})
    matches, misses, extras, ties, windows = _match(truth, predicted, len(gt))
    if ties:
        pending.extend(
            {"kind": "event_matching_tie", "gt_event": index} for index in ties
        )
    topology_uncertain = (
        count["status"] == "pending_review"
        or bool(ties)
        or (gt_pairing_ambiguous or pred_pairing_ambiguous)
    )

    def window_known(index: int) -> bool:
        start, end = windows[index]
        return (
            bool(reliable[math.ceil(start) : math.ceil(end)].all())
            and truth[index].complete
        )

    local_count_checks: list[dict[str, Any]] = []

    def local_window_count_check(index: int) -> dict[str, Any]:
        start, end = (math.ceil(value) for value in windows[index])
        local = pred[start:end]
        threshold = float(np.float32(settings["close_threshold"]))
        radius = float(settings["count_shift_radius"])
        # At both artificial crop boundaries all allowed offsets remain open.
        # Otherwise cutting a closure could alter its representative and count.
        bounded = bool(len(local)) and bool(
            (
                local[[0, -1]].astype(np.float32).astype(np.float64) + radius
                < threshold
            ).all()
        )
        if not window_known(index) or not bounded:
            return {
                "status": "insufficient_evidence",
                "reason": "local_count_boundary_not_certified",
            }
        local_reliable = np.ones(len(local), dtype=bool)
        local_events, ambiguous = detect_events(local, local_reliable, settings)
        result = audit_count(
            local,
            local_reliable,
            1,
            len(local_events),
            settings,
            evidence_complete=True,
            original_pairing_ambiguous=ambiguous,
        )
        local_count_checks.append({"gt_event": index, "window": [start, end], **result})
        return result

    for index in misses:
        item = {"kind": "missing_event", "gt_event": index}
        if topology_uncertain:
            local_check = local_window_count_check(index)
            if local_check["status"] == "fail":
                failures.append(item)
            else:
                pending.append(item)
        elif window_known(index) and count["status"] != "insufficient_evidence":
            failures.append(item)
        elif count["status"] == "insufficient_evidence":
            local_check = local_window_count_check(index)
            if local_check["status"] == "fail":
                failures.append(item)
            elif local_check["status"] == "pending_review":
                pending.append(item)
            else:
                unknown.append(item)
        else:
            unknown.append(item)
    for index in extras:
        item = {"kind": "extra_event", "pred_event": index}
        local_window = next(
            (
                gt_index
                for gt_index, (start, end) in enumerate(windows)
                if start <= predicted[index].representative < end
            ),
            None,
        )
        local_check = (
            local_window_count_check(local_window)
            if local_window is not None
            and (topology_uncertain or count["status"] == "insufficient_evidence")
            else None
        )
        if local_check is not None and local_check["status"] == "fail":
            failures.append(item)
            continue
        if topology_uncertain:
            pending.append(item)
        elif count_domain_known and count["status"] != "insufficient_evidence":
            failures.append(item)
        else:
            unknown.append(item)

    match_rows: list[dict[str, Any]] = []
    composition_differences: list[dict[str, Any]] = []
    for gt_index, pred_index in matches:
        actual, candidate = truth[gt_index], predicted[pred_index]
        row: dict[str, Any] = {
            "gt_event": gt_index,
            "pred_event": pred_index,
            "match_window": list(windows[gt_index]),
            "representative_error_frames": abs(
                actual.representative - candidate.representative
            ),
            "eyes": [],
        }
        association_known = not (
            gt_pairing_ambiguous or pred_pairing_ambiguous or gt_index in ties
        )
        candidate_eyes = {eye.eye: eye for eye in candidate.eyes}
        for gt_eye in actual.eyes:
            eye = candidate_eyes.get(gt_eye.eye)
            identifier = {
                "gt_event": gt_index,
                "pred_event": pred_index,
                "eye": gt_eye.eye,
            }
            if eye is None:
                item = {"kind": "missing_eye", **identifier}
                (
                    failures
                    if association_known and window_known(gt_index)
                    else unknown
                ).append(item)
                row["eyes"].append(
                    {
                        "eye": gt_eye.eye,
                        "required": True,
                        "predicted": False,
                        "status": "missing",
                    }
                )
                continue
            observed = eye.end - eye.start
            gt_duration = gt_eye.end - gt_eye.start
            tolerance = max(
                float(settings["duration_absolute_frames"]),
                float(settings["duration_relative"]) * gt_duration,
            )
            duration_known = gt_eye.complete and eye.complete
            duration_error = abs(observed - gt_duration) if duration_known else None
            boundary_frames = sorted(
                {
                    frame
                    for boundary in (eye.start, eye.end)
                    for frame in (boundary - 1, boundary)
                    if 0 <= frame < len(pred) and reliable[frame]
                }
            )
            margins = [
                abs(float(pred[frame, eye.eye]) - float(settings["close_threshold"]))
                for frame in boundary_frames
            ]
            eye_row = {
                "eye": eye.eye,
                "required": True,
                "predicted": True,
                "gt_duration_frames": gt_duration if gt_eye.complete else None,
                "pred_duration_frames": observed if eye.complete else None,
                "pred_duration_lower_bound_frames": observed
                if eye.start_known
                else None,
                "duration_error_frames": duration_error,
                "duration_tolerance_frames": tolerance if gt_eye.complete else None,
                "duration_error_seconds": duration_error / fps
                if duration_error is not None
                else None,
                "duration_excess_frames": max(0.0, duration_error - tolerance)
                if duration_error is not None
                else None,
                "boundary_threshold_margin": min(margins) if margins else None,
                "duration_status": "insufficient_evidence",
                "gt_phase_frames": [
                    gt_eye.peak_start - gt_eye.start,
                    gt_eye.peak_end - gt_eye.peak_start,
                    gt_eye.end - gt_eye.peak_end,
                ]
                if gt_eye.complete
                else None,
                "pred_phase_frames": [
                    eye.peak_start - eye.start,
                    eye.peak_end - eye.peak_start,
                    eye.end - eye.peak_end,
                ]
                if eye.complete
                else None,
            }
            if duration_known and association_known:
                excess = duration_error is not None and duration_error > tolerance
                eye_row["duration_status"] = "fail" if excess else "pass"
                if excess:
                    failures.append({"kind": "duration", **identifier})
            elif gt_eye.complete and association_known and full_evidence:
                if eye.end == len(pred) and not eye.recovery_known:
                    failures.append(
                        {"kind": "unrecovered_at_known_source_end", **identifier}
                    )
                if eye.start == 0 and not eye.start_known:
                    failures.append({"kind": "missing_closing_boundary", **identifier})
                if eye.start_known and observed - gt_duration > tolerance:
                    failures.append({"kind": "duration_lower_bound", **identifier})
                unknown.append({"kind": "final_duration_unobserved", **identifier})
            else:
                unknown.append({"kind": "duration", **identifier})
            row["eyes"].append(eye_row)
        required_eyes = {eye.eye for eye in actual.eyes}
        for eye in candidate.eyes:
            if eye.eye not in required_eyes:
                extra_eye = {
                    "kind": "extra_eye",
                    "gt_event": gt_index,
                    "pred_event": pred_index,
                    "eye": eye.eye,
                    "required": False,
                    "predicted": True,
                    "diagnostic_only": True,
                    "duration_status": "not_applicable_no_gt_eye_event",
                    "pred_duration_frames": eye.end - eye.start
                    if eye.complete
                    else None,
                }
                row["eyes"].append(extra_eye)
                composition_differences.append(extra_eye)
        match_rows.append(row)

    status = (
        "fail"
        if failures
        else "pending_review"
        if pending
        else "insufficient_evidence"
        if unknown
        else "pass"
    )
    severity: float | None = None
    if count["status"] in ("pass", "fail") and not topology_uncertain:
        try:
            severity = (
                float(settings["count_base"]) ** abs(len(predicted) - len(truth))
                - 1
                + float(settings["miss_severity"]) * len(misses)
            )
        except OverflowError:
            severity = None
    return {
        "status": status,
        "automatic_pass": status == "pass",
        "automatic_pass_scope": "structure_only_not_quality_or_production_acceptance",
        "extra_eye_gate_enabled": False,
        "gt_count": len(truth),
        "pred_count": len(predicted),
        "count": count,
        "local_count_checks": local_count_checks,
        "matches": match_rows,
        "misses": misses,
        "extras": extras,
        "failures": failures,
        "pending": pending,
        "unknown": unknown,
        "composition_differences": composition_differences,
        "severity": severity,
        "severity_scope": "count_and_missing_only_conditional_quality_order",
    }


def evaluate_blink_penalty(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    statuses: Sequence[str],
    fps: int,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    """评价一条完整源曲线，返回可序列化质量、结构、诊断和覆盖记录。

    输入为 T×52 Blendshape 或 T×2 左/右眼。全部可调参数由 settings 提供。
    仅可靠帧的眼部数值必须有效；未知补值不参与质量或连接事件。函数不
    修改输入、不反向传播，也不将质量和结构严重度相加。
    """
    _validate_settings(settings)
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1:
        raise ValueError("fps must be a positive integer")
    gt, pred = _eyes(ground_truth), _eyes(prediction)
    if gt.shape != pred.shape or len(statuses) != len(gt):
        raise ValueError("GT, prediction and evidence lengths must match")
    evidence = tuple(EvidenceStatus(status) for status in statuses)
    reliable = np.asarray(
        [status == EvidenceStatus.RELIABLE for status in evidence], dtype=bool
    )
    for name, curve in (("GT", gt), ("prediction", pred)):
        if not np.isfinite(curve[reliable]).all() or np.any(
            (curve[reliable] < 0) | (curve[reliable] > 1)
        ):
            raise ValueError(f"reliable {name} eye values must be finite and in [0,1]")
        curve[~reliable] = 0
    truth, gt_ambiguous = detect_events(gt, reliable, settings)
    predicted, pred_ambiguous = detect_events(pred, reliable, settings)
    quality, diagnostics = _quality(gt, pred, reliable, truth, settings)
    structure = _structure(
        gt,
        pred,
        reliable,
        truth,
        predicted,
        gt_ambiguous,
        pred_ambiguous,
        fps,
        settings,
    )
    diagnostics.update(
        gt_events=[event.record(f"gt:{index}") for index, event in enumerate(truth)],
        pred_events=[
            event.record(f"pred:{index}") for index, event in enumerate(predicted)
        ],
        phase_durations_are_diagnostic_only=True,
        count_shift_applies_to_duration=False,
        structure_input_precision="float32_canonical_base_and_threshold",
        quality_input_precision="float64_preserving_original_values",
    )
    return {
        "quality": quality,
        "structure": structure,
        "diagnostics": diagnostics,
        "coverage": {
            "reliable_frames": int(reliable.sum()),
            "total_frames": len(gt),
            "reliable_points": 2 * int(reliable.sum()),
            "adjacent_pairs": 2 * int((reliable[1:] & reliable[:-1]).sum()),
        },
    }
