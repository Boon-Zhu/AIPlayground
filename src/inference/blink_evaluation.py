"""源片段眨眼硬事件评价；所有数值由调用方提供冻结协议。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import numpy as np

from src.blendshape import BLENDSHAPE_NAMES, N_BLENDSHAPE
from src.data.blink_references import (
    BlinkDetectionSettings,
    BlinkSourceReference,
    build_blink_source_reference,
    closure_platform,
    sequence_fingerprint,
    evidence_status_fingerprint,
)
from src.data.missing_evidence import EvidenceStatus


@dataclass(frozen=True)
class BlinkEvaluationProtocol:
    """显式冻结的实验协议；不含生产默认值。"""

    rule_version: str
    count_base: float
    miss_penalty: float
    timing_tolerance_frames: float
    stage1_tolerance: float
    stage1_timing_tolerance_frames: float
    duration_tolerance_frames: float
    natural_duration_frames: tuple[float, float]
    quality_weight: float
    matched_quality_ceiling_fraction: float

    def __post_init__(self) -> None:
        numbers = (
            self.count_base,
            self.miss_penalty,
            self.timing_tolerance_frames,
            self.stage1_tolerance,
            self.stage1_timing_tolerance_frames,
            self.duration_tolerance_frames,
            *self.natural_duration_frames,
            self.quality_weight,
            self.matched_quality_ceiling_fraction,
        )
        if not self.rule_version or not all(np.isfinite(numbers)):
            raise ValueError("评价协议需要版本及有限数值")
        if (
            self.count_base <= 1
            or not 0 < self.miss_penalty < self.count_base**2 - self.count_base
        ):
            raise ValueError("次数与漏事件惩罚不满足指定排序")
        if (
            min(
                self.timing_tolerance_frames,
                self.stage1_tolerance,
                self.stage1_timing_tolerance_frames,
                self.duration_tolerance_frames,
            )
            < 0
            or self.quality_weight <= 0
        ):
            raise ValueError("容差必须非负，质量权重必须为正")
        if not 0 < self.matched_quality_ceiling_fraction < 1:
            raise ValueError("匹配质量上限比例必须在 (0, 1)")
        if (
            len(self.natural_duration_frames) != 2
            or not 0
            < self.natural_duration_frames[0]
            <= self.natural_duration_frames[1]
        ):
            raise ValueError("自然持续时间范围无效")


def evaluate_blink_source(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    *,
    source: BlinkSourceReference,
    evidence_statuses: Sequence[str | EvidenceStatus],
    protocol: BlinkEvaluationProtocol,
) -> dict[str, Any]:
    """评价完整源片段；阶段 1 原时间与阶段 2 事件结果互不混合。

    边界不完整真值事件及其匹配窗口从事件计数中移除；可靠帧仍进入
    阶段 1 原时间误差。预测缺少恢复时不可凭其不完整逃避惩罚。
    """
    gt = np.asarray(ground_truth)
    pred = np.asarray(prediction)
    if gt.shape != (source.frame_count, N_BLENDSHAPE) or pred.shape != gt.shape:
        return {
            "status": "insufficient_evidence",
            "reason": "full_source_frame_count_required",
        }
    if (
        len(evidence_statuses) != source.frame_count
        or not np.isfinite(gt).all()
        or not np.isfinite(pred).all()
    ):
        return {
            "status": "insufficient_evidence",
            "reason": "invalid_sequence_or_evidence",
        }
    if (
        sequence_fingerprint(gt) != source.sequence_sha256
        or evidence_status_fingerprint(evidence_statuses)
        != source.evidence_status_sha256
    ):
        raise ValueError("眨眼参照与 GT 或证据不一致")
    statuses = tuple(EvidenceStatus(value) for value in evidence_statuses)
    reliable = np.array([status == EvidenceStatus.RELIABLE for status in statuses])
    indices = [
        BLENDSHAPE_NAMES.index("eyeBlinkLeft"),
        BLENDSHAPE_NAMES.index("eyeBlinkRight"),
    ]
    if not reliable.any():
        return {"status": "insufficient_evidence", "reason": "no_reliable_frames"}
    differences = np.abs(gt[reliable][:, indices] - pred[reliable][:, indices])
    stage1 = {
        "denominator": int(differences.size),
        "mean_excess_error": float(
            np.maximum(differences - protocol.stage1_tolerance, 0).mean()
        ),
        "tolerance": protocol.stage1_tolerance,
    }
    stage1_events = []
    for event in source.events:
        for name, eye_index in zip(("left", "right"), indices, strict=True):
            eye = getattr(event, name)
            if eye is None:
                continue
            start = max(
                0,
                int(
                    eye.pre_state_frame
                    if eye.pre_state_frame is not None
                    else eye.start_frame
                ),
            )
            end = min(
                source.frame_count,
                int(
                    eye.post_state_frame
                    if eye.post_state_frame is not None
                    else eye.end_frame - 1
                )
                + 1,
            )
            available = np.flatnonzero(reliable[start:end]) + start
            if not len(available):
                continue
            predicted_max = float(np.max(pred[available, eye_index]))
            peak_start, peak_end = closure_platform(
                pred[available, eye_index], available, source.plateau_atol
            )
            peak_frame = (peak_start + peak_end) / 2.0
            truth_peak = eye.representative_frame
            peak_error = (
                abs(peak_frame - truth_peak)
                if predicted_max >= source.close_threshold
                else None
            )
            before = available[available <= truth_peak]
            after = available[available >= truth_peak]

            def original_error(frames: np.ndarray) -> float | None:
                return (
                    float(
                        np.abs(pred[frames, eye_index] - gt[frames, eye_index]).mean()
                    )
                    if len(frames)
                    else None
                )

            stage1_events.append(
                {
                    "truth_id": event.event_id,
                    "eye": name,
                    "denominator_frames": int(len(available)),
                    "representative_error_frames": peak_error,
                    "timing_excess_frames": max(
                        0.0, peak_error - protocol.stage1_timing_tolerance_frames
                    )
                    if peak_error is not None
                    else None,
                    "peak_detected": peak_error is not None,
                    "closure_error": abs(predicted_max - eye.closure_max),
                    "closing_original_time_mae": original_error(before),
                    "recovery_original_time_mae": original_error(after),
                    "unknown_attributes": list(eye.unknown_attributes),
                }
            )
    stage1["event_eye_denominator"] = len(stage1_events)
    stage1["timing_tolerance_frames"] = protocol.stage1_timing_tolerance_frames
    stage1["events"] = stage1_events
    try:
        predicted = build_blink_source_reference(
            clip_id=source.clip_id,
            sequence=pred,
            evidence_statuses=statuses,
            fps=source.fps,
            settings=BlinkDetectionSettings(
                close_threshold=source.close_threshold,
                pair_tolerance_frames=source.pair_tolerance_frames,
                plateau_atol=source.plateau_atol,
                source_start_known=True,
                source_end_known=True,
            ),
            rule_version=source.rule_version,
        )
    except ValueError as exc:
        return {
            "status": "insufficient_evidence",
            "reason": "prediction_event_conflict",
            "detail": str(exc),
            "stage1": stage1,
        }

    # 08 的源边界标记可能传播到内部事件；用 GT 事件自身邻帧与证据
    # 判断属性，不让预测的时长或预测边界决定 GT 是否可评价。
    def normalize_eye(eye: Any) -> Any:
        if eye is None:
            return None
        start, end = int(eye.start_frame), int(eye.end_frame)
        boundary_unknown: set[str] = set()
        if not source.source_start_known:
            boundary_unknown.update(("pre_state", "start", "duration"))
        if not source.source_end_known:
            boundary_unknown.update(("post_state", "recovery", "duration"))
        if (
            set(eye.unknown_attributes).issubset(boundary_unknown)
            and start > 0
            and end < source.frame_count
            and reliable[start - 1 : end + 1].all()
        ):
            return replace(
                eye,
                complete=True,
                unknown_attributes=(),
                pre_state_frame=float(start - 1),
                post_state_frame=float(end),
            )
        return eye

    normalized = []
    for event in source.events:
        left, right = normalize_eye(event.left), normalize_eye(event.right)
        complete = all(eye.complete for eye in (left, right) if eye is not None)
        normalized.append(replace(event, left=left, right=right, complete=complete))
    truth = [event for event in normalized if event.complete]
    uncertain = [event for event in normalized if not event.complete]
    predictions = list(predicted.events)
    matched: list[dict[str, Any]] = []
    used: set[str] = set()
    for event in truth:
        candidates = [
            item
            for item in predictions
            if item.event_id not in used
            and event.match_start_frame
            <= item.representative_frame
            < event.match_end_frame
        ]
        if not candidates:
            continue
        chosen = min(
            candidates,
            key=lambda item: (
                abs(item.representative_frame - event.representative_frame),
                item.representative_frame,
                item.event_id,
            ),
        )
        used.add(chosen.event_id)
        eyes: dict[str, Any] = {}
        timing_error = abs(chosen.representative_frame - event.representative_frame)
        error = timing_error
        for name in ("left", "right"):
            actual = getattr(event, name)
            candidate = getattr(chosen, name)
            if actual is None:
                eyes[name] = {"required": False, "predicted": candidate is not None}
                if candidate is not None:
                    error += protocol.miss_penalty
                continue
            if candidate is None:
                eyes[name] = {"required": True, "predicted": False, "complete": False}
                error += protocol.miss_penalty
                continue
            duration_error = max(
                0.0,
                abs(candidate.duration_frames - actual.duration_frames)
                - protocol.duration_tolerance_frames,
            )
            if not candidate.complete:
                duration_error = max(
                    0.0,
                    candidate.duration_frames
                    - actual.duration_frames
                    - protocol.duration_tolerance_frames,
                )
            amplitude_error = abs(candidate.closure_max - actual.closure_max)
            eye_index = indices[0 if name == "left" else 1]
            recovery_error = (
                abs(
                    float(pred[int(candidate.post_state_frame), eye_index])
                    - float(gt[int(actual.post_state_frame), eye_index])
                )
                if candidate.post_state_frame is not None
                and actual.post_state_frame is not None
                else 0.0
            )
            process_error = None
            phase_duration_errors = None
            if not candidate.complete:
                # 在 GT 已知恢复时刻仍闭眼是可靠失败；未知尾部不作为完整时长。
                if actual.post_state_frame is not None:
                    recovery_frame = int(actual.post_state_frame)
                    recovery_error = abs(
                        float(pred[recovery_frame, eye_index])
                        - float(gt[recovery_frame, eye_index])
                    )
                error += protocol.miss_penalty
            else:

                def phase_error(
                    start_gt: float, end_gt: float, start_pred: float, end_pred: float
                ) -> float:
                    points = max(
                        2, int(max(end_gt - start_gt, end_pred - start_pred)) + 1
                    )
                    progress = np.linspace(0.0, 1.0, points)
                    axis = np.arange(source.frame_count)
                    gt_values = np.interp(
                        start_gt + progress * (end_gt - start_gt),
                        axis,
                        gt[:, eye_index],
                    )
                    pred_values = np.interp(
                        start_pred + progress * (end_pred - start_pred),
                        axis,
                        pred[:, eye_index],
                    )
                    return float(np.abs(gt_values - pred_values).mean())

                assert (
                    actual.pre_state_frame is not None
                    and actual.post_state_frame is not None
                )
                assert (
                    candidate.pre_state_frame is not None
                    and candidate.post_state_frame is not None
                )
                closing = phase_error(
                    actual.pre_state_frame,
                    actual.representative_frame,
                    candidate.pre_state_frame,
                    candidate.representative_frame,
                )
                recovery = phase_error(
                    actual.representative_frame,
                    actual.post_state_frame,
                    candidate.representative_frame,
                    candidate.post_state_frame,
                )
                process_error = {"closing": closing, "recovery": recovery}
                phase_duration_errors = {
                    "closing": abs(
                        (candidate.representative_frame - candidate.pre_state_frame)
                        - (actual.representative_frame - actual.pre_state_frame)
                    ),
                    "recovery": abs(
                        (candidate.post_state_frame - candidate.representative_frame)
                        - (actual.post_state_frame - actual.representative_frame)
                    ),
                }
                error += (
                    closing
                    + recovery
                    + sum(
                        max(0.0, value - protocol.duration_tolerance_frames) ** 2
                        for value in phase_duration_errors.values()
                    )
                )
            error += duration_error**2 + amplitude_error + recovery_error
            eyes[name] = {
                "required": True,
                "predicted": True,
                "complete": candidate.complete,
                "duration_error": duration_error if candidate.complete else None,
                "duration_lower_bound_error": duration_error
                if not candidate.complete
                else None,
                "closure_error": amplitude_error,
                "recovery_error": recovery_error,
                "process_error": process_error,
                "phase_duration_errors": phase_duration_errors,
            }
        matched.append(
            {
                "truth_id": event.event_id,
                "prediction_id": chosen.event_id,
                "timing_error_frames": abs(
                    chosen.representative_frame - event.representative_frame
                ),
                "within_timing_tolerance": timing_error
                <= protocol.timing_tolerance_frames,
                "eyes": eyes,
                "quality_error": error,
            }
        )
    # 未知真值事件的整个匹配窗口不能断言是额外事件。预测是否覆盖
    # 不可靠帧不影响它与完整真值事件的匹配或被罚资格。
    extras = [
        event
        for event in predictions
        if event.event_id not in used
        and reliable[min(int(event.representative_frame), source.frame_count - 1)]
        and not any(
            item.match_start_frame <= event.representative_frame < item.match_end_frame
            for item in uncertain
        )
    ]
    predictions = [event for event in predictions if event.event_id in used] + extras
    extra_details = []
    for event in extras:
        if not event.complete:
            extra_details.append(
                {
                    "prediction_id": event.event_id,
                    "duration_penalty": None,
                    "incomplete_penalty": protocol.miss_penalty,
                }
            )
            continue
        low, high = protocol.natural_duration_frames
        excess = max(
            0.0,
            low - event.duration_frames - protocol.duration_tolerance_frames,
            event.duration_frames - high - protocol.duration_tolerance_frames,
        )
        extra_details.append(
            {
                "prediction_id": event.event_id,
                "duration_frames": event.duration_frames,
                "duration_penalty": excess**2,
            }
        )
    missing = len(truth) - len(matched)
    difference = len(predictions) - len(truth)
    count_penalty = protocol.count_base ** abs(difference) - 1
    # 每个已匹配事件的有界质量惩罚严格低于独立漏事件惩罚。
    # 仍输出原始误差，避免饱和后掩盖严重偏差。
    quality = sum(
        protocol.miss_penalty
        * protocol.matched_quality_ceiling_fraction
        * (item["quality_error"] * protocol.quality_weight)
        / (1.0 + item["quality_error"] * protocol.quality_weight)
        for item in matched
    )
    partial_observations = []
    for event in uncertain:
        start = max(0, int(np.floor(event.start_frame)))
        end = min(source.frame_count, int(np.ceil(event.end_frame)))
        frame_mask = reliable[start:end]
        for name, eye_index in zip(("left", "right"), indices, strict=True):
            eye = getattr(event, name)
            if eye is None:
                continue
            truth_values = gt[start:end, eye_index][frame_mask]
            pred_values = pred[start:end, eye_index][frame_mask]
            peak_frame = int(round(eye.representative_frame))
            peak_known = 0 <= peak_frame < source.frame_count and bool(
                reliable[peak_frame]
            )
            recovery_frame = (
                int(eye.post_state_frame) if eye.post_state_frame is not None else None
            )
            recovery_known = recovery_frame is not None and bool(
                reliable[recovery_frame]
            )
            candidates = [
                getattr(item, name)
                for item in predicted.events
                if event.match_start_frame
                <= item.representative_frame
                < event.match_end_frame
                and getattr(item, name) is not None
            ]
            candidate_eye = (
                min(
                    candidates,
                    key=lambda item: abs(
                        item.representative_frame - eye.representative_frame
                    ),
                )
                if candidates
                else None
            )
            duration_error = (
                abs(candidate_eye.duration_frames - eye.duration_frames)
                if eye.complete and candidate_eye is not None and candidate_eye.complete
                else None
            )
            partial_observations.append(
                {
                    "truth_id": event.event_id,
                    "eye": name,
                    "visible_closure_known": peak_known,
                    "complete_event_presence": "confirmed"
                    if any(
                        component is not None and component.complete
                        for component in (event.left, event.right)
                    )
                    else "unknown",
                    "event_count_eligible": False,
                    "attribute_known": {
                        "closure": peak_known,
                        "recovery": recovery_known,
                        "duration": eye.complete,
                        "visible_process": bool(truth_values.size),
                    },
                    "reliable_frames": int(frame_mask.sum()),
                    "visible_original_time_mae": float(
                        np.abs(truth_values - pred_values).mean()
                    )
                    if truth_values.size
                    else None,
                    "closure_error_original_time": abs(
                        float(pred[peak_frame, eye_index])
                        - float(gt[peak_frame, eye_index])
                    )
                    if peak_known
                    else None,
                    "recovery_error_original_time": abs(
                        float(pred[recovery_frame, eye_index])
                        - float(gt[recovery_frame, eye_index])
                    )
                    if recovery_known and recovery_frame is not None
                    else None,
                    "duration_error": duration_error,
                    "prediction_eye_present": candidate_eye is not None,
                    "prediction_eye_complete": candidate_eye.complete
                    if candidate_eye is not None
                    else False,
                    "unknown_attributes": list(eye.unknown_attributes),
                    "counted_as_miss": False,
                }
            )
    extra_duration_penalty = sum(
        item["duration_penalty"] or 0 for item in extra_details
    )
    extra_incomplete_penalty = sum(
        item.get("incomplete_penalty", 0) for item in extra_details
    )
    extra_penalty = extra_duration_penalty + extra_incomplete_penalty
    stage2 = {
        "denominator": "source_clip",
        "truth_count": len(truth),
        "prediction_count": len(predictions),
        "excluded_truth_count": len(uncertain),
        "matched_count": len(matched),
        "miss_count": missing,
        "extra_count": len(extras),
        "count_difference": difference,
        "count_penalty": count_penalty,
        "miss_penalty": missing * protocol.miss_penalty,
        "extra_duration_penalty": extra_duration_penalty,
        "extra_incomplete_penalty": extra_incomplete_penalty,
        "quality_penalty": quality,
        "penalty": count_penalty
        + missing * protocol.miss_penalty
        + extra_penalty
        + quality,
        "matches": matched,
        "extras": extra_details,
        "partial_observations": partial_observations,
    }
    incomplete = bool(
        uncertain
        or not reliable.all()
        or not source.source_start_known
        or not source.source_end_known
    )
    return {
        "status": "insufficient_evidence" if incomplete else "evaluated",
        "rule_version": protocol.rule_version,
        "protocol": asdict(protocol),
        "reference_rule_version": source.rule_version,
        "stage1": stage1,
        "stage2": stage2,
    }
