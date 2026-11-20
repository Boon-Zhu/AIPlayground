"""分段可微的眨眼过程原型；仅服务候选验证，不属于正式训练 API。

事件拓扑、对应关系与证据门控不反传；时刻／时长使用明确的局部平移／伸缩切向量
直通代理。离散次数评分单列，不能冒充可微优化信号。
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from scripts.experiments.blink_candidate_v2.geometry import (
    EventGeometry,
    EyeGeometry,
    detect_events,
    match_events,
)
from scripts.experiments.blink_candidate_v2.windows import EventSupport
from src.blendshape import BLENDSHAPE_NAMES, N_BLENDSHAPE
from src.data.missing_evidence import EvidenceStatus
from src.data.key_state_anchors import AnchorSettings, select_key_state_anchors


def _interpolate(values: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    positions = positions.clamp(0, len(values) - 1)
    lower = positions.floor().long()
    upper = (lower + 1).clamp_max(len(values) - 1)
    fraction = positions - lower.to(positions.dtype)
    return values[lower] * (1 - fraction) + values[upper] * fraction


def _straight_through(value: float, proxy: torch.Tensor) -> torch.Tensor:
    return proxy - proxy.detach() + value


def _local_tangent(
    curve: torch.Tensor, eye: EyeGeometry
) -> tuple[torch.Tensor, torch.Tensor]:
    segment = curve[eye.start : eye.end + 1]
    if len(segment) < 2:
        return segment, torch.zeros_like(segment)
    slope = torch.gradient(segment.detach())[0]
    return segment, -slope


def _landmarks(
    curve: torch.Tensor, eye: EyeGeometry, settings: Mapping[str, Any]
) -> tuple[torch.Tensor, ...]:
    segment, tangent = _local_tangent(curve, eye)
    frames = torch.arange(eye.start, eye.end + 1, dtype=curve.dtype)
    knots = (eye.start, eye.peak_start, eye.peak_end, eye.end)
    basis = curve.new_zeros((len(segment), len(knots)))
    for phase, (left, right) in enumerate(zip(knots[:-1], knots[1:], strict=True)):
        if right <= left:
            continue
        visible = (frames >= left) & (frames < right if phase < 2 else frames <= right)
        relative = (frames[visible] - left) / (right - left)
        basis[visible, phase] = 1 - relative
        basis[visible, phase + 1] = relative
    vectors = tangent[:, None] * basis
    gram = vectors.T @ vectors
    scale = gram.diagonal().mean().clamp_min(torch.finfo(curve.dtype).eps)
    regularized = (
        gram
        + torch.eye(len(knots), dtype=curve.dtype)
        * float(settings["transport_ridge"])
        * scale
    )
    jacobian = (
        torch.linalg.pinv(regularized, rtol=float(settings["transport_pinv_rtol"]))
        @ vectors.T
    )
    proxies = jacobian.detach() @ segment
    return tuple(
        _straight_through(float(knot), proxies[index])
        for index, knot in enumerate(knots)
    )


def _representative(
    curve: torch.Tensor, eye: EyeGeometry, settings: Mapping[str, Any]
) -> torch.Tensor:
    segment, tangent = _local_tangent(curve, eye)
    energy = tangent.square().sum()
    ridge = float(settings["transport_ridge"]) * energy.clamp_min(
        torch.finfo(curve.dtype).eps
    )
    proxy = (segment * tangent / (energy + ridge)).sum()
    return _straight_through(eye.representative, proxy)


class BlinkProcessCandidate:
    """完整源 GT 一次建参照；预测只提供 Blendshape，不提供 unknown 标签。"""

    def __init__(
        self,
        ground_truth: np.ndarray,
        statuses: Sequence[str],
        settings: Mapping[str, Any],
    ) -> None:
        truth = np.asarray(ground_truth)
        if truth.ndim != 2 or truth.shape[1] != N_BLENDSHAPE or not len(truth):
            raise ValueError("full source GT must have shape (T,52)")
        if not np.isfinite(truth).all() or np.any((truth < 0) | (truth > 1)):
            raise ValueError("GT must be finite and in [0,1]")
        if len(statuses) != len(truth):
            raise ValueError("evidence length must match source GT")
        statuses = tuple(EvidenceStatus(value) for value in statuses)
        self.settings = dict(settings)
        self._validate_settings()
        self.indices = [
            BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")
        ]
        self.frame_count = len(truth)
        self.truth = truth[:, self.indices].astype(np.float64, copy=True)
        self.truth.setflags(write=False)
        self.reliable = np.asarray(
            [value == EvidenceStatus.RELIABLE for value in statuses], dtype=bool
        )
        self.reliable.setflags(write=False)
        anchor_settings = AnchorSettings(
            grid_spacing=int(self.settings["anchor_grid_spacing"]),
            max_per_channel=int(self.settings["anchor_max_per_channel"]),
            prominence=float(self.settings["anchor_prominence"]),
            min_separation=int(self.settings["anchor_min_separation"]),
        )
        self.anchor_mask = (
            select_key_state_anchors(
                torch.tensor(truth.copy(), dtype=torch.float64),
                torch.tensor(self.reliable.copy()),
                BLENDSHAPE_NAMES,
                anchor_settings,
                stage=1,
            )[:, self.indices]
            if self.reliable.any()
            else torch.zeros((self.frame_count, 2), dtype=torch.bool)
        )
        self.source_fingerprint = hashlib.sha256(
            np.ascontiguousarray(truth).tobytes() + "|".join(statuses).encode()
        ).hexdigest()
        self.events = detect_events(
            self.truth, self.reliable, self.settings, hard_only=True, prefix="gt"
        )
        self.last_diagnostics: dict[str, Any] = {}

    def _validate_settings(self) -> None:
        positive = (
            "candidate_prominence",
            "baseline_atol",
            "amplitude_scale",
            "duration_floor_frames",
            "timing_scale_frames",
            "value_weight",
            "action_weight",
            "count_base",
            "miss_penalty",
            "transport_ridge",
            "transport_pinv_rtol",
            "residual_epsilon",
        )
        nonnegative = (
            "plateau_atol",
            "pair_tolerance_frames",
            "evidence_margin_frames",
            "timing_tolerance_frames",
            "velocity_weight",
            "duration_weight",
            "timing_weight",
            "interaction_weight",
            "rank_quality_weight",
        )
        for key in positive + nonnegative + ("close_threshold",):
            value = self.settings[key]
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError(f"invalid candidate setting {key}")
            if key in positive and float(value) <= 0:
                raise ValueError(f"{key} must be positive")
            if key in nonnegative and float(value) < 0:
                raise ValueError(f"{key} must be nonnegative")
        if not 0 < float(self.settings["close_threshold"]) < 1:
            raise ValueError("close_threshold must be in (0,1)")
        if not 0 < float(self.settings["rank_quality_weight"]) < 0.5:
            raise ValueError("rank quality must preserve discrete category order")
        if float(self.settings["count_base"]) <= 1:
            raise ValueError("count_base must exceed one")
        for key in (
            "phase_samples",
            "projection_iterations",
            "evidence_margin_frames",
            "anchor_grid_spacing",
            "anchor_max_per_channel",
            "anchor_min_separation",
        ):
            value = self.settings[key]
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError(f"invalid integer setting {key}")
        if int(self.settings["phase_samples"]) < 2:
            raise ValueError("phase_samples must exceed one")
        pair_tolerance = self.settings["pair_tolerance_frames"]
        if isinstance(pair_tolerance, bool) or int(pair_tolerance) != pair_tolerance:
            raise ValueError("pair_tolerance_frames must be an integer")
        for key in ("source_start_known", "source_end_known"):
            if not isinstance(self.settings[key], bool):
                raise ValueError(f"{key} must be bool")

    def event_supports(self) -> tuple[EventSupport, ...]:
        """完整源坐标支持，包含证据边距，供独立窗口计划器消费。"""
        margin = int(self.settings["evidence_margin_frames"])
        return tuple(
            EventSupport(
                event.event_id,
                max(0, event.start - margin),
                min(self.frame_count, event.end + margin + 1),
                complete=event.complete,
            )
            for event in self.events
        )

    def __call__(self, prediction: torch.Tensor) -> dict[str, torch.Tensor]:
        """评价一次完整源预测，不接受预测自报 unknown。"""
        if prediction.shape != (self.frame_count, N_BLENDSHAPE):
            raise ValueError("full source prediction required")
        return self._evaluate(prediction, np.ones(self.frame_count, dtype=bool))

    def evaluate_window(
        self,
        prediction: torch.Tensor,
        start_frame: int,
        *,
        event_weights: Mapping[str, float],
        frame_weights: Sequence[float],
        pair_weights: Sequence[float],
    ) -> dict[str, torch.Tensor]:
        """消费独立窗口；窗外零占位永不可见，不伪造预测恢复。

        权重来自源窗口计划器。GT 身份／匹配窗沿用本对象，不按裁剪重新检测。
        """
        length = len(prediction)
        end_frame = start_frame + length
        if (
            prediction.ndim != 2
            or prediction.shape[1] != N_BLENDSHAPE
            or start_frame < 0
            or end_frame > self.frame_count
            or length < 1
        ):
            raise ValueError("invalid source window")
        if len(frame_weights) != length or len(pair_weights) != max(0, length - 1):
            raise ValueError("window coverage weight shape mismatch")
        supports = {item.event_id: item for item in self.event_supports()}
        for event_id, weight in event_weights.items():
            support = supports.get(event_id)
            if (
                support is None
                or not support.complete
                or not math.isfinite(weight)
                or not 0 < weight <= 1
                or support.start_frame < start_frame
                or support.end_frame > end_frame
            ):
                raise ValueError("event weight requires full source support coverage")
        fw = np.asarray(frame_weights, dtype=float)
        pw = np.asarray(pair_weights, dtype=float)
        if (
            not np.isfinite(fw).all()
            or not np.isfinite(pw).all()
            or np.any((fw < 0) | (fw > 1))
            or np.any((pw < 0) | (pw > 1))
        ):
            raise ValueError("invalid source coverage weights")
        carrier = prediction.new_zeros((self.frame_count, N_BLENDSHAPE))
        carrier[start_frame:end_frame] = prediction
        observed = np.zeros(self.frame_count, dtype=bool)
        observed[start_frame:end_frame] = True
        frames = np.zeros(self.frame_count)
        pairs = np.zeros(max(0, self.frame_count - 1))
        frames[start_frame:end_frame] = fw
        pairs[start_frame : end_frame - 1] = pw
        return self._evaluate(carrier, observed, dict(event_weights), frames, pairs)

    def _curve_error(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        frame_weights: torch.Tensor | None = None,
        pair_weights: torch.Tensor | None = None,
        normalization: tuple[float, float] | None = None,
        anchor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        zero = prediction.sum() * 0
        if not bool(mask.any()):
            return zero
        raw_residual = prediction - target
        epsilon = float(self.settings["residual_epsilon"])
        scale = float(self.settings["amplitude_scale"])
        residual = raw_residual.sign() * (raw_residual.abs() - epsilon).relu() / scale
        value = residual.square()
        if frame_weights is not None:
            value = value * frame_weights
        value_mask = mask if anchor_mask is None else mask & anchor_mask
        value_loss = (
            zero
            if not bool(value_mask.any())
            else (
                value[value_mask].mean()
                if normalization is None
                else value[value_mask].sum() / max(1, normalization[0])
            )
        )
        loss = float(self.settings["value_weight"]) * value_loss
        pair_mask = mask[1:] & mask[:-1]
        if bool(pair_mask.any()):
            change_residual = raw_residual[1:] - raw_residual[:-1]
            changes = ((change_residual.abs() - epsilon).relu() / scale).square()
            if pair_weights is not None:
                changes = changes * pair_weights
            change_loss = (
                changes[pair_mask].mean()
                if normalization is None
                else changes[pair_mask].sum() / max(1, normalization[1])
            )
            loss = loss + float(self.settings["velocity_weight"]) * change_loss
        return loss

    def _formation_error(
        self,
        curve: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
        start: float,
        end: float,
    ) -> torch.Tensor:
        """分数帧支持权重连续变化，避免floor/ceil导致形成分母跳变。"""
        frames = torch.arange(self.frame_count, dtype=curve.dtype)
        weights = (frames - start + 1).clamp(0, 1) * (end - frames + 1).clamp(0, 1)
        pair_weights = torch.minimum(weights[1:], weights[:-1])
        count = float(weights[valid].sum())
        pairs = float(pair_weights[valid[1:] & valid[:-1]].sum())
        return self._curve_error(
            curve, target, valid, weights, pair_weights, (count, pairs)
        )

    def _shift_target(
        self, truth: torch.Tensor, eye: EyeGeometry, shift: float
    ) -> torch.Tensor:
        frames = torch.arange(self.frame_count, dtype=truth.dtype, device=truth.device)
        positions = (frames - shift).clamp(eye.start, eye.end)
        return _interpolate(truth, positions)

    def _project_shifts(
        self,
        events: tuple[EventGeometry, ...],
        shifts: list[float],
        fixed_indices: set[int],
    ) -> tuple[list[float], list[dict[str, Any]]]:
        projected = list(shifts)
        bounds = [
            (
                max(event.match_start - event.representative, -event.start),
                min(
                    np.nextafter(event.match_end, -np.inf) - event.representative,
                    self.frame_count - 1 - event.end,
                ),
            )
            for event in events
        ]
        for index in fixed_indices:
            bounds[index] = (0.0, 0.0)
        constraints: list[tuple[int, int, float]] = []
        for side in range(2):
            preceding: tuple[int, EyeGeometry] | None = None
            for index, event in enumerate(events):
                current = next((eye for eye in event.eyes if eye.eye == side), None)
                if current is None:
                    continue
                if preceding is not None:
                    j, previous = preceding
                    gt_gap = max(0, current.start - previous.end)
                    gap = min(gt_gap, int(self.settings["evidence_margin_frames"]))
                    constraints.append(
                        (j, index, float(previous.end + gap - current.start))
                    )
                preceding = index, current
        for _ in range(int(self.settings["projection_iterations"])):
            for i, (lower, upper) in enumerate(bounds):
                projected[i] = float(np.clip(projected[i], lower, upper))
            for left, right, offset in constraints:
                excess = projected[left] + offset - projected[right]
                if excess > 0:
                    projected[left] -= excess / 2
                    projected[right] += excess / 2
        conflicts = [
            {"truth_id": event.event_id, "desired_shift": old, "projected_shift": new}
            for event, old, new in zip(events, shifts, projected, strict=True)
            if not math.isclose(old, new, abs_tol=1e-9)
        ]
        tolerance = np.finfo(float).eps * max(1, self.frame_count) * 32
        feasible = all(
            lower - tolerance <= shift <= upper + tolerance
            for shift, (lower, upper) in zip(projected, bounds, strict=True)
        ) and all(
            projected[i] + gap <= projected[j] + tolerance for i, j, gap in constraints
        )
        if not feasible:
            # 原 GT 的可靠完整时序是可行点；不平均相互冲突的曲线。
            projected = [0.0] * len(events)
            conflicts.append(
                {"fallback": "source_truth_timing", "projection_converged": False}
            )
        return projected, conflicts

    def _evaluate(
        self,
        prediction: torch.Tensor,
        observed: np.ndarray,
        event_weights: dict[str, float] | None = None,
        frame_weights: np.ndarray | None = None,
        pair_weights: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        if prediction.device.type != "cpu" or prediction.dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise ValueError(
                "isolated candidate requires float32/float64 CPU prediction"
            )
        if not bool(torch.isfinite(prediction).all()) or bool(
            ((prediction < 0) | (prediction > 1)).any()
        ):
            raise ValueError("prediction must be finite and in [0,1]")
        pred = prediction[:, self.indices]
        truth = torch.tensor(self.truth.copy(), dtype=pred.dtype, device=pred.device)
        available = self.reliable & observed
        valid = torch.tensor(available, dtype=torch.bool)
        zero = pred.sum() * 0
        fw = (
            None
            if frame_weights is None
            else torch.tensor(frame_weights, dtype=pred.dtype)
        )
        pw = (
            None
            if pair_weights is None
            else torch.tensor(pair_weights, dtype=pred.dtype)
        )
        events = tuple(
            event
            for event in self.events
            if event.complete
            and (event_weights is None or event.event_id in event_weights)
        )
        predicted = detect_events(
            pred.detach().numpy(),
            available,
            self.settings,
            hard_only=False,
            prefix="pred",
        )
        matches = match_events(events, predicted)
        hard_predictions = tuple(event for event in predicted if event.hard)
        hard_matches = match_events(events, hard_predictions)
        ignored_ranges = [
            (event.match_start, event.match_end)
            for event in self.events
            if not event.complete
            or (event_weights is not None and event.event_id not in event_weights)
        ]
        hard_predictions = tuple(
            event
            for event in hard_predictions
            if not any(a <= event.representative < b for a, b in ignored_ranges)
        )
        background_mask = valid[:, None].expand(-1, 2).clone()
        background_weights = torch.ones_like(pred)
        shifts: list[float] = []
        for event in events:
            matched = matches.get(event.event_id)
            if matched is None:
                shifts.append(0.0)
            else:
                offsets: list[tuple[float, float]] = []
                for eye in matched.eyes:
                    gt_eye = next(
                        (item for item in event.eyes if item.eye == eye.eye), None
                    )
                    if gt_eye is None:
                        continue
                    if not eye.start_known:
                        # 起点不可见的常闭眼保留修正资格，但不捏造位移参照。
                        continue
                    offset = (
                        eye.start - gt_eye.start
                        if eye.start_known and not eye.end_known
                        else eye.representative - gt_eye.representative
                    )
                    offsets.append((float(offset), eye.signal_confidence))
                mass = sum(confidence for _, confidence in offsets)
                shifts.append(
                    sum(offset * confidence for offset, confidence in offsets)
                    / mass
                    * max(confidence for _, confidence in offsets)
                    if mass > 0
                    else 0.0
                )
        projected, conflicts = self._project_shifts(
            events,
            shifts,
            {i for i, event in enumerate(events) if event.event_id not in matches},
        )
        all_action: list[torch.Tensor] = []
        all_timing: list[torch.Tensor] = []
        all_interaction: list[torch.Tensor] = []
        all_duration: list[torch.Tensor] = []
        all_fill: list[torch.Tensor] = []
        records: list[dict[str, Any]] = []
        margin = int(self.settings["evidence_margin_frames"])
        frame_axis = torch.arange(self.frame_count, dtype=pred.dtype)
        for event, shift, desired in zip(events, projected, shifts, strict=True):
            matched = matches.get(event.event_id)
            weight = 1.0 if event_weights is None else event_weights[event.event_id]
            phase_records: list[dict[str, Any]] = []
            eye_losses: list[torch.Tensor] = []
            eye_fill_losses: list[torch.Tensor] = []
            event_duration: list[torch.Tensor] = []
            for gt_eye in event.eyes:
                side = gt_eye.eye
                pred_eye = (
                    None
                    if matched is None
                    else next((eye for eye in matched.eyes if eye.eye == side), None)
                )
                curve, target_curve = pred[:, side], truth[:, side]
                target = self._shift_target(target_curve, gt_eye, shift)
                event_index = events.index(event)
                responsibility_start, responsibility_end = (
                    0.0,
                    float(self.frame_count - 1),
                )
                for earlier_index in range(event_index - 1, -1, -1):
                    earlier_eye = next(
                        (eye for eye in events[earlier_index].eyes if eye.eye == side),
                        None,
                    )
                    if earlier_eye is not None:
                        responsibility_start = (
                            earlier_eye.end
                            + projected[earlier_index]
                            + gt_eye.start
                            + shift
                        ) / 2
                        break
                for later_index in range(event_index + 1, len(events)):
                    later_eye = next(
                        (eye for eye in events[later_index].eyes if eye.eye == side),
                        None,
                    )
                    if later_eye is not None:
                        responsibility_end = (
                            gt_eye.end
                            + shift
                            + later_eye.start
                            + projected[later_index]
                        ) / 2
                        break
                fill_valid = (
                    valid
                    & (frame_axis >= responsibility_start)
                    & (frame_axis <= responsibility_end)
                )
                # 同一次事件的源支持、目标支持与实际支持共同免除原时间回拉。
                background_mask[
                    max(0, gt_eye.start - margin) : min(
                        self.frame_count, gt_eye.end + margin + 1
                    ),
                    side,
                ] = False
                confidence = (
                    max(eye.signal_confidence for eye in matched.eyes)
                    if pred_eye is None and matched is not None
                    else pred_eye.signal_confidence
                    if pred_eye is not None
                    else 0.0
                )
                a, b = gt_eye.start + shift, gt_eye.end + shift
                background_weights[
                    max(0, math.floor(a) - margin) : min(
                        self.frame_count, math.ceil(b) + margin + 1
                    ),
                    side,
                ] *= 1 - confidence
                if pred_eye is not None:
                    background_weights[
                        max(0, pred_eye.start - margin) : min(
                            self.frame_count, pred_eye.end + margin + 1
                        ),
                        side,
                    ] *= 1 - confidence
                if pred_eye is None:
                    eye_losses.append(
                        self._formation_error(
                            curve,
                            target,
                            fill_valid,
                            gt_eye.start + shift - margin,
                            gt_eye.end + shift + margin,
                        )
                    )
                    eye_fill_losses.append(eye_losses[-1])
                    phase_records.append({"eye": side, "stage": "formation", "q": 0.0})
                    continue
                pred_knots = _landmarks(curve, pred_eye, self.settings)
                gt_knots = (
                    gt_eye.start,
                    gt_eye.peak_start,
                    gt_eye.peak_end,
                    gt_eye.end,
                )
                hard_knots = (
                    pred_eye.start,
                    pred_eye.peak_start,
                    pred_eye.peak_end,
                    pred_eye.end,
                )
                phase_losses: list[torch.Tensor] = []
                phase_fill_losses: list[torch.Tensor] = []
                for phase, name in enumerate(("closing", "holding", "recovery")):
                    gt_start, gt_end = gt_knots[phase : phase + 2]
                    pred_start, pred_end = hard_knots[phase : phase + 2]
                    if phase == 1 and gt_end == gt_start and pred_end == pred_start:
                        continue
                    q = pred_eye.signal_confidence
                    if phase == 0:
                        q *= pred_eye.start_confidence
                    elif phase == 2:
                        q *= pred_eye.end_confidence
                    elif pred_end == pred_start or gt_end == gt_start:
                        q = 0.0
                    if phase == 1 and not pred_eye.end_known:
                        q = 0.0
                    if not math.isclose(shift, desired, abs_tol=1e-9):
                        q = 0.0
                    low = max(0, math.floor(min(gt_start + shift, pred_start)))
                    high = min(
                        self.frame_count - 1, math.ceil(max(gt_end + shift, pred_end))
                    )
                    if phase == 2:
                        # stable 判定不能切换恢复补全的可见尾部和均值分母。
                        high = self.frame_count - 1
                        event_index = events.index(event)
                        for later_index in range(event_index + 1, len(events)):
                            later_eye = next(
                                (
                                    eye
                                    for eye in events[later_index].eyes
                                    if eye.eye == side
                                ),
                                None,
                            )
                            if later_eye is not None:
                                high = min(
                                    high,
                                    math.ceil(later_eye.start + projected[later_index])
                                    - 1,
                                )
                                break
                    mask = fill_valid & (frame_axis >= low) & (frame_axis <= high)
                    fill = self._curve_error(curve, target, mask)
                    progress = duration = lower = zero
                    if q > 0 and pred_end > pred_start and gt_end > gt_start:
                        u = torch.linspace(
                            0,
                            1,
                            max(
                                int(self.settings["phase_samples"]),
                                gt_end - gt_start + 1,
                                pred_end - pred_start + 1,
                            ),
                            dtype=pred.dtype,
                        )
                        pp = pred_knots[phase] + u * (
                            pred_knots[phase + 1] - pred_knots[phase]
                        )
                        gp = gt_start + u * (gt_end - gt_start)
                        pv, gv = (
                            _interpolate(curve, pp.detach()),
                            _interpolate(target_curve, gp),
                        )
                        progress = self._curve_error(
                            pv, gv, torch.ones_like(pv, dtype=torch.bool)
                        )
                        duration = (
                            (
                                pred_knots[phase + 1]
                                - pred_knots[phase]
                                - (gt_end - gt_start)
                            )
                            / max(
                                gt_end - gt_start,
                                float(self.settings["duration_floor_frames"]),
                            )
                        ).square()
                    if phase == 1:
                        # 零长度保持同样有可定义时长；未恢复时只记录下界。
                        delta = (
                            pred_knots[phase + 1]
                            - pred_knots[phase]
                            - (gt_end - gt_start)
                        )
                        if not pred_eye.end_known:
                            known_tail = (
                                valid
                                & (frame_axis >= gt_eye.end + shift)
                                & (frame_axis <= pred_eye.end)
                            )
                            # 前向保留时长下界，反向只降低已知应恢复尾部，
                            # 不通过推迟可靠闭合起点减少观测时长。
                            occupancy = (
                                (curve - target).relu()[known_tail].square().mean()
                                if bool(known_tail.any())
                                else zero
                            )
                            delta = _straight_through(
                                float(delta.detach()), occupancy
                            ).relu()
                        duration = (
                            delta
                            / max(
                                gt_end - gt_start,
                                float(self.settings["duration_floor_frames"]),
                            )
                        ).square()
                    complete_loss = (
                        progress + float(self.settings["duration_weight"]) * duration
                    )
                    phase_losses.append((1 - q) * fill + q * complete_loss)
                    phase_fill_losses.append((1 - q) * fill)
                    if phase == 2:
                        # 首次回到 GT 后状态容差内之前的已观察恢复耗时是下界；
                        # 后续小起伏不倒推为一直未恢复。
                        known_end = pred_eye.peak_end
                        for frame in range(
                            pred_eye.peak_end + 1, min(pred_eye.end, high) + 1
                        ):
                            if not available[frame] or float(
                                curve[frame].detach()
                            ) <= gt_eye.post_baseline + float(
                                self.settings["baseline_atol"]
                            ):
                                break
                            known_end = frame
                        elapsed_excess = max(
                            0.0, known_end - pred_eye.peak_end - (gt_end - gt_start)
                        )
                        tail = (
                            valid
                            & (frame_axis >= gt_eye.end + shift)
                            & (frame_axis <= known_end)
                        )
                        excess_curve = (
                            (curve - target).relu()[tail].square().mean()
                            if bool(tail.any())
                            else zero
                        )
                        lower = _straight_through(elapsed_excess, excess_curve) / max(
                            gt_end - gt_start,
                            float(self.settings["duration_floor_frames"]),
                        )
                        lower = lower.square()
                        phase_losses[-1] = (
                            phase_losses[-1]
                            + (1 - q) * float(self.settings["duration_weight"]) * lower
                        )
                        duration = q * duration + (1 - q) * lower
                    if phase == 1:
                        phase_losses[-1] = (
                            phase_losses[-1]
                            + (1 - q)
                            * float(self.settings["duration_weight"])
                            * duration
                        )
                    event_duration.append(duration)
                    phase_records.append(
                        {
                            "eye": side,
                            "stage": name,
                            "q": q,
                            "prediction_start": pred_start,
                            "prediction_end": pred_end,
                            "truth_start": gt_start,
                            "truth_end": gt_end,
                            "duration_error": float(duration.detach()),
                            "duration_lower_bound": (
                                phase == 1 and not pred_eye.end_known
                            )
                            or (phase == 2 and q < 1 and float(lower.detach()) > 0),
                            "recovery_lower_bound_error": float(
                                ((1 - q) * lower).detach()
                            )
                            if phase == 2
                            else 0.0,
                        }
                    )
                phased = torch.stack(phase_losses).mean() if phase_losses else zero
                formation = self._formation_error(
                    curve,
                    target,
                    fill_valid,
                    gt_eye.start + shift - margin,
                    gt_eye.end + shift + margin,
                )
                eye_losses.append(confidence * phased + (1 - confidence) * formation)
                phased_fill = (
                    torch.stack(phase_fill_losses).mean() if phase_fill_losses else zero
                )
                eye_fill_losses.append(
                    confidence * phased_fill + (1 - confidence) * formation
                )
            action = torch.stack(eye_losses).mean() if eye_losses else zero
            timing = zero
            if matched is not None:
                predicted_time = torch.stack(
                    [
                        _representative(pred[:, eye.eye], eye, self.settings)
                        for eye in matched.eyes
                    ]
                ).mean()
                error = (predicted_time - event.representative).abs()
                z = (
                    error - float(self.settings["timing_tolerance_frames"])
                ).relu() / float(self.settings["timing_scale_frames"])
                timing_raw = z.square()
                if not math.isclose(shift, desired, abs_tol=1e-9):
                    correction = (
                        predicted_time - event.representative - shift
                    ) / float(self.settings["timing_scale_frames"])
                    timing_raw = timing_raw + correction.square()
                timing = (
                    timing_raw
                    / (1 + timing_raw)
                    * max(eye.signal_confidence for eye in matched.eyes)
                )
            all_action.append(action * weight)
            all_fill.append(
                (torch.stack(eye_fill_losses).mean() if eye_fill_losses else zero)
                * weight
            )
            all_timing.append(timing * weight)
            all_interaction.append(action * timing.detach() * weight)
            all_duration.extend(value * weight for value in event_duration)
            records.append(
                {
                    "truth_id": event.event_id,
                    "prediction_id": None if matched is None else matched.event_id,
                    "representative_frame": None
                    if matched is None
                    else matched.representative,
                    "shift": shift,
                    "phases": phase_records,
                }
            )
        # 高幅度额外过程按独立身份处理，低幅度额外只留给普通监督。
        extras: list[torch.Tensor] = []
        normalization = (
            int(self.reliable.sum()),
            int((self.reliable[1:] & self.reliable[:-1]).sum()),
        )
        used = {event.event_id for event in matches.values()}
        for event in predicted:
            corresponding = next(
                (gt for gt in events if matches.get(gt.event_id) is event), None
            )
            required_eyes = (
                set()
                if corresponding is None
                else {eye.eye for eye in corresponding.eyes}
            )
            for eye in event.eyes:
                if not eye.hard or (
                    event.event_id in used and eye.eye in required_eyes
                ):
                    continue
                if any(a <= event.representative < b for a, b in ignored_ranges):
                    continue
                side = eye.eye
                mask = valid & (frame_axis >= eye.start) & (frame_axis <= eye.end)
                background_mask[mask, side] = False
                local = truth[:, side].clone()
                for gt_event in events:
                    gt_eye = next(
                        (item for item in gt_event.eyes if item.eye == side), None
                    )
                    if gt_eye is not None:
                        local[gt_eye.start : gt_eye.end + 1] = torch.linspace(
                            gt_eye.baseline,
                            gt_eye.post_baseline,
                            gt_eye.end - gt_eye.start + 1,
                            dtype=pred.dtype,
                        )
                extras.append(
                    self._curve_error(pred[:, side], local, mask, fw, pw, normalization)
                )
        background = torch.stack(
            [
                self._curve_error(
                    pred[:, eye],
                    truth[:, eye],
                    background_mask[:, eye],
                    background_weights[:, eye]
                    if fw is None
                    else fw * background_weights[:, eye],
                    torch.minimum(
                        background_weights[1:, eye], background_weights[:-1, eye]
                    )
                    if pw is None
                    else pw
                    * torch.minimum(
                        background_weights[1:, eye], background_weights[:-1, eye]
                    ),
                    (int(self.anchor_mask[:, eye].sum()), normalization[1]),
                    self.anchor_mask[:, eye],
                )
                for eye in range(2)
            ]
        ).mean()
        # 源事件平均分母固定，独立窗口分摊后相加不会重复增加事件权重。
        denominator = max(1, sum(event.complete for event in self.events))
        action = sum(all_action, zero) / denominator
        timing = sum(all_timing, zero) / denominator
        interaction = sum(all_interaction, zero) / denominator
        duration = sum(all_duration, zero) / denominator
        fill_component = sum(all_fill, zero) / denominator
        extra = sum(extras, zero) / len(self.indices)
        total = (
            float(self.settings["action_weight"]) * action
            + float(self.settings["timing_weight"]) * timing
            + float(self.settings["interaction_weight"]) * interaction
            + background
            + extra
        )
        hard_missed = len(events) - len(hard_matches)
        count_value = (
            float(self.settings["count_base"])
            ** abs(len(hard_predictions) - len(events))
            - 1
            + float(self.settings["miss_penalty"]) * hard_missed
        )
        discrete_count = zero + (count_value if available.any() else 0.0)
        rank_score = discrete_count + float(
            self.settings["rank_quality_weight"]
        ) * total / (1 + total)
        self.last_diagnostics = {
            "source_fingerprint": self.source_fingerprint,
            "matches": records,
            "predicted_events": [event.to_dict() for event in predicted],
            "hard_count": len(hard_predictions),
            "hard_missed": hard_missed,
            "soft_matched": len(matches),
            "conflicts": conflicts,
            "observed_frames": int(observed.sum()),
            "reliable_frames": int(available.sum()),
            "background_positions": int(background_mask.sum()),
            "background_anchor_positions": int(
                (background_mask & self.anchor_mask).sum()
            ),
            "gradient_contract": "detached topology with straight-through transport tangents",
        }
        return {
            "total": total,
            "action": action,
            "timing": timing,
            "interaction": interaction,
            "background": background,
            "extra": extra,
            "duration": duration,
            "fill": fill_component,
            "discrete_count": discrete_count,
            "rank_score": rank_score,
        }
