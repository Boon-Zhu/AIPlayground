"""v4 固定真值原时间候选；一般位置覆盖隔离后的全部可靠帧。"""

from __future__ import annotations

import hashlib
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.training.blink.geometry import detect_events
from src.training.blink.window_types import EventSupport
from src.blendshape import BLENDSHAPE_NAMES, N_BLENDSHAPE
from src.data.missing_evidence import EvidenceStatus


class BlinkDenseOriginalTimeCandidate:
    """一次建立源参照；一般全帧位置／变化与完整事件共同使用固定 GT。"""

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
        evidence = tuple(EvidenceStatus(value) for value in statuses)
        self.settings = MappingProxyType(dict(settings))
        self._validate_settings()
        self.frame_count = len(truth)
        self.indices = [
            BLENDSHAPE_NAMES.index(name) for name in ("eyeBlinkLeft", "eyeBlinkRight")
        ]
        self.truth = truth[:, self.indices].astype(np.float64, copy=True)
        self.truth.setflags(write=False)
        reliable = np.asarray([x == EvidenceStatus.RELIABLE for x in evidence])
        self.original_reliable = reliable.copy()
        self.original_reliable.setflags(write=False)
        self.events = detect_events(
            self.truth, reliable, self.settings, hard_only=True, prefix="gt"
        )
        margin = int(self.settings["evidence_margin_frames"])
        self._supports = tuple(
            EventSupport(
                event.event_id,
                max(0, event.start - margin),
                min(self.frame_count, event.end + margin + 1),
                complete=event.complete,
            )
            for event in self.events
        )
        maximum = int(self.settings["max_event_support_frames"])
        self.isolated_supports = tuple(
            support
            for support in self._supports
            if support.end_frame - support.start_frame > maximum
        )
        for support in self.isolated_supports:
            reliable[support.start_frame : support.end_frame] = False
        self.reliable = reliable
        self.reliable.setflags(write=False)
        support_by_id = {support.event_id: support for support in self._supports}
        self.trainable_events = tuple(
            event
            for event in self.events
            if event.complete
            and not any(
                support_by_id[event.event_id].start_frame < isolated.end_frame
                and isolated.start_frame < support_by_id[event.event_id].end_frame
                for isolated in self.isolated_supports
            )
        )
        self.position_mask = torch.tensor(self.reliable.copy())[:, None].expand(-1, 2)
        self._event_masks: dict[str, tuple[tuple[int, torch.Tensor], ...]] = {}
        for event in self.trainable_events:
            masks: list[tuple[int, torch.Tensor]] = []
            for eye in event.eyes:
                mask = np.zeros(self.frame_count, dtype=bool)
                mask[
                    max(0, eye.start - margin) : min(
                        self.frame_count, eye.end + margin + 1
                    )
                ] = True
                masks.append((eye.eye, torch.tensor(mask & self.reliable)))
            self._event_masks[event.event_id] = tuple(masks)
        self.source_fingerprint = hashlib.sha256(
            np.ascontiguousarray(truth).tobytes()
            + "|".join(str(value.value) for value in evidence).encode()
        ).hexdigest()
        self.last_diagnostics: dict[str, Any] = {}

    def _validate_settings(self) -> None:
        positive = (
            "candidate_prominence",
            "baseline_atol",
            "amplitude_scale",
            "value_weight",
            "event_weight",
            "ordinary_weight",
            "miss_penalty",
        )
        nonnegative = ("residual_epsilon", "velocity_weight", "plateau_atol")
        for key in (*positive, *nonnegative):
            value = self.settings[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or (value <= 0 if key in positive else value < 0)
            ):
                raise ValueError(f"invalid setting {key}")
        for key in ("close_threshold", "rank_quality_weight"):
            value = self.settings[key]
            upper = 0.5 if key == "rank_quality_weight" else 1.0
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 < value < upper
            ):
                raise ValueError(f"invalid setting {key}")
        base = self.settings["count_base"]
        if isinstance(base, bool) or not math.isfinite(base) or base <= 1:
            raise ValueError("count_base must exceed one")
        for key in (
            "evidence_margin_frames",
            "max_event_support_frames",
        ):
            value = self.settings[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"invalid integer setting {key}")
        value = self.settings["pair_tolerance_frames"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("pair_tolerance_frames must be a nonnegative integer")
        for key in ("source_start_known", "source_end_known"):
            if not isinstance(self.settings[key], bool):
                raise ValueError(f"{key} must be bool")

    def event_supports(self) -> tuple[EventSupport, ...]:
        """包括超长和不完整 GT 支持，供计划器隔离／记录覆盖缺口。"""
        return self._supports

    def __call__(self, prediction: torch.Tensor) -> dict[str, torch.Tensor]:
        """评价完整源预测；超长 GT 隔离，预测不能自报未知。"""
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
        """独立窗口消费：一般项使用源分母，完整事件按计划权重分摊。"""
        length = len(prediction)
        if (
            isinstance(start_frame, bool)
            or not isinstance(start_frame, int)
            or prediction.ndim != 2
            or prediction.shape[1] != N_BLENDSHAPE
            or length < 1
            or start_frame < 0
            or start_frame + length > self.frame_count
        ):
            raise ValueError("invalid source window")
        end_frame = start_frame + length
        supports = {support.event_id: support for support in self._supports}
        for event_id, weight in event_weights.items():
            support = supports.get(event_id)
            if (
                event_id not in self._event_masks
                or support is None
                or isinstance(weight, bool)
                or not math.isfinite(weight)
                or not 0 < weight <= 1
                or support.start_frame < start_frame
                or support.end_frame > end_frame
            ):
                raise ValueError(
                    "event weight requires complete eligible source support"
                )
        fw = np.asarray(frame_weights, dtype=float)
        pw = np.asarray(pair_weights, dtype=float)
        if fw.shape != (length,) or pw.shape != (length - 1,):
            raise ValueError("window coverage weight shape mismatch")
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

    def _curve_terms(
        self,
        residual: torch.Tensor,
        position_mask: torch.Tensor,
        source_pair_mask: torch.Tensor,
        observed: torch.Tensor,
        frame_weights: torch.Tensor,
        pair_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        epsilon = float(self.settings["residual_epsilon"])
        scale = float(self.settings["amplitude_scale"])
        values = ((residual.abs() - epsilon).relu() / scale).square()
        changes = (
            ((residual[1:] - residual[:-1]).abs() - epsilon).relu() / scale
        ).square()
        observed_pairs = observed[1:] & observed[:-1]
        value = (values * frame_weights)[position_mask & observed].sum() / max(
            1, int(position_mask.sum())
        )
        velocity = (changes * pair_weights)[
            source_pair_mask & observed_pairs
        ].sum() / max(1, int(source_pair_mask.sum()))
        return value, velocity

    def _evaluate(
        self,
        prediction: torch.Tensor,
        observed: np.ndarray,
        event_weights: dict[str, float] | None = None,
        frame_weights: np.ndarray | None = None,
        pair_weights: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        if prediction.dtype not in (torch.float32, torch.float64):
            raise ValueError("blink supervision requires float32/float64")
        if not bool(torch.isfinite(prediction).all()) or bool(
            ((prediction < 0) | (prediction > 1)).any()
        ):
            raise ValueError("prediction must be finite and in [0,1]")
        pred = prediction[:, self.indices]
        truth = torch.tensor(self.truth.copy(), dtype=pred.dtype, device=pred.device)
        residual = pred - truth
        zero = pred.sum() * 0
        observed_tensor = torch.tensor(observed, device=pred.device)
        reliable = torch.tensor(self.reliable.copy(), device=pred.device)
        pair_mask = reliable[1:] & reliable[:-1]
        frames = (
            torch.ones(self.frame_count, dtype=pred.dtype, device=pred.device)
            if frame_weights is None
            else torch.tensor(frame_weights, dtype=pred.dtype, device=pred.device)
        )
        pairs = (
            torch.ones(
                max(0, self.frame_count - 1), dtype=pred.dtype, device=pred.device
            )
            if pair_weights is None
            else torch.tensor(pair_weights, dtype=pred.dtype, device=pred.device)
        )
        ordinary_terms = [
            self._curve_terms(
                residual[:, side],
                self.position_mask[:, side].to(pred.device) & reliable,
                pair_mask,
                observed_tensor,
                frames,
                pairs,
            )
            for side in range(2)
        ]
        ordinary_value = torch.stack([term[0] for term in ordinary_terms]).mean()
        ordinary_velocity = torch.stack([term[1] for term in ordinary_terms]).mean()
        event_values: list[torch.Tensor] = []
        event_velocities: list[torch.Tensor] = []
        active_events = tuple(
            event
            for event in self.trainable_events
            if event_weights is None or event.event_id in event_weights
        )
        # 事件由 1/N 完整覆盖权重归约，不再次乘一般 frame/pair 权重。
        unit_frames = torch.ones(self.frame_count, dtype=pred.dtype, device=pred.device)
        unit_pairs = torch.ones(
            max(0, self.frame_count - 1), dtype=pred.dtype, device=pred.device
        )
        for event in active_events:
            weight = 1.0 if event_weights is None else event_weights[event.event_id]
            terms = [
                self._curve_terms(
                    residual[:, side],
                    mask.to(pred.device),
                    (mask[1:] & mask[:-1]).to(pred.device),
                    observed_tensor,
                    unit_frames,
                    unit_pairs,
                )
                for side, mask in self._event_masks[event.event_id]
            ]
            event_values.append(
                torch.stack([term[0] for term in terms]).mean() * weight
            )
            event_velocities.append(
                torch.stack([term[1] for term in terms]).mean() * weight
            )
        denominator = max(1, len(self.trainable_events))
        event_value = sum(event_values, zero) / denominator
        event_velocity = sum(event_velocities, zero) / denominator
        value_weight = float(self.settings["value_weight"])
        velocity_weight = float(self.settings["velocity_weight"])
        event_loss = value_weight * event_value + velocity_weight * event_velocity
        ordinary = value_weight * ordinary_value + velocity_weight * ordinary_velocity
        total = (
            float(self.settings["event_weight"]) * event_loss
            + float(self.settings["ordinary_weight"]) * ordinary
        )
        return {
            "total": total,
            "event": event_loss,
            "ordinary": ordinary,
            "event_value": event_value,
            "event_velocity": event_velocity,
            "ordinary_value": ordinary_value,
            "ordinary_velocity": ordinary_velocity,
            "extra": zero,
        }
