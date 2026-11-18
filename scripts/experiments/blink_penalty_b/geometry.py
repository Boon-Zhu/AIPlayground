"""单阈值可靠闭合段、双眼配对与精确整体幅度平移状态。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class EyeClosure:
    """连续可靠区间中的单眼闭合段；end 是首次下穿或证据边界。"""

    eye: int
    start: int
    end: int
    peak_start: int
    peak_end: int
    block: int
    start_known: bool
    recovery_known: bool

    @property
    def representative(self) -> float:
        return (self.peak_start + self.peak_end) / 2

    @property
    def complete(self) -> bool:
        return self.start_known and self.recovery_known

    def record(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            representative_frame=self.representative,
            duration_frames=self.end - self.start if self.complete else None,
            observed_duration_lower_bound_frames=self.end - self.start,
            complete=self.complete,
        )
        return result


@dataclass(frozen=True)
class Event:
    """就近一对一配对的双眼或单眼眨眼事件。"""

    eyes: tuple[EyeClosure, ...]

    @property
    def representative(self) -> float:
        return sum(eye.representative for eye in self.eyes) / len(self.eyes)

    @property
    def start(self) -> int:
        return min(eye.start for eye in self.eyes)

    @property
    def end(self) -> int:
        return max(eye.end for eye in self.eyes)

    @property
    def complete(self) -> bool:
        return all(eye.complete for eye in self.eyes)

    def record(self, event_id: str) -> dict[str, Any]:
        return {
            "event_id": event_id,
            "start_frame": self.start,
            "end_frame": self.end,
            "representative_frame": self.representative,
            "complete": self.complete,
            "eyes": [eye.record() for eye in self.eyes],
        }


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """返回布尔掩码中所有左闭右开的连续 True 区间。"""
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return [
        (int(start), int(end))
        for start, end in zip(
            np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True
        )
    ]


def eye_closures(
    values: np.ndarray,
    reliable: np.ndarray,
    eye: int,
    settings: Mapping[str, Any],
    *,
    closed: np.ndarray | None = None,
) -> tuple[EyeClosure, ...]:
    """只在连续可靠块内检测；未知帧不能连接或完成动作。"""
    if closed is None:
        closed = values >= float(settings["close_threshold"])
    result: list[EyeClosure] = []
    for block, (block_start, block_end) in enumerate(runs(reliable)):
        for local_start, local_end in runs(closed[block_start:block_end]):
            start, end = block_start + local_start, block_start + local_end
            segment = values[start:end]
            maximum = float(segment.max())
            anchor = int(np.flatnonzero(segment == maximum)[0])
            near = np.isclose(
                segment, maximum, rtol=0.0, atol=float(settings["plateau_atol"])
            )
            left = right = anchor
            while left > 0 and near[left - 1]:
                left -= 1
            while right + 1 < len(segment) and near[right + 1]:
                right += 1
            result.append(
                EyeClosure(
                    eye=eye,
                    start=start,
                    end=end,
                    peak_start=start + left,
                    peak_end=start + right,
                    block=block,
                    start_known=start > block_start,
                    recovery_known=end < block_end,
                )
            )
    return tuple(result)


def pair_eyes(
    left: tuple[EyeClosure, ...],
    right: tuple[EyeClosure, ...],
    tolerance: float,
) -> tuple[tuple[Event, ...], bool]:
    """沿用左眼顺序就近配对；等距只生成诊断解释，同时标记歧义。"""
    used: set[int] = set()
    events: list[Event] = []
    ambiguous = False
    for closure in left:
        candidates = sorted(
            (abs(closure.representative - other.representative), index)
            for index, other in enumerate(right)
            if index not in used
            and closure.block == other.block
            and abs(closure.representative - other.representative) <= tolerance
        )
        if candidates:
            if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
                ambiguous = True
            index = candidates[0][1]
            used.add(index)
            events.append(Event((closure, right[index])))
        else:
            events.append(Event((closure,)))
    events.extend(Event((eye,)) for index, eye in enumerate(right) if index not in used)
    return tuple(sorted(events, key=lambda value: value.representative)), ambiguous


def detect_events(
    curve: np.ndarray, reliable: np.ndarray, settings: Mapping[str, Any]
) -> tuple[tuple[Event, ...], bool]:
    """以同一证据范围检测双眼事件。"""
    canonical = curve.astype(np.float32)
    return pair_eyes(
        eye_closures(canonical[:, 0], reliable, 0, settings),
        eye_closures(canonical[:, 1], reliable, 1, settings),
        float(settings["pair_tolerance_frames"]),
    )


def offset_states(
    values: np.ndarray,
    reliable: np.ndarray,
    eye: int,
    settings: Mapping[str, Any],
) -> list[tuple[Fraction, tuple[EyeClosure, ...]]]:
    """精确枚举阈值断点、端点和开区间的状态；不裁剪分析平移值域。

    每个二进制输入浮点值作为精确有理数参与阈值比较。整眼平移不改变
    幅值差及峰平台，因此仅 threshold-value 可改变闭合段/代表/配对。
    在这些断点之间整个离散结构恒定；不是有限网格近似。
    """
    values = values.astype(np.float32)
    threshold = Fraction(float(np.float32(settings["close_threshold"])))
    radius = Fraction(float(settings["count_shift_radius"]))
    samples = [Fraction(float(value)) for value in values]
    boundaries = sorted(
        {-radius, radius}
        | {
            threshold - value
            for value, usable in zip(samples, reliable, strict=True)
            if usable and -radius <= threshold - value <= radius
        }
    )
    offsets = sorted(
        set(boundaries)
        | {(left + right) / 2 for left, right in zip(boundaries, boundaries[1:])}
    )
    result: list[tuple[Fraction, tuple[EyeClosure, ...]]] = []
    seen: set[tuple[EyeClosure, ...]] = set()
    for offset in offsets:
        closed = np.asarray([value + offset >= threshold for value in samples])
        closures = eye_closures(values, reliable, eye, settings, closed=closed)
        if closures not in seen:
            seen.add(closures)
            result.append((offset, closures))
    return result


def audit_count(
    curve: np.ndarray,
    reliable: np.ndarray,
    gt_count: int,
    pred_count: int,
    settings: Mapping[str, Any],
    *,
    evidence_complete: bool,
    original_pairing_ambiguous: bool,
) -> dict[str, Any]:
    """计数相同不扰动；不同才联合检查两眼全部可行离散状态。"""
    result: dict[str, Any] = {
        "status": "insufficient_evidence",
        "checked": False,
        "certified": False,
        "raw_difference": pred_count - gt_count,
        "witness": None,
        "states_examined": 0,
        "total_joint_states": None,
        "method": "exact_threshold_partition_no_clipping",
        "input_precision": "float32_canonical_base_and_threshold",
        "shift_precision": "exact_rational_no_requantization",
    }
    if not evidence_complete:
        result["reason"] = "incomplete_gt_or_reliable_count_domain"
        return result
    if original_pairing_ambiguous:
        result.update(status="pending_review", reason="original_pairing_tie")
        return result
    if gt_count == pred_count:
        result.update(status="pass", reason="equal_count_skip_shift")
        return result
    left = offset_states(curve[:, 0], reliable, 0, settings)
    right = offset_states(curve[:, 1], reliable, 1, settings)
    result.update(checked=True, total_joint_states=len(left) * len(right))
    ambiguous_states = 0
    counts: set[int] = set()
    for left_offset, left_closures in left:
        for right_offset, right_closures in right:
            if result["states_examined"] >= int(settings["max_joint_states"]):
                result.update(
                    status="pending_review", reason="joint_state_budget_exhausted"
                )
                result["reachable_counts"] = sorted(counts)
                result["ambiguous_states"] = ambiguous_states
                return result
            events, ambiguous = pair_eyes(
                left_closures,
                right_closures,
                float(settings["pair_tolerance_frames"]),
            )
            result["states_examined"] += 1
            if ambiguous:
                ambiguous_states += 1
                continue
            counts.add(len(events))
            if len(events) == gt_count:
                result.update(
                    status="pending_review",
                    certified=True,
                    reason="equal_count_shift_exists",
                    witness={
                        "left_offset": float(left_offset),
                        "right_offset": float(right_offset),
                        "left_offset_exact": str(left_offset),
                        "right_offset_exact": str(right_offset),
                        "event_count": len(events),
                    },
                    reachable_counts=sorted(counts),
                    ambiguous_states=ambiguous_states,
                )
                return result
    result.update(reachable_counts=sorted(counts), ambiguous_states=ambiguous_states)
    if ambiguous_states:
        result.update(status="pending_review", reason="pairing_tie_in_feasible_states")
    else:
        result.update(status="fail", certified=True, reason="equal_count_impossible")
    return result
