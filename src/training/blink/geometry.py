"""眨眼候选的源坐标几何；拓扑控制与可微优化明确分开。

局部基线与分段规则是待人工核实的原型启发式，不输出人工标签。
可靠性只能由 GT 证据提供，未知区间不会被插值跨越。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class EyeGeometry:
    """一眼的一次闭合过程；end 为恢复状态帧而非半开端点。"""

    eye: int
    start: int
    peak_start: int
    peak_end: int
    end: int
    baseline: float
    post_baseline: float
    peak: float
    start_known: bool
    end_known: bool
    signal_confidence: float
    start_confidence: float
    end_confidence: float
    hard: bool

    @property
    def representative(self) -> float:
        return (self.peak_start + self.peak_end) / 2.0

    @property
    def complete(self) -> bool:
        return self.start_known and self.end_known


@dataclass(frozen=True)
class EventGeometry:
    """已做双眼配对的一次事件，身份不依赖匹配窗口编号。"""

    event_id: str
    eyes: tuple[EyeGeometry, ...]
    representative: float
    match_start: float
    match_end: float

    @property
    def start(self) -> int:
        return min(eye.start for eye in self.eyes)

    @property
    def end(self) -> int:
        return max(eye.end for eye in self.eyes)

    @property
    def complete(self) -> bool:
        return all(eye.complete for eye in self.eyes)

    @property
    def hard(self) -> bool:
        return any(eye.hard for eye in self.eyes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {
            "start": self.start,
            "end": self.end,
            "complete": self.complete,
            "hard": self.hard,
        }


def smoothstep(value: float) -> float:
    """单位区间三次插值，端点斜率为零。"""
    x = float(np.clip(value, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """返回布尔序列的半开连续区间。"""
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return [
        (int(start), int(end))
        for start, end in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        )
    ]


def _eye_processes(
    values: np.ndarray,
    reliable: np.ndarray,
    eye: int,
    settings: Mapping[str, Any],
) -> list[EyeGeometry]:
    prominence = float(settings["candidate_prominence"])
    atol = float(settings["baseline_atol"])
    plateau_atol = float(settings["plateau_atol"])
    threshold = float(settings["close_threshold"])
    margin = int(settings["evidence_margin_frames"])
    result: list[EyeGeometry] = []
    for block_start, block_end in true_runs(reliable):
        block = values[block_start:block_end]
        hard_runs = [
            (int(a + block_start), int(b + block_start))
            for a, b in true_runs(block >= threshold)
        ]
        segments = [(a, b, True) for a, b in hard_runs]
        peaks, properties = find_peaks(block, prominence=prominence, plateau_size=True)
        for i, peak_index in enumerate(peaks):
            peak_frame = int(peak_index + block_start)
            if values[peak_frame] >= threshold:
                continue
            segments.append(
                (
                    int(properties["left_edges"][i] + block_start),
                    int(properties["right_edges"][i] + block_start + 1),
                    False,
                )
            )
        # 低幅度动作已有闭合但尚未恢复，find_peaks 不会返回片尾峰。
        if len(block) > 1 and block[-1] < threshold:
            top = float(block[-1])
            plateau = block_end - 1
            while (
                plateau > block_start and abs(values[plateau - 1] - top) <= plateau_atol
            ):
                plateau -= 1
            if (
                plateau > block_start
                and top - float(values[plateau - 1]) > plateau_atol
            ):
                segments.append((plateau, block_end, False))
        block_processes: list[EyeGeometry] = []
        for left, right, hard in sorted(segments, key=lambda x: (not x[2], x[0])):
            peak = float(values[left:right].max())
            maximum = (
                np.flatnonzero(np.abs(values[left:right] - peak) <= plateau_atol) + left
            )
            peak_start = int(maximum[0])
            peak_end = peak_start
            while (
                peak_end + 1 < right
                and abs(values[peak_end + 1] - peak) <= plateau_atol
            ):
                peak_end += 1
            cutoff = threshold if hard else peak - prominence
            start, end = left, right - 1
            start_known = end_known = False
            # 最近局部稳定的低闭合状态；前后基线允许不同。
            for index in range(left - 1, block_start - 1, -1):
                before = values[max(block_start, index - margin) : index + 1]
                if (
                    values[index] < cutoff
                    and len(before) > margin
                    and np.ptp(before) <= atol
                ):
                    start, start_known = index, True
                    break
                start = index
                if index < left - 1 and values[index] >= threshold:
                    break
            for index in range(right, block_end):
                after = values[index : min(block_end, index + margin + 1)]
                if (
                    values[index] < cutoff
                    and len(after) > margin
                    and np.ptp(after) <= atol
                ):
                    end, end_known = index, True
                    break
                end = index
                if index > right and values[index] >= threshold:
                    break
            if start == 0 and not settings["source_start_known"]:
                start_known = False
            if end == len(values) - 1 and not settings["source_end_known"]:
                end_known = False
            before = values[max(block_start, start - margin) : start + 1]
            after = values[end : min(block_end, end + margin + 1)]
            baseline = float(np.mean(before))
            post_baseline = float(np.mean(after))
            if not hard and peak - min(baseline, post_baseline) <= prominence:
                continue
            if not hard and any(
                process.start <= peak_start <= process.end
                for process in block_processes
                if process.hard
            ):
                continue
            if not hard and any(
                process.start == start and process.end == end
                for process in block_processes
            ):
                continue
            signal = smoothstep((peak - baseline - prominence) / prominence)
            if hard and not start_known:
                # 明确闭眼但起点不可见仍是不完整动作，不能因无上升沿免罚。
                signal = 1.0
            start_confidence = (
                smoothstep(1.0 - abs(float(values[start]) - baseline) / atol)
                * smoothstep(1.0 - float(np.ptp(before)) / atol)
                if start_known
                else 0.0
            )
            end_confidence = (
                smoothstep(1.0 - abs(float(values[end]) - post_baseline) / atol)
                * smoothstep(1.0 - float(np.ptp(after)) / atol)
                if end_known
                else 0.0
            )
            block_processes.append(
                EyeGeometry(
                    eye=eye,
                    start=start,
                    peak_start=peak_start,
                    peak_end=peak_end,
                    end=end,
                    baseline=baseline,
                    post_baseline=post_baseline,
                    peak=peak,
                    start_known=start_known,
                    end_known=end_known,
                    signal_confidence=signal,
                    start_confidence=start_confidence,
                    end_confidence=end_confidence,
                    hard=hard,
                )
            )
        result.extend(block_processes)
    return result


def detect_events(
    values: np.ndarray,
    reliable: np.ndarray,
    settings: Mapping[str, Any],
    *,
    hard_only: bool,
    prefix: str,
) -> tuple[EventGeometry, ...]:
    """从可靠源坐标提取过程并配对；GT 用 hard_only，预测保留弱动作。"""
    per_eye = [
        _eye_processes(values[:, eye], reliable, eye, settings) for eye in range(2)
    ]
    if hard_only:
        per_eye = [[eye for eye in group if eye.hard] for group in per_eye]
    tolerance = float(settings["pair_tolerance_frames"])
    used: set[int] = set()
    pairs: list[tuple[EyeGeometry, ...]] = []
    for left in per_eye[0]:
        candidates = [
            (abs(left.representative - right.representative), right.representative, i)
            for i, right in enumerate(per_eye[1])
            if i not in used
            and abs(left.representative - right.representative) <= tolerance
        ]
        if candidates:
            index = min(candidates)[2]
            used.add(index)
            pairs.append((left, per_eye[1][index]))
        else:
            pairs.append((left,))
    pairs.extend((right,) for i, right in enumerate(per_eye[1]) if i not in used)
    pairs.sort(
        key=lambda pair: (np.mean([eye.representative for eye in pair]), pair[0].eye)
    )
    representatives = [
        float(np.mean([eye.representative for eye in pair])) for pair in pairs
    ]
    return tuple(
        EventGeometry(
            event_id=f"{prefix}_{i}",
            eyes=pair,
            representative=representatives[i],
            match_start=(representatives[i - 1] + representatives[i]) / 2 if i else 0.0,
            match_end=(representatives[i] + representatives[i + 1]) / 2
            if i + 1 < len(pairs)
            else float(len(values)),
        )
        for i, pair in enumerate(pairs)
    )


def match_events(
    truth: tuple[EventGeometry, ...], prediction: tuple[EventGeometry, ...]
) -> dict[str, EventGeometry]:
    """同窗最近、同距较早；事件身份至多消费一次。"""
    used: set[str] = set()
    matches: dict[str, EventGeometry] = {}
    for event in truth:
        candidates = [
            value
            for value in prediction
            if value.event_id not in used
            and event.match_start <= value.representative < event.match_end
        ]
        if candidates:
            selected = min(
                candidates,
                key=lambda value: (
                    abs(value.representative - event.representative),
                    value.representative,
                    value.event_id,
                ),
            )
            matches[event.event_id] = selected
            used.add(selected.event_id)
    return matches
