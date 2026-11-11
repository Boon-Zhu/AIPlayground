"""v3 源窗口计划：已观察支持超长的完整或不完整 GT 均隔离。"""

from __future__ import annotations

from typing import Sequence

from scripts.experiments.blink_candidate_v2.windows import (
    BlinkWindowPlan,
    EventSupport,
    IsolatedWindow,
    PlannedWindow,
    UncoveredEvent,
)


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _intersects(start: int, end: int, event: EventSupport) -> bool:
    return start < event.end_frame and event.start_frame < end


def _contains(start: int, end: int, event: EventSupport) -> bool:
    return start <= event.start_frame and event.end_frame <= end


def _validate_events(
    events: Sequence[EventSupport], frame_count: int
) -> tuple[EventSupport, ...]:
    event_ids: set[str] = set()
    for event in events:
        if not isinstance(event, EventSupport):
            raise ValueError("events must contain EventSupport records")
        if not isinstance(event.event_id, str) or not event.event_id.strip():
            raise ValueError("event_id must be a nonempty string")
        if event.event_id in event_ids:
            raise ValueError(f"duplicate event_id: {event.event_id}")
        event_ids.add(event.event_id)
        if (
            isinstance(event.start_frame, bool)
            or isinstance(event.end_frame, bool)
            or not isinstance(event.start_frame, int)
            or not isinstance(event.end_frame, int)
            or not 0 <= event.start_frame < event.end_frame <= frame_count
        ):
            raise ValueError(f"invalid source support: {event.event_id}")
        if not isinstance(event.complete, bool):
            raise ValueError("complete must be bool")
    return tuple(sorted(events, key=lambda event: (event.start_frame, event.event_id)))


def plan_blink_windows(
    frame_count: int,
    events: Sequence[EventSupport],
    window_length: int,
    stride: int,
    alignment: int,
) -> BlinkWindowPlan:
    """规划独立源坐标窗口，并归一完整事件、局部帧与相邻 pair 的重复覆盖。

    已观察支持长度超过 ``window_length`` 的真实事件触发隔离，不因
    最终恢复未知而豁免。事件完整性元数据保持原样。先保留
    合法规则窗口，再为未覆盖完整事件补充可行对齐窗口。源尾可使用不足
    ``window_length`` 的真实帧；其余 padding 不进入支持范围或归约分母。
    窗口之间没有预测共享或拼接，事件标识始终保持源片段身份。
    """
    for value, name in (
        (frame_count, "frame_count"),
        (window_length, "window_length"),
        (stride, "stride"),
        (alignment, "alignment"),
    ):
        _positive_integer(value, name)
    if window_length % alignment or stride % alignment:
        raise ValueError("window_length and stride must respect alignment")
    source_events = _validate_events(events, frame_count)
    isolated = tuple(
        event
        for event in source_events
        if event.end_frame - event.start_frame > window_length
    )
    isolated_ids = {event.event_id for event in isolated}
    if frame_count < window_length:
        regular_starts = [0]
    else:
        regular_starts = list(range(0, frame_count - window_length + 1, stride))
        tail = frame_count - window_length
        regular_starts.append(tail - tail % alignment)

    starts: dict[int, bool] = {}
    removed: list[IsolatedWindow] = []
    for start in sorted(set(regular_starts)):
        end = min(start + window_length, frame_count)
        collisions = tuple(
            event.event_id for event in isolated if _intersects(start, end, event)
        )
        if collisions:
            removed.append(IsolatedWindow(start, end, collisions))
        else:
            starts[start] = False

    uncovered: list[UncoveredEvent] = []
    for event in source_events:
        if not event.complete or event.event_id in isolated_ids:
            continue
        if any(
            _contains(start, min(start + window_length, frame_count), event)
            for start in starts
        ):
            continue
        lower = max(0, event.end_frame - window_length)
        upper = event.start_frame
        first = ((lower + alignment - 1) // alignment) * alignment
        candidates = list(range(first, upper + 1, alignment))
        allowed = [
            start
            for start in candidates
            if not any(
                _intersects(start, min(start + window_length, frame_count), other)
                for other in isolated
            )
        ]
        if not allowed:
            uncovered.append(
                UncoveredEvent(
                    event.event_id,
                    "isolation_conflict" if candidates else "alignment_uncoverable",
                )
            )
            continue
        # 对称上下文仅用于确定性选窗，不改变事件时刻或匹配窗口。
        middle_start_twice = event.start_frame + event.end_frame - window_length
        selected = min(
            allowed, key=lambda start: (abs(2 * start - middle_start_twice), start)
        )
        starts[selected] = True

    ordered_starts = sorted(starts)
    frame_counts = [0] * frame_count
    pair_counts = [0] * max(0, frame_count - 1)
    complete_counts: dict[str, int] = {}
    for start in ordered_starts:
        end = min(start + window_length, frame_count)
        for frame in range(start, end):
            frame_counts[frame] += 1
        for frame in range(start, end - 1):
            pair_counts[frame] += 1
        for event in source_events:
            if event.complete and _contains(start, end, event):
                complete_counts[event.event_id] = (
                    complete_counts.get(event.event_id, 0) + 1
                )

    windows: list[PlannedWindow] = []
    for start in ordered_starts:
        end = min(start + window_length, frame_count)
        weights = tuple(
            (event.event_id, 1.0 / complete_counts[event.event_id])
            for event in source_events
            if event.complete and _contains(start, end, event)
        )
        partial = tuple(
            event.event_id
            for event in source_events
            if _intersects(start, end, event)
            and (not event.complete or not _contains(start, end, event))
        )
        windows.append(
            PlannedWindow(
                start_frame=start,
                end_frame=end,
                supplemental=starts[start],
                event_weights=weights,
                partial_event_ids=partial,
                frame_weights=tuple(1.0 / frame_counts[t] for t in range(start, end)),
                pair_weights=tuple(1.0 / pair_counts[t] for t in range(start, end - 1)),
            )
        )
    return BlinkWindowPlan(
        frame_count=frame_count,
        window_length=window_length,
        alignment=alignment,
        windows=tuple(windows),
        isolated_events=isolated,
        isolated_windows=tuple(removed),
        uncovered_events=tuple(uncovered),
    )
