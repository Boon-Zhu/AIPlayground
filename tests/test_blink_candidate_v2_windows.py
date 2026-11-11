"""源坐标窗口覆盖、超长隔离及独立监督归权的语义反例。"""

from __future__ import annotations

import json

import pytest

from scripts.experiments.blink_candidate_v2.windows import (
    BlinkWindowPlan,
    EventSupport,
    plan_blink_windows,
)


def _coverage_totals(plan: BlinkWindowPlan) -> tuple[list[float], list[float]]:
    frames = [0.0] * plan.frame_count
    pairs = [0.0] * (plan.frame_count - 1)
    for window in plan.windows:
        for offset, weight in enumerate(window.frame_weights):
            frames[window.start_frame + offset] += weight
        for offset, weight in enumerate(window.pair_weights):
            pairs[window.start_frame + offset] += weight
    return frames, pairs


def test_adds_complete_event_window_without_cutting_to_matching_window() -> None:
    """支持区间比规则窗交集长时补窗，不拆成两个半事件。"""
    plan = plan_blink_windows(210, [EventSupport("source:blink:0", 40, 125)], 90, 45, 3)

    complete = [window for window in plan.windows if window.event_weights]
    assert plan.coverage_complete
    assert len(complete) == 1
    assert complete[0].supplemental
    assert complete[0].start_frame <= 40 < 125 <= complete[0].end_frame
    assert complete[0].start_frame % 3 == 0
    assert complete[0].event_weights == (("source:blink:0", 1.0),)
    partial = [window for window in plan.windows if window.partial_event_ids]
    assert partial
    assert all(not window.event_weights for window in partial)


def test_existing_complete_windows_share_one_event_weight() -> None:
    plan = plan_blink_windows(180, [EventSupport("shared", 60, 75)], 90, 45, 3)

    weights = [dict(window.event_weights).get("shared", 0.0) for window in plan.windows]
    assert weights == [0.5, 0.5, 0.0]
    assert sum(weights) == pytest.approx(1.0)
    assert not any(window.supplemental for window in plan.windows)


def test_frame_and_pair_weights_normalize_independently() -> None:
    plan = plan_blink_windows(180, [EventSupport("shared", 60, 75)], 90, 45, 3)
    frame_totals, pair_totals = _coverage_totals(plan)

    assert frame_totals == pytest.approx([1.0] * 180)
    assert pair_totals == pytest.approx([1.0] * 179)
    first = plan.windows[0]
    assert first.frame_weights[-1] == pytest.approx(0.5)
    # The pair crossing 89 -> 90 is absent from the first independent prediction.
    assert len(first.pair_weights) == 89
    assert dict(first.event_weights)["shared"] == pytest.approx(0.5)


def test_long_event_isolates_intersecting_windows_and_preserves_other_events() -> None:
    plan = plan_blink_windows(
        300,
        [EventSupport("long", 100, 201), EventSupport("normal", 250, 280)],
        90,
        45,
        3,
    )

    assert [event.event_id for event in plan.isolated_events] == ["long"]
    assert [(window.start_frame, window.end_frame) for window in plan.windows] == [
        (0, 90),
        (210, 300),
    ]
    assert len(plan.isolated_windows) == 4
    assert all(window.event_ids == ("long",) for window in plan.isolated_windows)
    assert plan.windows[-1].event_weights == (("normal", 1.0),)
    frames, pairs = _coverage_totals(plan)
    assert frames[100:201] == [0.0] * 101
    assert pairs[99:201] == [0.0] * 102
    assert frames[:90] == [1.0] * 90
    assert frames[210:] == [1.0] * 90
    assert plan.coverage_complete


def test_short_event_blocked_by_isolation_reports_failure_instead_of_training_partial() -> (
    None
):
    plan = plan_blink_windows(
        300,
        [EventSupport("long", 100, 201), EventSupport("overlap", 95, 105)],
        90,
        45,
        3,
    )

    assert not plan.coverage_complete
    assert len(plan.uncovered_events) == 1
    assert plan.uncovered_events[0].event_id == "overlap"
    assert plan.uncovered_events[0].reason == "isolation_conflict"
    assert all(not window.event_weights for window in plan.windows)


def test_independent_event_near_isolation_can_receive_safe_supplemental_window() -> (
    None
):
    plan = plan_blink_windows(
        300,
        [EventSupport("long", 100, 201), EventSupport("after", 205, 220)],
        90,
        45,
        3,
    )

    assert plan.coverage_complete
    event_windows = [window for window in plan.windows if window.event_weights]
    assert len(event_windows) == 1
    assert event_windows[0].start_frame == 201
    assert event_windows[0].supplemental
    assert event_windows[0].event_weights == (("after", 1.0),)


def test_alignment_can_make_non_long_event_uncoverable() -> None:
    plan = plan_blink_windows(180, [EventSupport("unaligned", 40, 130)], 90, 45, 3)

    assert not plan.coverage_complete
    assert not plan.isolated_events
    assert plan.uncovered_events[0].reason == "alignment_uncoverable"
    assert all(not window.event_weights for window in plan.windows)


def test_aligned_event_exactly_window_length_is_not_isolated() -> None:
    plan = plan_blink_windows(180, [EventSupport("exact", 39, 129)], 90, 45, 3)

    assert plan.coverage_complete
    assert not plan.isolated_events
    event_window = next(window for window in plan.windows if window.event_weights)
    assert (event_window.start_frame, event_window.end_frame) == (39, 129)


def test_source_tail_event_is_covered_with_real_frames_only() -> None:
    plan = plan_blink_windows(227, [EventSupport("tail", 220, 227)], 90, 45, 3)

    assert plan.coverage_complete
    event_window = next(window for window in plan.windows if window.event_weights)
    assert event_window.start_frame % 3 == 0
    assert event_window.end_frame == 227
    assert len(event_window.frame_weights) == 227 - event_window.start_frame
    assert len(event_window.pair_weights) == len(event_window.frame_weights) - 1
    assert len(event_window.frame_weights) < 90
    assert all(window.end_frame <= 227 for window in plan.windows)


def test_short_source_uses_one_real_range_without_padding_evidence() -> None:
    plan = plan_blink_windows(17, [EventSupport("short", 2, 15)], 90, 45, 3)

    assert len(plan.windows) == 1
    window = plan.windows[0]
    assert (window.start_frame, window.end_frame) == (0, 17)
    assert window.frame_weights == (1.0,) * 17
    assert window.pair_weights == (1.0,) * 16
    assert window.event_weights == (("short", 1.0),)


def test_one_frame_source_has_no_pair_or_false_event() -> None:
    plan = plan_blink_windows(1, [], 90, 45, 3)

    assert len(plan.windows) == 1
    assert plan.windows[0].frame_weights == (1.0,)
    assert plan.windows[0].pair_weights == ()
    assert plan.windows[0].event_weights == ()


def test_unknown_process_is_neither_complete_nor_isolated_for_visible_length() -> None:
    plan = plan_blink_windows(
        200, [EventSupport("unknown", 5, 160, complete=False)], 90, 45, 3
    )

    assert not plan.isolated_events
    assert not plan.uncovered_events
    assert plan.windows
    assert all(not window.event_weights for window in plan.windows)
    assert all("unknown" in window.partial_event_ids for window in plan.windows)


def test_all_isolated_produces_no_training_windows() -> None:
    plan = plan_blink_windows(120, [EventSupport("long", 0, 120)], 90, 45, 3)

    assert plan.windows == ()
    assert len(plan.isolated_events) == 1
    assert len(plan.isolated_windows) == 2
    assert plan.coverage_complete  # Excluded is different from uncovered or trainable.


def test_duplicate_event_identity_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate event_id"):
        plan_blink_windows(
            120, [EventSupport("same", 1, 4), EventSupport("same", 40, 45)], 90, 45, 3
        )


@pytest.mark.parametrize(
    "events",
    [
        [EventSupport("outside", -1, 4)],
        [EventSupport("outside", 1, 121)],
        [EventSupport("empty", 4, 4)],
        [EventSupport("", 1, 4)],
    ],
)
def test_invalid_source_support_is_rejected(events: list[EventSupport]) -> None:
    with pytest.raises(ValueError):
        plan_blink_windows(120, events, 90, 45, 3)


@pytest.mark.parametrize(
    ("frame_count", "window_length", "stride", "alignment"),
    [
        (0, 90, 45, 3),
        (120, 0, 45, 3),
        (120, 90, 0, 3),
        (120, 90, 45, 0),
        (120, 89, 45, 3),
        (120, 90, 44, 3),
        (True, 90, 45, 3),
    ],
)
def test_invalid_window_parameters_rejected(
    frame_count: int, window_length: int, stride: int, alignment: int
) -> None:
    with pytest.raises(ValueError):
        plan_blink_windows(frame_count, [], window_length, stride, alignment)


def test_input_order_does_not_change_plan_or_identity_and_records_serialize() -> None:
    events = [EventSupport("second", 100, 110), EventSupport("first", 10, 20)]
    plan = plan_blink_windows(180, events, 90, 45, 3)
    reverse_plan = plan_blink_windows(180, list(reversed(events)), 90, 45, 3)

    assert plan == reverse_plan
    assert json.loads(json.dumps(plan.to_dict()))["coverage_complete"] is True
