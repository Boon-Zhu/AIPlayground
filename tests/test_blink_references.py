"""眨眼源片段参照与窗口三态测试。

所有阈值和容差均是显式 ``TEST ONLY`` 合成值，不代表生产标定。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.blendshape import BLENDSHAPE_NAMES
from src.data.blink_references import (
    BLINK_REFERENCE_SCHEMA_VERSION,
    BlinkDetectionSettings,
    BlinkReferenceState,
    build_blink_window_reference,
    build_blink_source_reference,
    load_blink_source_reference,
    source_frame_to_window_frame,
    window_frame_to_source_frame,
    write_blink_source_reference,
)
from src.data.missing_evidence import EvidenceStatus


def _reliable_eyes(values_left: list[float], values_right: list[float]) -> np.ndarray:
    """构造只含两个眨眼通道的微型完整 52 维序列。"""
    assert len(values_left) == len(values_right)
    sequence = np.zeros((len(values_left), len(BLENDSHAPE_NAMES)), dtype=np.float32)
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[:, left] = np.asarray(values_left, dtype=np.float32)
    sequence[:, right] = np.asarray(values_right, dtype=np.float32)
    return sequence


def _test_only_settings() -> BlinkDetectionSettings:
    """显式合成判据：闭合 >= 0.8，平台差 <= 1e-6，双眼差 <= 1 帧。"""
    return BlinkDetectionSettings(
        close_threshold=0.8,
        pair_tolerance_frames=1,
        plateau_atol=1e-6,
        source_start_known=True,
        source_end_known=True,
    )


def test_paired_blink_uses_max_closure_platform_midpoint() -> None:
    """双眼平台重合时形成一个事件，代表时刻为平台中点。"""
    sequence = _reliable_eyes(
        [0.0, 0.0, 0.9, 0.9, 0.2, 0.0, 0.0],
        [0.0, 0.1, 0.9, 0.9, 0.1, 0.0, 0.0],
    )

    reference = build_blink_source_reference(
        clip_id="fixture_blink",
        sequence=sequence,
        evidence_statuses=[EvidenceStatus.RELIABLE] * sequence.shape[0],
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY fixture-blink-v1",
    )

    assert len(reference.events) == 1
    event = reference.events[0]
    assert event.representative_frame == pytest.approx(2.5)
    assert event.left is not None
    assert event.right is not None
    assert event.left.representative_frame == pytest.approx(2.5)
    assert event.right.representative_frame == pytest.approx(2.5)
    assert event.left.pre_state_frame == pytest.approx(1.0)
    assert event.left.post_state_frame == pytest.approx(4.0)
    assert event.start_frame == pytest.approx(2.0)
    assert event.end_frame == pytest.approx(4.0)
    assert event.duration_frames == pytest.approx(2.0)
    assert event.complete
    assert not event.unknown_attributes


def test_prediction_uses_same_max_closure_definition() -> None:
    """预测序列通过同一构建入口得到相同的平台中点规则。"""
    prediction = _reliable_eyes(
        [0.0, 0.0, 0.2, 0.7, 0.2, 0.0, 0.0],
        [0.0, 0.0, 0.1, 0.7, 0.2, 0.0, 0.0],
    )
    reference = build_blink_source_reference(
        clip_id="fixture_prediction",
        sequence=prediction,
        evidence_statuses=[EvidenceStatus.RELIABLE] * prediction.shape[0],
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.7,
            pair_tolerance_frames=1,
            plateau_atol=1e-6,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY fixture-prediction-v1",
    )

    assert len(reference.events) == 1
    assert reference.events[0].representative_frame == pytest.approx(3.0)


def test_single_eye_long_closure_and_matching_windows_keep_source_identity() -> None:
    """单眼事件保留，长闭眼不丢弃，匹配窗口按相邻代表时刻中点划分。"""
    sequence = _reliable_eyes(
        [0.0] * 20,
        [0.0] * 20,
    )
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[3:5, left] = 0.9
    sequence[4:6, right] = 0.9
    sequence[9, right] = 0.9
    sequence[14:18, left] = 0.9
    sequence[14:18, right] = 0.9

    reference = build_blink_source_reference(
        clip_id="fixture_mixed",
        sequence=sequence,
        evidence_statuses=[EvidenceStatus.RELIABLE] * sequence.shape[0],
        fps=10,
        settings=_test_only_settings(),
        rule_version="TEST ONLY fixture-blink-v2",
    )

    assert [event.event_id for event in reference.events] == [
        "fixture_mixed:blink:0000",
        "fixture_mixed:blink:0001",
        "fixture_mixed:blink:0002",
    ]
    paired, single, long = reference.events
    assert paired.left is not None and paired.right is not None
    assert single.left is None and single.right is not None
    assert single.right.eye == "eyeBlinkRight"
    assert long.duration_frames == pytest.approx(4.0)
    assert long.complete
    assert [
        (
            event.match_start_frame,
            event.match_end_frame,
        )
        for event in reference.events
    ] == pytest.approx(
        [
            (0.0, 6.5),
            (6.5, 12.25),
            (12.25, 20.0),
        ]
    )


def test_window_keeps_event_identity_and_masks_only_cropped_attributes() -> None:
    """窗口裁断恢复过程时只屏蔽对应属性，可靠峰与事件身份仍保留。"""
    sequence = _reliable_eyes([0.0] * 20, [0.0] * 20)
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[9, right] = 0.9
    statuses = [EvidenceStatus.RELIABLE] * 20
    source = build_blink_source_reference(
        clip_id="fixture_window",
        sequence=sequence,
        evidence_statuses=statuses,
        fps=10,
        settings=_test_only_settings(),
        rule_version="TEST ONLY fixture-window-v1",
    )

    first = build_blink_window_reference(
        source,
        evidence_statuses=statuses,
        start_frame=0,
        end_frame=10,
    )
    overlapping = build_blink_window_reference(
        source,
        evidence_statuses=statuses,
        start_frame=0,
        end_frame=13,
    )

    event_id = source.events[0].event_id
    assert first.right.event_ids == (event_id,)
    assert overlapping.right.event_ids == (event_id,)
    assert first.right.state == BlinkReferenceState.INCOMPLETE_OR_UNCERTAIN
    assert {"recovery", "duration"}.issubset(first.right.unknown_attributes)
    assert "closure_peak" not in first.right.unknown_attributes
    assert overlapping.right.state == BlinkReferenceState.COMPLETE
    assert first.left.state == BlinkReferenceState.EXPLICIT_NONE


def test_source_window_still_rejects_out_of_bounds_coordinates() -> None:
    """空的未知参照不改变已知源片段的窗口越界校验。"""
    sequence = _reliable_eyes([0.0] * 6, [0.0] * 6)
    statuses = [EvidenceStatus.RELIABLE] * 6
    source = build_blink_source_reference(
        clip_id="fixture_bounds",
        sequence=sequence,
        evidence_statuses=statuses,
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY fixture-bounds-v1",
    )
    for start, end in ((-1, 2), (5, 7), (6, 6)):
        with pytest.raises(ValueError, match="越出"):
            build_blink_window_reference(
                source, evidence_statuses=statuses, start_frame=start, end_frame=end
            )


def test_explicit_none_requires_reliable_local_evidence() -> None:
    """可靠的无闭合窗口才是明确无；含缺失帧时保持不完整或不确定。"""
    sequence = _reliable_eyes([0.0] * 6, [0.0] * 6)
    reliable = [EvidenceStatus.RELIABLE] * 6
    source = build_blink_source_reference(
        clip_id="fixture_none",
        sequence=sequence,
        evidence_statuses=reliable,
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY fixture-window-v2",
    )
    complete_none = build_blink_window_reference(
        source,
        evidence_statuses=reliable,
        start_frame=1,
        end_frame=5,
    )
    missing = [EvidenceStatus.RELIABLE] * 6
    missing[2] = EvidenceStatus.UNKNOWN
    source_missing = build_blink_source_reference(
        clip_id="fixture_none",
        sequence=sequence,
        evidence_statuses=missing,
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY",
    )
    uncertain = build_blink_window_reference(
        source_missing,
        evidence_statuses=missing,
        start_frame=1,
        end_frame=5,
    )

    assert complete_none.left.state == BlinkReferenceState.EXPLICIT_NONE
    assert complete_none.right.state == BlinkReferenceState.EXPLICIT_NONE
    assert uncertain.left.state == BlinkReferenceState.INCOMPLETE_OR_UNCERTAIN
    assert uncertain.right.state == BlinkReferenceState.INCOMPLETE_OR_UNCERTAIN
    assert uncertain.left.unknown_attributes == ("event_presence",)


def test_window_marks_unknown_event_attributes_but_keeps_reliable_peak() -> None:
    """事件内缺失只屏蔽受影响的峰值/过程属性，不把整个事件删掉。"""
    sequence = _reliable_eyes([0.0] * 8, [0.0] * 8)
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[3, left] = 0.9
    sequence[3, right] = 0.9
    reliable = [EvidenceStatus.RELIABLE] * 8
    source = build_blink_source_reference(
        clip_id="fixture_partial",
        sequence=sequence,
        evidence_statuses=reliable,
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY fixture-window-partial-v1",
    )
    partial = [EvidenceStatus.RELIABLE] * 8
    partial[2] = EvidenceStatus.UNKNOWN
    source = build_blink_source_reference(
        clip_id="fixture_partial",
        sequence=sequence,
        evidence_statuses=partial,
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY",
    )

    window = build_blink_window_reference(
        source,
        evidence_statuses=partial,
        start_frame=0,
        end_frame=8,
    )

    assert window.left.event_ids == (source.events[0].event_id,)
    assert window.right.event_ids == (source.events[0].event_id,)
    assert window.left.state == BlinkReferenceState.INCOMPLETE_OR_UNCERTAIN
    assert "eyeBlinkLeft.start" in source.events[0].unknown_attributes
    assert window.left.reliable_ranges == ((0, 2), (3, 8))


def test_unknown_inside_one_long_closure_does_not_split_event_identity() -> None:
    """同一持续闭眼内的未知帧只降低属性可信度，不制造多个事件。"""
    sequence = _reliable_eyes([0.0] * 10, [0.0] * 10)
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[3:7, left] = 0.9
    sequence[3:7, right] = 0.9
    statuses = [EvidenceStatus.RELIABLE] * 10
    statuses[5] = EvidenceStatus.UNKNOWN

    reference = build_blink_source_reference(
        clip_id="fixture_unknown_inside",
        sequence=sequence,
        evidence_statuses=statuses,
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY fixture-unknown-inside-v1",
    )

    assert len(reference.events) == 1
    event = reference.events[0]
    assert not event.complete
    assert event.left is not None
    assert "eyeBlinkLeft.process" in event.unknown_attributes
    assert event.left.platform_end_frame == 4.0


def test_source_crop_keeps_visible_peak_but_masks_unknown_start_and_duration() -> None:
    """源切片截断只屏蔽不可知起止属性，可靠闭合峰仍保留。"""
    sequence = _reliable_eyes([0.0] * 8, [0.0] * 8)
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[0:3, left] = 0.9
    sequence[0:3, right] = 0.9

    reference = build_blink_source_reference(
        clip_id="fixture_cropped",
        sequence=sequence,
        evidence_statuses=[EvidenceStatus.RELIABLE] * 8,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=1e-6,
            source_start_known=False,
            source_end_known=True,
        ),
        rule_version="TEST ONLY fixture-cropped-v1",
    )

    event = reference.events[0]
    assert not event.complete
    assert event.representative_frame == pytest.approx(1.0)
    assert "eyeBlinkLeft.start" in event.unknown_attributes
    assert "eyeBlinkLeft.duration" in event.unknown_attributes
    assert "eyeBlinkLeft.closure_peak" not in event.unknown_attributes


def test_exact_midpoint_belongs_to_later_matching_window() -> None:
    """代表时刻等于相邻事件中点时，以左闭右开规则归后续事件。"""
    sequence = _reliable_eyes([0.0] * 8, [0.0] * 8)
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    sequence[3, left] = 0.9
    sequence[5, left] = 0.9
    reference = build_blink_source_reference(
        clip_id="fixture_midpoint",
        sequence=sequence,
        evidence_statuses=[EvidenceStatus.RELIABLE] * 8,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=0,
            plateau_atol=1e-6,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY fixture-midpoint-v1",
    )

    assert [
        (event.match_start_frame, event.match_end_frame) for event in reference.events
    ] == pytest.approx([(0.0, 4.0), (4.0, 8.0)])


def test_source_reference_roundtrip_preserves_identity_and_coordinates(
    tmp_path: Path,
) -> None:
    """sidecar 与坐标映射往返后保留事件身份和源片段时间。"""
    sequence = _reliable_eyes([0.0] * 12, [0.0] * 12)
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[7, right] = 0.9
    source = build_blink_source_reference(
        clip_id="fixture_roundtrip",
        sequence=sequence,
        evidence_statuses=[EvidenceStatus.RELIABLE] * 12,
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY fixture-roundtrip-v1",
    )
    path = write_blink_source_reference(
        tmp_path / "fixture_roundtrip_blendshape.npy",
        source,
    )
    loaded = load_blink_source_reference(
        path,
        expected_clip_id="fixture_roundtrip",
        frame_count=12,
    )

    assert loaded == source
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["reference"]["rule_version"] = "TEST ONLY altered rule"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="指纹不一致"):
        load_blink_source_reference(
            path, expected_clip_id="fixture_roundtrip", frame_count=12
        )
    source_frame = source.events[0].representative_frame
    window_frame = source_frame_to_window_frame(
        source_frame,
        start_frame=3,
        frame_count=12,
    )
    assert window_frame == pytest.approx(4.0)
    assert window_frame_to_source_frame(
        window_frame,
        start_frame=3,
        frame_count=12,
    ) == pytest.approx(source_frame)
    with pytest.raises(ValueError, match="越出"):
        source_frame_to_window_frame(12.0, start_frame=3, frame_count=12)


def test_reference_loader_rejects_duplicate_or_conflicting_events(
    tmp_path: Path,
) -> None:
    """重复身份和“完整但未知属性”冲突不得静默去重。"""
    sequence = _reliable_eyes([0.0] * 8, [0.0] * 8)
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[4, right] = 0.9
    source = build_blink_source_reference(
        clip_id="fixture_bad",
        sequence=sequence,
        evidence_statuses=[EvidenceStatus.RELIABLE] * 8,
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY fixture-bad-v1",
    )
    payload = source.to_dict()
    payload["events"].append(payload["events"][0].copy())
    duplicate_path = tmp_path / "fixture_bad_blink_reference.json"
    duplicate_path.write_text(
        json.dumps(
            {
                "schema_version": BLINK_REFERENCE_SCHEMA_VERSION,
                "reference": payload,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="重复"):
        load_blink_source_reference(
            duplicate_path,
            expected_clip_id="fixture_bad",
            frame_count=8,
        )

    payload = source.to_dict()
    payload["events"][0]["unknown_attributes"] = ["duration"]
    conflict_path = tmp_path / "fixture_conflict_blink_reference.json"
    conflict_path.write_text(
        json.dumps(
            {
                "schema_version": BLINK_REFERENCE_SCHEMA_VERSION,
                "reference": payload,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="完整"):
        load_blink_source_reference(
            conflict_path,
            expected_clip_id="fixture_bad",
            frame_count=8,
        )

    payload = source.to_dict()
    payload["events"][0]["left"] = None
    payload["events"][0]["right"]["pre_state_frame"] = None
    missing_pre_path = tmp_path / "fixture_missing_pre_blink_reference.json"
    missing_pre_path.write_text(
        json.dumps(
            {
                "schema_version": BLINK_REFERENCE_SCHEMA_VERSION,
                "reference": payload,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="前状态"):
        load_blink_source_reference(
            missing_pre_path,
            expected_clip_id="fixture_bad",
            frame_count=8,
        )


def test_ambiguous_eye_pairing_is_a_diagnostic_failure() -> None:
    """一个左眼闭合与两个等距右眼闭合无法唯一配对时明确失败。"""
    sequence = _reliable_eyes([0.0] * 10, [0.0] * 10)
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[5, left] = 0.9
    sequence[4, right] = 0.9
    sequence[6, right] = 0.9

    with pytest.raises(ValueError, match="唯一"):
        build_blink_source_reference(
            clip_id="fixture_ambiguous",
            sequence=sequence,
            evidence_statuses=[EvidenceStatus.RELIABLE] * 10,
            fps=30,
            settings=_test_only_settings(),
            rule_version="TEST ONLY fixture-ambiguous-v1",
        )


def test_separated_equal_peaks_choose_earliest_actual_peak() -> None:
    sequence = _reliable_eyes([0, 0.9, 1, 0.9, 1, 0.9, 0], [0] * 7)
    source = build_blink_source_reference(
        clip_id="fixture_tied",
        sequence=sequence,
        evidence_statuses=[EvidenceStatus.RELIABLE] * 7,
        fps=30,
        settings=_test_only_settings(),
        rule_version="TEST ONLY",
    )
    eye = source.events[0].left
    assert eye is not None
    assert eye.representative_frame == 2
    assert eye.platform_start_frame == eye.platform_end_frame == 2
