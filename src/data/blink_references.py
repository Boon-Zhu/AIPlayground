"""源片段眨眼事件、匹配窗口与窗口三态参照。

事件在完整源片段坐标系中建立，再按代表时刻映射到训练窗口。闭合阈值、
平台容差与双眼配对容差没有生产默认值，必须由调用方显式提供。
"""

from __future__ import annotations

import json
import hashlib
import os
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from omegaconf import DictConfig

from src.blendshape import BLENDSHAPE_NAMES, N_BLENDSHAPE
from src.data.fingerprints import canonical_sha256, file_sha256
from src.data.missing_evidence import (
    EvidenceStatus,
    evidence_path,
    load_blendshape_evidence,
    MissingEvidenceSettings,
)

BLINK_REFERENCE_SCHEMA_VERSION = "blink-source-reference-v2"
BLINK_REFERENCE_SUFFIX = "_blink_reference.json"


@dataclass(frozen=True)
class BlinkDetectionSettings:
    """显式眨眼检测判据；不提供待标定的生产数值。"""

    close_threshold: float
    pair_tolerance_frames: int
    plateau_atol: float
    source_start_known: bool
    source_end_known: bool

    def __post_init__(self) -> None:
        if not 0.0 <= self.close_threshold <= 1.0:
            raise ValueError("close_threshold 必须在 [0, 1]")
        if self.pair_tolerance_frames < 0:
            raise ValueError("pair_tolerance_frames 必须 >= 0")
        if self.plateau_atol < 0.0:
            raise ValueError("plateau_atol 必须 >= 0")


@dataclass(frozen=True)
class BlinkReferenceConsumerSettings:
    """数据与验收消费策略；不包含眨眼检测阈值。"""

    enabled: bool = True
    required: bool = False

    @classmethod
    def from_config(
        cls,
        data_cfg: DictConfig | None,
    ) -> BlinkReferenceConsumerSettings:
        """从 ``data.blink_reference`` 读取消费策略。"""
        if data_cfg is None:
            return cls(enabled=False)
        raw = data_cfg.get("blink_reference")
        if raw is None:
            return cls(enabled=False)
        if not isinstance(raw, Mapping):
            raise ValueError("data.blink_reference 必须是配置对象")
        return cls(
            enabled=bool(raw.get("enabled", True)),
            required=bool(raw.get("required", False)),
        )


class BlinkReferenceState(StrEnum):
    """窗口属性三态。"""

    COMPLETE = "complete"
    EXPLICIT_NONE = "explicit_none"
    INCOMPLETE_OR_UNCERTAIN = "incomplete_or_uncertain"


@dataclass(frozen=True)
class EyeClosureReference:
    """单眼闭合过程在源片段时间轴上的参照。"""

    eye: str
    start_frame: float
    end_frame: float
    representative_frame: float
    closure_max: float
    platform_start_frame: float
    platform_end_frame: float
    pre_state_frame: float | None
    post_state_frame: float | None
    complete: bool
    unknown_attributes: tuple[str, ...]

    @property
    def duration_frames(self) -> float:
        """从开始闭合计至完全恢复睁开。"""
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class BlinkEventReference:
    """一个单眼或双眼眨眼事件；身份在整个源片段内稳定。"""

    event_id: str
    representative_frame: float
    start_frame: float
    end_frame: float
    left: EyeClosureReference | None
    right: EyeClosureReference | None
    complete: bool
    unknown_attributes: tuple[str, ...]
    match_start_frame: float
    match_end_frame: float

    @property
    def duration_frames(self) -> float:
        """事件从开始闭合计至完全恢复睁开。"""
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class BlinkSourceReference:
    """完整源片段的眨眼事件参照。"""

    clip_id: str
    fps: int
    frame_count: int
    rule_version: str
    events: tuple[BlinkEventReference, ...]
    close_threshold: float
    pair_tolerance_frames: int
    plateau_atol: float
    source_start_known: bool
    source_end_known: bool
    sequence_sha256: str
    evidence_status_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """返回可 JSON 序列化的参照。"""
        return {
            "clip_id": self.clip_id,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "rule_version": self.rule_version,
            "close_threshold": self.close_threshold,
            "pair_tolerance_frames": self.pair_tolerance_frames,
            "plateau_atol": self.plateau_atol,
            "source_start_known": self.source_start_known,
            "source_end_known": self.source_end_known,
            "sequence_sha256": self.sequence_sha256,
            "evidence_status_sha256": self.evidence_status_sha256,
            "events": [_event_to_dict(event) for event in self.events],
        }


@dataclass(frozen=True)
class BlinkWindowEyeReference:
    """一个训练窗口内单眼的三态参照。"""

    eye: str
    state: BlinkReferenceState
    event_ids: tuple[str, ...]
    reliable_ranges: tuple[tuple[int, int], ...]
    unknown_attributes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """返回可 JSON 序列化的窗口属性参照。"""
        return {
            "eye": self.eye,
            "state": self.state.value,
            "event_ids": list(self.event_ids),
            "reliable_ranges": [
                {"start_frame": start, "end_frame": end}
                for start, end in self.reliable_ranges
            ],
            "unknown_attributes": list(self.unknown_attributes),
        }


@dataclass(frozen=True)
class BlinkWindowReference:
    """训练窗口映射后的双眼三态参照。"""

    clip_id: str
    start_frame: int
    end_frame: int
    left: BlinkWindowEyeReference
    right: BlinkWindowEyeReference
    events: tuple[BlinkEventReference, ...]

    def to_dict(self) -> dict[str, Any]:
        """返回可 JSON 序列化的窗口参照。"""
        return {
            "clip_id": self.clip_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "events": [_event_to_dict(event) for event in self.events],
        }


def sequence_fingerprint(sequence: np.ndarray) -> str:
    """对标准 float32 序列计算内容指纹。"""
    values = np.ascontiguousarray(sequence, dtype="<f4")
    return hashlib.sha256(values.tobytes()).hexdigest()


def evidence_status_fingerprint(statuses: Sequence[str | EvidenceStatus]) -> str:
    values = [EvidenceStatus(value).value for value in statuses]
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


def build_blink_source_reference(
    *,
    clip_id: str,
    sequence: np.ndarray,
    evidence_statuses: Sequence[str | EvidenceStatus],
    fps: int,
    settings: BlinkDetectionSettings,
    rule_version: str,
) -> BlinkSourceReference:
    """从完整序列构建眨眼事件参照。

    真值与预测调用同一事件定义。预测检测必须复用源片段真值的逐帧证据与
    源边界，不能由预测结果自行扩大未知范围或把可靠轨迹改为不完整。
    """
    if not rule_version.strip():
        raise ValueError("眨眼 rule_version 不能为空")
    values = np.asarray(sequence, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != N_BLENDSHAPE:
        raise ValueError(f"sequence 形状 {values.shape}，期望 (T, {N_BLENDSHAPE})")
    if values.shape[0] < 1:
        raise ValueError("sequence 至少需要 1 帧")
    if fps < 1:
        raise ValueError("fps 必须 >= 1")
    statuses = tuple(
        value if isinstance(value, EvidenceStatus) else EvidenceStatus(str(value))
        for value in evidence_statuses
    )
    if len(statuses) != values.shape[0]:
        raise ValueError(
            f"evidence_statuses 长度 {len(statuses)} 与 sequence 帧数 "
            f"{values.shape[0]} 不一致"
        )

    left = _eye_closures(
        values[:, BLENDSHAPE_NAMES.index("eyeBlinkLeft")],
        statuses,
        eye="eyeBlinkLeft",
        settings=settings,
    )
    right = _eye_closures(
        values[:, BLENDSHAPE_NAMES.index("eyeBlinkRight")],
        statuses,
        eye="eyeBlinkRight",
        settings=settings,
    )
    paired = _pair_eye_closures(
        left,
        right,
        tolerance_frames=settings.pair_tolerance_frames,
    )
    unpartitioned_events = tuple(
        _make_event(
            clip_id=clip_id,
            index=index,
            left=left_closure,
            right=right_closure,
            source_start_known=settings.source_start_known,
            source_end_known=settings.source_end_known,
        )
        for index, (left_closure, right_closure) in enumerate(paired)
    )
    events = _assign_match_windows(
        unpartitioned_events,
        frame_count=int(values.shape[0]),
    )
    return BlinkSourceReference(
        clip_id=clip_id,
        fps=fps,
        frame_count=int(values.shape[0]),
        rule_version=rule_version,
        events=events,
        close_threshold=settings.close_threshold,
        pair_tolerance_frames=settings.pair_tolerance_frames,
        plateau_atol=settings.plateau_atol,
        source_start_known=settings.source_start_known,
        source_end_known=settings.source_end_known,
        sequence_sha256=sequence_fingerprint(values),
        evidence_status_sha256=evidence_status_fingerprint(statuses),
    )


def build_blink_window_reference(
    source: BlinkSourceReference,
    *,
    evidence_statuses: Sequence[str | EvidenceStatus],
    start_frame: int,
    end_frame: int,
) -> BlinkWindowReference:
    """把完整源片段参照映射到 ``[start_frame, end_frame)`` 窗口。

    事件按代表时刻归窗；动作过程可以跨越窗口。属性未知掩码只屏蔽受窗口
    裁断或缺失证据影响的部分，仍可靠可见的峰值和轨迹继续保留。
    未知掩码只来自源片段真值证据；预测只在本参照允许的范围内被匹配和评价。
    """
    if evidence_status_fingerprint(evidence_statuses) != source.evidence_status_sha256:
        raise ValueError("眨眼参照与证据不一致")
    if len(evidence_statuses) != source.frame_count:
        raise ValueError(
            f"evidence_statuses 长度 {len(evidence_statuses)} 与源片段帧数 "
            f"{source.frame_count} 不一致"
        )
    if not 0 <= start_frame < end_frame <= source.frame_count:
        raise ValueError(
            f"窗口 [{start_frame}, {end_frame}) 越出源片段 [0, {source.frame_count})"
        )
    statuses = tuple(
        value if isinstance(value, EvidenceStatus) else EvidenceStatus(str(value))
        for value in evidence_statuses
    )
    assigned = tuple(
        event
        for event in source.events
        if start_frame <= event.representative_frame < end_frame
    )
    left = _window_eye_reference(
        "eyeBlinkLeft",
        assigned,
        statuses=statuses,
        start_frame=start_frame,
        end_frame=end_frame,
    )
    right = _window_eye_reference(
        "eyeBlinkRight",
        assigned,
        statuses=statuses,
        start_frame=start_frame,
        end_frame=end_frame,
    )
    return BlinkWindowReference(
        clip_id=source.clip_id,
        start_frame=start_frame,
        end_frame=end_frame,
        left=left,
        right=right,
        events=assigned,
    )


def unknown_blink_window_reference(
    *,
    clip_id: str,
    start_frame: int,
    end_frame: int,
) -> BlinkWindowReference:
    """为缺少参照的窗口返回不完整或不确定三态，空窗口无可评价范围。"""
    if start_frame < 0 or end_frame < start_frame:
        raise ValueError("未知眨眼参照窗口坐标无效")
    left = BlinkWindowEyeReference(
        eye="eyeBlinkLeft",
        state=BlinkReferenceState.INCOMPLETE_OR_UNCERTAIN,
        event_ids=(),
        reliable_ranges=(),
        unknown_attributes=("event_presence",),
    )
    right = BlinkWindowEyeReference(
        eye="eyeBlinkRight",
        state=BlinkReferenceState.INCOMPLETE_OR_UNCERTAIN,
        event_ids=(),
        reliable_ranges=(),
        unknown_attributes=("event_presence",),
    )
    return BlinkWindowReference(
        clip_id=clip_id,
        start_frame=start_frame,
        end_frame=end_frame,
        left=left,
        right=right,
        events=(),
    )


def blink_reference_path(blendshape_path: str | Path) -> Path:
    """返回 Blendshape 对应的源片段眨眼参照 sidecar 路径。"""
    path = Path(blendshape_path)
    if path.suffix != ".npy":
        raise ValueError(f"Blendshape 文件必须是 .npy: {path}")
    suffix = "_blendshape.npy"
    clip_id = path.name[: -len(suffix)] if path.name.endswith(suffix) else path.stem
    return path.with_name(f"{clip_id}{BLINK_REFERENCE_SUFFIX}")


def write_blink_source_reference(
    blendshape_path: str | Path,
    reference: BlinkSourceReference,
) -> Path:
    """原子写入源片段眨眼参照 sidecar。"""
    path = blink_reference_path(blendshape_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blend_path = Path(blendshape_path)
    if (
        blend_path.is_file()
        and sequence_fingerprint(np.load(blend_path)) != reference.sequence_sha256
    ):
        raise ValueError("眨眼参照与 GT 不一致")
    evidence_file = evidence_path(blend_path)
    if evidence_file.is_file():
        evidence = load_blendshape_evidence(
            blend_path,
            frame_count=reference.frame_count,
            settings=MissingEvidenceSettings(enabled=True, unknown_policy="fail"),
            clip_id=reference.clip_id,
        )
        if (
            evidence_status_fingerprint(evidence.statuses)
            != reference.evidence_status_sha256
        ):
            raise ValueError("眨眼参照与证据不一致")
    payload = {
        "schema_version": BLINK_REFERENCE_SCHEMA_VERSION,
        "reference": reference.to_dict(),
        "blendshape_file_sha256": file_sha256(blend_path)
        if blend_path.is_file()
        else None,
        "evidence_file_sha256": file_sha256(evidence_file)
        if evidence_file.is_file()
        else None,
    }
    payload["reference_fingerprint"] = canonical_sha256(payload)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def load_blink_source_reference(
    path: str | Path,
    *,
    expected_clip_id: str,
    frame_count: int,
    blendshape_path: str | Path | None = None,
) -> BlinkSourceReference:
    """读取并严格校验源片段眨眼参照 sidecar。"""
    sidecar = Path(path)
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"眨眼参照顶层必须是 JSON 对象: {sidecar}")
    if raw.get("schema_version") != BLINK_REFERENCE_SCHEMA_VERSION:
        raise ValueError(
            f"眨眼参照 schema_version={raw.get('schema_version')!r}，"
            f"期望 {BLINK_REFERENCE_SCHEMA_VERSION}: {sidecar}"
        )
    blend_path = (
        Path(blendshape_path)
        if blendshape_path is not None
        else sidecar.with_name(
            sidecar.name.removesuffix(BLINK_REFERENCE_SUFFIX) + "_blendshape.npy"
        )
    )
    if blendshape_path is not None and not blend_path.is_file():
        raise ValueError("眨眼参照 GT 文件缺失")
    evidence_file = evidence_path(blend_path)
    if blend_path.is_file():
        if raw.get("blendshape_file_sha256") != file_sha256(blend_path):
            raise ValueError("眨眼参照 GT 文件失效或不一致")
        stored_evidence = raw.get("evidence_file_sha256")
        if not evidence_file.is_file() or stored_evidence != file_sha256(evidence_file):
            raise ValueError("眨眼参照证据失效或不一致")
    reference_raw = raw.get("reference")
    if not isinstance(reference_raw, dict):
        raise ValueError(f"眨眼参照缺少 reference 对象: {sidecar}")
    clip_id = str(reference_raw.get("clip_id", ""))
    if clip_id != expected_clip_id:
        raise ValueError(
            f"眨眼参照 clip_id={clip_id!r} 与期望 {expected_clip_id!r} 不一致"
        )
    stored_count = int(reference_raw.get("frame_count", -1))
    if stored_count != frame_count:
        raise ValueError(
            f"眨眼参照帧数 {stored_count} 与 Blendshape 帧数 {frame_count} 不一致"
        )
    if blend_path.is_file() and sequence_fingerprint(
        np.load(blend_path)
    ) != reference_raw.get("sequence_sha256"):
        raise ValueError("眨眼参照 GT 失效或不一致")
    for key in ("sequence_sha256", "evidence_status_sha256"):
        if not isinstance(reference_raw.get(key), str) or len(reference_raw[key]) != 64:
            raise ValueError(f"眨眼参照缺少 {key}")
    if (
        not isinstance(reference_raw.get("rule_version"), str)
        or not reference_raw["rule_version"].strip()
    ):
        raise ValueError("眨眼参照缺少 rule_version")
    fps = int(reference_raw.get("fps", 0))
    if fps < 1:
        raise ValueError(f"眨眼参照 fps={fps} 必须 >= 1")
    close_threshold = float(reference_raw.get("close_threshold", -1.0))
    if not 0.0 <= close_threshold <= 1.0:
        raise ValueError("眨眼参照 close_threshold 必须在 [0, 1]")
    pair_tolerance = int(reference_raw.get("pair_tolerance_frames", -1))
    if pair_tolerance < 0:
        raise ValueError("眨眼参照 pair_tolerance_frames 必须 >= 0")
    plateau_atol = float(reference_raw.get("plateau_atol", -1.0))
    if plateau_atol < 0.0:
        raise ValueError("眨眼参照 plateau_atol 必须 >= 0")
    raw_events = reference_raw.get("events")
    if not isinstance(raw_events, list):
        raise ValueError("眨眼参照 events 必须是列表")
    events = tuple(
        _event_from_dict(value, frame_count=frame_count) for value in raw_events
    )
    ids = [event.event_id for event in events]
    if len(ids) != len(set(ids)):
        raise ValueError("眨眼参照存在重复事件身份")
    representatives = [event.representative_frame for event in events]
    if representatives != sorted(representatives) or len(representatives) != len(
        set(representatives)
    ):
        raise ValueError("眨眼参照事件必须按代表时刻稳定排序")
    _validate_match_windows(events, frame_count=frame_count)
    unsigned = dict(raw)
    recorded_fingerprint = unsigned.pop("reference_fingerprint", None)
    if recorded_fingerprint != canonical_sha256(unsigned):
        raise ValueError("眨眼参照内容、规则或 schema 指纹不一致")
    return BlinkSourceReference(
        clip_id=clip_id,
        fps=fps,
        frame_count=frame_count,
        rule_version=str(reference_raw.get("rule_version", "")),
        events=events,
        close_threshold=close_threshold,
        pair_tolerance_frames=pair_tolerance,
        plateau_atol=plateau_atol,
        source_start_known=bool(reference_raw.get("source_start_known", False)),
        source_end_known=bool(reference_raw.get("source_end_known", False)),
        sequence_sha256=reference_raw["sequence_sha256"],
        evidence_status_sha256=reference_raw["evidence_status_sha256"],
    )


def source_frame_to_window_frame(
    source_frame: float,
    *,
    start_frame: int,
    frame_count: int,
) -> float:
    """把源片段坐标转换为窗口坐标；早于窗口的事件不映射。"""
    if start_frame < 0 or frame_count < 1 or start_frame >= frame_count:
        raise ValueError(f"窗口起点 {start_frame} 或源片段帧数 {frame_count} 无效")
    if not start_frame <= source_frame < frame_count:
        raise ValueError(
            f"源片段帧 {source_frame} 越出窗口可映射范围 [{start_frame}, {frame_count})"
        )
    return source_frame - start_frame


def window_frame_to_source_frame(
    window_frame: float,
    *,
    start_frame: int,
    frame_count: int,
) -> float:
    """把窗口坐标转换回源片段坐标，并拒绝越界值。"""
    if start_frame < 0 or frame_count < 1 or start_frame >= frame_count:
        raise ValueError(f"窗口起点 {start_frame} 或源片段帧数 {frame_count} 无效")
    if not 0 <= window_frame < frame_count - start_frame:
        raise ValueError(f"窗口帧 {window_frame} 越出 [0, {frame_count - start_frame})")
    return window_frame + start_frame


def _window_eye_reference(
    eye: str,
    assigned: tuple[BlinkEventReference, ...],
    *,
    statuses: tuple[EvidenceStatus, ...],
    start_frame: int,
    end_frame: int,
) -> BlinkWindowEyeReference:
    reliable_ranges = _reliable_ranges(
        statuses,
        start_frame=start_frame,
        end_frame=end_frame,
    )
    components: list[tuple[BlinkEventReference, EyeClosureReference]] = []
    for event in assigned:
        component = event.left if eye == "eyeBlinkLeft" else event.right
        if component is not None:
            components.append((event, component))

    if not components:
        all_reliable = sum(end - start for start, end in reliable_ranges) == (
            end_frame - start_frame
        )
        state = (
            BlinkReferenceState.EXPLICIT_NONE
            if all_reliable
            else BlinkReferenceState.INCOMPLETE_OR_UNCERTAIN
        )
        no_component_unknown = () if all_reliable else ("event_presence",)
        return BlinkWindowEyeReference(
            eye=eye,
            state=state,
            event_ids=(),
            reliable_ranges=reliable_ranges,
            unknown_attributes=no_component_unknown,
        )

    unknown: list[str] = []
    complete = True
    for _event, component in components:
        visible_start = max(start_frame, int(np.ceil(component.start_frame)))
        visible_end = min(end_frame, int(np.ceil(component.end_frame)))
        process_statuses = statuses[visible_start:visible_end]
        if any(status != EvidenceStatus.RELIABLE for status in process_statuses):
            complete = False
            unknown.append("process")
        peak_index = int(round(component.representative_frame))
        if not 0 <= peak_index < len(statuses) or (
            statuses[peak_index] != EvidenceStatus.RELIABLE
        ):
            complete = False
            unknown.append("closure_peak")
        if component.start_frame <= start_frame:
            complete = False
            unknown.extend(("start", "pre_state", "duration"))
        if component.end_frame >= end_frame:
            complete = False
            unknown.extend(("recovery", "duration"))
        if not component.complete:
            complete = False
            unknown.extend(
                attribute
                for attribute in component.unknown_attributes
                if attribute not in {"start", "recovery", "duration"}
            )
    state = (
        BlinkReferenceState.COMPLETE
        if complete
        else BlinkReferenceState.INCOMPLETE_OR_UNCERTAIN
    )
    return BlinkWindowEyeReference(
        eye=eye,
        state=state,
        event_ids=tuple(event.event_id for event, _component in components),
        reliable_ranges=reliable_ranges,
        unknown_attributes=tuple(dict.fromkeys(unknown)),
    )


def _reliable_ranges(
    statuses: tuple[EvidenceStatus, ...],
    *,
    start_frame: int,
    end_frame: int,
) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    run_start: int | None = None
    for frame in range(start_frame, end_frame + 1):
        reliable = frame < end_frame and statuses[frame] == EvidenceStatus.RELIABLE
        if reliable and run_start is None:
            run_start = frame
        elif not reliable and run_start is not None:
            ranges.append((run_start, frame))
            run_start = None
    return tuple(ranges)


def closure_platform(
    values: np.ndarray, positions: np.ndarray, atol: float
) -> tuple[float, float]:
    """选择首个绝对最大值所在的连续容差平台；分离的并列峰按最早者处理。"""
    maximum = float(np.max(values))
    anchor = int(np.flatnonzero(values == maximum)[0])
    near = np.isclose(values, maximum, rtol=0.0, atol=atol)
    start = end = anchor
    while (
        start > 0 and near[start - 1] and positions[start] == positions[start - 1] + 1
    ):
        start -= 1
    while (
        end + 1 < len(values)
        and near[end + 1]
        and positions[end + 1] == positions[end] + 1
    ):
        end += 1
    return float(positions[start]), float(positions[end])


def _eye_closures(
    values: np.ndarray,
    statuses: tuple[EvidenceStatus, ...],
    *,
    eye: str,
    settings: BlinkDetectionSettings,
) -> tuple[EyeClosureReference, ...]:
    closed_candidate = np.asarray(
        values >= settings.close_threshold,
        dtype=bool,
    )
    closures: list[EyeClosureReference] = []
    run_start: int | None = None
    for index in range(len(closed_candidate) + 1):
        is_closed = index < len(closed_candidate) and bool(closed_candidate[index])
        if is_closed and run_start is None:
            run_start = index
            continue
        if is_closed or run_start is None:
            continue

        run_end = index
        assert run_start is not None
        reliable_positions = [
            position
            for position in range(run_start, run_end)
            if statuses[position] == EvidenceStatus.RELIABLE
        ]
        if not reliable_positions:
            run_start = None
            continue
        segment = values[reliable_positions]
        maximum = float(np.max(segment))
        platform_start, platform_end = closure_platform(
            segment, np.asarray(reliable_positions), settings.plateau_atol
        )
        representative = (platform_start + platform_end) / 2.0
        unknown: list[str] = []

        pre_state = (
            run_start > 0
            and statuses[run_start - 1] == EvidenceStatus.RELIABLE
            and float(values[run_start - 1]) < settings.close_threshold
        )
        post_state = (
            run_end < len(values)
            and statuses[run_end] == EvidenceStatus.RELIABLE
            and float(values[run_end]) < settings.close_threshold
        )
        if not settings.source_start_known or run_start == 0:
            pre_state = False
            unknown.append("pre_state")
        if not settings.source_end_known or run_end == len(values):
            post_state = False
            unknown.append("post_state")
        if not pre_state:
            unknown.extend(("start", "duration"))
        if not post_state:
            unknown.extend(("recovery", "duration"))

        process_complete = len(reliable_positions) == run_end - run_start
        if not process_complete:
            unknown.append("process")
        complete = pre_state and post_state and process_complete
        closures.append(
            EyeClosureReference(
                eye=eye,
                start_frame=float(run_start),
                end_frame=float(run_end),
                representative_frame=representative,
                closure_max=maximum,
                platform_start_frame=platform_start,
                platform_end_frame=platform_end,
                pre_state_frame=(float(run_start - 1) if pre_state else None),
                post_state_frame=(float(run_end) if post_state else None),
                complete=complete,
                unknown_attributes=tuple(dict.fromkeys(unknown)),
            )
        )
        run_start = None
    return tuple(closures)


def _pair_eye_closures(
    left: tuple[EyeClosureReference, ...],
    right: tuple[EyeClosureReference, ...],
    *,
    tolerance_frames: int,
) -> tuple[tuple[EyeClosureReference | None, EyeClosureReference | None], ...]:
    pairs: list[tuple[EyeClosureReference | None, EyeClosureReference | None]] = []
    right_used: set[int] = set()
    for left_closure in left:
        candidates = [
            (abs(left_closure.representative_frame - value.representative_frame), index)
            for index, value in enumerate(right)
            if index not in right_used
            and abs(left_closure.representative_frame - value.representative_frame)
            <= tolerance_frames
        ]
        if candidates:
            candidates.sort()
            if len(candidates) > 1 and np.isclose(
                candidates[0][0],
                candidates[1][0],
                rtol=0.0,
                atol=1e-9,
            ):
                raise ValueError(f"{left_closure.eye} 闭合无法与右眼建立唯一事件配对")
            _distance, index = min(candidates)
            right_used.add(index)
            pairs.append((left_closure, right[index]))
        else:
            pairs.append((left_closure, None))
    pairs.extend(
        (None, right_closure)
        for index, right_closure in enumerate(right)
        if index not in right_used
    )
    return tuple(sorted(pairs, key=_pair_representative_frame))


def _pair_representative_frame(
    pair: tuple[EyeClosureReference | None, EyeClosureReference | None],
) -> float:
    left, right = pair
    if left is not None and right is not None:
        return (left.representative_frame + right.representative_frame) / 2.0
    component = left if left is not None else right
    assert component is not None
    return component.representative_frame


def _make_event(
    *,
    clip_id: str,
    index: int,
    left: EyeClosureReference | None,
    right: EyeClosureReference | None,
    source_start_known: bool,
    source_end_known: bool,
) -> BlinkEventReference:
    components = tuple(value for value in (left, right) if value is not None)
    if not components:
        raise ValueError("眨眼事件至少需要一个眼睛闭合分量")
    unknown: list[str] = []
    if not source_start_known:
        unknown.append("source_start")
    if not source_end_known:
        unknown.append("source_end")
    for component in components:
        unknown.extend(
            f"{component.eye}.{attribute}" for attribute in component.unknown_attributes
        )
    return BlinkEventReference(
        event_id=f"{clip_id}:blink:{index:04d}",
        representative_frame=_pair_representative_frame((left, right)),
        start_frame=min(component.start_frame for component in components),
        end_frame=max(component.end_frame for component in components),
        left=left,
        right=right,
        complete=all(component.complete for component in components),
        unknown_attributes=tuple(dict.fromkeys(unknown)),
        match_start_frame=0.0,
        match_end_frame=0.0,
    )


def _assign_match_windows(
    events: tuple[BlinkEventReference, ...],
    *,
    frame_count: int,
) -> tuple[BlinkEventReference, ...]:
    """按相邻代表时刻中点划分匹配窗口。

    窗口采用左闭右开区间，最后一项包含片段终点；代表时刻恰好等于中点时
    归后续事件。该确定性端点规则属于参照表示，不新增可调参数。
    """
    if not events:
        return ()
    representatives = [event.representative_frame for event in events]
    if representatives != sorted(representatives) or len(representatives) != len(
        set(representatives)
    ):
        raise ValueError("眨眼事件代表时刻必须严格递增")
    assigned: list[BlinkEventReference] = []
    for index, event in enumerate(events):
        start = (
            0.0
            if index == 0
            else (events[index - 1].representative_frame + event.representative_frame)
            / 2.0
        )
        end = (
            float(frame_count)
            if index == len(events) - 1
            else (event.representative_frame + events[index + 1].representative_frame)
            / 2.0
        )
        assigned.append(
            replace(
                event,
                match_start_frame=start,
                match_end_frame=end,
            )
        )
    return tuple(assigned)


def _eye_to_dict(reference: EyeClosureReference) -> dict[str, Any]:
    return {
        "eye": reference.eye,
        "start_frame": reference.start_frame,
        "end_frame": reference.end_frame,
        "representative_frame": reference.representative_frame,
        "duration_frames": reference.duration_frames,
        "closure_max": reference.closure_max,
        "platform_start_frame": reference.platform_start_frame,
        "platform_end_frame": reference.platform_end_frame,
        "pre_state_frame": reference.pre_state_frame,
        "post_state_frame": reference.post_state_frame,
        "complete": reference.complete,
        "unknown_attributes": list(reference.unknown_attributes),
    }


def _event_to_dict(reference: BlinkEventReference) -> dict[str, Any]:
    return {
        "event_id": reference.event_id,
        "representative_frame": reference.representative_frame,
        "start_frame": reference.start_frame,
        "end_frame": reference.end_frame,
        "duration_frames": reference.duration_frames,
        "complete": reference.complete,
        "unknown_attributes": list(reference.unknown_attributes),
        "match_start_frame": reference.match_start_frame,
        "match_end_frame": reference.match_end_frame,
        "left": None if reference.left is None else _eye_to_dict(reference.left),
        "right": None if reference.right is None else _eye_to_dict(reference.right),
    }


def _eye_from_dict(
    raw: Any,
    *,
    frame_count: int,
) -> EyeClosureReference | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("眨眼事件眼睛属性必须是对象或 null")
    complete = bool(raw.get("complete", False))
    unknown = tuple(str(value) for value in raw.get("unknown_attributes", []))
    if complete and unknown:
        raise ValueError("眨眼事件眼睛完整但仍有未知属性")
    start = float(raw.get("start_frame", -1.0))
    end = float(raw.get("end_frame", -1.0))
    representative = float(raw.get("representative_frame", -1.0))
    platform_start = float(raw.get("platform_start_frame", -1.0))
    platform_end = float(raw.get("platform_end_frame", -1.0))
    if not (0.0 <= start <= platform_start <= representative <= platform_end < end):
        raise ValueError("眨眼事件眼睛坐标或平台顺序无效")
    if end > frame_count:
        raise ValueError("眨眼事件眼睛属性越出源片段")
    pre_state = (
        None if raw.get("pre_state_frame") is None else float(raw["pre_state_frame"])
    )
    post_state = (
        None if raw.get("post_state_frame") is None else float(raw["post_state_frame"])
    )
    if pre_state is not None and not 0.0 <= pre_state < start:
        raise ValueError("眨眼事件前状态坐标无效")
    if post_state is not None and not end <= post_state < frame_count:
        raise ValueError("眨眼事件后状态坐标无效")
    if complete and pre_state is None:
        raise ValueError("眨眼事件眼睛完整但缺少前状态")
    if complete and post_state is None:
        raise ValueError("眨眼事件眼睛完整但缺少后状态")
    return EyeClosureReference(
        eye=str(raw.get("eye", "")),
        start_frame=start,
        end_frame=end,
        representative_frame=representative,
        closure_max=float(raw.get("closure_max", 0.0)),
        platform_start_frame=platform_start,
        platform_end_frame=platform_end,
        pre_state_frame=pre_state,
        post_state_frame=post_state,
        complete=complete,
        unknown_attributes=unknown,
    )


def _event_from_dict(raw: Any, *, frame_count: int) -> BlinkEventReference:
    if not isinstance(raw, dict):
        raise ValueError("眨眼事件必须是对象")
    event_id = str(raw.get("event_id", ""))
    if not event_id:
        raise ValueError("眨眼事件缺少 event_id")
    representative = float(raw.get("representative_frame", -1.0))
    start = float(raw.get("start_frame", -1.0))
    end = float(raw.get("end_frame", -1.0))
    if not 0.0 <= representative < frame_count:
        raise ValueError(f"眨眼事件 {event_id} 代表时刻 {representative} 越出源片段")
    if not 0.0 <= start <= representative < end <= frame_count:
        raise ValueError(f"眨眼事件 {event_id} 时间坐标顺序或范围无效")
    left = _eye_from_dict(raw.get("left"), frame_count=frame_count)
    right = _eye_from_dict(raw.get("right"), frame_count=frame_count)
    if left is None and right is None:
        raise ValueError(f"眨眼事件 {event_id} 缺少眼睛属性")
    if left is not None and left.eye != "eyeBlinkLeft":
        raise ValueError(f"眨眼事件 {event_id} left.eye 必须为 eyeBlinkLeft")
    if right is not None and right.eye != "eyeBlinkRight":
        raise ValueError(f"眨眼事件 {event_id} right.eye 必须为 eyeBlinkRight")
    complete = bool(raw.get("complete", False))
    unknown = tuple(str(value) for value in raw.get("unknown_attributes", []))
    if complete and unknown:
        raise ValueError(f"眨眼事件 {event_id} 完整但仍有未知属性")
    match_start = float(raw.get("match_start_frame", -1.0))
    match_end = float(raw.get("match_end_frame", -1.0))
    if not 0.0 <= match_start < match_end <= frame_count:
        raise ValueError(f"眨眼事件 {event_id} 匹配窗口越出源片段")
    return BlinkEventReference(
        event_id=event_id,
        representative_frame=representative,
        start_frame=start,
        end_frame=end,
        left=left,
        right=right,
        complete=complete,
        unknown_attributes=unknown,
        match_start_frame=match_start,
        match_end_frame=match_end,
    )


def _validate_match_windows(
    events: tuple[BlinkEventReference, ...],
    *,
    frame_count: int,
) -> None:
    if not events:
        return
    if events[0].match_start_frame != 0.0:
        raise ValueError("首个眨眼匹配窗口必须从源片段起点开始")
    if events[-1].match_end_frame != float(frame_count):
        raise ValueError("末个眨眼匹配窗口必须延至源片段终点")
    for index, event in enumerate(events):
        expected_start = (
            0.0
            if index == 0
            else (events[index - 1].representative_frame + event.representative_frame)
            / 2.0
        )
        expected_end = (
            float(frame_count)
            if index == len(events) - 1
            else (event.representative_frame + events[index + 1].representative_frame)
            / 2.0
        )
        if not np.isclose(
            event.match_start_frame,
            expected_start,
            rtol=0.0,
            atol=1e-9,
        ) or not np.isclose(
            event.match_end_frame,
            expected_end,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                f"眨眼事件 {event.event_id} 匹配窗口未按相邻代表时刻中点划分"
            )
        if not (
            event.match_start_frame
            <= event.representative_frame
            < event.match_end_frame
        ):
            raise ValueError(f"眨眼事件 {event.event_id} 代表时刻不在其匹配窗口内")
        if index and (event.match_start_frame != events[index - 1].match_end_frame):
            raise ValueError("眨眼匹配窗口不连续")
