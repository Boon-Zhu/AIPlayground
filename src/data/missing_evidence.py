"""Blendshape 逐帧缺失证据、变化端点权重与长缺失隔离。

证据契约把“数组里有数值”和“该数值是可靠动作真值”分开：

- ``RELIABLE``：检测器在该帧得到恰好一张人脸，可直接监督；
- ``INTERPOLATED``：内部线性插值，只能按显式有限权重参与变化端点；
- ``EDGE_COPY``：原片段两端的复制补帧，不参与真实动作监督；
- ``UNKNOWN``：历史产物缺字段或证据无法判定，不默认视为可靠。

窗口 padding 不属于源片段证据，由 Dataset 在切片后追加为 ``UNKNOWN``，
并强制零权重。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from omegaconf import DictConfig

EVIDENCE_SCHEMA_VERSION = "blendshape-evidence-v1"
EVIDENCE_RULE_VERSION = "ack-missing-supervision-1029/p25-v1"
EVIDENCE_SUFFIX = "_blendshape_evidence.json"


class EvidenceStatus(StrEnum):
    """源片段逐帧证据状态（CLI/JSON 使用字符串值）。"""

    RELIABLE = "reliable"
    INTERPOLATED = "interpolated"
    EDGE_COPY = "edge_copy"
    UNKNOWN = "unknown"


class EvidenceStatusCode(IntEnum):
    """Dataset 张量使用的紧凑证据状态码，顺序是稳定 schema。"""

    RELIABLE = 0
    INTERPOLATED = 1
    EDGE_COPY = 2
    UNKNOWN = 3


_STATUS_TO_CODE = {
    status.value: int(EvidenceStatusCode[status.name]) for status in EvidenceStatus
}


@dataclass(frozen=True)
class EvidenceRecord:
    """一个完整源片段的逐帧证据。

    Args:
        statuses: 逐帧证据状态。
        reasons: 逐帧来源/缺失原因，长度与 ``statuses`` 相同。
        metadata: 生产规则与来源信息；历史缺字段时为空。
    """

    statuses: tuple[EvidenceStatus, ...]
    reasons: tuple[str, ...]
    metadata: Mapping[str, Any]

    @property
    def codes(self) -> np.ndarray:
        """返回 ``(T,) int8`` 状态码。"""
        return np.asarray(
            [_STATUS_TO_CODE[status.value] for status in self.statuses],
            dtype=np.int8,
        )


@dataclass(frozen=True)
class LongGapRecord:
    """一个被长连续缺失判据隔离的源片段记录。"""

    clip_id: str
    reason: str
    rule_version: str
    affected_ranges: tuple[tuple[int, int], ...]
    threshold_frames: int

    def to_dict(self) -> dict[str, Any]:
        """转成可审计 JSON 对象。"""
        return {
            "clip_id": self.clip_id,
            "reason": self.reason,
            "rule_version": self.rule_version,
            "affected_ranges": [
                {"start_frame": start, "end_frame": end, "length": end - start}
                for start, end in self.affected_ranges
            ],
            "threshold_frames": self.threshold_frames,
        }


@dataclass(frozen=True)
class MissingEvidenceSettings:
    """训练期缺失证据策略。

    数值权重和长缺失阈值只从配置显式传入；默认 ``None`` 表示尚未标定，
    不对应任何生产值。
    """

    enabled: bool = False
    interpolated_endpoint_weight: float | None = None
    pair_weight_floor: float | None = None
    long_gap_frames: int | None = None
    unknown_policy: str = "mask"

    def __post_init__(self) -> None:
        if self.unknown_policy not in {"mask", "fail"}:
            raise ValueError(
                f"未知 evidence unknown_policy={self.unknown_policy!r}；"
                "可选 mask / fail"
            )
        if self.long_gap_frames is not None and self.long_gap_frames < 1:
            raise ValueError("long_gap_frames 必须 >= 1 或为 null")
        values = (
            self.interpolated_endpoint_weight,
            self.pair_weight_floor,
        )
        if (values[0] is None) != (values[1] is None):
            raise ValueError(
                "interpolated_endpoint_weight 与 pair_weight_floor 必须同时配置"
            )
        if values[0] is not None and values[1] is not None:
            weight = float(values[0])
            floor = float(values[1])
            if not 0.0 < floor <= weight < 1.0:
                raise ValueError(
                    "证据权重必须满足 0 < pair_weight_floor <= "
                    "interpolated_endpoint_weight < 1"
                )

    @classmethod
    def from_config(cls, data_cfg: DictConfig | None) -> MissingEvidenceSettings:
        """从 ``data.missing_evidence`` 读取策略；配置缺省时保持旧行为关闭。"""
        if data_cfg is None:
            return cls()
        raw = data_cfg.get("missing_evidence")
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError("data.missing_evidence 必须是配置对象")
        long_gap = raw.get("long_gap_frames")
        return cls(
            enabled=bool(raw.get("enabled", False)),
            interpolated_endpoint_weight=(
                None
                if raw.get("interpolated_endpoint_weight") is None
                else float(raw["interpolated_endpoint_weight"])
            ),
            pair_weight_floor=(
                None
                if raw.get("pair_weight_floor") is None
                else float(raw["pair_weight_floor"])
            ),
            long_gap_frames=None if long_gap is None else int(long_gap),
            unknown_policy=str(raw.get("unknown_policy", "mask")),
        )

    @property
    def endpoint_weight_configured(self) -> bool:
        """内部插值端点权重是否已显式配置。"""
        return self.interpolated_endpoint_weight is not None


def evidence_path(blendshape_path: str | Path) -> Path:
    """返回 Blendshape ``.npy`` 对应的证据 sidecar 路径。"""
    path = Path(blendshape_path)
    if path.suffix != ".npy":
        raise ValueError(f"Blendshape 文件必须是 .npy: {path}")
    suffix = "_blendshape.npy"
    clip_id = path.name[: -len(suffix)] if path.name.endswith(suffix) else path.stem
    return path.with_name(f"{clip_id}{EVIDENCE_SUFFIX}")


def write_blendshape_evidence(
    blendshape_path: str | Path,
    *,
    statuses: Sequence[str | EvidenceStatus],
    reasons: Sequence[str],
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """原子写入逐帧证据 sidecar，并校验状态/原因不冲突。"""
    normalized = tuple(_normalize_status(value) for value in statuses)
    reason_values = tuple(str(value) for value in reasons)
    _validate_statuses_and_reasons(normalized, reason_values)
    payload = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "rule_version": EVIDENCE_RULE_VERSION,
        "frame_count": len(normalized),
        "frame_status": [status.value for status in normalized],
        "frame_reason": list(reason_values),
        "metadata": dict(metadata or {}),
    }
    path = evidence_path(blendshape_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def load_blendshape_evidence(
    blendshape_path: str | Path,
    *,
    frame_count: int,
    settings: MissingEvidenceSettings,
    clip_id: str | None = None,
) -> EvidenceRecord:
    """读取并规范化证据；sidecar 缺失即整段 ``UNKNOWN``。

    ``unknown_policy=fail`` 时，证据文件缺失或字段缺失会明确失败；``mask``
    时返回可审计的未知状态，由 loss 以零权消费。
    """
    path = evidence_path(blendshape_path)
    if not path.is_file():
        if settings.unknown_policy == "fail":
            raise FileNotFoundError(
                f"{clip_id or Path(blendshape_path).name}: 缺少缺失证据 sidecar "
                f"{path.name}；请重跑提取或显式选择 unknown_policy=mask"
            )
        return _unknown_record(frame_count, "missing_evidence_sidecar")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"证据 sidecar 顶层必须是 JSON 对象: {path}")
    if raw.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
        raise ValueError(
            f"证据 schema_version={raw.get('schema_version')!r}，"
            f"期望 {EVIDENCE_SCHEMA_VERSION}: {path}"
        )
    stored_count = raw.get("frame_count")
    statuses_raw = raw.get("frame_status")
    if stored_count is None or statuses_raw is None:
        if settings.unknown_policy == "fail":
            raise ValueError(f"证据 sidecar 缺 frame_count/frame_status: {path}")
        return _unknown_record(frame_count, "missing_evidence_fields")
    if int(stored_count) != frame_count:
        raise ValueError(
            f"证据帧数 {stored_count} 与 Blendshape 帧数 {frame_count} 不一致: {path}"
        )
    if not isinstance(statuses_raw, list) or len(statuses_raw) != frame_count:
        raise ValueError(f"frame_status 必须是长度 {frame_count} 的列表: {path}")
    statuses = tuple(_normalize_status(value) for value in statuses_raw)
    reasons_raw = raw.get("frame_reason")
    if reasons_raw is None:
        reasons = tuple("unknown_reason" for _ in statuses)
    elif isinstance(reasons_raw, list) and len(reasons_raw) == frame_count:
        reasons = tuple(str(value) for value in reasons_raw)
    else:
        raise ValueError(f"frame_reason 必须是长度 {frame_count} 的列表: {path}")
    _validate_statuses_and_reasons(statuses, reasons)
    metadata = raw.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError(f"证据 metadata 必须是对象: {path}")
    return EvidenceRecord(
        statuses=statuses,
        reasons=reasons,
        metadata=metadata or {},
    )


def classify_detection_evidence(
    detected: Sequence[bool],
    *,
    strategy: str,
    reasons: Sequence[str] | None = None,
) -> tuple[tuple[EvidenceStatus, ...], tuple[str, ...]]:
    """把逐帧检测事实按填充策略规范化为证据状态。"""
    mask = np.asarray(detected, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("detected 必须是一维逐帧布尔序列")
    if strategy not in {"interpolate", "copy_last", "drop"}:
        raise ValueError(f"不支持的 missing_frame_strategy: {strategy}")
    reason_values = (
        tuple(str(value) for value in reasons)
        if reasons is not None
        else tuple("ok" if value else "unknown" for value in mask)
    )
    if len(reason_values) != len(mask):
        raise ValueError("reasons 长度必须与 detected 一致")
    reliable_indices = np.flatnonzero(mask)
    if reliable_indices.size == 0:
        raise ValueError("全部帧缺少可靠检测，无法构建证据")
    first = int(reliable_indices[0])
    last = int(reliable_indices[-1])
    statuses: list[EvidenceStatus] = []
    for index, detected_value in enumerate(mask):
        if detected_value:
            statuses.append(EvidenceStatus.RELIABLE)
        elif index < first or index > last:
            statuses.append(EvidenceStatus.EDGE_COPY)
        elif strategy == "interpolate":
            statuses.append(EvidenceStatus.INTERPOLATED)
        else:
            # copy_last 的内部值没有可靠运动过程，drop 本不应缺失。
            statuses.append(EvidenceStatus.UNKNOWN)
    return tuple(statuses), reason_values


def frame_evidence_tensors(
    record: EvidenceRecord,
    *,
    settings: MissingEvidenceSettings,
) -> tuple[torch.Tensor, torch.Tensor]:
    """生成可靠直接掩码与变化端点权重。"""
    codes = torch.from_numpy(record.codes.copy())
    reliable = codes == int(EvidenceStatusCode.RELIABLE)
    if not settings.enabled:
        reliable = torch.ones_like(reliable)
    endpoints = torch.zeros(codes.shape, dtype=torch.float32)
    endpoints[reliable] = 1.0
    interpolated = codes == int(EvidenceStatusCode.INTERPOLATED)
    if settings.enabled and bool(interpolated.any()):
        if not settings.endpoint_weight_configured:
            raise ValueError(
                "证据包含内部插值端点，但 data.missing_evidence 的 "
                "interpolated_endpoint_weight / pair_weight_floor 尚未配置；"
                "正式训练前必须冻结这两个值"
            )
        assert settings.interpolated_endpoint_weight is not None
        endpoints[interpolated] = settings.interpolated_endpoint_weight
    return reliable, endpoints


def pad_window_evidence(
    record: EvidenceRecord,
    *,
    start: int,
    length: int,
    settings: MissingEvidenceSettings,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """裁出单窗口证据并为尾部 padding 添加零权 ``UNKNOWN``。"""
    total = len(record.statuses)
    valid = max(0, min(length, total - start))
    clipped = EvidenceRecord(
        statuses=record.statuses[start : start + valid],
        reasons=record.reasons[start : start + valid],
        metadata=record.metadata,
    )
    direct, endpoints = frame_evidence_tensors(clipped, settings=settings)
    pad = length - valid
    if pad > 0:
        direct = torch.cat([direct, torch.zeros(pad, dtype=torch.bool)])
        endpoints = torch.cat([endpoints, torch.zeros(pad, dtype=torch.float32)])
    status_codes = clipped.codes
    if pad > 0:
        status_codes = np.concatenate(
            [status_codes, np.full(pad, int(EvidenceStatusCode.UNKNOWN), dtype=np.int8)]
        )
    return direct, endpoints, torch.from_numpy(status_codes.copy())


def find_long_gap_ranges(
    record: EvidenceRecord,
    *,
    threshold_frames: int,
) -> tuple[tuple[int, int], ...]:
    """返回所有 ``!= RELIABLE`` 且长度超过阈值的连续区间。"""
    if threshold_frames < 1:
        raise ValueError("threshold_frames 必须 >= 1")
    gaps: list[tuple[int, int]] = []
    start: int | None = None
    for index, status in enumerate(record.statuses):
        if status != EvidenceStatus.RELIABLE:
            if start is None:
                start = index
        elif start is not None:
            if index - start > threshold_frames:
                gaps.append((start, index))
            start = None
    total = len(record.statuses)
    if start is not None and total - start > threshold_frames:
        gaps.append((start, total))
    return tuple(gaps)


def long_gap_record(
    record: EvidenceRecord,
    *,
    clip_id: str,
    threshold_frames: int,
) -> LongGapRecord | None:
    """按显式阈值生成整片段隔离记录；未超限返回 ``None``。"""
    ranges = find_long_gap_ranges(record, threshold_frames=threshold_frames)
    if not ranges:
        return None
    return LongGapRecord(
        clip_id=clip_id,
        reason="continuous_missing_evidence_exceeds_threshold",
        rule_version=EVIDENCE_RULE_VERSION,
        affected_ranges=ranges,
        threshold_frames=threshold_frames,
    )


def write_isolation_report(
    path: str | Path,
    *,
    stage: str,
    records: Sequence[LongGapRecord],
    evidence_summary: Mapping[str, int] | None = None,
) -> Path:
    """原子写训练运行的长缺失隔离审计报告。"""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "rule_version": EVIDENCE_RULE_VERSION,
        "stage": stage,
        "isolated_clips": [record.to_dict() for record in records],
        "evidence_summary": dict(evidence_summary or {}),
    }
    tmp = output.with_name(output.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, output)
    return output


def _unknown_record(frame_count: int, reason: str) -> EvidenceRecord:
    if frame_count < 0:
        raise ValueError("frame_count 必须非负")
    return EvidenceRecord(
        statuses=tuple(EvidenceStatus.UNKNOWN for _ in range(frame_count)),
        reasons=tuple(reason for _ in range(frame_count)),
        metadata={},
    )


def _normalize_status(value: str | EvidenceStatus) -> EvidenceStatus:
    try:
        return (
            value if isinstance(value, EvidenceStatus) else EvidenceStatus(str(value))
        )
    except ValueError as exc:
        raise ValueError(f"未知证据状态: {value!r}") from exc


def _validate_statuses_and_reasons(
    statuses: Sequence[EvidenceStatus],
    reasons: Sequence[str],
) -> None:
    if len(statuses) != len(reasons):
        raise ValueError(
            f"frame_status 长度 {len(statuses)} 与 frame_reason 长度 {len(reasons)} 不一致"
        )
    for index, (status, reason) in enumerate(zip(statuses, reasons, strict=True)):
        if status == EvidenceStatus.RELIABLE and reason in {
            EvidenceStatus.INTERPOLATED.value,
            EvidenceStatus.EDGE_COPY.value,
            EvidenceStatus.UNKNOWN.value,
        }:
            raise ValueError(
                f"证据冲突：帧 {index} 标为 reliable，但 reason={reason!r}"
            )
