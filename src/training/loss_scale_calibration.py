"""可追溯的 loss 尺度标定资产。

标定资格只由冻结的 train split、显式准入版本和源片段证据决定。它独立于
训练 loss 使用的 ``valid_frames``、``valid_codes`` 等运行时掩码。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from itertools import pairwise
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
from src.data.missing_evidence import (
    EvidenceStatusCode,
    MissingEvidenceSettings,
    evidence_path,
    load_blendshape_evidence,
)

CALIBRATION_SCHEMA_VERSION = "loss-scale-calibration/v1"
SCOPE_SCHEMA_VERSION = "loss-calibration-scope/v1"
CALIBRATION_RULE_VERSION = "loss-design-ticket-04/v1"

_SPLIT_NAMES = ("train", "val", "test")
_FLOOR_PENDING = "pending_calibration"
_FLOOR_EXPLICIT = "explicit_value_not_frozen"


@dataclass(frozen=True)
class LossScaleCalibration:
    """已加载或待写入的标定资产。"""

    payload: dict[str, Any]
    path: Path | None = None

    def endpoint_scale(self, channel: str, span: int, quantile: str) -> float:
        """取经显式下限保护后的端点变化尺度。"""
        try:
            values = self.payload["statistics"]["endpoint_change"][channel][str(span)][
                "quantiles"
            ]
        except KeyError as exc:
            raise ValueError(f"标定资产缺少 channel={channel!r}, span={span}") from exc
        return _effective_scale(
            values,
            quantile,
            floor=self.payload["floors"]["endpoint_change_scale"]["value"],
            channel=channel,
            span=span,
        )

    def activity_reference(self, channel: str, span: int, quantile: str) -> float:
        """取活动区间范围参照；与端点尺度存储和读取均独立。"""
        try:
            values = self.payload["statistics"]["activity_reference"][channel][
                str(span)
            ]["quantiles"]
        except KeyError as exc:
            raise ValueError(f"标定资产缺少 channel={channel!r}, span={span}") from exc
        return _effective_scale(
            values,
            quantile,
            floor=self.payload["floors"]["activity_reference"]["value"],
            channel=channel,
            span=span,
            floor_name="activity_reference_floor",
        )


def build_loss_scale_calibration(
    *,
    data_root: str | Path,
    splits_path: str | Path,
    scope_path: str | Path,
    spans: Sequence[int],
    quantiles: Sequence[float],
    endpoint_scale_floor: float | None,
    activity_reference_floor: float | None,
    provisional_quantile: float,
) -> LossScaleCalibration:
    """从明确 admitted 的 train 片段构建逐通道逐跨度统计。

    Args:
        data_root: 扁平训练数据根目录。
        splits_path: train/val/test 冻结划分。
        scope_path: 带 admission_version 的片段准入状态。
        spans: 正的片内帧跨度。
        quantiles: 分位数候选，必须包含 P90/P95/P99。
        endpoint_scale_floor: 端点变化尺度下限；``None`` 表示待标定。
        activity_reference_floor: 活动参照下限；``None`` 表示待标定。
        provisional_quantile: 暂定采用分位数；当前只允许 0.95。
    """
    root = Path(data_root)
    split_path = Path(splits_path)
    scope_file = Path(scope_path)
    span_values = validate_change_spans(spans)
    quantile_values = _validate_quantiles(quantiles)
    selected = _validate_provisional_quantile(provisional_quantile, quantile_values)
    endpoint_floor = _validate_floor(endpoint_scale_floor, name="endpoint_scale_floor")
    activity_floor = _validate_floor(
        activity_reference_floor, name="activity_reference_floor"
    )

    splits = _load_splits(split_path)
    scope = _load_scope(scope_file, splits)
    admitted = scope["admitted_clip_ids"]

    source_fingerprints: dict[str, dict[str, str]] = {}
    values_by_clip: list[tuple[dict[str, np.ndarray], np.ndarray]] = []
    for clip_id in admitted:
        blend_path = root / clip_id / f"{clip_id}_blendshape.npy"
        sidecar_path = evidence_path(blend_path)
        if not blend_path.is_file():
            raise FileNotFoundError(f"admitted train 片段缺少 Blendshape: {blend_path}")
        if not sidecar_path.is_file():
            raise FileNotFoundError(
                f"admitted train 片段缺少证据 sidecar: {sidecar_path}"
            )
        data = np.load(blend_path)
        if data.ndim != 2 or data.shape[1] != len(BLENDSHAPE_NAMES):
            raise ValueError(
                f"{clip_id}: Blendshape 形状 {data.shape}，"
                f"期望 (T, {len(BLENDSHAPE_NAMES)})"
            )
        record = load_blendshape_evidence(
            blend_path,
            frame_count=int(data.shape[0]),
            settings=MissingEvidenceSettings(unknown_policy="mask"),
            clip_id=clip_id,
        )
        source_fingerprints[clip_id] = {
            "blendshape": _file_sha256(blend_path),
            "evidence": _file_sha256(sidecar_path),
        }
        action_indices = [
            index
            for index, name in enumerate(BLENDSHAPE_NAMES)
            if name in ACTION_CHANNEL_NAMES
        ]
        values_by_clip.append(
            (
                {
                    name: np.asarray(data[:, index], dtype=np.float64)
                    for name, index in zip(
                        ACTION_CHANNEL_NAMES, action_indices, strict=True
                    )
                },
                np.asarray(record.codes, dtype=np.int8),
            )
        )

    statistics = _collect_statistics(
        values_by_clip,
        spans=span_values,
        quantiles=quantile_values,
    )
    coverage = {
        "scope_status": ("complete" if scope["is_complete"] else "partial_evidence"),
        "raw_train_clip_count": len(splits["train"]),
        "admitted_clip_count": len(admitted),
        "calibrated_clip_count": len(source_fingerprints),
        "pending_clip_count": len(scope["pending_clip_ids"]),
        "excluded_clip_count": len(scope["excluded_clip_ids"]),
        "admitted_coverage_ratio": (
            len(source_fingerprints) / len(admitted) if admitted else 0.0
        ),
        "is_complete": scope["is_complete"],
        "pending_clip_ids": scope["pending_clip_ids"],
        "excluded_clip_ids": scope["excluded_clip_ids"],
    }
    payload: dict[str, Any] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "rule_version": CALIBRATION_RULE_VERSION,
        "scope": {
            "split": "train",
            "admission_version": scope["admission_version"],
            "splits_file": str(split_path),
            "splits_sha256": _file_sha256(split_path),
            "scope_file": str(scope_file),
            "scope_sha256": _file_sha256(scope_file),
            "admitted_clip_ids": admitted,
            "non_admitted_clips": scope["non_admitted_clips"],
        },
        "coverage": coverage,
        "channels": list(ACTION_CHANNEL_NAMES),
        "spans": span_values,
        "quantiles": {
            "candidates": quantile_values,
            "provisional_selected": selected,
            "provisional_status": "P95_tentative_not_experimentally_optimal",
            "comparison_candidates": [
                value for value in quantile_values if value != selected
            ],
        },
        "floors": {
            "endpoint_change_scale": {
                "value": endpoint_floor,
                "status": _FLOOR_PENDING if endpoint_floor is None else _FLOOR_EXPLICIT,
            },
            "activity_reference": {
                "value": activity_floor,
                "status": _FLOOR_PENDING if activity_floor is None else _FLOOR_EXPLICIT,
            },
        },
        "statistics": statistics,
        "source_fingerprints": source_fingerprints,
        "source_fingerprint": _source_fingerprint(source_fingerprints),
    }
    return LossScaleCalibration(payload=payload)


def write_loss_scale_calibration(
    path: str | Path,
    asset: LossScaleCalibration,
) -> Path:
    """原子写入资产，并附内容指纹。"""
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖历史标定资产: {output}")
    payload = _copy_payload(asset.payload)
    payload.pop("asset_fingerprint", None)
    _validate_payload(payload)
    payload["asset_fingerprint"] = _canonical_sha256(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, output)
    return output


def load_loss_scale_calibration(path: str | Path) -> LossScaleCalibration:
    """读取资产并校验 schema、指纹、partial 状态和统计结构。"""
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("标定资产顶层必须是 JSON 对象")
    recorded = raw.get("asset_fingerprint")
    if not isinstance(recorded, str) or not recorded:
        raise ValueError("标定资产缺少内容指纹")
    unsigned = dict(raw)
    unsigned.pop("asset_fingerprint", None)
    if recorded != _canonical_sha256(unsigned):
        raise ValueError("标定资产内容指纹不匹配；资产已被手工改写")
    _validate_payload(raw)
    return LossScaleCalibration(payload=raw, path=source)


def load_configured_loss_scale_calibration(
    settings: Mapping[str, Any],
    *,
    data_root: str | Path,
) -> LossScaleCalibration | None:
    """从训练配置加载并校验资产；未启用时保持历史训练行为。

    这里只处理资产资格与来源一致性，不修改 ``valid_frames``、
    ``valid_codes`` 或逐帧 evidence 权重。
    """
    if not bool(settings.get("enabled", False)):
        return None
    asset_value = settings.get("asset_path")
    splits_value = settings.get("splits_file")
    if not isinstance(asset_value, str) or not asset_value.strip():
        raise ValueError("training.loss_calibration.asset_path 必须显式提供")
    if not isinstance(splits_value, str) or not splits_value.strip():
        raise ValueError("training.loss_calibration.splits_file 必须显式提供")
    expected_spans = validate_change_spans(settings.get("spans"))
    quantile = str(settings.get("quantile", ""))
    if not quantile:
        raise ValueError("training.loss_calibration.quantile 必须显式提供")

    asset_path = Path(asset_value)
    if not asset_path.is_file():
        raise FileNotFoundError(f"训练标定资产不存在: {asset_path}")
    asset = load_loss_scale_calibration(asset_path)
    payload = asset.payload
    scope = payload["scope"]
    if scope.get("split") != "train":
        raise ValueError("标定资产 split 不是 train")
    if payload.get("spans") != expected_spans:
        raise ValueError(
            f"标定资产 spans={payload.get('spans')} 与训练配置 {expected_spans} 不一致"
        )
    candidates = payload["quantiles"]["candidates"]
    if not any(math.isclose(float(quantile), float(value)) for value in candidates):
        raise ValueError(f"标定资产不支持 quantile={quantile}")
    for span in expected_spans:
        for channel in ACTION_CHANNEL_NAMES:
            asset.endpoint_scale(channel, span, quantile)
    coverage = payload["coverage"]
    if not bool(settings.get("allow_partial_evidence", False)) and not bool(
        coverage.get("is_complete", False)
    ):
        raise ValueError(
            "标定资产仅为 partial evidence；train 消费必须显式允许或使用完整资产"
        )
    split_path = Path(splits_value)
    if not split_path.is_file():
        raise FileNotFoundError(f"训练标定 splits 文件不存在: {split_path}")
    if scope.get("splits_sha256") != _file_sha256(split_path):
        raise ValueError("当前 splits 指纹与标定资产不一致")
    current_splits = _load_splits(split_path)
    admitted = scope.get("admitted_clip_ids")
    if not isinstance(admitted, list) or any(
        not isinstance(clip_id, str) for clip_id in admitted
    ):
        raise ValueError("标定资产 admitted_clip_ids 非法")
    outside_train = sorted(set(admitted) - set(current_splits["train"]))
    if outside_train:
        raise ValueError(f"标定资产包含 train split 外片段: {outside_train}")

    fingerprints = payload.get("source_fingerprints")
    if not isinstance(fingerprints, Mapping):
        raise ValueError("标定资产缺少 source_fingerprints")
    root = Path(data_root)
    for clip_id in admitted:
        expected = fingerprints.get(clip_id)
        if not isinstance(expected, Mapping):
            raise ValueError(f"标定资产缺少 {clip_id} 的源数据指纹")
        blend_path = root / clip_id / f"{clip_id}_blendshape.npy"
        sidecar_path = evidence_path(blend_path)
        if not blend_path.is_file() or not sidecar_path.is_file():
            raise FileNotFoundError(f"{clip_id}: 标定源文件不存在")
        if expected.get("blendshape") != _file_sha256(blend_path) or expected.get(
            "evidence"
        ) != _file_sha256(sidecar_path):
            raise ValueError(f"{clip_id}: 源数据指纹与标定资产不一致")
    return asset


def _collect_statistics(
    clips: Sequence[tuple[dict[str, np.ndarray], np.ndarray]],
    *,
    spans: list[int],
    quantiles: list[float],
) -> dict[str, Any]:
    endpoint: dict[str, dict[str, Any]] = {}
    activity: dict[str, dict[str, Any]] = {}
    for channel in ACTION_CHANNEL_NAMES:
        endpoint[channel] = {}
        activity[channel] = {}
        for span in spans:
            change_values: list[np.ndarray] = []
            range_values: list[np.ndarray] = []
            invalid_reasons: dict[str, int] = {}
            for values, evidence_codes in clips:
                series = values[channel]
                if series.size <= span:
                    continue
                left = series[:-span]
                right = series[span:]
                valid_codes = {
                    int(EvidenceStatusCode.RELIABLE),
                    int(EvidenceStatusCode.INTERPOLATED),
                }
                left_valid = np.isin(evidence_codes[:-span], list(valid_codes))
                right_valid = np.isin(evidence_codes[span:], list(valid_codes))
                pair_valid = left_valid & right_valid
                finite = np.isfinite(left) & np.isfinite(right)
                eligible = pair_valid & finite
                if bool(eligible.any()):
                    change_values.append(np.abs(right[eligible] - left[eligible]))
                    interval_ranges = _interval_ranges(series, span)
                    range_values.append(interval_ranges[eligible])
                non_finite_count = int((~finite).sum())
                if non_finite_count:
                    _add_reason(
                        invalid_reasons, "non_finite_endpoint", non_finite_count
                    )
                for index in np.flatnonzero(~pair_valid & finite):
                    reason = _exclusion_reason(
                        int(evidence_codes[index]),
                        int(evidence_codes[index + span]),
                    )
                    _add_reason(invalid_reasons, reason, 1)
            endpoint[channel][str(span)] = _quantile_record(
                change_values, quantiles, invalid_reasons
            )
            activity[channel][str(span)] = _quantile_record(
                range_values, quantiles, invalid_reasons
            )
    return {
        "endpoint_change": endpoint,
        "activity_reference": activity,
    }


def _interval_ranges(series: np.ndarray, span: int) -> np.ndarray:
    """逐 pair 计算闭区间 ``[t, t+span]`` 的范围。"""
    pairs = np.lib.stride_tricks.sliding_window_view(series, span + 1)
    return pairs.max(axis=1) - pairs.min(axis=1)


def _quantile_record(
    values: Sequence[np.ndarray],
    quantiles: Sequence[float],
    invalid_reasons: Mapping[str, int],
) -> dict[str, Any]:
    flattened = (
        np.concatenate(values).astype(np.float64, copy=False)
        if values
        else np.empty(0, dtype=np.float64)
    )
    return {
        "valid_pair_count": int(flattened.size),
        "invalid_pair_count": int(sum(invalid_reasons.values())),
        "excluded_reason_counts": dict(sorted(invalid_reasons.items())),
        "quantiles": {
            _quantile_key(value): (
                None if flattened.size == 0 else float(np.quantile(flattened, value))
            )
            for value in quantiles
        },
    }


def _load_splits(path: Path) -> dict[str, list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("splits 顶层必须是 JSON 对象")
    result: dict[str, list[str]] = {}
    for split in _SPLIT_NAMES:
        values = raw.get(split)
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value for value in values
        ):
            raise ValueError(f"splits.{split} 必须是字符串数组")
        if len(values) != len(set(values)):
            raise ValueError(f"splits.{split} 存在重复 clip_id")
        result[split] = list(values)
    all_ids = [clip_id for values in result.values() for clip_id in values]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("splits 存在跨划分重复 clip_id")
    if not result["train"]:
        raise ValueError("splits.train 不能为空")
    return result


def _load_scope(path: Path, splits: Mapping[str, list[str]]) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("标定 scope 顶层必须是 JSON 对象")
    if raw.get("schema_version") != SCOPE_SCHEMA_VERSION:
        raise ValueError("标定 scope schema_version 不兼容")
    if raw.get("split") != "train":
        raise ValueError("标定 scope 只允许 train split")
    admission_version = raw.get("admission_version")
    if not isinstance(admission_version, str) or not admission_version.strip():
        raise ValueError("标定 scope 缺少 admission_version")
    clips = raw.get("clips")
    if not isinstance(clips, dict):
        raise ValueError("标定 scope.clips 必须是对象")
    if set(clips) != set(splits["train"]):
        missing = sorted(set(splits["train"]) - set(clips))
        extra = sorted(set(clips) - set(splits["train"]))
        raise ValueError(
            f"标定 scope 与 train split 不一致: missing={missing}, extra={extra}"
        )
    by_status: dict[str, list[str]] = {
        "admitted": [],
        "pending": [],
        "excluded": [],
    }
    non_admitted: list[dict[str, str]] = []
    for clip_id, value in clips.items():
        if not isinstance(value, dict):
            raise ValueError(f"scope.clips.{clip_id} 必须是对象")
        status = value.get("status")
        if status not in by_status:
            raise ValueError(f"scope.clips.{clip_id}.status 非法: {status!r}")
        by_status[status].append(clip_id)
        if status != "admitted":
            reason = value.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"scope.clips.{clip_id}.reason 必须是非空字符串")
            non_admitted.append(
                {"clip_id": clip_id, "status": status, "reason": reason}
            )
    for key in by_status:
        by_status[key].sort()
    is_complete = bool(by_status["admitted"]) and not by_status["pending"]
    return {
        "admission_version": admission_version,
        "admitted_clip_ids": by_status["admitted"],
        "pending_clip_ids": by_status["pending"],
        "excluded_clip_ids": by_status["excluded"],
        "non_admitted_clips": sorted(
            non_admitted, key=lambda row: (row["clip_id"], row["status"])
        ),
        "is_complete": is_complete,
    }


def _validate_payload(payload: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
        raise ValueError("标定资产 schema_version 不兼容")
    if payload.get("rule_version") != CALIBRATION_RULE_VERSION:
        raise ValueError("标定资产 rule_version 不兼容")
    scope = payload.get("scope")
    coverage = payload.get("coverage")
    if not isinstance(scope, Mapping) or not isinstance(coverage, Mapping):
        raise ValueError("标定资产缺少 scope 或 coverage")
    if scope.get("split") != "train":
        raise ValueError("标定资产只允许 train split")
    admitted_ids = scope.get("admitted_clip_ids")
    if not isinstance(admitted_ids, list) or admitted_ids != sorted(admitted_ids):
        raise ValueError("标定资产 admitted_clip_ids 必须是无重复升序数组")
    if len(admitted_ids) != len(set(admitted_ids)):
        raise ValueError("标定资产 admitted_clip_ids 存在重复项")
    pending_ids = coverage.get("pending_clip_ids")
    excluded_ids = coverage.get("excluded_clip_ids")
    if not isinstance(pending_ids, list) or not isinstance(excluded_ids, list):
        raise ValueError("标定资产 coverage 缺少 pending/excluded clip_id 列表")
    if pending_ids != sorted(pending_ids) or excluded_ids != sorted(excluded_ids):
        raise ValueError("标定资产 coverage clip_id 列表必须升序")
    if coverage.get("admitted_clip_count") != len(admitted_ids):
        raise ValueError("标定资产 admitted clip 计数与列表不一致")
    calibrated_count = coverage.get("calibrated_clip_count")
    if (
        not isinstance(calibrated_count, int)
        or isinstance(calibrated_count, bool)
        or not 0 <= calibrated_count <= len(admitted_ids)
    ):
        raise ValueError("标定资产 calibrated_clip_count 非法")
    if coverage.get("pending_clip_count") != len(pending_ids):
        raise ValueError("标定资产 pending clip 计数与列表不一致")
    if coverage.get("excluded_clip_count") != len(excluded_ids):
        raise ValueError("标定资产 excluded clip 计数与列表不一致")
    non_admitted = scope.get("non_admitted_clips")
    if not isinstance(non_admitted, list):
        raise ValueError("标定资产缺少 non_admitted_clips")
    recorded_non_admitted = {
        (str(row.get("clip_id", "")), str(row.get("status", "")))
        for row in non_admitted
        if isinstance(row, Mapping)
    }
    expected_non_admitted = {
        *((clip_id, "pending") for clip_id in pending_ids),
        *((clip_id, "excluded") for clip_id in excluded_ids),
    }
    if recorded_non_admitted != expected_non_admitted:
        raise ValueError("标定资产 non_admitted_clips 与 coverage 不一致")
    if coverage.get("raw_train_clip_count") != (
        len(admitted_ids) + len(pending_ids) + len(excluded_ids)
    ):
        raise ValueError("标定资产 raw train 计数与准入状态明细不一致")
    expected_ratio = calibrated_count / len(admitted_ids) if admitted_ids else 0.0
    if coverage.get("admitted_coverage_ratio") != expected_ratio:
        raise ValueError("标定资产 admitted coverage ratio 不一致")
    expected_complete = (
        bool(admitted_ids) and not pending_ids and calibrated_count == len(admitted_ids)
    )
    if coverage.get("is_complete") != expected_complete:
        raise ValueError("标定资产 is_complete 与覆盖计数不一致")
    if (not expected_complete) and (coverage.get("scope_status") != "partial_evidence"):
        raise ValueError("存在 pending 或 admitted 未覆盖时只能标记 partial evidence")
    if expected_complete and coverage.get("scope_status") != "complete":
        raise ValueError("完整覆盖必须标记 complete")
    if (
        coverage.get("scope_status") == "complete"
        and coverage.get("is_complete") is not True
    ):
        raise ValueError("complete 标定资产的 is_complete 必须为 true")
    source_fingerprints = payload.get("source_fingerprints")
    if (
        not isinstance(source_fingerprints, Mapping)
        or len(source_fingerprints) != calibrated_count
        or set(source_fingerprints) != set(admitted_ids)
    ):
        raise ValueError("标定资产源文件覆盖与 admitted/calibrated 计数不一致")
    if payload.get("source_fingerprint") != _source_fingerprint(source_fingerprints):
        raise ValueError("标定资产源数据汇总指纹不匹配")
    if payload.get("channels") != list(ACTION_CHANNEL_NAMES):
        raise ValueError("标定资产通道集合或顺序不兼容")
    spans = payload.get("spans")
    if not isinstance(spans, list) or spans != validate_change_spans(spans):
        raise ValueError("标定资产 spans 非法")
    quantiles = payload.get("quantiles")
    if not isinstance(quantiles, Mapping):
        raise ValueError("标定资产缺少 quantiles")
    _validate_quantiles(quantiles.get("candidates"))
    provisional = quantiles.get("provisional_selected")
    if provisional != 0.95:
        raise ValueError("当前暂定分位数必须是 P95，且不得表述为最优")
    statistics = payload.get("statistics")
    if not isinstance(statistics, Mapping):
        raise ValueError("标定资产缺少 statistics")
    for family in ("endpoint_change", "activity_reference"):
        values = statistics.get(family)
        if not isinstance(values, Mapping) or set(values) != set(ACTION_CHANNEL_NAMES):
            raise ValueError(f"标定统计 {family} 的通道集合不兼容")
        for channel in ACTION_CHANNEL_NAMES:
            channel_values = values[channel]
            if not isinstance(channel_values, Mapping) or set(channel_values) != set(
                map(str, spans)
            ):
                raise ValueError(f"标定统计 {family}.{channel} 的跨度集合不兼容")
            for span in spans:
                record = channel_values[str(span)]
                if not isinstance(record, Mapping):
                    raise ValueError(f"标定统计 {family}.{channel}.{span} 必须为对象")
                valid_count = record.get("valid_pair_count")
                invalid_count = record.get("invalid_pair_count")
                if (
                    not isinstance(valid_count, int)
                    or isinstance(valid_count, bool)
                    or valid_count < 0
                    or not isinstance(invalid_count, int)
                    or isinstance(invalid_count, bool)
                    or invalid_count < 0
                ):
                    raise ValueError("标定 pair 计数必须为非负整数")
                reasons = record.get("excluded_reason_counts")
                if not isinstance(reasons, Mapping):
                    raise ValueError("标定统计缺少 excluded_reason_counts")
                if invalid_count != sum(int(value) for value in reasons.values()):
                    raise ValueError("标定 invalid_pair_count 与排除原因汇总不一致")
                q_values = record.get("quantiles")
                expected_keys = {
                    _quantile_key(float(value)) for value in quantiles["candidates"]
                }
                if not isinstance(q_values, Mapping) or set(q_values) != expected_keys:
                    raise ValueError("标定统计分位数集合不兼容")
                for value in q_values.values():
                    if value is not None and (
                        not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                    ):
                        raise ValueError("标定分位数必须为有限数值或 null")
    floors = payload.get("floors")
    if not isinstance(floors, Mapping) or set(floors) != {
        "endpoint_change_scale",
        "activity_reference",
    }:
        raise ValueError("标定资产 floors 结构不兼容")
    for name, floor_record in floors.items():
        if not isinstance(floor_record, Mapping) or set(floor_record) != {
            "value",
            "status",
        }:
            raise ValueError(f"标定资产 floors.{name} 结构不兼容")
        floor_value = _validate_floor(floor_record.get("value"), name=f"{name}.value")
        expected_status = _FLOOR_PENDING if floor_value is None else _FLOOR_EXPLICIT
        if floor_record.get("status") != expected_status:
            raise ValueError(f"标定资产 floors.{name}.status 不兼容")


def validate_change_spans(values: Sequence[int] | Any) -> list[int]:
    """校验非空、严格正整数且按 d, 2d, 4d... 逐项加倍的跨度序列。"""
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError("spans 必须是正整数数组")
    raw_values = list(values)
    if not raw_values or any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in raw_values
    ):
        raise ValueError("spans 必须是非空正整数数组")
    result = [int(value) for value in raw_values]
    if any(value < 1 for value in result):
        raise ValueError("spans 必须是非空正整数数组")
    if any(current != previous * 2 for previous, current in pairwise(result)):
        raise ValueError("spans 必须从首项开始按 d, 2d, 4d... 逐项加倍")
    return result


def validate_change_span_weights(
    weights: Mapping[Any, Any] | None,
    spans: Sequence[int] | Any,
) -> dict[int, float]:
    """严格解析跨度权重键和值，并校验键集合与跨度一一对应。"""
    if not isinstance(weights, Mapping):
        raise ValueError("change_span_weights 必须是显式映射")
    span_values = validate_change_spans(spans)
    normalized: dict[int, float] = {}
    for raw_key, raw_value in weights.items():
        span = _parse_change_span_key(raw_key)
        if span in normalized:
            raise ValueError(f"change_span_weights 存在重复整数键: {span}")
        if isinstance(raw_value, bool):
            raise ValueError("change_span_weights 必须全部有限且大于零")
        value = float(raw_value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("change_span_weights 必须全部有限且大于零")
        normalized[span] = value
    if set(normalized) != set(span_values):
        raise ValueError("change_span_weights 必须与 change_spans 一一对应")
    return normalized


def _parse_change_span_key(value: Any) -> int:
    """解析 Hydra 整数键；字符串必须是规范十进制文本且不得截断。"""
    if isinstance(value, bool):
        raise ValueError("change_span_weights 键必须是正整数键或规范整数字符串")
    if isinstance(value, Integral):
        parsed = int(value)
    elif isinstance(value, str):
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ValueError(
                "change_span_weights 键必须是正整数键或规范整数字符串"
            ) from exc
        if str(parsed) != value:
            raise ValueError("change_span_weights 键必须是正整数键或规范整数字符串")
    else:
        raise ValueError("change_span_weights 键必须是正整数键或规范整数字符串")
    if parsed < 1:
        raise ValueError("change_span_weights 键必须是正整数键或规范整数字符串")
    return parsed


def _validate_quantiles(values: Sequence[float] | Any) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError("quantiles 必须是数值数组")
    result = [float(value) for value in values]
    if any(not math.isfinite(value) or not 0.0 < value < 1.0 for value in result):
        raise ValueError("quantiles 必须位于 (0, 1) 且有限")
    for required in (0.9, 0.95, 0.99):
        if not any(math.isclose(value, required) for value in result):
            raise ValueError("quantiles 必须包含 P90/P95/P99 候选")
    return result


def _validate_provisional_quantile(value: float, candidates: Sequence[float]) -> float:
    selected = float(value)
    if not any(math.isclose(selected, candidate) for candidate in candidates):
        raise ValueError("provisional_quantile 必须来自 quantiles 候选")
    if not math.isclose(selected, 0.95):
        raise ValueError("当前暂定分位数只能标记为 P95")
    return selected


def _validate_floor(value: float | None, *, name: str) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} 必须有限且非负，或为 null")
    return result


def _finite_scale(
    values: Mapping[str, Any],
    quantile: str,
    *,
    channel: str,
    span: int,
) -> float:
    value = values.get(quantile)
    if value is None:
        raise ValueError(f"标定统计为空: channel={channel!r}, span={span}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(
            f"标定尺度必须有限且大于零: channel={channel!r}, span={span}, value={result}"
        )
    return result


def _effective_scale(
    values: Mapping[str, Any],
    quantile: str,
    *,
    floor: Any,
    channel: str,
    span: int,
    floor_name: str = "endpoint_scale_floor",
) -> float:
    value = values.get(quantile)
    if value is None:
        raise ValueError(f"标定统计为空: channel={channel!r}, span={span}")
    raw = float(value)
    if not math.isfinite(raw) or raw < 0.0:
        raise ValueError(
            f"标定尺度必须有限且非负: channel={channel!r}, span={span}, value={raw}"
        )
    effective = raw
    if floor is not None:
        floor_value = _validate_floor(float(floor), name=floor_name)
        assert floor_value is not None
        effective = max(raw, floor_value)
    if effective <= 0.0:
        raise ValueError(
            f"标定尺度为零且未配置 {floor_name}: channel={channel!r}, span={span}"
        )
    return effective


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_fingerprint(
    fingerprints: Mapping[str, Mapping[str, str]],
) -> str:
    return _canonical_sha256(fingerprints)


def _copy_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(payload, ensure_ascii=False))


def _quantile_key(value: float) -> str:
    return format(value, "g")


def _add_reason(counts: dict[str, int], reason: str, amount: int) -> None:
    counts[reason] = counts.get(reason, 0) + amount


def _exclusion_reason(left: int, right: int) -> str:
    """为无效 pair 记录一个确定、可汇总的首要原因。"""
    edge = int(EvidenceStatusCode.EDGE_COPY)
    unknown = int(EvidenceStatusCode.UNKNOWN)
    has_edge = left == edge or right == edge
    has_unknown = left == unknown or right == unknown
    if has_edge and has_unknown:
        return "edge_copy_and_unknown_endpoint"
    if has_edge:
        return "edge_copy_endpoint"
    if has_unknown:
        return "unknown_endpoint"
    return "ineligible_endpoint"
