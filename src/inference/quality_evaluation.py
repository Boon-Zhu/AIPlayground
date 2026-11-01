"""独立 free 生成质量评价；阈值与适用区间均由冻结协议提供。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from src.blendshape import BLENDSHAPE_NAMES
from src.data.missing_evidence import EvidenceStatus


@dataclass(frozen=True)
class QualityProtocol:
    """完整质量协议；不内置生产参数。"""

    version: str
    sample_manifest: str
    sample_sha256: str
    generation_mode: str
    mouth_channels: tuple[str, ...]
    mouth_min_gt_change: float
    mouth_max_change_error: float
    mouth_max_position_error: float
    static_channels: tuple[str, ...]
    static_long_span: int
    static_max_short_change: float
    static_max_long_change: float
    blink_max_penalty: float
    mouth_min_clips: int
    mouth_min_units: int
    blink_min_clips: int
    blink_min_units: int
    static_min_clips: int
    static_min_units: int

    def __post_init__(self) -> None:
        if (
            not self.version.strip()
            or not self.sample_manifest.strip()
            or len(self.sample_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.sample_sha256)
        ):
            raise ValueError("质量协议版本、样本清单及 SHA256 必须完整冻结")
        if self.generation_mode != "isolated":
            raise ValueError("目前质量评价仅支持 isolated 连续 free 模式")
        if any(not name.startswith(("mouth", "jaw")) for name in self.mouth_channels):
            raise ValueError("口型通道必须属于 mouth 或 jaw")
        for channels in (self.mouth_channels, self.static_channels):
            if (
                not channels
                or len(set(channels)) != len(channels)
                or any(
                    name not in BLENDSHAPE_NAMES or name == "_neutral"
                    for name in channels
                )
            ):
                raise ValueError("质量协议通道不合法")
        for value in (
            self.mouth_min_gt_change,
            self.mouth_max_change_error,
            self.mouth_max_position_error,
            self.static_max_short_change,
            self.static_max_long_change,
            self.blink_max_penalty,
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError("质量阈值必须有限且非负")
        if (
            self.mouth_min_gt_change <= 0
            or isinstance(self.static_long_span, bool)
            or not isinstance(self.static_long_span, int)
            or self.static_long_span < 2
        ):
            raise ValueError("发音真值变化须为正且长期跨度至少为 2")
        for value in (
            self.mouth_min_clips,
            self.mouth_min_units,
            self.blink_min_clips,
            self.blink_min_units,
            self.static_min_clips,
            self.static_min_units,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("覆盖阈值须为正整数")

    def coverage(self) -> dict[str, dict[str, int]]:
        """集合级覆盖下限。"""
        return {
            name: {
                "min_clips": getattr(self, f"{name}_min_clips"),
                "min_units": getattr(self, f"{name}_min_units"),
            }
            for name in ("mouth", "blink", "static")
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _range_mask(ranges: Any, length: int) -> np.ndarray:
    if not isinstance(ranges, list):
        raise ValueError("适用区间必须是列表")
    mask = np.zeros(length, dtype=bool)
    for pair in ranges:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in pair)
        ):
            raise ValueError("适用区间必须是 [start, end)")
        start, end = pair
        if not 0 <= start < end <= length or mask[start:end].any():
            raise ValueError("适用区间越界或重复")
        mask[start:end] = True
    return mask


def evaluate_quality_source(
    gt: np.ndarray,
    pred: np.ndarray,
    *,
    reference: Mapping[str, Any],
    evidence: Sequence[EvidenceStatus],
    blink: Mapping[str, Any] | None,
    protocol: QualityProtocol,
) -> dict[str, dict[str, Any]]:
    """同一源片段上的适用语音变化、眨眼和静止残差；不使用窗口分母。"""

    def insufficient(reason: str) -> dict[str, Any]:
        return {"status": "insufficient_evidence", "reason": reason, "units": 0}

    if gt.shape != pred.shape or gt.ndim != 2 or gt.shape[1] != len(BLENDSHAPE_NAMES):
        return {
            name: insufficient("full_source_frame_count_required")
            for name in ("mouth", "blink", "static")
        }
    if (
        len(evidence) != len(gt)
        or not np.isfinite(gt).all()
        or not np.isfinite(pred).all()
    ):
        return {
            name: insufficient("invalid_sequence_or_evidence")
            for name in ("mouth", "blink", "static")
        }
    reliable = np.array([status == EvidenceStatus.RELIABLE for status in evidence])
    result: dict[str, dict[str, Any]] = {}
    for name, span in (("mouth", 1), ("static", protocol.static_long_span)):
        provenance = reference.get(f"{name}_evidence")
        if (
            not isinstance(provenance, Mapping)
            or not isinstance(provenance.get("source"), str)
            or not provenance["source"].strip()
            or not isinstance(provenance.get("version"), str)
            or not provenance["version"].strip()
        ):
            result[name] = insufficient("applicability_evidence_missing")
            continue
        try:
            mask = _range_mask(reference[f"{name}_ranges"], len(gt))
        except (KeyError, ValueError, TypeError) as exc:
            result[name] = insufficient(f"invalid_reference: {exc}")
            continue
        if not mask.any():
            result[name] = {
                "status": "not_applicable",
                "units": 0,
                "reason": "explicit_empty_ranges",
            }
            continue
        if not reliable[mask].all():
            result[name] = insufficient("unreliable_applicable_frames")
            continue
        indices = [
            BLENDSHAPE_NAMES.index(c) for c in getattr(protocol, f"{name}_channels")
        ]

        def changes(lag: int) -> tuple[np.ndarray, np.ndarray]:
            if lag >= len(mask):
                empty = np.empty((0, len(indices)), dtype=np.float32)
                return empty, empty
            valid = np.array(
                [mask[i : i + lag + 1].all() for i in range(len(mask) - lag)],
                dtype=bool,
            )
            return (gt[lag:, indices] - gt[:-lag, indices])[valid], (
                pred[lag:, indices] - pred[:-lag, indices]
            )[valid]

        truth_short, predicted_short = changes(1)
        if name == "mouth":
            if not len(truth_short):
                result[name] = insufficient("no_speech_pairs")
                continue
            motion = float(np.abs(truth_short).mean())
            error = float(np.abs(predicted_short - truth_short).mean())
            position_error = float(
                np.abs(pred[mask][:, indices] - gt[mask][:, indices]).mean(axis=0).max()
            )
            status = (
                "insufficient_evidence"
                if motion < protocol.mouth_min_gt_change
                else (
                    "pass"
                    if error <= protocol.mouth_max_change_error
                    and position_error <= protocol.mouth_max_position_error
                    else "fail"
                )
            )
            result[name] = {
                "status": status,
                "units": len(truth_short),
                "ground_truth_change": motion,
                "change_error": error,
                "position_error": position_error,
                "applicable_frames": int(mask.sum()),
            }
        else:
            truth_long, _ = changes(span)
            if not len(truth_short) or not len(truth_long):
                result[name] = insufficient("no_static_pairs_at_required_spans")
                continue
            short_error = float(np.abs(predicted_short - truth_short).mean())
            valid_long = np.array(
                [mask[i : i + span + 1].all() for i in range(len(mask) - span)],
                dtype=bool,
            )
            residual = pred[:, indices] - gt[:, indices]
            long_error = float(
                np.maximum(np.abs(residual[span:]) - np.abs(residual[:-span]), 0)[
                    valid_long
                ].mean()
            )
            result[name] = {
                "status": "pass"
                if short_error <= protocol.static_max_short_change
                and long_error <= protocol.static_max_long_change
                else "fail",
                "units": len(truth_long),
                "short_residual_change": short_error,
                "long_residual_growth": long_error,
                "short_pairs": len(truth_short),
                "long_span": span,
                "applicable_frames": int(mask.sum()),
            }
    if blink is None:
        return result
    if blink.get("status") != "evaluated":
        result["blink"] = insufficient(
            str(blink.get("reason", "blink_source_incomplete"))
        )
    else:
        stage2 = blink["stage2"]
        count = int(stage2["truth_count"])
        penalty = float(stage2["penalty"])
        status = (
            "fail"
            if penalty > protocol.blink_max_penalty
            else ("pass" if count else "not_applicable")
        )
        result["blink"] = {
            "status": status,
            "units": count,
            "penalty": penalty,
            "predictions": stage2["prediction_count"],
            "denominator": "source_clip",
        }
    return result
