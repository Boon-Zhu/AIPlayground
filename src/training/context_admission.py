"""Context 冲突报告、冻结准入清单与阶段 2 门禁。

本模块只处理 Context 职责。阶段 1 不读取这里的结果；Blendshape 质量、split、
缺失证据和长缺失等规则由各自独立的门禁负责。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.data.fingerprints import (
    canonical_sha256 as _canonical_sha256,
    file_sha256 as _file_sha256,
)
from typing import Any, Literal

from src.data.text_provenance import summary_provenance_is_self_consistent

ADMISSION_SCHEMA_VERSION = "context-admission/v1"
REPORT_SCHEMA_VERSION = "context-conflict-report/v1"
OBSERVATIONS_SCHEMA_VERSION = "context-observations/v1"

CONFIRMED_CONFLICT = "confirmed_conflict"
EVIDENCE_BACKED_SUSPICION = "evidence_backed_suspicion"
NO_CONTEXT_CONFLICT = "none"
VALID_CLASSIFICATIONS = {
    CONFIRMED_CONFLICT,
    EVIDENCE_BACKED_SUSPICION,
    NO_CONTEXT_CONFLICT,
}
VALID_REVIEW_STATUSES = {"unreviewed", "reviewed", "revised"}
SPLIT_NAMES = ("train", "val", "test")

GateStatus = Literal["allow", "block", "unable_to_determine"]


class ContextAdmissionError(ValueError):
    """Context 准入资产不完整、失效或禁止当前轮变更。"""


@dataclass(frozen=True)
class AdmissionDecision:
    """已冻结的 Context 准入决策。"""

    status: GateStatus
    manifest_path: Path
    report_path: Path
    manifest: dict[str, Any]
    report: dict[str, Any]

    def require_allowed(self) -> None:
        """拒绝已冻结但禁止启动或证据不足的决定。"""
        if self.status != "allow":
            reasons = self.report["decision"].get("reasons", [])
            raise ContextAdmissionError(
                f"Context 准入状态为 {self.status}，禁止阶段 2 启动；"
                f"reasons={reasons}；记录见 {self.report_path}"
            )


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContextAdmissionError(f"无法读取 JSON 资产 {path}: {exc}") from exc


def _write_json(path: Path, payload: Any) -> None:
    """原子写入 JSON，避免留下半截冻结资产。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _load_splits(path: Path) -> dict[str, list[str]]:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        raise ContextAdmissionError("splits 顶层必须是 JSON 对象")
    splits: dict[str, list[str]] = {}
    seen: set[str] = set()
    for split in SPLIT_NAMES:
        values = payload.get(split)
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(value, str) and value for value in values)
        ):
            raise ContextAdmissionError(f"splits.{split} 必须是非空字符串列表")
        if len(values) != len(set(values)):
            raise ContextAdmissionError(f"splits.{split} 存在重复 clip_id")
        overlap = seen.intersection(values)
        if overlap:
            raise ContextAdmissionError(f"splits 跨划分重复 clip_id: {sorted(overlap)}")
        seen.update(values)
        splits[split] = list(values)
    return splits


def _load_observations(path: Path) -> dict[str, dict[str, Any]]:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        raise ContextAdmissionError("Context 观察报告顶层必须是 JSON 对象")
    if payload.get("schema_version") != OBSERVATIONS_SCHEMA_VERSION:
        raise ContextAdmissionError(
            f"Context 观察报告 schema_version 必须为 {OBSERVATIONS_SCHEMA_VERSION}"
        )
    rows = payload.get("observations")
    if not isinstance(rows, list):
        raise ContextAdmissionError("Context 观察报告 observations 必须是列表")

    result: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ContextAdmissionError(f"observations[{index}] 必须是对象")
        clip_id = row.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id:
            raise ContextAdmissionError(f"observations[{index}].clip_id 必须非空")
        if clip_id in result:
            raise ContextAdmissionError(f"Context 观察报告含重复 clip_id: {clip_id}")
        classification = row.get("classification")
        if classification not in VALID_CLASSIFICATIONS:
            raise ContextAdmissionError(
                f"{clip_id}: classification 非法: {classification!r}"
            )
        review_status = row.get("review_status")
        if review_status not in VALID_REVIEW_STATUSES:
            raise ContextAdmissionError(
                f"{clip_id}: review_status 非法: {review_status!r}"
            )
        evidence = row.get("evidence")
        if not isinstance(evidence, list):
            raise ContextAdmissionError(f"{clip_id}: evidence 必须是列表")
        if classification in {CONFIRMED_CONFLICT, EVIDENCE_BACKED_SUSPICION}:
            if not evidence:
                raise ContextAdmissionError(
                    f"{clip_id}: {classification} 必须包含具体 evidence"
                )
            for evidence_index, item in enumerate(evidence):
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("code"), str)
                    or not item["code"].strip()
                    or not isinstance(item.get("detail"), str)
                    or not item["detail"].strip()
                ):
                    raise ContextAdmissionError(
                        f"{clip_id}: evidence[{evidence_index}] 需要非空 code/detail"
                    )
        impact_scope = row.get("impact_scope")
        if (
            not isinstance(impact_scope, dict)
            or not isinstance(impact_scope.get("fields"), list)
            or not all(isinstance(field, str) for field in impact_scope["fields"])
            or not isinstance(impact_scope.get("description"), str)
        ):
            raise ContextAdmissionError(f"{clip_id}: impact_scope 结构非法")
        source_files = row.get("source_files")
        if not isinstance(source_files, list) or not all(
            isinstance(item, str) and item for item in source_files
        ):
            raise ContextAdmissionError(f"{clip_id}: source_files 必须是字符串列表")
        result[clip_id] = row
    return result


def _load_criteria(path: Path) -> dict[str, Any]:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        raise ContextAdmissionError("准入判据顶层必须是 JSON 对象")
    criteria_version = payload.get("criteria_version")
    if not isinstance(criteria_version, str) or not criteria_version.strip():
        raise ContextAdmissionError("准入判据 criteria_version 必须非空")
    failure_rate = payload.get("failure_rate")
    if not isinstance(failure_rate, dict):
        raise ContextAdmissionError("准入判据 failure_rate 必须是对象")
    if failure_rate.get("metric") != "unresolved_fraction":
        raise ContextAdmissionError("failure_rate.metric 必须为 unresolved_fraction")
    threshold = failure_rate.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not 0.0 <= float(threshold) <= 1.0
    ):
        raise ContextAdmissionError("failure_rate.threshold 必须在 [0, 1]")
    if failure_rate.get("comparison") not in {"gt", "gte"}:
        raise ContextAdmissionError("failure_rate.comparison 必须为 gt 或 gte")
    systemic_codes = payload.get("systemic_evidence_codes")
    if not isinstance(systemic_codes, list) or not all(
        isinstance(code, str) and code for code in systemic_codes
    ):
        raise ContextAdmissionError("systemic_evidence_codes 必须是字符串列表")
    return payload


def _source_file_fingerprints(
    observations_path: Path, observations: dict[str, dict[str, Any]]
) -> tuple[dict[str, str], list[str], list[str]]:
    fingerprints: dict[str, str] = {}
    missing: list[str] = []
    invalid_provenance: list[str] = []
    base = observations_path.parent
    for clip_id, row in observations.items():
        if not row["source_files"]:
            missing.append(f"{clip_id}:<source_files>")
            continue
        if not any(
            Path(raw_path).name.endswith("_summary.json")
            for raw_path in row["source_files"]
        ):
            expected_summary = base / "processed" / clip_id / f"{clip_id}_summary.json"
            missing.append(f"{clip_id}:{expected_summary}")
            continue
        for raw_path in row["source_files"]:
            path = Path(raw_path)
            if not path.is_absolute():
                path = base / path
            resolved = path.resolve()
            if not resolved.is_file():
                missing.append(f"{clip_id}:{resolved}")
                continue
            fingerprints[str(resolved)] = _file_sha256(resolved)
            if resolved.name.endswith("_summary.json"):
                provenance_path = resolved.with_name(
                    resolved.name.removesuffix("_summary.json")
                    + "_summary_provenance.json"
                )
                if not summary_provenance_is_self_consistent(
                    summary_path=resolved,
                    provenance_path=provenance_path,
                ):
                    invalid_provenance.append(f"{clip_id}:{provenance_path}")
                    continue
                fingerprints[str(provenance_path.resolve())] = _file_sha256(
                    provenance_path
                )
    return fingerprints, missing, invalid_provenance


def _classify_rows(
    splits: dict[str, list[str]], observations: dict[str, dict[str, Any]]
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    confirmed: list[dict[str, Any]] = []
    suspicion: list[dict[str, Any]] = []
    unreviewed: list[dict[str, Any]] = []
    reviewed_clean: list[dict[str, Any]] = []
    split_by_clip = {
        clip_id: split for split in SPLIT_NAMES for clip_id in splits[split]
    }
    for clip_id, row in observations.items():
        enriched = dict(row)
        enriched["split"] = split_by_clip[clip_id]
        classification = row["classification"]
        if classification == CONFIRMED_CONFLICT:
            enriched["current_round_disposition"] = "isolated_stage2"
            confirmed.append(enriched)
        elif classification == EVIDENCE_BACKED_SUSPICION:
            enriched["current_round_disposition"] = "isolated_stage2"
            suspicion.append(enriched)
        elif row["review_status"] == "unreviewed" and not row["evidence"]:
            enriched["current_round_disposition"] = "admitted_stage2"
            unreviewed.append(enriched)
        else:
            enriched["current_round_disposition"] = "admitted_stage2"
            reviewed_clean.append(enriched)
    return confirmed, suspicion, unreviewed, reviewed_clean


def _report_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    return (SPLIT_NAMES.index(row["split"]), row["clip_id"])


def _write_frozen_assets(
    *,
    round_id: str,
    output_dir: Path,
    criteria: dict[str, Any] | None,
    input_files: set[Path],
    report: dict[str, Any],
    stage2: dict[str, Any],
) -> AdmissionDecision:
    manifest_path = output_dir / "admission_manifest.json"
    report_path = output_dir / "context_conflict_report.json"
    receipt_path = output_dir / "admission_manifest.sha256"
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(report_path, report)
    input_fingerprints = {
        str(path.resolve()): _file_sha256(path)
        for path in sorted(input_files, key=str)
        if path.is_file()
    }
    manifest = {
        "schema_version": ADMISSION_SCHEMA_VERSION,
        "round_id": round_id,
        "created_at": datetime.now(UTC).isoformat(),
        "criteria_version": (
            criteria.get("criteria_version") if isinstance(criteria, dict) else None
        ),
        "criteria": criteria,
        "input_fingerprints": input_fingerprints,
        "report_path": str(report_path.resolve()),
        "report_fingerprint": _file_sha256(report_path),
        "decision": report["decision"],
        "stage1": {
            "context_policy": "not_used",
            "admission": "blendshape_and_other_independent_gates",
            "excluded_by_context": [],
        },
        "stage2": stage2,
    }
    manifest["manifest_version"] = _canonical_sha256(manifest)
    _write_json(manifest_path, manifest)
    receipt_path.write_text(_file_sha256(manifest_path) + "\n", encoding="utf-8")
    return AdmissionDecision(
        status=report["decision"]["status"],
        manifest_path=manifest_path,
        report_path=report_path,
        manifest=manifest,
        report=report,
    )


def _write_unable_decision(
    *,
    round_id: str,
    output_dir: Path,
    splits: dict[str, list[str]],
    observations: dict[str, dict[str, Any]],
    criteria: dict[str, Any] | None,
    input_files: set[Path],
    reason: str,
    details: list[str],
    decision_fields: dict[str, Any] | None = None,
) -> AdmissionDecision:
    expected_ids = {clip_id for values in splits.values() for clip_id in values}
    filt_observations = {
        clip_id: row for clip_id, row in observations.items() if clip_id in expected_ids
    }
    confirmed, suspicion, unreviewed, reviewed_clean = _classify_rows(
        splits, filt_observations
    )
    isolated = {
        CONFIRMED_CONFLICT: {split: [] for split in SPLIT_NAMES},
        EVIDENCE_BACKED_SUSPICION: {split: [] for split in SPLIT_NAMES},
    }
    for row in confirmed:
        isolated[CONFIRMED_CONFLICT][row["split"]].append(row["clip_id"])
    for row in suspicion:
        isolated[EVIDENCE_BACKED_SUSPICION][row["split"]].append(row["clip_id"])
    isolated_ids = {row["clip_id"] for row in [*confirmed, *suspicion]}
    admitted_by_split = {
        split: [clip_id for clip_id in splits[split] if clip_id not in isolated_ids]
        for split in SPLIT_NAMES
    }
    decision = {
        "status": "unable_to_determine",
        "reasons": [reason],
        "details": details,
    }
    if decision_fields:
        decision.update(decision_fields)
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "round_id": round_id,
        "criteria_version": (
            criteria.get("criteria_version") if isinstance(criteria, dict) else None
        ),
        "classification_counts": {
            CONFIRMED_CONFLICT: len(confirmed),
            EVIDENCE_BACKED_SUSPICION: len(suspicion),
            "unreviewed_without_evidence": len(unreviewed),
            "reviewed_without_conflict": len(reviewed_clean),
        },
        "confirmed_conflicts": sorted(confirmed, key=_report_sort_key),
        "evidence_backed_suspicions": sorted(suspicion, key=_report_sort_key),
        "unreviewed_without_evidence": sorted(unreviewed, key=_report_sort_key),
        "reviewed_without_conflict": sorted(reviewed_clean, key=_report_sort_key),
        "decision": decision,
    }
    return _write_frozen_assets(
        round_id=round_id,
        output_dir=output_dir,
        criteria=criteria,
        input_files=input_files,
        report=report,
        stage2={
            "eligible_by_split": splits,
            "admitted_by_split": admitted_by_split,
            "isolated_by_class": isolated,
        },
    )


def freeze_context_admission(
    *,
    round_id: str,
    splits_path: Path,
    observations_path: Path,
    criteria_path: Path,
    output_dir: Path,
) -> AdmissionDecision:
    """生成并冻结一轮 Context 冲突报告、阶段 2 清单和指纹回执。

    同一输出目录不允许重新冻结；修订或复核结果必须使用新的 ``round_id`` 和输出
    目录，从而进入下一轮。
    """
    if not round_id.strip():
        raise ContextAdmissionError("round_id 不能为空")
    output_paths = (
        output_dir / "admission_manifest.json",
        output_dir / "context_conflict_report.json",
        output_dir / "admission_manifest.sha256",
    )
    if any(path.exists() for path in output_paths):
        raise ContextAdmissionError(f"当前轮已冻结，不能动态改写: {output_dir}")

    splits = _load_splits(splits_path)
    observations = _load_observations(observations_path)
    try:
        criteria = _load_criteria(criteria_path)
    except ContextAdmissionError as exc:
        raw_criteria = None
        try:
            candidate = _load_json(criteria_path)
            if isinstance(candidate, dict):
                raw_criteria = candidate
        except ContextAdmissionError:
            pass
        return _write_unable_decision(
            round_id=round_id,
            output_dir=output_dir,
            splits=splits,
            observations=observations,
            criteria=raw_criteria,
            input_files={splits_path, observations_path, criteria_path},
            reason="criteria_unknown_or_insufficient",
            details=[str(exc)],
        )

    expected_ids = {clip_id for values in splits.values() for clip_id in values}
    observed_ids = set(observations)
    if missing := sorted(expected_ids - observed_ids):
        return _write_unable_decision(
            round_id=round_id,
            output_dir=output_dir,
            splits=splits,
            observations=observations,
            criteria=criteria,
            input_files={splits_path, observations_path, criteria_path},
            reason="missing_observations",
            details=[f"Context 观察报告缺少 clip_id: {missing}"],
            decision_fields={"missing_clip_ids": missing},
        )
    if extra := sorted(observed_ids - expected_ids):
        return _write_unable_decision(
            round_id=round_id,
            output_dir=output_dir,
            splits=splits,
            observations=observations,
            criteria=criteria,
            input_files={splits_path, observations_path, criteria_path},
            reason="observations_outside_splits",
            details=[f"Context 观察报告含 split 外 clip_id: {extra}"],
            decision_fields={"unexpected_clip_ids": extra},
        )

    confirmed, suspicion, unreviewed, reviewed_clean = _classify_rows(
        splits, observations
    )
    isolated = {
        CONFIRMED_CONFLICT: {split: [] for split in SPLIT_NAMES},
        EVIDENCE_BACKED_SUSPICION: {split: [] for split in SPLIT_NAMES},
    }
    for row in confirmed:
        isolated[CONFIRMED_CONFLICT][row["split"]].append(row["clip_id"])
    for row in suspicion:
        isolated[EVIDENCE_BACKED_SUSPICION][row["split"]].append(row["clip_id"])

    isolated_ids = {row["clip_id"] for row in [*confirmed, *suspicion]}
    admitted_by_split = {
        split: [clip_id for clip_id in splits[split] if clip_id not in isolated_ids]
        for split in SPLIT_NAMES
    }

    eligible_count = len(expected_ids)
    unresolved_count = len(isolated_ids)
    unresolved_fraction = unresolved_count / eligible_count
    failure_rate = criteria["failure_rate"]
    threshold = float(failure_rate["threshold"])
    threshold_hit = (
        unresolved_fraction > threshold
        if failure_rate["comparison"] == "gt"
        else unresolved_fraction >= threshold
    )
    systemic_codes = set(criteria["systemic_evidence_codes"])
    systemic_hits = sorted(
        {
            evidence["code"]
            for row in [*confirmed, *suspicion]
            for evidence in row["evidence"]
            if evidence["code"] in systemic_codes
        }
    )
    status: GateStatus = "block" if threshold_hit or systemic_hits else "allow"
    reasons: list[str] = []
    if threshold_hit:
        reasons.append("unresolved_fraction_threshold_hit")
    if systemic_hits:
        reasons.append("systemic_evidence_code_hit")

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "round_id": round_id,
        "criteria_version": criteria["criteria_version"],
        "classification_counts": {
            CONFIRMED_CONFLICT: len(confirmed),
            EVIDENCE_BACKED_SUSPICION: len(suspicion),
            "unreviewed_without_evidence": len(unreviewed),
            "reviewed_without_conflict": len(reviewed_clean),
        },
        "confirmed_conflicts": sorted(confirmed, key=_report_sort_key),
        "evidence_backed_suspicions": sorted(suspicion, key=_report_sort_key),
        "unreviewed_without_evidence": sorted(unreviewed, key=_report_sort_key),
        "reviewed_without_conflict": sorted(reviewed_clean, key=_report_sort_key),
        "decision": {
            "status": status,
            "reasons": reasons,
            "eligible_stage2_clips": eligible_count,
            "unresolved_clips": unresolved_count,
            "unresolved_fraction": unresolved_fraction,
            "threshold": threshold,
            "comparison": failure_rate["comparison"],
            "systemic_evidence_codes": sorted(systemic_codes),
            "systemic_evidence_hits": systemic_hits,
        },
    }

    source_fingerprints, missing_sources, invalid_provenance = (
        _source_file_fingerprints(observations_path, observations)
    )
    if missing_sources:
        return _write_unable_decision(
            round_id=round_id,
            output_dir=output_dir,
            splits=splits,
            observations=observations,
            criteria=criteria,
            input_files={splits_path, observations_path, criteria_path},
            reason="missing_context_or_summary_assets",
            details=sorted(missing_sources),
            decision_fields={"missing_assets": sorted(missing_sources)},
        )
    if invalid_provenance:
        return _write_unable_decision(
            round_id=round_id,
            output_dir=output_dir,
            splits=splits,
            observations=observations,
            criteria=criteria,
            input_files={splits_path, observations_path, criteria_path},
            reason="invalid_summary_provenance",
            details=sorted(invalid_provenance),
            decision_fields={"invalid_summary_provenance": sorted(invalid_provenance)},
        )

    input_files = {
        splits_path.resolve(),
        observations_path.resolve(),
        criteria_path.resolve(),
    }
    input_files.update(Path(path) for path in source_fingerprints)
    return _write_frozen_assets(
        round_id=round_id,
        output_dir=output_dir,
        criteria=criteria,
        input_files=input_files,
        report=report,
        stage2={
            "eligible_by_split": splits,
            "admitted_by_split": admitted_by_split,
            "isolated_by_class": isolated,
            "summary_sources_by_clip": {
                clip_id: [
                    str((observations_path.parent / path).resolve())
                    for path in row["source_files"]
                    if Path(path).name == f"{clip_id}_summary.json"
                ]
                for clip_id, row in observations.items()
            },
        },
    )


def load_frozen_context_admission(
    manifest_path: Path, *, coverage: dict[str, Any] | None = None
) -> AdmissionDecision:
    """读取并验证冻结回执、报告指纹和全部输入资产指纹。"""
    receipt_path = manifest_path.with_suffix(".sha256")
    if not manifest_path.is_file() or not receipt_path.is_file():
        raise ContextAdmissionError(
            f"Context 准入清单或冻结回执不存在: {manifest_path}, {receipt_path}"
        )
    expected_manifest_sha = receipt_path.read_text(encoding="utf-8").strip()
    actual_manifest_sha = _file_sha256(manifest_path)
    if expected_manifest_sha != actual_manifest_sha:
        raise ContextAdmissionError("Context 准入清单与冻结回执不一致")

    manifest = _load_json(manifest_path)
    if not isinstance(manifest, dict):
        raise ContextAdmissionError("Context 准入清单顶层必须是 JSON 对象")
    if manifest.get("schema_version") != ADMISSION_SCHEMA_VERSION:
        raise ContextAdmissionError(
            f"Context 准入清单 schema_version 必须为 {ADMISSION_SCHEMA_VERSION}"
        )
    recorded_manifest_version = manifest.get("manifest_version")
    unsigned_manifest = dict(manifest)
    unsigned_manifest.pop("manifest_version", None)
    if recorded_manifest_version != _canonical_sha256(unsigned_manifest):
        raise ContextAdmissionError("Context 准入清单内容指纹不一致")

    report_path = Path(str(manifest.get("report_path", "")))
    if not report_path.is_file():
        raise ContextAdmissionError(f"Context 冲突报告不存在: {report_path}")
    if manifest.get("report_fingerprint") != _file_sha256(report_path):
        raise ContextAdmissionError("Context 冲突报告与冻结清单指纹不一致")

    raw_fingerprints = manifest.get("input_fingerprints")
    if not isinstance(raw_fingerprints, dict) or not raw_fingerprints:
        raise ContextAdmissionError("Context 准入清单缺少输入资产指纹")
    changed: list[str] = []
    missing: list[str] = []
    checked: list[str] = []
    verified: list[str] = []
    if coverage is not None:
        coverage.update(
            requested_input_count=len(raw_fingerprints),
            checked_inputs=checked,
            verified_inputs=verified,
        )
    for raw_path, expected_sha in raw_fingerprints.items():
        if not isinstance(raw_path, str) or not isinstance(expected_sha, str):
            raise ContextAdmissionError("Context 准入输入指纹结构非法")
        path = Path(raw_path)
        checked.append(raw_path)
        if not path.is_file():
            missing.append(raw_path)
        elif _file_sha256(path) != expected_sha:
            changed.append(raw_path)
        else:
            verified.append(raw_path)
    if missing or changed:
        raise ContextAdmissionError(
            "当前轮 Context 输入资产已失效或被修改；"
            f"missing={missing}, changed={changed}"
        )

    decision = manifest.get("decision")
    if not isinstance(decision, dict) or decision.get("status") not in {
        "allow",
        "block",
        "unable_to_determine",
    }:
        raise ContextAdmissionError("Context 准入决策结构非法")
    report = _load_json(report_path)
    if not isinstance(report, dict):
        raise ContextAdmissionError("Context 冲突报告顶层必须是 JSON 对象")
    return AdmissionDecision(
        status=decision["status"],
        manifest_path=manifest_path,
        report_path=report_path,
        manifest=manifest,
        report=report,
    )


def apply_context_admission(
    splits: dict[str, list[str]], manifest_path: Path, *, data_dir: Path | None = None
) -> dict[str, list[str]]:
    """只在阶段 2 消费冻结清单；阻断或证据不足时拒绝训练启动。"""
    decision = load_frozen_context_admission(manifest_path)
    return bind_context_splits(decision, splits, data_dir=data_dir)


def require_allowed_context(
    manifest_path: Path, *, coverage: dict[str, Any] | None = None
) -> AdmissionDecision:
    """检查冻结输入与 allow 决策，独立于当前训练划分。"""
    decision = load_frozen_context_admission(manifest_path, coverage=coverage)
    decision.require_allowed()
    return decision


def bind_context_splits(
    decision: AdmissionDecision,
    splits: dict[str, list[str]],
    *,
    data_dir: Path | None,
    coverage: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    """将当前划分及实际消费的摘要绑定到已通过的冻结清单。"""
    decision.require_allowed()
    stage2 = decision.manifest.get("stage2")
    if not isinstance(stage2, dict):
        raise ContextAdmissionError("Context 准入清单缺少 stage2")
    eligible_by_split = stage2.get("eligible_by_split")
    admitted_by_split = stage2.get("admitted_by_split")
    if eligible_by_split != splits:
        raise ContextAdmissionError("当前 splits 与冻结 Context 准入清单不一致")
    if not isinstance(admitted_by_split, dict):
        raise ContextAdmissionError("Context 准入清单缺少 admitted_by_split")
    result: dict[str, list[str]] = {}
    for split in SPLIT_NAMES:
        values = admitted_by_split.get(split)
        if not isinstance(values, list) or not all(
            isinstance(clip_id, str) for clip_id in values
        ):
            raise ContextAdmissionError(
                f"Context 准入清单 stage2.admitted_by_split.{split} 非法"
            )
        result[split] = list(values)
    if data_dir is not None:
        verified: list[str] = []
        if coverage is not None:
            coverage["verified_summary_clip_ids"] = verified
        fingerprints = decision.manifest["input_fingerprints"]
        for clip_id in (item for ids in result.values() for item in ids):
            summary = (data_dir / clip_id / f"{clip_id}_summary.json").resolve()
            provenance = summary.with_name(f"{clip_id}_summary_provenance.json")
            summary_sources = stage2.get("summary_sources_by_clip", {})
            if (
                not isinstance(summary_sources, dict)
                or str(summary) not in summary_sources.get(clip_id, [])
                or str(summary) not in fingerprints
                or str(provenance) not in fingerprints
            ):
                raise ContextAdmissionError(
                    f"{clip_id}: Dataset 实际摘要及 provenance 未纳入冻结清单"
                )
            if not summary_provenance_is_self_consistent(
                summary_path=summary, provenance_path=provenance
            ):
                raise ContextAdmissionError(
                    f"{clip_id}: Dataset 实际摘要 provenance 无效"
                )
            verified.append(clip_id)
    return result
