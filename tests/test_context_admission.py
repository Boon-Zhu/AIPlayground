"""Context 冲突报告与训练准入边界测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from src.data.text_provenance import (
    summary_provenance_payload,
    summary_source_fingerprint,
)
from src.training.context_admission import (
    ContextAdmissionError,
    freeze_context_admission,
    load_frozen_context_admission,
)


def _write_json(path: Path, payload: Any) -> None:
    if (
        isinstance(payload, dict)
        and payload.get("schema_version") == "context-observations/v1"
    ):
        for row in payload.get("observations", []):
            if isinstance(row, dict) and not row.get("source_files"):
                clip_id = str(row["clip_id"])
                summary_path = _write_summary_fixture(
                    path.parent,
                    clip_id,
                    {
                        "emotion": "平静",
                        "traits": ["沉稳"],
                        "context": f"{clip_id} 摘要",
                    },
                )
                row["source_files"] = [str(summary_path.relative_to(path.parent))]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_summary_fixture(
    tmp_path: Path, clip_id: str, summary: dict[str, object]
) -> Path:
    clip_dir = tmp_path / "processed" / clip_id
    transcript_path = clip_dir / "transcript.txt"
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_path.write_text(f"{clip_id} 台词", encoding="utf-8")
    summary_bytes = json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8")
    summary_path = clip_dir / f"{clip_id}_summary.json"
    summary_path.write_bytes(summary_bytes)
    source_fingerprint = summary_source_fingerprint(
        current_line=f"{clip_id} 台词",
        dialogue_context=str(summary.get("context", "")),
        character_overview={"name": "甲"},
        summarizer_config={"summary_mode": "deterministic"},
        source_files={"transcript": transcript_path},
    )
    provenance = summary_provenance_payload(
        summary=summary,
        source_fingerprint=source_fingerprint,
        summary_bytes=summary_bytes,
        source_files={"transcript": transcript_path},
    )
    _write_json(
        clip_dir / f"{clip_id}_summary_provenance.json",
        provenance,
    )
    return summary_path


def test_freeze_reports_context_classes_and_isolates_only_stage2(
    tmp_path: Path,
) -> None:
    splits_path = tmp_path / "splits.json"
    observations_path = tmp_path / "context_observations.json"
    criteria_path = tmp_path / "criteria.json"
    output_dir = tmp_path / "admission"
    clip_ids = [
        "clip_conflict",
        "clip_suspicion",
        "clip_unreviewed_clean",
        "clip_reviewed_clean",
    ]
    for clip_id in clip_ids:
        _write_summary_fixture(
            tmp_path,
            clip_id,
            {"emotion": "平静", "traits": ["沉稳"], "context": f"{clip_id} 摘要"},
        )

    _write_json(
        splits_path,
        {"train": clip_ids, "val": ["clip_val"], "test": ["clip_test"]},
    )
    _write_summary_fixture(
        tmp_path,
        "clip_val",
        {"emotion": "平静", "traits": ["沉稳"], "context": "val"},
    )
    _write_summary_fixture(
        tmp_path,
        "clip_test",
        {"emotion": "平静", "traits": ["沉稳"], "context": "test"},
    )
    observations = {
        "schema_version": "context-observations/v1",
        "observations": [
            {
                "clip_id": "clip_conflict",
                "classification": "confirmed_conflict",
                "review_status": "reviewed",
                "evidence": [
                    {
                        "code": "speaker_mismatch",
                        "detail": "当前台词属于另一角色",
                    }
                ],
                "impact_scope": {
                    "fields": ["current_line", "character_overview"],
                    "description": "角色和台词均错配",
                },
                "source_files": ["processed/clip_conflict/clip_conflict_summary.json"],
            },
            {
                "clip_id": "clip_suspicion",
                "classification": "evidence_backed_suspicion",
                "review_status": "unreviewed",
                "evidence": [
                    {
                        "code": "scene_context_disagreement",
                        "detail": "对话上下文与场次概述冲突",
                    }
                ],
                "impact_scope": {
                    "fields": ["dialogue_context"],
                    "description": "语境可能错配",
                },
                "source_files": [
                    "processed/clip_suspicion/clip_suspicion_summary.json"
                ],
            },
            {
                "clip_id": "clip_unreviewed_clean",
                "classification": "none",
                "review_status": "unreviewed",
                "evidence": [],
                "impact_scope": {"fields": [], "description": "无已知影响"},
                "source_files": [
                    "processed/clip_unreviewed_clean/clip_unreviewed_clean_summary.json"
                ],
            },
            {
                "clip_id": "clip_reviewed_clean",
                "classification": "none",
                "review_status": "reviewed",
                "evidence": [],
                "impact_scope": {"fields": [], "description": "人工复核通过"},
                "source_files": [
                    "processed/clip_reviewed_clean/clip_reviewed_clean_summary.json"
                ],
            },
            {
                "clip_id": "clip_val",
                "classification": "none",
                "review_status": "unreviewed",
                "evidence": [],
                "impact_scope": {"fields": [], "description": "无已知影响"},
                "source_files": ["processed/clip_val/clip_val_summary.json"],
            },
            {
                "clip_id": "clip_test",
                "classification": "none",
                "review_status": "unreviewed",
                "evidence": [],
                "impact_scope": {"fields": [], "description": "无已知影响"},
                "source_files": ["processed/clip_test/clip_test_summary.json"],
            },
        ],
    }
    _write_json(observations_path, observations)
    _write_json(
        criteria_path,
        {
            "criteria_version": "fixture-v1",
            "failure_rate": {
                "metric": "unresolved_fraction",
                "threshold": 0.5,
                "comparison": "gt",
            },
            "systemic_evidence_codes": [],
        },
    )

    decision = freeze_context_admission(
        round_id="round-fixture-1",
        splits_path=splits_path,
        observations_path=observations_path,
        criteria_path=criteria_path,
        output_dir=output_dir,
    )

    assert decision.status == "allow"
    assert decision.manifest_path.is_file()
    assert decision.report_path.is_file()
    assert [row["clip_id"] for row in decision.report["confirmed_conflicts"]] == [
        "clip_conflict"
    ]
    assert decision.report["confirmed_conflicts"][0]["evidence"][0]["code"] == (
        "speaker_mismatch"
    )
    assert decision.report["confirmed_conflicts"][0]["impact_scope"]["fields"] == [
        "current_line",
        "character_overview",
    ]
    assert (
        decision.report["confirmed_conflicts"][0]["current_round_disposition"]
        == "isolated_stage2"
    )
    assert [
        row["clip_id"] for row in decision.report["evidence_backed_suspicions"]
    ] == ["clip_suspicion"]
    assert [
        row["clip_id"] for row in decision.report["unreviewed_without_evidence"]
    ] == ["clip_unreviewed_clean", "clip_val", "clip_test"]

    stage2 = decision.manifest["stage2"]
    assert stage2["admitted_by_split"]["train"] == [
        "clip_unreviewed_clean",
        "clip_reviewed_clean",
    ]
    assert stage2["isolated_by_class"]["confirmed_conflict"]["train"] == [
        "clip_conflict"
    ]
    assert stage2["isolated_by_class"]["evidence_backed_suspicion"]["train"] == [
        "clip_suspicion"
    ]
    assert decision.manifest["stage1"]["excluded_by_context"] == []


def test_freeze_blocks_when_frozen_failure_rate_is_reached(
    tmp_path: Path,
) -> None:
    _write_json(
        tmp_path / "splits.json",
        {
            "train": ["clip_clean", "clip_conflict"],
            "val": ["clip_suspicion"],
            "test": ["clip_test_a", "clip_test_b"],
        },
    )
    observation_rows: list[dict[str, Any]] = []
    for clip_id in ("clip_clean", "clip_test_a", "clip_test_b"):
        observation_rows.append(
            {
                "clip_id": clip_id,
                "classification": "none",
                "review_status": "unreviewed",
                "evidence": [],
                "impact_scope": {"fields": [], "description": "无已知影响"},
                "source_files": [],
            }
        )
    observation_rows.extend(
        [
            {
                "clip_id": "clip_conflict",
                "classification": "confirmed_conflict",
                "review_status": "reviewed",
                "evidence": [{"code": "speaker_mismatch", "detail": "角色错配"}],
                "impact_scope": {
                    "fields": ["character_overview"],
                    "description": "角色概述冲突",
                },
                "source_files": [],
            },
            {
                "clip_id": "clip_suspicion",
                "classification": "evidence_backed_suspicion",
                "review_status": "unreviewed",
                "evidence": [{"code": "context_conflict", "detail": "语境冲突"}],
                "impact_scope": {
                    "fields": ["dialogue_context"],
                    "description": "对话上下文冲突",
                },
                "source_files": [],
            },
        ]
    )
    _write_json(
        tmp_path / "observations.json",
        {
            "schema_version": "context-observations/v1",
            "observations": observation_rows,
        },
    )
    _write_json(
        tmp_path / "criteria.json",
        {
            "criteria_version": "fixture-threshold-v1",
            "failure_rate": {
                "metric": "unresolved_fraction",
                "threshold": 0.4,
                "comparison": "gte",
            },
            "systemic_evidence_codes": [],
        },
    )

    decision = freeze_context_admission(
        round_id="round-fixture-threshold",
        splits_path=tmp_path / "splits.json",
        observations_path=tmp_path / "observations.json",
        criteria_path=tmp_path / "criteria.json",
        output_dir=tmp_path / "admission",
    )

    assert decision.status == "block"
    assert decision.report["decision"]["unresolved_fraction"] == 0.4
    assert decision.report["decision"]["reasons"] == [
        "unresolved_fraction_threshold_hit"
    ]


def test_freeze_blocks_when_systemic_evidence_code_is_observed(
    tmp_path: Path,
) -> None:
    _write_json(
        tmp_path / "splits.json",
        {"train": ["clip_issue"], "val": ["clip_val"], "test": ["clip_test"]},
    )
    _write_json(
        tmp_path / "observations.json",
        {
            "schema_version": "context-observations/v1",
            "observations": [
                {
                    "clip_id": "clip_issue",
                    "classification": "evidence_backed_suspicion",
                    "review_status": "unreviewed",
                    "evidence": [
                        {
                            "code": "systemic_context_regression",
                            "detail": "同一来源多个片段出现同向冲突",
                        }
                    ],
                    "impact_scope": {
                        "fields": ["dialogue_context"],
                        "description": "系统性语境冲突",
                    },
                    "source_files": [],
                },
                *[
                    {
                        "clip_id": clip_id,
                        "classification": "none",
                        "review_status": "unreviewed",
                        "evidence": [],
                        "impact_scope": {
                            "fields": [],
                            "description": "无已知影响",
                        },
                        "source_files": [],
                    }
                    for clip_id in ("clip_val", "clip_test")
                ],
            ],
        },
    )
    _write_json(
        tmp_path / "criteria.json",
        {
            "criteria_version": "fixture-systemic-v1",
            "failure_rate": {
                "metric": "unresolved_fraction",
                "threshold": 0.9,
                "comparison": "gt",
            },
            "systemic_evidence_codes": ["systemic_context_regression"],
        },
    )

    decision = freeze_context_admission(
        round_id="round-systemic",
        splits_path=tmp_path / "splits.json",
        observations_path=tmp_path / "observations.json",
        criteria_path=tmp_path / "criteria.json",
        output_dir=tmp_path / "admission",
    )

    assert decision.status == "block"
    assert decision.report["decision"]["reasons"] == ["systemic_evidence_code_hit"]


def test_freeze_marks_missing_observation_as_unable_to_determine(
    tmp_path: Path,
) -> None:
    _write_json(
        tmp_path / "splits.json",
        {"train": ["clip_seen"], "val": ["clip_missing"], "test": ["clip_test"]},
    )
    _write_json(
        tmp_path / "observations.json",
        {
            "schema_version": "context-observations/v1",
            "observations": [
                {
                    "clip_id": clip_id,
                    "classification": "none",
                    "review_status": "unreviewed",
                    "evidence": [],
                    "impact_scope": {"fields": [], "description": "无已知影响"},
                    "source_files": [],
                }
                for clip_id in ("clip_seen", "clip_test")
            ],
        },
    )
    _write_json(
        tmp_path / "criteria.json",
        {
            "criteria_version": "fixture-assets-v1",
            "failure_rate": {
                "metric": "unresolved_fraction",
                "threshold": 0.5,
                "comparison": "gt",
            },
            "systemic_evidence_codes": [],
        },
    )

    decision = freeze_context_admission(
        round_id="round-fixture-assets",
        splits_path=tmp_path / "splits.json",
        observations_path=tmp_path / "observations.json",
        criteria_path=tmp_path / "criteria.json",
        output_dir=tmp_path / "admission",
    )

    assert decision.status == "unable_to_determine"
    assert decision.report["decision"]["reasons"] == ["missing_observations"]
    assert decision.report["decision"]["missing_clip_ids"] == ["clip_missing"]
    assert decision.manifest["decision"]["status"] == "unable_to_determine"


def test_freeze_marks_unknown_criteria_as_unable_to_determine(
    tmp_path: Path,
) -> None:
    _write_json(
        tmp_path / "splits.json",
        {"train": ["clip_train"], "val": ["clip_val"], "test": ["clip_test"]},
    )
    _write_json(
        tmp_path / "observations.json",
        {
            "schema_version": "context-observations/v1",
            "observations": [
                {
                    "clip_id": clip_id,
                    "classification": "none",
                    "review_status": "unreviewed",
                    "evidence": [],
                    "impact_scope": {"fields": [], "description": "无已知影响"},
                    "source_files": [],
                }
                for clip_id in ("clip_train", "clip_val", "clip_test")
            ],
        },
    )
    _write_json(
        tmp_path / "criteria.json",
        {
            "criteria_version": "fixture-unknown-threshold-v1",
            "failure_rate": {"metric": "unresolved_fraction"},
            "systemic_evidence_codes": [],
        },
    )

    decision = freeze_context_admission(
        round_id="round-unknown-criteria",
        splits_path=tmp_path / "splits.json",
        observations_path=tmp_path / "observations.json",
        criteria_path=tmp_path / "criteria.json",
        output_dir=tmp_path / "admission",
    )

    assert decision.status == "unable_to_determine"
    assert decision.report["decision"]["reasons"] == [
        "criteria_unknown_or_insufficient"
    ]


def test_frozen_round_cannot_be_rewritten(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "splits.json",
        {"train": ["clip_train"], "val": ["clip_val"], "test": ["clip_test"]},
    )
    observations_path = tmp_path / "observations.json"
    _write_json(
        observations_path,
        {
            "schema_version": "context-observations/v1",
            "observations": [
                {
                    "clip_id": clip_id,
                    "classification": "none",
                    "review_status": "unreviewed",
                    "evidence": [],
                    "impact_scope": {"fields": [], "description": "无已知影响"},
                    "source_files": [],
                }
                for clip_id in ("clip_train", "clip_val", "clip_test")
            ],
        },
    )
    _write_json(
        tmp_path / "criteria.json",
        {
            "criteria_version": "fixture-freeze-v1",
            "failure_rate": {
                "metric": "unresolved_fraction",
                "threshold": 0.5,
                "comparison": "gt",
            },
            "systemic_evidence_codes": [],
        },
    )
    output_dir = tmp_path / "admission"
    decision = freeze_context_admission(
        round_id="round-frozen",
        splits_path=tmp_path / "splits.json",
        observations_path=observations_path,
        criteria_path=tmp_path / "criteria.json",
        output_dir=output_dir,
    )
    frozen_files = [
        decision.manifest_path,
        decision.report_path,
        output_dir / "admission_manifest.sha256",
    ]
    before = {path: path.read_bytes() for path in frozen_files}

    changed = json.loads(observations_path.read_text(encoding="utf-8"))
    changed["observations"][0]["classification"] = "confirmed_conflict"
    changed["observations"][0]["review_status"] = "reviewed"
    changed["observations"][0]["evidence"] = [
        {"code": "speaker_mismatch", "detail": "复核后确认"}
    ]
    _write_json(observations_path, changed)

    with pytest.raises(ContextAdmissionError, match="当前轮已冻结"):
        freeze_context_admission(
            round_id="round-frozen",
            splits_path=tmp_path / "splits.json",
            observations_path=observations_path,
            criteria_path=tmp_path / "criteria.json",
            output_dir=output_dir,
        )
    assert {path: path.read_bytes() for path in frozen_files} == before

    next_round = freeze_context_admission(
        round_id="round-frozen-next",
        splits_path=tmp_path / "splits.json",
        observations_path=observations_path,
        criteria_path=tmp_path / "criteria.json",
        output_dir=tmp_path / "admission_next",
    )
    assert next_round.status == "allow"
    assert next_round.report["confirmed_conflicts"][0]["clip_id"] == "clip_train"


def test_freeze_cli_reports_frozen_manifest(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "splits.json",
        {"train": ["clip_train"], "val": ["clip_val"], "test": ["clip_test"]},
    )
    _write_json(
        tmp_path / "observations.json",
        {
            "schema_version": "context-observations/v1",
            "observations": [
                {
                    "clip_id": clip_id,
                    "classification": "none",
                    "review_status": "unreviewed",
                    "evidence": [],
                    "impact_scope": {"fields": [], "description": "无已知影响"},
                    "source_files": [],
                }
                for clip_id in ("clip_train", "clip_val", "clip_test")
            ],
        },
    )
    _write_json(
        tmp_path / "criteria.json",
        {
            "criteria_version": "fixture-cli-v1",
            "failure_rate": {
                "metric": "unresolved_fraction",
                "threshold": 0.5,
                "comparison": "gt",
            },
            "systemic_evidence_codes": [],
        },
    )
    result = subprocess.run(
        [
            sys.executable,
            str(
                Path(__file__).resolve().parents[1]
                / "scripts/freeze_context_admission.py"
            ),
            "--round-id",
            "round-cli",
            "--splits",
            str(tmp_path / "splits.json"),
            "--observations",
            str(tmp_path / "observations.json"),
            "--criteria",
            str(tmp_path / "criteria.json"),
            "--output-dir",
            str(tmp_path / "admission"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["status"] == "allow"
    assert Path(output["manifest"]).is_file()


def test_load_rejects_changed_context_or_summary_asset(tmp_path: Path) -> None:
    summary_path = _write_summary_fixture(
        tmp_path,
        "clip_train",
        {"emotion": "平静", "traits": ["沉稳"], "context": "原始摘要"},
    )
    _write_json(
        tmp_path / "splits.json",
        {"train": ["clip_train"], "val": ["clip_val"], "test": ["clip_test"]},
    )
    observations = []
    for clip_id in ("clip_train", "clip_val", "clip_test"):
        observations.append(
            {
                "clip_id": clip_id,
                "classification": "none",
                "review_status": "unreviewed",
                "evidence": [],
                "impact_scope": {"fields": [], "description": "无已知影响"},
                "source_files": (
                    ["processed/clip_train/clip_train_summary.json"]
                    if clip_id == "clip_train"
                    else []
                ),
            }
        )
    _write_json(
        tmp_path / "observations.json",
        {
            "schema_version": "context-observations/v1",
            "observations": observations,
        },
    )
    _write_json(
        tmp_path / "criteria.json",
        {
            "criteria_version": "fixture-assets-v2",
            "failure_rate": {
                "metric": "unresolved_fraction",
                "threshold": 0.5,
                "comparison": "gt",
            },
            "systemic_evidence_codes": [],
        },
    )
    decision = freeze_context_admission(
        round_id="round-assets",
        splits_path=tmp_path / "splits.json",
        observations_path=tmp_path / "observations.json",
        criteria_path=tmp_path / "criteria.json",
        output_dir=tmp_path / "admission",
    )
    assert load_frozen_context_admission(decision.manifest_path).status == "allow"

    _write_json(
        summary_path,
        {"emotion": "愤怒", "traits": ["激动"], "context": "后续修订"},
    )

    with pytest.raises(ContextAdmissionError, match="输入资产已失效或被修改"):
        load_frozen_context_admission(decision.manifest_path)


def test_freeze_marks_summary_without_provenance_as_unable(
    tmp_path: Path,
) -> None:
    summary_path = tmp_path / "processed" / "clip_train" / "clip_train_summary.json"
    _write_json(
        summary_path,
        {"emotion": "平静", "traits": ["沉稳"], "context": "无来源侧车"},
    )
    _write_json(
        tmp_path / "splits.json",
        {"train": ["clip_train"], "val": ["clip_val"], "test": ["clip_test"]},
    )
    _write_json(
        tmp_path / "observations.json",
        {
            "schema_version": "context-observations/v1",
            "observations": [
                {
                    "clip_id": "clip_train",
                    "classification": "none",
                    "review_status": "unreviewed",
                    "evidence": [],
                    "impact_scope": {"fields": [], "description": "无已知影响"},
                    "source_files": ["processed/clip_train/clip_train_summary.json"],
                },
                *[
                    {
                        "clip_id": clip_id,
                        "classification": "none",
                        "review_status": "unreviewed",
                        "evidence": [],
                        "impact_scope": {
                            "fields": [],
                            "description": "无已知影响",
                        },
                        "source_files": [],
                    }
                    for clip_id in ("clip_val", "clip_test")
                ],
            ],
        },
    )
    _write_json(
        tmp_path / "criteria.json",
        {
            "criteria_version": "fixture-provenance-v1",
            "failure_rate": {
                "metric": "unresolved_fraction",
                "threshold": 0.5,
                "comparison": "gt",
            },
            "systemic_evidence_codes": [],
        },
    )

    decision = freeze_context_admission(
        round_id="round-missing-provenance",
        splits_path=tmp_path / "splits.json",
        observations_path=tmp_path / "observations.json",
        criteria_path=tmp_path / "criteria.json",
        output_dir=tmp_path / "admission",
    )

    assert decision.status == "unable_to_determine"
    assert decision.report["decision"]["reasons"] == ["invalid_summary_provenance"]


def test_freeze_requires_summary_asset_for_each_clip(tmp_path: Path) -> None:
    context_path = tmp_path / "context" / "clip_train_context.json"
    _write_json(
        context_path,
        {
            "current_line": "台词",
            "dialogue_context": "上下文",
            "character_overview": {"name": "甲"},
        },
    )
    _write_json(
        tmp_path / "splits.json",
        {"train": ["clip_train"], "val": ["clip_val"], "test": ["clip_test"]},
    )
    _write_json(
        tmp_path / "observations.json",
        {
            "schema_version": "context-observations/v1",
            "observations": [
                {
                    "clip_id": "clip_train",
                    "classification": "none",
                    "review_status": "unreviewed",
                    "evidence": [],
                    "impact_scope": {"fields": [], "description": "无已知影响"},
                    "source_files": ["context/clip_train_context.json"],
                },
                *[
                    {
                        "clip_id": clip_id,
                        "classification": "none",
                        "review_status": "unreviewed",
                        "evidence": [],
                        "impact_scope": {
                            "fields": [],
                            "description": "无已知影响",
                        },
                        "source_files": [],
                    }
                    for clip_id in ("clip_val", "clip_test")
                ],
            ],
        },
    )
    _write_json(
        tmp_path / "criteria.json",
        {
            "criteria_version": "fixture-summary-required-v1",
            "failure_rate": {
                "metric": "unresolved_fraction",
                "threshold": 0.5,
                "comparison": "gt",
            },
            "systemic_evidence_codes": [],
        },
    )

    decision = freeze_context_admission(
        round_id="round-summary-required",
        splits_path=tmp_path / "splits.json",
        observations_path=tmp_path / "observations.json",
        criteria_path=tmp_path / "criteria.json",
        output_dir=tmp_path / "admission",
    )

    assert decision.status == "unable_to_determine"
    assert decision.report["decision"]["reasons"] == [
        "missing_context_or_summary_assets"
    ]
    assert decision.report["decision"]["missing_assets"] == [
        f"clip_train:{tmp_path}/processed/clip_train/clip_train_summary.json"
    ]
