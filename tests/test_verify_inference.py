"""推理验收脚本测试（第六批，tmp_path 合成产物）。

覆盖：来源判定、分层抽样确定性、排除规则（失败清单 / 越界清单 / 缺件 / 时长）、
``--dry-run`` 不加载模型、门禁三条件。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

from src.blendshape import BLENDSHAPE_NAMES
from src.data.blink_references import (
    BlinkDetectionSettings,
    build_blink_source_reference,
    write_blink_source_reference,
)
from src.data.missing_evidence import EvidenceStatus, write_blendshape_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "verify_inference.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("verify_inference", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod() -> Any:
    return _load_module()


def _make_clip(root: Path, batch: str, clip_id: str, seconds: float) -> Path:
    """构造一个六件套齐备的假片段。"""
    clip_dir = root / batch / clip_id
    clip_dir.mkdir(parents=True)
    np.save(
        clip_dir / f"{clip_id}_blendshape.npy", np.zeros((30, 52), dtype=np.float32)
    )
    sf.write(
        str(clip_dir / f"{clip_id}_vocals.wav"),
        np.zeros(int(seconds * 16000), dtype=np.float32),
        16000,
    )
    for suffix, payload in (
        ("_alignment.json", [{"text": "你", "start": 0.0, "end": 0.1, "score": 1.0}]),
        ("_summary.json", {"emotion": "未知", "traits": ["未知"], "context": "你"}),
        ("_video_status.json", {"status": "ok"}),
        ("_audio_status.json", {"status": "ok", "word_count": 1}),
    ):
        (clip_dir / f"{clip_id}{suffix}").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    return clip_dir


def _make_roots(tmp_path: Path) -> tuple[Path, Path, Path]:
    """构造假 processed / raw / quality 三处输入。"""
    processed = tmp_path / "processed"
    raw = tmp_path / "raw"
    _make_clip(processed, "B1", "etk_G00001_01_01_001", 2.0)
    _make_clip(processed, "B1", "etk_G00001_01_01_002", 2.0)  # 失败清单
    _make_clip(processed, "B5", "cncvs_s00001_001_00001", 2.0)  # 越界清单
    _make_clip(processed, "B5", "cncvs_s00001_001_00002", 0.2)  # 时长过短
    _make_clip(processed, "B4", "cs2_video_0001_0001", 2.0)
    # 缺件片段：删掉 alignment
    broken = _make_clip(processed, "B4", "cs2_video_0001_0002", 2.0)
    (broken / "cs2_video_0001_0002_alignment.json").unlink()
    for batch in ("B1", "B4", "B5"):
        (raw / batch).mkdir(parents=True, exist_ok=True)
    (processed / "B1" / "preprocess_failures.json").write_text(
        json.dumps(
            {
                "total": 1,
                "av_failures": [{"clip_id": "etk_G00001_01_01_002"}],
                "llm_failures": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    quality = tmp_path / "quality.json"
    quality.write_text(
        json.dumps(
            {"count": 1, "clip_ids": ["cncvs_s00001_001_00001"]}, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    return processed, raw, quality


def test_source_of_prefixes(mod: Any) -> None:
    assert mod.source_of("etk_G00002_01_01_001") == "etk"
    assert mod.source_of("cncvs_s00001_001_00001") == "cncvs"
    assert mod.source_of("cs2_video_0001_0001") == "cs2_video"
    assert mod.source_of("unknown_0001") == "other"


def test_collect_clips_applies_exclusions(mod: Any, tmp_path: Path) -> None:
    processed, raw, quality = _make_roots(tmp_path)
    result = mod.collect_clips(
        processed,
        batches=("B1", "B4", "B5"),
        raw_root=raw,
        overrun_ids=mod.load_overrun_ids(quality),
    )
    selected = {clip.clip_id for clip in result.selected}
    assert selected == {
        "etk_G00001_01_01_001",
        "cs2_video_0001_0001",
    }
    assert result.excluded["已登记失败"] == 1
    assert result.excluded["alignment 越界清单"] == 1
    assert result.excluded["时长越界"] == 1
    assert result.excluded["六件套缺失"] == 1
    assert result.candidates["etk"] == 1


def test_collect_clips_excludes_long_missing_evidence_with_audit(
    mod: Any, tmp_path: Path
) -> None:
    """片段验收入口按显式判据隔离长缺失，并保留规则与受影响范围。"""
    processed, raw, _quality = _make_roots(tmp_path)
    clip_id = "etk_G00001_01_01_001"
    blendshape = processed / "B1" / clip_id / f"{clip_id}_blendshape.npy"
    statuses = [EvidenceStatus.RELIABLE] * 30
    statuses[10:14] = [EvidenceStatus.UNKNOWN] * 4
    for other in processed.glob("*/*/*_blendshape.npy"):
        if other == blendshape:
            continue
        write_blendshape_evidence(
            other,
            statuses=[EvidenceStatus.RELIABLE] * 30,
            reasons=["ok"] * 30,
            metadata={"fixture": "test_only_reliable"},
        )
    write_blendshape_evidence(
        blendshape,
        statuses=statuses,
        reasons=[
            "ok" if status == EvidenceStatus.RELIABLE else "missing"
            for status in statuses
        ],
        metadata={"fixture": "test_only_long_gap"},
    )

    result = mod.collect_clips(
        processed,
        batches=("B1", "B4", "B5"),
        raw_root=raw,
        overrun_ids=set(),
        long_gap_frames=3,
    )

    assert clip_id not in {clip.clip_id for clip in result.selected}
    assert result.excluded["长缺失隔离"] == 1
    assert result.isolation_records[0]["clip_id"] == clip_id
    assert result.isolation_records[0]["affected_ranges"] == [
        {"start_frame": 10, "end_frame": 14, "length": 4}
    ]


def test_sample_clips_is_deterministic_and_stratified(mod: Any, tmp_path: Path) -> None:
    processed, raw, _quality = _make_roots(tmp_path)
    result = mod.collect_clips(
        processed, batches=("B1", "B4", "B5"), raw_root=raw, overrun_ids=set()
    )
    first = mod.sample_clips(result.selected, 2, seed=7)
    second = mod.sample_clips(result.selected, 2, seed=7)
    assert [c.clip_id for c in first] == [c.clip_id for c in second]
    # 每个来源最多抽 --per-source 条
    counts = {}
    for clip in first:
        counts[clip.source] = counts.get(clip.source, 0) + 1
    assert all(count <= 2 for count in counts.values())
    # 大池子抽 1 条时，逐来源各 1 条
    third = mod.sample_clips(result.selected, 1, seed=7)
    assert {c.source for c in third} == {c.source for c in result.selected}


def test_dry_run_writes_sampling_without_models(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed, raw, quality = _make_roots(tmp_path)
    out = tmp_path / "out"

    def _fail(*_args: Any, **_kwargs: Any) -> Any:  # pragma: no cover - 不应被调用
        raise AssertionError("--dry-run 不应加载模型")

    monkeypatch.setattr(mod, "BlendshapeInference", _fail)
    code = mod.main(
        [
            "--dry-run",
            "--per-source",
            "1",
            "--processed-root",
            str(processed),
            "--raw-root",
            str(raw),
            "--quality",
            str(quality),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    sampling = json.loads((out / "sampling.json").read_text(encoding="utf-8"))
    assert len(sampling["selected"]) == 2
    assert sampling["excluded"]["已登记失败"] == 1


def _outcome(mod: Any, *, mae: float = 0.05, errors=(), violations=()) -> Any:
    return mod.ClipOutcome(
        clip_id="clip",
        source="etk",
        duration_s=1.0,
        frames_gt=30,
        frames_pred=30,
        metrics={"isolated": {"mae": mae}},
        violations=list(violations),
        errors=list(errors),
    )


def test_gate_passes_when_metrics_beat_baseline(mod: Any) -> None:
    outcomes = [_outcome(mod)]
    ladder = {"isolated": {"mae_mean": 0.05}, "copy_last": {"mae_mean": 0.08}}
    assert mod.gate_reasons(outcomes, ladder) == []


def test_gate_flags_baseline_loss_and_violations(mod: Any) -> None:
    outcomes = [_outcome(mod, mae=0.2, violations=["值域越界"])]
    ladder = {"isolated": {"mae_mean": 0.2}, "copy_last": {"mae_mean": 0.1}}
    reasons = mod.gate_reasons(outcomes, ladder)
    assert any("契约违规" in r for r in reasons)
    assert any("copy-last" in r for r in reasons)


def test_gate_flags_inference_errors(mod: Any) -> None:
    outcomes = [_outcome(mod, errors=["isolated: RuntimeError: boom"])]
    ladder = {"isolated": {"mae_mean": 0.01}, "copy_last": {"mae_mean": 0.5}}
    assert any("推理失败" in r for r in mod.gate_reasons(outcomes, ladder))


def test_report_only_rebuilds_from_metrics(mod: Any, tmp_path: Path) -> None:
    """``--report-only`` 只读 metrics.json/sampling.json，不加载模型。"""
    out = tmp_path / "run"
    out.mkdir()
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "meta": {
                    "date": "2026-10-08",
                    "commit": "abc1234",
                    "device": "cpu",
                    "dtype": "float32",
                    "seed": 1,
                    "per_source": 1,
                    "vqvae_sha1": "v",
                    "generator_sha1": "g",
                },
                "ladder": {
                    "copy_last": {"clips": 1, "mae_mean": 0.5},
                    "isolated": {"clips": 1, "mae_mean": 0.4},
                },
                "channel_ranking": [{"channel": "jawOpen", "mae": 0.3}],
                "gate": {"passed": True, "reasons": []},
                "clips": [
                    {
                        "clip_id": "etk_X",
                        "source": "etk",
                        "duration_s": 1.5,
                        "frames_ground_truth": 45,
                        "frames_prediction": 45,
                        "metrics": {"isolated": {"mae": 0.4, "mse": 0.2}},
                        "violations": [],
                        "errors": [],
                        "warnings": [],
                        "codes_sha1": "x",
                        "timings_ms": {},
                        "worst_channels": [{"channel": "jawOpen", "mae": 0.3}],
                        "video": None,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out / "sampling.json").write_text(
        json.dumps({"excluded": {"已登记失败": 2}}), encoding="utf-8"
    )
    dest = tmp_path / "docs" / "report.md"
    code = mod.rebuild_report(out, dest)
    assert code == 0
    text = dest.read_text(encoding="utf-8")
    assert "推理验收报告" in text
    assert "etk_X" in text
    assert "jawOpen" in text
    assert "已登记失败 2" in text
    assert "眨眼参照三态" in text
    assert "硬事件评分：未生成" in text


def test_evaluate_clip_records_blink_coverage_without_hard_event_score(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """片段验收消费源参照，但不提前产生 09 的硬事件通过/失败。"""
    processed, raw, _quality = _make_roots(tmp_path)
    clip_id = "etk_G00001_01_01_001"
    clip_dir = processed / "B1" / clip_id
    blend_path = clip_dir / f"{clip_id}_blendshape.npy"
    sequence = np.zeros((30, 52), dtype=np.float32)
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[15, right] = 0.9
    np.save(blend_path, sequence)
    statuses = [EvidenceStatus.RELIABLE] * 30
    write_blendshape_evidence(
        blend_path,
        statuses=statuses,
        reasons=["ok"] * 30,
        metadata={"fixture": "TEST ONLY inference-blink-v1"},
    )
    source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=sequence,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=1e-6,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY inference-blink-v1",
    )
    write_blink_source_reference(blend_path, source)
    raw_clip = raw / "B1" / clip_id
    raw_clip.mkdir(parents=True)
    (raw_clip / "transcript.txt").write_text("测试台词", encoding="utf-8")
    clip = mod.ClipRef(
        clip_id=clip_id,
        source="etk",
        batch="B1",
        processed_dir=clip_dir,
        raw_dir=raw_clip,
        duration_s=1.0,
    )
    result = SimpleNamespace(
        blendshape=np.zeros((30, 52), dtype=np.float32),
        codes=torch.zeros(10, dtype=torch.long),
        warnings=[],
        timings_ms={},
    )
    engine = SimpleNamespace(infer=lambda _request: result)
    monkeypatch.setattr(mod, "vqvae_roundtrip", lambda gt, _vqvae: gt.copy())
    monkeypatch.setattr(mod, "plot_comparison", lambda *_args, **_kwargs: None)

    outcome = mod.evaluate_clip(
        clip,
        engine,
        object(),
        video_source="none",
        out_dir=tmp_path / "out",
        make_video=False,
    )

    assert outcome.blink_reference["left"]["state"] == "explicit_none"
    assert outcome.blink_reference["right"]["state"] == "complete"
    assert outcome.blink_event_score is None
    payload = outcome.to_dict()
    assert payload["blink_reference"]["right"]["event_ids"] == [
        source.events[0].event_id
    ]
    assert payload["blink_event_score"] is None


def test_blink_hard_evaluation_requires_explicit_protocol(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """源片段验收只有显式协议才能输出硬事件结果。"""
    processed, raw, _ = _make_roots(tmp_path)
    clip_id = "etk_G00001_01_01_001"
    clip_dir = processed / "B1" / clip_id
    blend_path = clip_dir / f"{clip_id}_blendshape.npy"
    sequence = np.zeros((30, 52), dtype=np.float32)
    sequence[10:12, BLENDSHAPE_NAMES.index("eyeBlinkRight")] = 0.9
    np.save(blend_path, sequence)
    statuses = [EvidenceStatus.RELIABLE] * 30
    write_blendshape_evidence(
        blend_path,
        statuses=statuses,
        reasons=["ok"] * 30,
        metadata={"fixture": "TEST ONLY"},
    )
    source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=sequence,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, source)
    raw_clip = raw / "B1" / clip_id
    raw_clip.mkdir(parents=True)
    (raw_clip / "transcript.txt").write_text("测试", encoding="utf-8")
    clip = mod.ClipRef(
        clip_id=clip_id,
        source="etk",
        batch="B1",
        processed_dir=clip_dir,
        raw_dir=raw_clip,
        duration_s=1.0,
    )
    result = SimpleNamespace(
        blendshape=sequence.copy(),
        codes=torch.zeros(10, dtype=torch.long),
        warnings=[],
        timings_ms={},
    )
    monkeypatch.setattr(mod, "vqvae_roundtrip", lambda gt, _vqvae: gt.copy())
    monkeypatch.setattr(mod, "plot_comparison", lambda *_args, **_kwargs: None)
    protocol = mod.BlinkEvaluationProtocol(
        rule_version="TEST ONLY",
        count_base=3.0,
        miss_penalty=2.0,
        timing_tolerance_frames=2.0,
        stage1_tolerance=0.1,
        stage1_timing_tolerance_frames=0.5,
        duration_tolerance_frames=1.0,
        natural_duration_frames=(1.0, 5.0),
        quality_weight=1.0,
        matched_quality_ceiling_fraction=0.25,
    )
    outcome = mod.evaluate_clip(
        clip,
        SimpleNamespace(infer=lambda _: result),
        object(),
        video_source="none",
        out_dir=tmp_path / "out",
        make_video=False,
        blink_protocol=protocol,
    )
    assert outcome.blink_evaluation["stage2"]["matched_count"] == 1
    assert outcome.blink_evaluation["stage2"]["penalty"] == 0
    assert outcome.blink_evaluation["stage1"]["mean_excess_error"] == 0


def test_blink_hard_event_counts_and_stage_isolation(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """缺失、额外及错位事件从同一片段验收入口产生不同结果。"""
    processed, raw, _ = _make_roots(tmp_path)
    clip_id = "etk_G00001_01_01_001"
    clip_dir = processed / "B1" / clip_id
    blend_path = clip_dir / f"{clip_id}_blendshape.npy"
    gt = np.zeros((30, 52), dtype=np.float32)
    eye = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    gt[10:12, eye] = 0.9
    np.save(blend_path, gt)
    statuses = [EvidenceStatus.RELIABLE] * 30
    write_blendshape_evidence(
        blend_path,
        statuses=statuses,
        reasons=["ok"] * 30,
        metadata={"fixture": "TEST ONLY"},
    )
    source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=gt,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, source)
    raw_clip = raw / "B1" / clip_id
    raw_clip.mkdir(parents=True)
    (raw_clip / "transcript.txt").write_text("测试", encoding="utf-8")
    clip = mod.ClipRef(
        clip_id=clip_id,
        source="etk",
        batch="B1",
        processed_dir=clip_dir,
        raw_dir=raw_clip,
        duration_s=1.0,
    )
    protocol = mod.BlinkEvaluationProtocol(
        rule_version="TEST ONLY",
        count_base=3,
        miss_penalty=2,
        timing_tolerance_frames=2,
        stage1_tolerance=0.1,
        stage1_timing_tolerance_frames=0.5,
        duration_tolerance_frames=0,
        natural_duration_frames=(2, 4),
        quality_weight=1,
        matched_quality_ceiling_fraction=0.25,
    )
    monkeypatch.setattr(mod, "vqvae_roundtrip", lambda gt, _vqvae: gt.copy())
    monkeypatch.setattr(mod, "plot_comparison", lambda *_args, **_kwargs: None)

    def evaluate(prediction: np.ndarray) -> dict[str, Any]:
        result = SimpleNamespace(
            blendshape=prediction,
            codes=torch.zeros(10, dtype=torch.long),
            warnings=[],
            timings_ms={},
        )
        outcome = mod.evaluate_clip(
            clip,
            SimpleNamespace(infer=lambda _: result),
            object(),
            video_source="none",
            out_dir=tmp_path / "out",
            make_video=False,
            blink_protocol=protocol,
        )
        return outcome.blink_evaluation

    empty = np.zeros_like(gt)
    extra = gt.copy()
    extra[20:22, eye] = 0.9
    two_extra = extra.copy()
    two_extra[25:27, eye] = 0.9
    shifted = np.roll(gt, 1, axis=0)
    missing_result = evaluate(empty)["stage2"]
    assert (
        evaluate(extra)["stage2"]["penalty"]
        < missing_result["penalty"]
        < evaluate(two_extra)["stage2"]["penalty"]
    )
    assert missing_result["miss_count"] == 1
    assert missing_result["miss_penalty"] == 2
    monkeypatch.setattr(mod, "vqvae_roundtrip", lambda _gt, _vqvae: shifted.copy())
    shifted_result = evaluate(shifted)
    monkeypatch.setattr(mod, "vqvae_roundtrip", lambda gt, _vqvae: gt.copy())
    assert shifted_result["stage2"]["matches"][0]["within_timing_tolerance"]
    assert shifted_result["stage2"]["quality_penalty"] > 0
    assert shifted_result["stage1"]["mean_excess_error"] > 0
    assert shifted_result["stage1"]["events"][0]["representative_error_frames"] > 0
    assert shifted_result["stage1"]["events"][0]["closing_original_time_mae"] > 0
    assert shifted_result["stage1"]["timing_tolerance_frames"] == 0.5
    assert shifted_result["stage2"]["quality_penalty"] < protocol.miss_penalty * 0.25

    short = gt.copy()
    short[20, eye] = 0.9
    long = gt.copy()
    long[18:24, eye] = 0.9
    assert evaluate(short)["stage2"]["extra_duration_penalty"] == 1
    assert evaluate(long)["stage2"]["extra_duration_penalty"] == 4
    far = np.roll(gt, 5, axis=0)
    assert evaluate(far)["stage2"]["quality_penalty"] > 0
    sustained = gt.copy()
    sustained[10:22, eye] = 0.9
    assert evaluate(sustained)["stage2"]["prediction_count"] == 1
    assert evaluate(sustained)["stage2"]["matched_count"] == 1

    # 源片段起点未知，不将裁断事件当成漏事件。
    boundary = np.zeros_like(gt)
    boundary[:3, eye] = 0.9
    np.save(blend_path, boundary)
    boundary_source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=boundary,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=False,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, boundary_source)
    boundary_result = evaluate(empty)
    assert boundary_result["status"] == "insufficient_evidence"
    assert boundary_result["stage2"]["miss_count"] == 0
    assert boundary_result["stage2"]["excluded_truth_count"] == 1
    assert boundary_result["stage2"]["partial_observations"][0]["reliable_frames"] == 3
    assert (
        boundary_result["stage2"]["partial_observations"][0][
            "visible_original_time_mae"
        ]
        > 0
    )
    assert (
        "duration"
        in boundary_result["stage2"]["partial_observations"][0]["unknown_attributes"]
    )

    partial = boundary_result["stage2"]["partial_observations"][0]
    assert partial["visible_closure_known"] is True
    assert partial["complete_event_presence"] == "unknown"
    assert partial["attribute_known"] == {
        "closure": True,
        "recovery": True,
        "duration": False,
        "visible_process": True,
    }
    assert partial["closure_error_original_time"] > 0
    assert partial["recovery_error_original_time"] == 0
    assert partial["duration_error"] is None

    # 双眼真值仅预测一眼，不可作为完整双眼事件。
    both = np.zeros_like(gt)
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    both[10:12, [left, eye]] = 0.9
    np.save(blend_path, both)
    both_source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=both,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, both_source)
    one_eye = np.zeros_like(gt)
    one_eye[10:12, eye] = 0.9
    both_result = evaluate(one_eye)["stage2"]
    assert both_result["matches"][0]["eyes"]["left"]["complete"] is False
    assert both_result["quality_penalty"] > 0

    # 一次持续闭眼不能匹配两个真值事件。
    double = np.zeros_like(gt)
    double[7:9, eye] = 0.9
    double[17:19, eye] = 0.9
    np.save(blend_path, double)
    double_source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=double,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, double_source)
    continuous = np.zeros_like(gt)
    continuous[7:19, eye] = 0.9
    double_result = evaluate(continuous)["stage2"]
    assert double_result["matched_count"] == 1
    assert double_result["miss_count"] == 1
    assert double_result["matches"][0]["truth_id"] == double_source.events[1].event_id

    # 预测一直闭到片段边界：仍计数、匹配，并因未恢复而受罚。
    no_recovery = np.zeros_like(gt)
    no_recovery[17:, eye] = 0.9
    no_recovery_result = evaluate(no_recovery)["stage2"]
    assert no_recovery_result["prediction_count"] == 1
    assert no_recovery_result["matched_count"] == 1
    assert no_recovery_result["miss_count"] == 1
    assert no_recovery_result["matches"][0]["eyes"]["right"]["complete"] is False
    assert no_recovery_result["quality_penalty"] > 0

    # 真值长闭眼与同样长的预测完全一致时，不用自然额外事件范围惩罚。
    long_gt = np.zeros_like(gt)
    long_gt[5:20, eye] = 0.9
    np.save(blend_path, long_gt)
    long_source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=long_gt,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, long_source)
    long_result = evaluate(long_gt)
    assert long_result["stage2"]["penalty"] == 0
    assert long_result["stage1"]["events"][0]["representative_error_frames"] == 0

    # 两条序列帧数不一致不能伪装为完整源片段评价。
    assert evaluate(long_gt[:-1])["reason"] == "full_source_frame_count_required"

    # 全可靠且双方无事件，与无证据、无参照分别可区分。
    no_blink = np.zeros_like(gt)
    np.save(blend_path, no_blink)
    no_blink_source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=no_blink,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, no_blink_source)
    empty_result = evaluate(no_blink)
    assert empty_result["status"] == "evaluated"
    assert empty_result["stage2"]["truth_count"] == 0
    assert empty_result["stage2"]["prediction_count"] == 0
    ambiguous = np.zeros_like(gt)
    ambiguous[11, left] = 0.9
    ambiguous[10, eye] = 0.9
    ambiguous[12, eye] = 0.9
    assert evaluate(ambiguous)["reason"] == "prediction_event_conflict"
    write_blendshape_evidence(
        blend_path,
        statuses=[EvidenceStatus.UNKNOWN] * 30,
        reasons=["unknown"] * 30,
        metadata={"fixture": "TEST ONLY"},
    )
    assert evaluate(no_blink)["reason"] == "no_reliable_frames"
    mod.blink_reference_path(blend_path).unlink()
    assert evaluate(no_blink)["reason"] == "missing_reference"


def test_blink_clip_separates_roundtrip_from_generator(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed, raw, _ = _make_roots(tmp_path)
    clip_id = "etk_G00001_01_01_001"
    clip_dir = processed / "B1" / clip_id
    blend_path = clip_dir / f"{clip_id}_blendshape.npy"
    gt = np.zeros((30, 52), dtype=np.float32)
    eye = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    gt[10:12, eye] = 0.9
    np.save(blend_path, gt)
    statuses = [EvidenceStatus.RELIABLE] * 30
    write_blendshape_evidence(
        blend_path,
        statuses=statuses,
        reasons=["ok"] * 30,
        metadata={"fixture": "TEST ONLY"},
    )
    source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=gt,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, source)
    raw_clip = raw / "B1" / clip_id
    raw_clip.mkdir(parents=True)
    (raw_clip / "transcript.txt").write_text("测试", encoding="utf-8")
    clip = mod.ClipRef(
        clip_id=clip_id,
        source="etk",
        batch="B1",
        processed_dir=clip_dir,
        raw_dir=raw_clip,
        duration_s=1.0,
    )
    protocol = mod.BlinkEvaluationProtocol(
        rule_version="TEST ONLY",
        count_base=3,
        miss_penalty=2,
        timing_tolerance_frames=2,
        stage1_tolerance=0.1,
        stage1_timing_tolerance_frames=0.5,
        duration_tolerance_frames=0,
        natural_duration_frames=(2, 4),
        quality_weight=1,
        matched_quality_ceiling_fraction=0.25,
    )
    result = SimpleNamespace(
        blendshape=np.zeros_like(gt),
        codes=torch.zeros(10, dtype=torch.long),
        warnings=[],
        timings_ms={},
    )
    monkeypatch.setattr(mod, "vqvae_roundtrip", lambda gt, _vqvae: gt.copy())
    monkeypatch.setattr(mod, "plot_comparison", lambda *_args, **_kwargs: None)
    outcome = mod.evaluate_clip(
        clip,
        SimpleNamespace(infer=lambda _: result),
        object(),
        video_source="none",
        out_dir=tmp_path / "out",
        make_video=False,
        blink_protocol=protocol,
    )
    assert outcome.blink_evaluation["stage1"]["trajectory"] == "vqvae_roundtrip"
    assert outcome.blink_evaluation["stage1"]["mean_excess_error"] == 0
    assert outcome.blink_evaluation["stage2"]["trajectory"] == "isolated"
    assert outcome.blink_evaluation["stage2"]["miss_count"] == 1


def test_blink_unknown_truth_and_prediction_boundary_are_separate(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed, raw, _ = _make_roots(tmp_path)
    clip_id = "etk_G00001_01_01_001"
    clip_dir = processed / "B1" / clip_id
    blend_path = clip_dir / f"{clip_id}_blendshape.npy"
    eye = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    gt = np.zeros((30, 52), dtype=np.float32)
    gt[:2, eye] = 0.9
    gt[12:14, eye] = 0.9
    np.save(blend_path, gt)
    statuses = [EvidenceStatus.RELIABLE] * 30
    statuses[-1] = EvidenceStatus.UNKNOWN
    write_blendshape_evidence(
        blend_path,
        statuses=statuses,
        reasons=["fixture"] * 30,
        metadata={"fixture": "TEST ONLY"},
    )
    source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=gt,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=False,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, source)
    raw_clip = raw / "B1" / clip_id
    raw_clip.mkdir(parents=True)
    (raw_clip / "transcript.txt").write_text("测试", encoding="utf-8")
    clip = mod.ClipRef(
        clip_id=clip_id,
        source="etk",
        batch="B1",
        processed_dir=clip_dir,
        raw_dir=raw_clip,
        duration_s=1.0,
    )
    protocol = mod.BlinkEvaluationProtocol(
        rule_version="TEST ONLY",
        count_base=3,
        miss_penalty=2,
        timing_tolerance_frames=2,
        stage1_tolerance=0.1,
        stage1_timing_tolerance_frames=0.5,
        duration_tolerance_frames=0,
        natural_duration_frames=(2, 4),
        quality_weight=1,
        matched_quality_ceiling_fraction=0.25,
    )
    monkeypatch.setattr(mod, "vqvae_roundtrip", lambda gt, _vqvae: gt.copy())
    monkeypatch.setattr(mod, "plot_comparison", lambda *_args, **_kwargs: None)

    def evaluate(pred: np.ndarray) -> dict[str, Any]:
        result = SimpleNamespace(
            blendshape=pred,
            codes=torch.zeros(10, dtype=torch.long),
            warnings=[],
            timings_ms={},
        )
        return mod.evaluate_clip(
            clip,
            SimpleNamespace(infer=lambda _: result),
            object(),
            video_source="none",
            out_dir=tmp_path / "out",
            make_video=False,
            blink_protocol=protocol,
        ).blink_evaluation

    pred = np.zeros_like(gt)
    pred[3:5, eye] = 0.9  # 未知事件的匹配窗口内错位，不应判额外事件
    pred[12:, eye] = 0.9  # 跨到不可靠帧仍需匹配内段完整 GT 并惩罚
    result = evaluate(pred)
    assert result["status"] == "insufficient_evidence"
    event = result["stage2"]
    assert event["truth_count"] == 1
    assert event["matched_count"] == 1
    assert event["prediction_count"] == 1
    assert event["extra_count"] == 0
    assert event["matches"][0]["eyes"]["right"]["complete"] is False
    assert event["matches"][0]["eyes"]["right"]["duration_error"] is None
    assert event["matches"][0]["eyes"]["right"]["recovery_error"] > 0
    assert event["quality_penalty"] > 0
    assert event["partial_observations"][0]["closure_error_original_time"] > 0


def test_main_loads_explicit_hydra_blink_protocol(
    mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    from omegaconf import OmegaConf

    processed, raw, quality = _make_roots(tmp_path)
    clip_id = "etk_G00001_01_01_001"
    blend_path = processed / "B1" / clip_id / f"{clip_id}_blendshape.npy"
    gt = np.zeros((30, 52), dtype=np.float32)
    gt[10:12, BLENDSHAPE_NAMES.index("eyeBlinkRight")] = 0.9
    np.save(blend_path, gt)
    statuses = [EvidenceStatus.RELIABLE] * 30
    write_blendshape_evidence(
        blend_path,
        statuses=statuses,
        reasons=["ok"] * 30,
        metadata={"fixture": "TEST ONLY"},
    )
    source = build_blink_source_reference(
        clip_id=clip_id,
        sequence=gt,
        evidence_statuses=statuses,
        fps=30,
        settings=BlinkDetectionSettings(
            close_threshold=0.8,
            pair_tolerance_frames=1,
            plateau_atol=0,
            source_start_known=True,
            source_end_known=True,
        ),
        rule_version="TEST ONLY",
    )
    write_blink_source_reference(blend_path, source)
    raw_clip = raw / "B1" / clip_id
    raw_clip.mkdir(parents=True)
    (raw_clip / "transcript.txt").write_text("测试", encoding="utf-8")
    config_dir = tmp_path / "configs"
    shutil.copytree(REPO_ROOT / "configs", config_dir)
    pipeline_path = config_dir / "pipeline" / "default.yaml"
    pipeline = OmegaConf.load(pipeline_path)
    pipeline.blink_evaluation = {
        "rule_version": "TEST ONLY",
        "count_base": 3,
        "miss_penalty": 2,
        "timing_tolerance_frames": 2,
        "stage1_tolerance": 0.1,
        "stage1_timing_tolerance_frames": 0.5,
        "duration_tolerance_frames": 0,
        "natural_duration_frames": [2, 4],
        "quality_weight": 1,
        "matched_quality_ceiling_fraction": 0.25,
    }
    OmegaConf.save(pipeline, pipeline_path)
    result = SimpleNamespace(
        blendshape=np.zeros_like(gt),
        codes=torch.zeros(10, dtype=torch.long),
        warnings=[],
        timings_ms={},
    )
    monkeypatch.setattr(
        mod,
        "BlendshapeInference",
        lambda *_args, **_kwargs: SimpleNamespace(infer=lambda _: result),
    )
    monkeypatch.setattr(mod, "load_vqvae", lambda _: object())
    monkeypatch.setattr(mod, "vqvae_roundtrip", lambda gt, _vqvae: gt.copy())
    monkeypatch.setattr(mod, "plot_comparison", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mod, "plot_metric_distribution", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mod, "plot_error_vs_duration", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mod, "_sha1", lambda _: "fixture")
    out = tmp_path / "out"
    mod.main(
        [
            "--config",
            str(config_dir / "config.yaml"),
            "--processed-root",
            str(processed),
            "--raw-root",
            str(raw),
            "--quality",
            str(quality),
            "--sources",
            "etk",
            "--per-source",
            "1",
            "--no-videos",
            "--no-report",
            "--out",
            str(out),
        ]
    )
    data = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    evaluation = data["clips"][0]["blink_evaluation"]
    assert evaluation["protocol"]["rule_version"] == "TEST ONLY"
    assert evaluation["stage1"]["trajectory"] == "vqvae_roundtrip"
    assert evaluation["stage2"]["miss_count"] == 1
    assert "VQ-VAE 往返重建的原时间轨迹" in (out / "report.md").read_text(
        encoding="utf-8"
    )
    pipeline.blink_evaluation["miss_penalty"] = None
    OmegaConf.save(pipeline, pipeline_path)
    with pytest.raises(ValueError, match="必须完整冻结"):
        mod.main(
            [
                "--config",
                str(config_dir / "config.yaml"),
                "--processed-root",
                str(processed),
                "--raw-root",
                str(raw),
                "--quality",
                str(quality),
                "--sources",
                "etk",
                "--per-source",
                "1",
                "--no-videos",
                "--no-report",
                "--out",
                str(tmp_path / "partial"),
            ]
        )
