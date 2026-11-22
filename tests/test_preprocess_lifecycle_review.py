"""生命周期独立反例：公开 interface、历史证据与发布事务。"""

from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.data import failure_review
from src.data import preprocess_lifecycle as lifecycle_mod
from src.data.preprocess_lifecycle import (
    LifecycleError,
    PreprocessLifecycle,
    SourceChanged,
    read_batch,
)


def _source(root: Path, cid: str = "clip_a") -> SimpleNamespace:
    directory = root / "raw" / cid
    directory.mkdir(parents=True)
    video = directory / "video.mp4"
    video.write_bytes(b"source-media-placeholder")
    transcript = directory / "transcript.txt"
    transcript.write_text("你好", encoding="utf-8")
    return SimpleNamespace(
        clip_id=cid,
        video_path=video,
        audio_path=None,
        transcript_path=transcript,
        context_path=None,
        transcript="你好",
        dialogue_context="",
        character_overview="",
    )


def _lifecycle(root: Path, out: Path | None = None) -> PreprocessLifecycle:
    return PreprocessLifecycle(
        out or root / "out", review_root=root / "review", min_valid_frame_ratio=0.5
    )


def _artifacts(out: Path, cid: str) -> dict[str, dict]:
    directory = out / cid
    directory.mkdir(parents=True, exist_ok=True)
    blend = directory / f"{cid}_blendshape.npy"
    np.save(blend, np.zeros((2, 52), dtype=np.float32))
    audio = directory / f"{cid}_vocals.wav"
    with wave.open(str(audio), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 1600)
    alignment = directory / f"{cid}_alignment.json"
    alignment.write_text(
        json.dumps([{"start": 0.0, "end": 0.05, "text": "你好"}]), encoding="utf-8"
    )
    summary = directory / f"{cid}_summary.json"
    summary.write_text(
        json.dumps({"emotion": "平静", "traits": [], "context": "你好"}),
        encoding="utf-8",
    )
    return {
        "video": {
            "status": "ok",
            "steps": {"blendshape": str(blend)},
            "stats": {
                "total_frames": 2,
                "valid_frames": 2,
                "valid_frame_ratio": 1.0,
            },
        },
        "audio": {
            "status": "ok",
            "steps": {"audio": str(audio), "alignment": str(alignment)},
            "word_count": 1,
        },
        "summary": {"status": "ok", "steps": {"summary": str(summary)}},
    }


def _success(root: Path) -> tuple[SimpleNamespace, PreprocessLifecycle]:
    clip = _source(root)
    lifecycle = _lifecycle(root)
    with lifecycle.batch([clip]):
        stages = _artifacts(lifecycle.output_dir, clip.clip_id)
        for role in ("video", "audio"):
            lifecycle.record_stage(clip.clip_id, role, stages[role])
        lifecycle.record_summary(clip.clip_id, stages["summary"])
    return clip, lifecycle


def _summary_failure(root: Path) -> tuple[SimpleNamespace, PreprocessLifecycle]:
    clip = _source(root)
    lifecycle = _lifecycle(root)
    with lifecycle.batch([clip]):
        stages = _artifacts(lifecycle.output_dir, clip.clip_id)
        for role in ("video", "audio"):
            lifecycle.record_stage(clip.clip_id, role, stages[role])
        lifecycle.record_summary(
            clip.clip_id, {"status": "error", "error": "原文本失败", "steps": {}}
        )
    return clip, lifecycle


def _tree_bytes(path: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()
    }


def test_query_is_readonly_and_does_not_read_media(tmp_path, monkeypatch) -> None:
    clip, lifecycle = _success(tmp_path)
    before = _tree_bytes(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("query must not hash media")

    monkeypatch.setattr(lifecycle_mod, "file_sha256", forbidden)
    result = read_batch(lifecycle.output_dir)
    assert result.clips[clip.clip_id].outcome == "success"
    assert _tree_bytes(tmp_path) == before


def test_authorized_interrupted_retry_resumes_without_new_request(tmp_path) -> None:
    clip, lifecycle = _summary_failure(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        with lifecycle.batch([clip], retry_ids=[clip.clip_id]):
            result = read_batch(lifecycle.output_dir)
            assert result.clips[clip.clip_id].issues[0]["message"] == "原文本失败"
            assert not result.complete
            raise KeyboardInterrupt
    with lifecycle.batch([clip]):
        assert lifecycle.pending_ids() == [clip.clip_id]
        assert lifecycle.ready_for_summary(clip.clip_id)


def test_retry_partial_completion_keeps_original_issue(tmp_path) -> None:
    clip, lifecycle = _summary_failure(tmp_path)
    with lifecycle.batch([clip], retry_ids=[clip.clip_id]):
        assert not lifecycle.needs_stage(clip.clip_id, "video")
        assert not lifecycle.needs_stage(clip.clip_id, "audio")
        lifecycle.publish()
        assert (
            failure_review.read_snapshot(lifecycle.snapshot_path)["issues"][0][
                "message"
            ]
            == "原文本失败"
        )


def _legacy(root: Path) -> tuple[SimpleNamespace, PreprocessLifecycle, dict]:
    clip = _source(root)
    lifecycle = _lifecycle(root)
    stages = _artifacts(lifecycle.output_dir, clip.clip_id)
    all_steps = {}
    for stage in stages.values():
        all_steps.update(stage["steps"])
    report = {
        "clips": [
            {
                "clip_id": clip.clip_id,
                "status": "ok",
                "steps": all_steps,
                "stats": stages["video"]["stats"],
            }
        ]
    }
    (lifecycle.output_dir / "preprocess_report.json").write_text(json.dumps(report))
    return clip, lifecycle, stages


def test_legacy_success_report_conflicting_error_sidecar_is_unknown(tmp_path) -> None:
    clip, lifecycle, _ = _legacy(tmp_path)
    sidecar = lifecycle.output_dir / clip.clip_id / f"{clip.clip_id}_video_status.json"
    sidecar.write_text(
        json.dumps(
            {
                "clip_id": clip.clip_id,
                "stage": "video",
                "status": "error",
                "error": "视频失败",
                "category": "全帧无人脸",
                "steps": {},
            }
        )
    )
    original = _tree_bytes(lifecycle.output_dir)
    with lifecycle.batch([clip], migrate_legacy=True):
        assert lifecycle.result().clips[clip.clip_id].outcome == "unconfirmed"
    for name, content in original.items():
        assert (lifecycle.output_dir / name).read_bytes() == content


def test_legacy_malformed_failure_list_does_not_admit_success(tmp_path) -> None:
    clip, lifecycle, _ = _legacy(tmp_path)
    (lifecycle.output_dir / "preprocess_failures.json").write_text(
        json.dumps({"av_failures": {"clip_a": "failure"}, "llm_failures": []})
    )
    with lifecycle.batch([clip], migrate_legacy=True):
        assert lifecycle.result().clips[clip.clip_id].outcome == "unconfirmed"


def test_legacy_report_without_quality_evidence_is_unknown(tmp_path) -> None:
    clip, lifecycle, _ = _legacy(tmp_path)
    path = lifecycle.output_dir / "preprocess_report.json"
    report = json.loads(path.read_text())
    report["clips"][0].pop("stats")
    path.write_text(json.dumps(report))
    with lifecycle.batch([clip], migrate_legacy=True):
        assert lifecycle.result().clips[clip.clip_id].outcome == "unconfirmed"


def test_source_changes_same_size_are_rejected_without_state_change(tmp_path) -> None:
    clip, lifecycle = _success(tmp_path)
    before = _tree_bytes(lifecycle.output_dir)
    content = clip.video_path.read_bytes()
    clip.video_path.write_bytes(b"X" * len(content))
    with pytest.raises(SourceChanged):
        with lifecycle.batch([clip]):
            pytest.fail("changed sources must not execute")
    assert _tree_bytes(lifecycle.output_dir) == before


def test_copy_rejected_and_original_snapshot_preserved(tmp_path) -> None:
    clip, lifecycle = _success(tmp_path)
    snapshot_before = lifecycle.snapshot_path.read_bytes()
    duplicate = tmp_path / "duplicate"
    shutil.copytree(lifecycle.output_dir, duplicate)
    copied = _lifecycle(tmp_path, duplicate)
    with pytest.raises(RuntimeError, match="身份冲突"):
        with copied.batch([clip]):
            pytest.fail("copy must not publish")
    assert lifecycle.snapshot_path.read_bytes() == snapshot_before


def test_move_allows_old_path_reused_for_unrelated_directory(tmp_path) -> None:
    clip, lifecycle = _success(tmp_path)
    old = lifecycle.output_dir
    moved = tmp_path / "moved"
    old.rename(moved)
    old.mkdir()
    (old / "unrelated.txt").write_text("other batch")
    relocated = _lifecycle(tmp_path, moved)
    with relocated.batch([clip]):
        assert relocated.result().clips[clip.clip_id].outcome == "success"
    snapshot = failure_review.read_snapshot(relocated.snapshot_path)
    assert snapshot["source_root"] == str(moved)
    result = read_batch(moved).clips[clip.clip_id]
    assert all(
        Path(path).is_relative_to(moved) for path in result.report["steps"].values()
    )


def test_corrupt_audio_becomes_unconfirmed_instead_of_aborting_batch(tmp_path) -> None:
    clip = _source(tmp_path)
    lifecycle = _lifecycle(tmp_path)
    with lifecycle.batch([clip]):
        stages = _artifacts(lifecycle.output_dir, clip.clip_id)
        Path(stages["audio"]["steps"]["audio"]).write_bytes(b"not a wav")
        lifecycle.record_stage(clip.clip_id, "audio", stages["audio"])
        assert lifecycle.result().clips[clip.clip_id].outcome == "unconfirmed"


def test_success_cannot_be_overwritten_without_explicit_retry(tmp_path) -> None:
    clip = _source(tmp_path)
    lifecycle = _lifecycle(tmp_path)
    with lifecycle.batch([clip]):
        stages = _artifacts(lifecycle.output_dir, clip.clip_id)
        for role in ("video", "audio"):
            lifecycle.record_stage(clip.clip_id, role, stages[role])
        lifecycle.record_summary(clip.clip_id, stages["summary"])
        with pytest.raises(LifecycleError):
            lifecycle.record_stage(
                clip.clip_id,
                "video",
                {"status": "error", "error": "accidental overwrite"},
            )


def test_failed_snapshot_replace_preserves_last_published_bytes(
    tmp_path, monkeypatch
) -> None:
    clip, lifecycle = _summary_failure(tmp_path)
    previous = lifecycle.snapshot_path.read_bytes()
    original_replace = failure_review.os.replace

    def fail_snapshot(source, destination):
        if Path(destination) == lifecycle.snapshot_path:
            raise OSError("injected snapshot replacement failure")
        return original_replace(source, destination)

    monkeypatch.setattr(failure_review.os, "replace", fail_snapshot)
    with pytest.raises(OSError, match="injected"):
        with lifecycle.batch([clip]):
            pytest.fail("publication must fail before execution")
    assert lifecycle.snapshot_path.read_bytes() == previous


def test_legacy_migration_cannot_silently_drop_unlisted_historical_failure(
    tmp_path,
) -> None:
    clip, lifecycle, _ = _legacy(tmp_path)
    (lifecycle.output_dir / "preprocess_failures.json").write_text(
        json.dumps(
            {
                "av_failures": [
                    {
                        "clip_id": "clip_b",
                        "step": "blendshape",
                        "category": "全帧无人脸",
                        "error": "old failure",
                    }
                ],
                "llm_failures": [],
            }
        )
    )
    try:
        with lifecycle.batch([clip], migrate_legacy=True):
            pass
    except LifecycleError:
        return  # Rejecting an incomplete migration source is also safe.
    result = read_batch(lifecycle.output_dir)
    assert "clip_b" in result.failed_ids


@pytest.mark.parametrize(
    ("valid", "ratio", "threshold", "expected"),
    [
        (1, 0.5, 0.5, "success"),
        (1, 0.5, 0.6, "av_failure"),
        (1, 1.0, 0.5, "unconfirmed"),
    ],
)
def test_video_quality_threshold_and_contradictory_evidence(
    tmp_path, valid, ratio, threshold, expected
) -> None:
    clip = _source(tmp_path)
    lifecycle = PreprocessLifecycle(
        tmp_path / "out",
        review_root=tmp_path / "review",
        min_valid_frame_ratio=threshold,
    )
    with lifecycle.batch([clip]):
        stages = _artifacts(lifecycle.output_dir, clip.clip_id)
        stages["video"]["stats"].update(valid_frames=valid, valid_frame_ratio=ratio)
        lifecycle.record_stage(clip.clip_id, "video", stages["video"])
        lifecycle.record_stage(clip.clip_id, "audio", stages["audio"])
        if lifecycle.ready_for_summary(clip.clip_id):
            lifecycle.record_summary(clip.clip_id, stages["summary"])
    assert read_batch(lifecycle.output_dir).clips[clip.clip_id].outcome == expected


def test_empty_alignment_is_confirmed_processing_failure(tmp_path) -> None:
    clip = _source(tmp_path)
    lifecycle = _lifecycle(tmp_path)
    with lifecycle.batch([clip]):
        stages = _artifacts(lifecycle.output_dir, clip.clip_id)
        Path(stages["audio"]["steps"]["alignment"]).write_text("[]")
        stages["audio"]["word_count"] = 0
        lifecycle.record_stage(clip.clip_id, "audio", stages["audio"])
    result = read_batch(lifecycle.output_dir).clips[clip.clip_id]
    assert result.outcome == "av_failure"
    assert result.issues[0]["category"] == "时间对齐信号为空"


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_invalid_quality_threshold_is_rejected(tmp_path, threshold) -> None:
    with pytest.raises(ValueError):
        PreprocessLifecycle(
            tmp_path / "out",
            review_root=tmp_path / "review",
            min_valid_frame_ratio=threshold,
        )


def test_input_subset_cannot_hide_previously_registered_clip(tmp_path) -> None:
    clips = [_source(tmp_path, "clip_a"), _source(tmp_path, "clip_b")]
    lifecycle = _lifecycle(tmp_path)
    with lifecycle.batch(clips):
        lifecycle.record_stage(
            "clip_b", "video", {"status": "error", "error": "failure"}
        )
    before = _tree_bytes(lifecycle.output_dir)
    with pytest.raises(SourceChanged):
        with lifecycle.batch(clips[:1]):
            pytest.fail("input subset must not hide a registered clip")
    assert _tree_bytes(lifecycle.output_dir) == before


@pytest.mark.parametrize("builder", ["make_dataset_splits", "make_smoke_subset"])
def test_dataset_builders_do_not_admit_failure_with_complete_artifacts(
    tmp_path, builder
) -> None:
    import importlib

    module = importlib.import_module(f"scripts.{builder}")
    processed = tmp_path / "processed"
    clips = [_source(tmp_path, "etk_G00002_good"), _source(tmp_path, "etk_G00002_bad")]
    lifecycle = _lifecycle(tmp_path, processed / "B1")
    with lifecycle.batch(clips):
        for clip in clips:
            stages = _artifacts(lifecycle.output_dir, clip.clip_id)
            for role in ("video", "audio"):
                lifecycle.record_stage(clip.clip_id, role, stages[role])
            lifecycle.record_summary(
                clip.clip_id,
                stages["summary"]
                if clip.clip_id.endswith("good")
                else {
                    "status": "error",
                    "error": "summary failed but old artifact remains",
                },
            )
    result = module.scan_clips(processed)
    selected = (
        [clip for clips in result.values() for clip in clips]
        if isinstance(result, dict)
        else result
    )
    assert [clip.clip_id for clip in selected] == ["etk_G00002_good"]


def test_selection_registration_rejects_old_copied_media(tmp_path) -> None:
    from src.data.preprocess_lifecycle import register_selection

    clip, lifecycle = _success(tmp_path)
    derived = tmp_path / "derived"
    shutil.copytree(lifecycle.output_dir / clip.clip_id, derived / clip.clip_id)
    np.save(
        derived / clip.clip_id / f"{clip.clip_id}_blendshape.npy",
        np.ones((2, 52), dtype=np.float32),
    )
    with pytest.raises(LifecycleError, match="不一致"):
        register_selection(derived, {clip.clip_id: lifecycle.output_dir})


def test_selection_rejects_changed_source_result(tmp_path) -> None:
    from src.data.preprocess_lifecycle import read_results, register_selection

    clip, lifecycle = _success(tmp_path)
    derived = tmp_path / "derived"
    shutil.copytree(lifecycle.output_dir / clip.clip_id, derived / clip.clip_id)
    register_selection(derived, {clip.clip_id: lifecycle.output_dir})
    assert read_results(derived)[clip.clip_id].outcome == "success"
    (lifecycle.output_dir / clip.clip_id / f"{clip.clip_id}_summary.json").write_text(
        "{}"
    )
    with lifecycle.batch([clip]):
        assert lifecycle.pending_ids() == []
    with pytest.raises(LifecycleError):
        read_results(derived)


def test_selection_rejects_source_path_replaced_with_another_batch(tmp_path) -> None:
    from src.data.preprocess_lifecycle import read_results, register_selection

    clip, lifecycle = _success(tmp_path)
    derived = tmp_path / "derived"
    shutil.copytree(lifecycle.output_dir / clip.clip_id, derived / clip.clip_id)
    register_selection(derived, {clip.clip_id: lifecycle.output_dir})
    lifecycle.output_dir.rename(tmp_path / "old_batch")
    replacement = _lifecycle(tmp_path)
    with replacement.batch([clip]):
        stages = _artifacts(replacement.output_dir, clip.clip_id)
        for role in ("video", "audio"):
            replacement.record_stage(clip.clip_id, role, stages[role])
        replacement.record_summary(clip.clip_id, stages["summary"])
    with pytest.raises(LifecycleError, match="身份或结果"):
        read_results(derived)


def test_public_result_mutation_does_not_change_live_or_persisted_state(
    tmp_path,
) -> None:
    clip = _source(tmp_path)
    lifecycle = _lifecycle(tmp_path)
    with lifecycle.batch([clip]):
        stages = _artifacts(lifecycle.output_dir, clip.clip_id)
        for role in ("video", "audio"):
            lifecycle.record_stage(clip.clip_id, role, stages[role])
        lifecycle.record_summary(clip.clip_id, stages["summary"])
        view = lifecycle.result().clips[clip.clip_id]
        view.report["stats"]["valid_frames"] = 0
        view.stages["video"]["stats"]["valid_frames"] = 0
        assert (
            lifecycle.result().clips[clip.clip_id].report["stats"]["valid_frames"] == 2
        )
        assert (
            read_batch(lifecycle.output_dir)
            .clips[clip.clip_id]
            .report["stats"]["valid_frames"]
            == 2
        )
