"""通过生命周期 interface 验证持久化、迁移和指定重试。"""

from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.data.failure_review import ReviewUnavailable, read_snapshot
from src.data.preprocess_lifecycle import (
    LifecycleError,
    MigrationRequired,
    PreprocessLifecycle,
    SourceChanged,
    read_batch,
    read_results,
    register_selection,
)


def source(tmp_path: Path, cid: str = "clip_001") -> SimpleNamespace:
    raw = tmp_path / "raw" / cid
    raw.mkdir(parents=True)
    (raw / "video.mp4").write_bytes(b"immutable source video")
    (raw / "transcript.txt").write_text("你好", encoding="utf-8")
    return SimpleNamespace(
        clip_id=cid,
        video_path=raw / "video.mp4",
        audio_path=None,
        transcript_path=raw / "transcript.txt",
        context_path=None,
        transcript="你好",
        dialogue_context="",
        character_overview="",
    )


def stages(out: Path, cid: str = "clip_001") -> dict[str, dict]:
    root = out / cid
    root.mkdir(parents=True, exist_ok=True)
    blend = root / f"{cid}_blendshape.npy"
    np.save(blend, np.zeros((2, 52), dtype=np.float32))
    audio = root / f"{cid}_vocals.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16000, 1600, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 1600)
    alignment = root / f"{cid}_alignment.json"
    alignment.write_text(json.dumps([{"text": "你好", "start": 0.0, "end": 0.1}]))
    summary = root / f"{cid}_summary.json"
    summary.write_text(json.dumps({"emotion": "平静", "traits": [], "context": "你好"}))
    return {
        "video": {
            "status": "ok",
            "steps": {"blendshape": str(blend)},
            "stats": {
                "total_frames": 2,
                "valid_frames": 2,
                "valid_frame_ratio": 1.0,
                "no_face_frames": 0,
                "multi_face_frames": 0,
            },
        },
        "audio": {
            "status": "ok",
            "steps": {"audio": str(audio), "alignment": str(alignment)},
            "word_count": 1,
        },
        "summary": {"status": "ok", "steps": {"summary": str(summary)}},
    }


def manager(tmp_path: Path, output: Path | None = None) -> PreprocessLifecycle:
    return PreprocessLifecycle(
        output or tmp_path / "out",
        review_root=tmp_path / "review",
        min_valid_frame_ratio=0.5,
    )


def complete(
    lifecycle: PreprocessLifecycle, payloads: dict[str, dict], cid: str = "clip_001"
) -> None:
    lifecycle.record_stage(cid, "video", payloads["video"])
    lifecycle.record_stage(cid, "audio", payloads["audio"])
    lifecycle.record_summary(cid, payloads["summary"])


def test_success_resume_and_query_are_independent_of_legacy_files(
    tmp_path: Path,
) -> None:
    clip = source(tmp_path)
    life = manager(tmp_path)
    with life.batch([clip]):
        assert life.pending_ids() == [clip.clip_id]
        complete(life, stages(life.output_dir))
    result = read_batch(life.output_dir)
    assert result.complete and not result.failed_ids
    assert result.clips[clip.clip_id].outcome == "success"
    assert not (life.output_dir / "preprocess_failures.json").exists()
    assert not (life.output_dir / "preprocess_checkpoint.json").exists()
    with manager(tmp_path).batch([clip]) as resumed:
        assert resumed.pending_ids() == []


def test_failures_survive_resume_and_partial_batch(tmp_path: Path) -> None:
    clips = [source(tmp_path, "clip_001"), source(tmp_path, "clip_002")]
    life = manager(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        with life.batch(clips):
            life.record_stage(
                "clip_001",
                "video",
                {"status": "error", "category": "全帧无人脸", "error": "未检出人脸"},
            )
            raise KeyboardInterrupt
    with manager(tmp_path).batch(clips) as resumed:
        assert resumed.pending_ids() == ["clip_002"]
        snapshot = read_snapshot(resumed.snapshot_path)
        assert [item["item_id"] for item in snapshot["issues"]] == ["clip_001"]
        complete(resumed, stages(resumed.output_dir, "clip_002"), "clip_002")
    assert read_batch(life.output_dir).complete
    assert read_batch(life.output_dir).failed_ids == {"clip_001"}


def test_summary_retry_reuses_av_and_preserves_history(tmp_path: Path) -> None:
    clip = source(tmp_path)
    life = manager(tmp_path)
    with life.batch([clip]):
        payloads = stages(life.output_dir)
        life.record_stage(clip.clip_id, "video", payloads["video"])
        life.record_stage(clip.clip_id, "audio", payloads["audio"])
        life.record_summary(clip.clip_id, {"status": "error", "error": "摘要超时"})
    with manager(tmp_path).batch([clip]) as resumed:
        assert resumed.pending_ids() == []
    with manager(tmp_path).batch([clip], retry_ids=[clip.clip_id]) as retry:
        assert not retry.needs_stage(clip.clip_id, "video")
        assert not retry.needs_stage(clip.clip_id, "audio")
        assert retry.ready_for_summary(clip.clip_id)
        assert read_snapshot(retry.snapshot_path)["issues"][0]["message"] == "摘要超时"
        retry.record_summary(clip.clip_id, payloads["summary"])
    assert read_snapshot(retry.snapshot_path)["issues"] == []
    saved = json.loads(
        (life.output_dir / ".preprocess_lifecycle/clips/clip_001.json").read_text()
    )
    assert any(
        event.get("issues", [{}])[0].get("message") == "摘要超时"
        for event in saved["history"]
        if event.get("issues")
    )


def test_interrupted_explicit_retry_resumes_without_reauthorization(
    tmp_path: Path,
) -> None:
    clip = source(tmp_path)
    life = manager(tmp_path)
    with life.batch([clip]):
        life.record_stage(clip.clip_id, "video", {"status": "error", "error": "失败"})
    with pytest.raises(KeyboardInterrupt):
        with manager(tmp_path).batch([clip], retry_ids=[clip.clip_id]):
            raise KeyboardInterrupt
    with manager(tmp_path).batch([clip]) as resumed:
        assert resumed.pending_ids() == [clip.clip_id]
        assert read_snapshot(resumed.snapshot_path)["issues"]
        complete(resumed, stages(resumed.output_dir))
    assert not read_batch(life.output_dir).failed_ids


def test_bad_quality_missing_stats_and_changed_artifacts_are_not_success(
    tmp_path: Path,
) -> None:
    clip = source(tmp_path)
    life = manager(tmp_path)
    with life.batch([clip]):
        payload = stages(life.output_dir)["video"]
        payload["stats"] = None
        life.record_stage(clip.clip_id, "video", payload)
    assert read_batch(life.output_dir).clips[clip.clip_id].outcome == "unconfirmed"
    with manager(tmp_path).batch([clip], retry_ids=[clip.clip_id]) as retry:
        complete(retry, stages(retry.output_dir))
    np.save(
        life.output_dir / clip.clip_id / f"{clip.clip_id}_blendshape.npy",
        np.ones((2, 52), dtype=np.float32),
    )
    with manager(tmp_path).batch([clip]) as invalid:
        assert invalid.pending_ids() == []
        assert invalid.result().clips[clip.clip_id].outcome == "unconfirmed"


def test_source_change_requires_new_directory_and_preserves_old_state(
    tmp_path: Path,
) -> None:
    clip = source(tmp_path)
    life = manager(tmp_path)
    with life.batch([clip]):
        complete(life, stages(life.output_dir))
    old = (life.output_dir / ".preprocess_lifecycle/clips/clip_001.json").read_bytes()
    clip.video_path.write_bytes(b"changed video")
    with pytest.raises(SourceChanged):
        with manager(tmp_path).batch([clip]):
            pass
    with manager(tmp_path, tmp_path / "new_out").batch([clip]) as fresh:
        assert fresh.pending_ids() == [clip.clip_id]
    assert (
        life.output_dir / ".preprocess_lifecycle/clips/clip_001.json"
    ).read_bytes() == old


@pytest.mark.parametrize(
    "evidence, expected",
    [
        ("sufficient", "success"),
        ("missing", "unconfirmed"),
        ("contradiction", "unconfirmed"),
    ],
)
def test_explicit_legacy_import_preserves_evidence(
    tmp_path: Path, evidence: str, expected: str
) -> None:
    clip = source(tmp_path)
    life = manager(tmp_path)
    payloads = stages(life.output_dir)
    checkpoint = life.output_dir / "preprocess_checkpoint.json"
    checkpoint.write_text('["clip_001"]\n')
    if evidence != "missing":
        for role in ("video", "audio"):
            (
                life.output_dir / clip.clip_id / f"{clip.clip_id}_{role}_status.json"
            ).write_text(json.dumps(payloads[role]))
        (life.output_dir / "preprocess_report.json").write_text(
            json.dumps({"clips": [{"clip_id": clip.clip_id, "status": "ok"}]})
        )
    if evidence == "contradiction":
        (life.output_dir / "preprocess_failures.json").write_text(
            json.dumps(
                {
                    "av_failures": [
                        {
                            "clip_id": clip.clip_id,
                            "step": "blendshape",
                            "error": "历史失败",
                        }
                    ]
                }
            )
        )
    with pytest.raises(MigrationRequired):
        read_batch(life.output_dir)
    with pytest.raises(MigrationRequired):
        with life.batch([clip]):
            pass
    with manager(tmp_path).batch([clip], migrate_legacy=True) as migrated:
        assert migrated.result().clips[clip.clip_id].outcome == expected
        assert migrated.pending_ids() == []
    assert checkpoint.read_text() == '["clip_001"]\n'
    assert (
        life.output_dir / ".preprocess_lifecycle/legacy/preprocess_checkpoint.json"
    ).read_bytes() == checkpoint.read_bytes()


def test_clip_id_cannot_escape_output_directory(tmp_path: Path) -> None:
    clip = source(tmp_path)
    clip.clip_id = "../escape"
    with pytest.raises(LifecycleError):
        with manager(tmp_path).batch([clip]):
            pass
    assert not (tmp_path / "escape.json").exists()


def test_single_writer_and_copied_batch_identity_conflict(tmp_path: Path) -> None:
    clip = source(tmp_path)
    life = manager(tmp_path)
    with life.batch([clip]):
        with pytest.raises(RuntimeError, match="写入者"):
            with manager(tmp_path).batch([clip]):
                pass
        complete(life, stages(life.output_dir))
    copied = tmp_path / "copied"
    shutil.copytree(life.output_dir, copied)
    with pytest.raises(RuntimeError, match="身份冲突"):
        with manager(tmp_path, copied).batch([clip]):
            pass


def test_corrupt_state_and_unknown_review_version_fail_closed(tmp_path: Path) -> None:
    clip = source(tmp_path)
    life = manager(tmp_path)
    with life.batch([clip]):
        complete(life, stages(life.output_dir))
    (life.output_dir / ".preprocess_lifecycle/clips/clip_001.json").write_text("{}")
    with pytest.raises(LifecycleError):
        read_batch(life.output_dir)
    snapshot = json.loads(life.snapshot_path.read_text())
    snapshot["schema_version"] = True
    life.snapshot_path.write_text(json.dumps(snapshot))
    with pytest.raises(ReviewUnavailable):
        read_snapshot(life.snapshot_path)


def test_state_write_failure_propagates_and_does_not_publish_success(
    tmp_path: Path, monkeypatch
) -> None:
    import src.data.preprocess_lifecycle as module

    clip = source(tmp_path)
    life = manager(tmp_path)
    original = module.atomic_json
    with pytest.raises(OSError, match="disk full"):
        with life.batch([clip]):

            def fail_state(path, payload):
                if path.parent.name == "clips":
                    raise OSError("disk full")
                original(path, payload)

            monkeypatch.setattr(module, "atomic_json", fail_state)
            life.record_stage(clip.clip_id, "video", stages(life.output_dir)["video"])
    assert read_batch(life.output_dir).clips[clip.clip_id].outcome == "incomplete"


def test_summary_provenance_is_checked_without_automatic_refresh(
    tmp_path: Path,
) -> None:
    from src.data.text_provenance import (
        summary_provenance_payload,
        summary_source_fingerprint,
    )

    clip = source(tmp_path)
    cfg = {"provenance_enabled": True, "summary_mode": "deterministic"}
    life = PreprocessLifecycle(
        tmp_path / "out",
        review_root=tmp_path / "review",
        min_valid_frame_ratio=0.5,
        summary_config=cfg,
    )
    with life.batch([clip]):
        payloads = stages(life.output_dir)
        summary = Path(payloads["summary"]["steps"]["summary"])
        source_files = {"transcript": clip.transcript_path}
        source_digest = summary_source_fingerprint(
            current_line=clip.transcript,
            dialogue_context="",
            character_overview="",
            summarizer_config=cfg,
            source_files=source_files,
        )
        provenance = summary_provenance_payload(
            summary=json.loads(summary.read_text()),
            source_fingerprint=source_digest,
            summary_bytes=summary.read_bytes(),
            source_files=source_files,
        )
        summary.with_name(f"{clip.clip_id}_summary_provenance.json").write_text(
            json.dumps(provenance)
        )
        complete(life, payloads)
    assert read_batch(life.output_dir).clips[clip.clip_id].outcome == "success"
    summary.write_text('{"emotion":"changed","traits":[],"context":"你好"}')
    before = summary.read_bytes()
    with life.batch([clip]):
        assert life.pending_ids() == []
        assert life.result().clips[clip.clip_id].outcome == "unconfirmed"
        assert summary.read_bytes() == before
    with life.batch([clip], retry_ids=[clip.clip_id]):
        assert not life.needs_stage(clip.clip_id, "video")
        assert life.ready_for_summary(clip.clip_id)


def test_interrupted_legacy_import_can_resume_without_losing_originals(
    tmp_path: Path, monkeypatch
) -> None:
    import src.data.preprocess_lifecycle as module

    clip = source(tmp_path)
    life = manager(tmp_path)
    life.output_dir.mkdir()
    legacy = life.output_dir / "preprocess_checkpoint.json"
    legacy.write_text('["clip_001"]\n')
    original = module.atomic_json

    def fail_once(path, payload):
        if path.parent.name == "clips":
            raise OSError("migration interrupted")
        original(path, payload)

    with monkeypatch.context() as patcher:
        patcher.setattr(module, "atomic_json", fail_once)
        with pytest.raises(OSError, match="migration interrupted"):
            with life.batch([clip], migrate_legacy=True):
                pass
    with pytest.raises(MigrationRequired):
        read_batch(life.output_dir)
    with manager(tmp_path).batch([clip], migrate_legacy=True) as resumed:
        assert resumed.result().clips[clip.clip_id].outcome == "unconfirmed"
    assert legacy.read_bytes() == b'["clip_001"]\n'


def _copy_selection(source_root: Path, destination: Path, cid: str) -> None:
    destination.mkdir()
    shutil.copytree(source_root / cid, destination / cid)


def test_selection_queries_source_success_and_exposes_destination_paths(
    tmp_path: Path, monkeypatch
) -> None:
    import src.data.preprocess_lifecycle as module

    clip = source(tmp_path)
    life = manager(tmp_path)
    with life.batch([clip]):
        complete(life, stages(life.output_dir))
    selected = tmp_path / "selected"
    _copy_selection(life.output_dir, selected, clip.clip_id)
    register_selection(selected, {clip.clip_id: life.output_dir})

    def no_media_reads(*args):
        raise AssertionError("read_results must not hash media")

    monkeypatch.setattr(module, "file_sha256", no_media_reads)
    result = read_results(selected)[clip.clip_id]
    assert result.outcome == "success"
    assert result.report["steps"]["blendshape"] == str(
        selected / clip.clip_id / f"{clip.clip_id}_blendshape.npy"
    )
    assert not (selected / ".preprocess_lifecycle/batch.json").exists()
    with pytest.raises(LifecycleError, match="派生数据集"):
        with manager(tmp_path, selected).batch([clip]):
            pass


def test_selection_registration_rejects_mismatched_actual_media(tmp_path: Path) -> None:
    clip = source(tmp_path)
    life = manager(tmp_path)
    with life.batch([clip]):
        complete(life, stages(life.output_dir))
    selected = tmp_path / "selected"
    _copy_selection(life.output_dir, selected, clip.clip_id)
    (selected / clip.clip_id / f"{clip.clip_id}_summary.json").write_text("{}")
    with pytest.raises(LifecycleError, match="不一致"):
        register_selection(selected, {clip.clip_id: life.output_dir})
    assert not (selected / ".preprocess_lifecycle/selection.json").exists()


def test_selection_binds_only_selected_clip_and_rejects_changed_source(
    tmp_path: Path,
) -> None:
    clips = [source(tmp_path, "clip_001"), source(tmp_path, "clip_002")]
    life = manager(tmp_path)
    with life.batch(clips):
        for clip in clips:
            complete(life, stages(life.output_dir, clip.clip_id), clip.clip_id)
    selected = tmp_path / "selected"
    _copy_selection(life.output_dir, selected, "clip_001")
    register_selection(selected, {"clip_001": life.output_dir})
    second = tmp_path / "second_selection"
    _copy_selection(selected, second, "clip_001")
    register_selection(second, {"clip_001": selected})
    (life.output_dir / "clip_002/clip_002_summary.json").write_text("{}")
    with manager(tmp_path).batch(clips):
        pass
    assert read_results(selected)["clip_001"].outcome == "success"
    assert read_results(second)["clip_001"].outcome == "success"
    (life.output_dir / "clip_001/clip_001_summary.json").write_text("{}")
    with manager(tmp_path).batch(clips):
        pass
    with pytest.raises(LifecycleError):
        read_results(selected)
    with pytest.raises(LifecycleError):
        read_results(second)
