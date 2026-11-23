"""真实入口的生命周期回归；媒体执行用合成产物，不加载 GPU 或网络模型。"""

from __future__ import annotations

import json
import sys
import threading
import wave
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from src.data import preprocess as prep
from src.data.preprocess import ClipPreprocessor
from src.data.preprocess_lifecycle import MigrationRequired, SourceChanged, read_batch
from src.data.preprocess_split import run_split


def make_raw(root: Path, cid: str) -> Path:
    clip = root / cid
    clip.mkdir(parents=True, exist_ok=True)
    (clip / "video.mp4").write_bytes(b"synthetic video placeholder")
    (clip / "transcript.txt").write_text("你好", encoding="utf-8")
    return clip


def write_stage(out: Path, cid: str, role: str) -> dict:
    clip = out / cid
    clip.mkdir(parents=True, exist_ok=True)
    if role == "video":
        path = clip / f"{cid}_blendshape.npy"
        np.save(path, np.zeros((30, 52), dtype=np.float32))
        return {
            "status": "ok",
            "steps": {"blendshape": str(path)},
            "stats": {
                "total_frames": 30,
                "valid_frames": 30,
                "valid_frame_ratio": 1.0,
                "no_face_frames": 0,
                "multi_face_frames": 0,
            },
        }
    vocals = clip / f"{cid}_vocals.wav"
    with wave.open(str(vocals), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00" * 16000)
    aligned = clip / f"{cid}_alignment.json"
    aligned.write_text(
        json.dumps([{"text": "你好", "start": 0.0, "end": 0.5, "score": 1.0}]),
        encoding="utf-8",
    )
    return {
        "status": "ok",
        "steps": {"audio": str(vocals), "alignment": str(aligned)},
        "word_count": 1,
    }


@pytest.fixture
def setup(tmp_path, monkeypatch):
    full = OmegaConf.load("configs/pipeline/default.yaml")
    full.preprocess.input_dir = str(tmp_path / "raw")
    full.preprocess.output_dir = str(tmp_path / "out")
    full.preprocess.review_root = str(tmp_path / "review")
    full.preprocess.progress_poll_seconds = 0.001
    full.text_summarize.summary_mode = "deterministic"
    monkeypatch.setattr(ClipPreprocessor, "_get_pipeline_cfg", lambda self: full)
    raw, out = Path(full.preprocess.input_dir), Path(full.preprocess.output_dir)
    make_raw(raw, "clip_001")
    calls = []

    def execute(self, clip, output, role):
        calls.append((clip.clip_id, role))
        return write_stage(output, clip.clip_id, role)

    monkeypatch.setattr(ClipPreprocessor, "execute_stage", execute)

    def run(mode="serial", **kwargs):
        if mode == "serial":
            return ClipPreprocessor(full.preprocess).process(raw, out, **kwargs)

        def stage(role, cid, cfg, input_root, output_root, force):
            calls.append((cid, role))
            return write_stage(output_root, cid, role)

        runner = kwargs.pop("stage_runner", stage)
        return run_split(raw, out, full.preprocess, stage_runner=runner, **kwargs)

    return full, raw, out, calls, run


@pytest.mark.parametrize("mode", ["serial", "split"])
def test_success_and_resume_share_state_without_legacy_exports(setup, mode):
    full, raw, out, calls, run = setup
    assert run(mode)[0]["status"] == "ok"
    assert read_batch(out).clips["clip_001"].outcome == "success"
    assert len(calls) == 2
    assert run(mode)[0]["status"] == "ok"
    assert len(calls) == 2
    assert not (out / "preprocess_failures.json").exists()
    assert not (out / "preprocess_checkpoint.json").exists()
    batch = read_batch(out)
    snapshot = (
        Path(full.preprocess.review_root)
        / "preprocess"
        / batch.batch_id
        / "current.json"
    )
    snapshot.unlink()
    run(mode)
    assert json.loads(snapshot.read_text())["issues"] == []
    assert len(calls) == 2


@pytest.mark.parametrize("mode", ["serial", "split"])
def test_summary_failure_requires_targeted_retry_reuses_media(setup, monkeypatch, mode):
    _, _, out, calls, run = setup
    original = ClipPreprocessor.execute_summary
    monkeypatch.setattr(
        ClipPreprocessor,
        "execute_summary",
        lambda *args: {"status": "error", "error": "fixture summary failure"},
    )
    run(mode)
    assert read_batch(out).clips["clip_001"].outcome == "summary_failure"
    run(mode)
    assert len(calls) == 2
    monkeypatch.setattr(ClipPreprocessor, "execute_summary", original)
    run(mode, retry_ids=("clip_001",))
    assert len(calls) == 2
    assert read_batch(out).clips["clip_001"].outcome == "success"


@pytest.mark.parametrize("mode", ["serial", "split"])
def test_quality_failure_and_retry_only_rebuilds_video(setup, monkeypatch, mode):
    _, _, out, calls, run = setup
    failures = []

    def failed_stage(role, cid, cfg, raw, output, force):
        failures.append(role)
        result = write_stage(output, cid, role)
        if role == "video":
            result["stats"].update(valid_frames=3, valid_frame_ratio=0.1)
        return result

    if mode == "serial":
        original = ClipPreprocessor.execute_stage
        monkeypatch.setattr(
            ClipPreprocessor,
            "execute_stage",
            lambda self, clip, output, role: failed_stage(
                role, clip.clip_id, None, None, output, True
            ),
        )
        run(mode)
        monkeypatch.setattr(ClipPreprocessor, "execute_stage", original)
    else:
        run(mode, stage_runner=failed_stage)
    assert read_batch(out).clips["clip_001"].outcome == "av_failure"
    run(mode)
    assert calls == []
    run(mode, retry_ids=("clip_001",))
    assert calls == [("clip_001", "video")]
    assert read_batch(out).clips["clip_001"].outcome == "success"


@pytest.mark.parametrize("mode", ["serial", "split"])
def test_source_change_is_rejected_and_new_directory_is_allowed(setup, mode):
    full, raw, out, _, run = setup
    run(mode)
    before = (out / "clip_001" / "clip_001_summary.json").read_bytes()
    (raw / "clip_001" / "transcript.txt").write_text("来源改变", encoding="utf-8")
    with pytest.raises(SourceChanged, match="新输出目录"):
        run(mode)
    assert (out / "clip_001" / "clip_001_summary.json").read_bytes() == before
    new = out.with_name("new_out")
    ClipPreprocessor(full.preprocess).process(raw, new)
    assert read_batch(new).batch_id != read_batch(out).batch_id


@pytest.mark.parametrize("mode", ["serial", "split"])
def test_explicit_migration_never_executes_media(setup, mode):
    _, _, out, calls, run = setup
    out.mkdir()
    old = out / "preprocess_checkpoint.json"
    old.write_text('["clip_001"]', encoding="utf-8")
    with pytest.raises(MigrationRequired):
        run(mode)
    run(mode, migrate_legacy=True)
    assert calls == []
    assert old.read_text() == '["clip_001"]'
    assert read_batch(out).clips["clip_001"].outcome == "unconfirmed"
    run(mode)
    assert calls == []


@pytest.mark.parametrize("mode", ["serial", "split"])
def test_force_cannot_bypass_lifecycle(setup, mode):
    _, _, _, calls, run = setup
    with pytest.raises(ValueError, match="retry-clip"):
        run(mode, force=True)
    assert calls == []


def test_serial_persists_summary_while_later_media_is_blocked(setup, monkeypatch):
    _, raw, out, _, run = setup
    make_raw(raw, "clip_002")
    release = threading.Event()
    entered = threading.Event()
    original = ClipPreprocessor.execute_stage
    errors = []

    def execute(self, clip, output, role):
        if clip.clip_id == "clip_002" and role == "video":
            entered.set()
            assert release.wait(10)
        return original(self, clip, output, role)

    monkeypatch.setattr(ClipPreprocessor, "execute_stage", execute)

    def invoke():
        try:
            run()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=invoke)
    thread.start()
    try:
        assert entered.wait(10)
        # The summary Future can finish after second media starts; coordinator must drain it.
        for _ in range(200):
            if read_batch(out).clips["clip_001"].outcome == "success":
                break
            release.wait(0.01)
        assert read_batch(out).clips["clip_001"].outcome == "success"
        assert read_batch(out).clips["clip_002"].outcome == "incomplete"
    finally:
        release.set()
        thread.join(10)
    assert not thread.is_alive()
    assert errors == []


def test_cli_completed_failures_return_zero_and_print_snapshot(
    setup, monkeypatch, capsys, tmp_path
):
    full, raw, out, _, _ = setup
    monkeypatch.setattr(
        ClipPreprocessor,
        "execute_summary",
        lambda *args: {"status": "error", "error": "summary failed"},
    )
    config = tmp_path / "pipeline.yaml"
    OmegaConf.save(full, config)
    monkeypatch.setattr(
        sys, "argv", ["preprocess", str(raw), "-o", str(out), "--cfg", str(config)]
    )
    prep.main()
    assert read_batch(out).complete
    assert "问题清单:" in capsys.readouterr().out


def test_cli_migration_is_explicit_and_does_not_process(setup, monkeypatch, tmp_path):
    full, raw, out, calls, _ = setup
    out.mkdir()
    (out / "preprocess_checkpoint.json").write_text('["clip_001"]')
    config = tmp_path / "pipeline.yaml"
    OmegaConf.save(full, config)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preprocess",
            str(raw),
            "-o",
            str(out),
            "--cfg",
            str(config),
            "--migrate-legacy",
        ],
    )
    prep.main()
    assert calls == []


def load_script(name):
    import importlib.util

    path = Path("scripts") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"integration_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_real_consumers_query_lifecycle_without_legacy_sidecars(setup):
    _, raw, out, _, run = setup
    (raw / "clip_001").rename(raw / "etk_test_001")
    run()
    assert not list(out.glob("*/*_status.json"))
    qa = load_script("check_processed")
    reports = qa.run([out], 1, 3)
    assert len(reports) == 1
    assert reports[0].ok, reports[0].errors
    inference = load_script("verify_inference")
    candidates = inference.collect_clips(out.parent, batches=(out.name,), raw_root=raw)
    assert [clip.clip_id for clip in candidates.selected] == ["etk_test_001"]
    # The record is successful, but QA still independently checks current media.
    np.save(
        out / "etk_test_001" / "etk_test_001_blendshape.npy",
        np.zeros((30, 51), dtype=np.float32),
    )
    assert any("形状" in error for error in qa.run([out], 1, 3)[0].errors)


def test_real_consumers_exclude_summary_failure_and_unregistered_clip(
    setup, monkeypatch
):
    _, raw, out, _, run = setup
    (raw / "clip_001").rename(raw / "etk_failed")
    monkeypatch.setattr(
        ClipPreprocessor,
        "execute_summary",
        lambda *args: {"status": "error", "error": "fixture failure"},
    )
    run()
    orphan = out / "etk_orphan"
    orphan.mkdir()
    np.save(orphan / "etk_orphan_blendshape.npy", np.zeros((30, 52), dtype=np.float32))
    qa = load_script("check_processed")
    reports = {report.clip_id: report for report in qa.run([out], 1, 3)}
    assert any("summary_failure" in e for e in reports["etk_failed"].errors)
    assert any("没有持久化记录" in e for e in reports["etk_orphan"].errors)
    inference = load_script("verify_inference")
    candidates = inference.collect_clips(out.parent, batches=(out.name,))
    assert candidates.selected == []
    assert candidates.excluded["预处理未确认成功"] == 2


def test_split_real_supervisor_commits_while_other_worker_is_alive(setup, monkeypatch):
    from types import SimpleNamespace
    from src.data import preprocess_split as split

    full, raw, out, _, _ = setup
    make_raw(raw, "clip_002")
    release, blocked = threading.Event(), threading.Event()
    original = ClipPreprocessor.execute_stage
    processes, errors = [], []

    def execute(self, clip, output, role):
        if clip.clip_id == "clip_002" and role == "video":
            blocked.set()
            assert release.wait(10)
        return original(self, clip, output, role)

    class Process:
        def __init__(self, target, args, name):
            self.exitcode = None
            self.thread = threading.Thread(
                target=self.invoke, args=(target, args), name=name
            )
            processes.append(self)

        def invoke(self, target, args):
            try:
                target(*args)
                self.exitcode = 0
            except BaseException as exc:
                errors.append(exc)
                self.exitcode = 1

        def start(self):
            self.thread.start()

        def is_alive(self):
            return self.thread.is_alive()

        def join(self, timeout=None):
            self.thread.join(timeout)

        def terminate(self):
            release.set()

    monkeypatch.setattr(ClipPreprocessor, "execute_stage", execute)
    monkeypatch.setattr(
        split.multiprocessing, "get_context", lambda _: SimpleNamespace(Process=Process)
    )

    def run():
        try:
            run_split(raw, out, full.preprocess, video_workers=2, audio_workers=1)
        except BaseException as exc:
            errors.append(exc)

    coordinator = threading.Thread(target=run)
    coordinator.start()
    try:
        assert blocked.wait(10)
        for _ in range(200):
            if read_batch(out).clips["clip_001"].outcome == "success":
                break
            release.wait(0.01)
        assert any(process.is_alive() for process in processes)
        assert read_batch(out).clips["clip_001"].outcome == "success"
        assert read_batch(out).clips["clip_002"].outcome == "incomplete"
    finally:
        release.set()
        coordinator.join(10)
    assert not coordinator.is_alive()
    assert all(not process.is_alive() for process in processes)
    assert errors == []


@pytest.mark.parametrize("mode", ["serial", "split"])
def test_unfinished_batch_resume_preserves_failure(setup, monkeypatch, mode):
    _, raw, out, calls, run = setup
    make_raw(raw, "clip_002")
    original = ClipPreprocessor.execute_stage

    def execute(self, clip, output, role):
        if clip.clip_id == "clip_002":
            raise KeyboardInterrupt()
        return {"status": "error", "error": "known media failure"}

    if mode == "serial":
        monkeypatch.setattr(ClipPreprocessor, "execute_stage", execute)
        with pytest.raises(KeyboardInterrupt):
            run(mode)
        monkeypatch.setattr(ClipPreprocessor, "execute_stage", original)
    else:

        def stage(role, cid, cfg, input_dir, output, force):
            if cid == "clip_002":
                raise KeyboardInterrupt()
            return {"status": "error", "error": "known media failure"}

        with pytest.raises(KeyboardInterrupt):
            run(mode, stage_runner=stage)
    run(mode)
    assert read_batch(out).clips["clip_001"].outcome == "av_failure"
    assert read_batch(out).clips["clip_002"].outcome == "success"
    assert all(cid == "clip_002" for cid, _ in calls)


@pytest.mark.parametrize(
    "version,sidecars,missing_media,expected_error",
    [
        (None, True, False, None),
        (1, False, False, "缺失"),
        (2, False, False, None),
        (99, True, False, "版本不支持"),
        (2, False, True, "缺失"),
    ],
)
def test_frozen_manifest_version_keeps_historical_checks(
    version, sidecars, missing_media, expected_error
):
    import hashlib
    from types import SimpleNamespace

    mod = load_script("verify_inference")
    fingerprints = {
        key: "fixture-sha"
        for key in (
            *mod.REQUIRED_PREPROCESS_SUFFIXES,
            "evidence",
            "blink_reference",
            "transcript",
        )
    }
    if sidecars:
        fingerprints.update(
            {
                "_video_status.json": "historical-video-sha",
                "_audio_status.json": "historical-audio-sha",
            }
        )
    if missing_media:
        fingerprints["_vocals.wav"] = None
    manifest = {
        "sample_version": "fixture-frozen",
        "clips": [
            {
                "clip_id": "etk_test",
                "evidence_version": "fixture",
                "input_fingerprints": fingerprints,
            }
        ],
    }
    if version is not None:
        manifest["preprocess_contract_version"] = version
    text = json.dumps(manifest)
    before = text.encode()
    protocol = SimpleNamespace(sample_sha256=hashlib.sha256(before).hexdigest())
    outcome = SimpleNamespace(clip_id="etk_test", input_fingerprints=fingerprints)
    errors = mod.audit_frozen_sample([outcome], manifest, text, protocol)
    if expected_error:
        assert any(expected_error in error for error in errors)
    else:
        assert errors == []
    assert json.dumps(manifest).encode() == before


@pytest.mark.parametrize("failure", ["state", "publish"])
def test_cli_persistence_failures_have_nonzero_process_exit(setup, tmp_path, failure):
    import subprocess
    import textwrap

    full, raw, out, _, _ = setup
    config = tmp_path / "pipeline.yaml"
    OmegaConf.save(full, config)
    code = textwrap.dedent("""
        import sys
        from unittest.mock import patch
        from src.data import preprocess_lifecycle as lifecycle
        from src.data.preprocess import ClipPreprocessor, main
        original = lifecycle.atomic_json
        def save(path, payload):
            if path.name == "clip_001.json":
                raise OSError("fixture state save failure")
            return original(path, payload)
        def publish(self):
            raise OSError("fixture publish failure")
        mode = sys.argv.pop(1)
        lifecycle.atomic_json = save if mode == "state" else original
        if mode == "publish":
            lifecycle.PreprocessLifecycle.publish = publish
        ClipPreprocessor.execute_stage = lambda *args: {"status": "error", "error": "fixture media failure"}
        main()
    """)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            failure,
            str(raw),
            "-o",
            str(out),
            "--cfg",
            str(config),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert f"fixture {failure}" in proc.stderr


@pytest.mark.parametrize(
    "options",
    [
        {"force": True},
        {"migrate_legacy": True},
        {"migrate_legacy": True, "retry_ids": ("clip_001",)},
    ],
)
def test_convenience_api_rejects_invalid_options_before_video_split(
    options, monkeypatch
):
    from unittest.mock import Mock
    from src.data import video_splitter

    splitter = Mock(side_effect=AssertionError("must not construct VideoSplitter"))
    monkeypatch.setattr(video_splitter, "VideoSplitter", splitter)
    with pytest.raises(ValueError):
        prep.preprocess_clips(
            cfg=OmegaConf.create({}), manifest_path="unused.json", **options
        )
    splitter.assert_not_called()


def test_cli_custom_pipeline_threshold_reaches_execution_and_lifecycle(
    tmp_path, monkeypatch
):
    full = OmegaConf.load("configs/pipeline/default.yaml")
    raw, out = tmp_path / "raw", tmp_path / "out"
    make_raw(raw, "clip_001")
    full.preprocess.review_root = str(tmp_path / "review")
    full.blendshape_extract.min_valid_frame_ratio = 0.8
    full.text_summarize.summary_mode = "deterministic"
    config = tmp_path / "pipeline.yaml"
    OmegaConf.save(full, config)
    observed = []

    def execute(self, clip, output, role):
        observed.append(
            self._get_pipeline_cfg().blendshape_extract.min_valid_frame_ratio
        )
        result = write_stage(output, clip.clip_id, role)
        if role == "video":
            result["stats"].update(valid_frames=18, valid_frame_ratio=0.6)
        return result

    monkeypatch.setattr(ClipPreprocessor, "execute_stage", execute)
    monkeypatch.setattr(
        sys, "argv", ["preprocess", str(raw), "-o", str(out), "--cfg", str(config)]
    )
    prep.main()
    assert observed == [0.8, 0.8]
    result = read_batch(out).clips["clip_001"]
    assert result.outcome == "av_failure"
    assert any("80.0%" in issue["message"] for issue in result.issues)


@pytest.mark.parametrize(
    "builder_name",
    ["make_dataset_splits", "make_smoke_subset", "make_dataset_splits_no_link"],
)
def test_dataset_builder_queries_success_and_registers_derived_sources(
    setup, tmp_path, monkeypatch, builder_name
):
    from src.data.preprocess_lifecycle import LifecycleError, read_results

    full, raw, _, _, _ = setup
    success, failure = "etk_G00002_01_01_001", "etk_G00002_01_01_002"
    (raw / "clip_001").rename(raw / success)
    make_raw(raw, failure)
    original = ClipPreprocessor.execute_summary

    def summary(self, clip, output):
        result = original(self, clip, output)
        return (
            {"status": "error", "error": "fixture rejected summary"}
            if clip.clip_id == failure
            else result
        )

    monkeypatch.setattr(ClipPreprocessor, "execute_summary", summary)
    source_root = tmp_path / "processed"
    source = source_root / "B1"
    processor = ClipPreprocessor(full.preprocess)
    processor.process(raw, source)
    assert read_batch(source).clips[failure].outcome == "summary_failure"
    derived = tmp_path / "derived"
    builder = load_script(builder_name.removesuffix("_no_link"))
    args = [builder_name, "--source-root", str(source_root), "--out", str(derived)]
    if builder_name.startswith("make_dataset_splits"):
        manifest = tmp_path / "speakers.json"
        manifest.write_text('{"speakers": []}')
        meta = tmp_path / "meta.csv"
        meta.write_text("video_id,clip_id,mode\n")
        args.extend(["--cncvs-manifest", str(manifest), "--cs2-meta", str(meta)])
        if builder_name.endswith("_no_link"):
            args.append("--no-link")
    else:
        args.extend(["--size", "1"])
    monkeypatch.setattr(sys, "argv", args)
    builder.main()
    splits = json.loads((derived / "splits.json").read_text())
    assert [cid for values in splits.values() for cid in values] == [success]
    assert not (derived / failure).exists()
    if builder_name.endswith("_no_link"):
        with pytest.raises(LifecycleError):
            read_results(derived)
        assert not (derived / success).exists()
        return
    assert list(read_results(derived)) == [success]
    assert read_results(derived)[success].outcome == "success"
    qa = load_script("check_processed")
    assert qa.run([derived], 1, 3)[0].ok
    with pytest.raises(SystemExit) as exc:
        builder.main()
    assert exc.value.code == 2
    # Changes in original processing evidence invalidate the derived reference.
    (source / success / f"{success}_summary.json").write_text("{}")
    with processor.lifecycle(source).batch(processor._scan_clips(raw)):
        pass
    with pytest.raises(LifecycleError):
        read_results(derived)


def test_asr_configuration_change_requires_new_batch(setup):
    full, _, _, _, run = setup
    run()
    full.asr_align.model_name = "fixture-different-alignment-model"
    with pytest.raises(SourceChanged, match="新输出目录"):
        run()


def test_scheduling_changes_do_not_invalidate_media_evidence(setup):
    full, _, out, calls, run = setup
    run()
    full.preprocess.video_workers = 1
    full.preprocess.audio_workers = 2
    full.preprocess.max_workers = 1
    full.preprocess.progress_poll_seconds = 0.5
    full.blendshape_extract.async_close_workers = 0
    run()
    assert read_batch(out).clips["clip_001"].outcome == "success"
    assert len(calls) == 2
