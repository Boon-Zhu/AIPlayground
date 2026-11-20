"""合成媒体闭环与真实 ffmpeg 发布恢复；模型全部替代，不联网。"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from src.data.film_expansion import runner as module
from src.data.film_expansion.cli import execute
from src.data.film_expansion.cutting import aligned_words, manual_clip, safe_clips
from src.data.film_expansion.export import Publisher
from src.data.film_expansion.records import digest, read_json, write_json
from src.data.film_expansion.review import ReviewStore


@pytest.fixture
def synthetic(tmp_path: Path) -> Path:
    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=25:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=3",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-shortest",
            str(source),
        ],
        check=True,
    )
    return source


def configuration(tmp_path: Path, source: Path) -> Any:
    script = tmp_path / "script.txt"
    script.write_text("甲：你好。\n", encoding="utf-8")
    manifest = tmp_path / "input.json"
    write_json(
        manifest,
        {
            "film_id": "test_movie",
            "source_version": "one",
            "video_path": str(source),
            "script_path": str(script),
            "selected_characters": ["甲"],
        },
    )
    with initialize_config_dir(
        config_dir=str(Path("configs").resolve()), version_base="1.3"
    ):
        return compose(
            config_name="config",
            overrides=[
                "pipeline=film_expansion",
                f"pipeline.film_expansion.manifest={manifest}",
                f"pipeline.film_expansion.work_root={tmp_path}/work",
                f"pipeline.film_expansion.export_root={tmp_path}/exports",
                "pipeline.film_expansion.preset=ultrafast",
                "pipeline.film_expansion.transcription_source=asr",
                "pipeline.film_expansion.text_llm.ocr_cleanup=false",
                "pipeline.film_expansion.text_llm.script_match=false",
            ],
        )


def approve(root: Path, kind: str) -> None:
    store = ReviewStore(root)
    index = read_json(root / "review" / f"{kind}.index.json")
    path = root / "review" / f"{kind}_{digest(index)}.json"
    payload = read_json(path)
    for row in payload.values():
        row["status"] = "approved"
    write_json(path, payload)
    store.import_file(kind, path)


def test_old_visual_config_preserves_separate_tracks_and_effective_signatures(
    tmp_path: Path, synthetic: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = configuration(tmp_path, synthetic)
    options = cfg.pipeline.film_expansion
    with open_dict(options):
        for key in (
            "crop_padding_fallbacks",
            "visual_join_tolerance",
            "max_context_padding",
        ):
            del options[key]
    runner = module.FilmRunner(cfg)
    runner.run_stage("prepare")
    monkeypatch.setattr(runner, "model_signature", lambda name: "test-model")
    runner.save("script/timeline.json", [])
    runner.save("alignment/timeline.json", [])
    runner.save("faces/identity.json", {"candidates": []})
    runner.save("candidates/clips.json", [])
    runner.save("candidates/selection_visual.json", [])
    for stage in ("track", "select", "annotate"):
        assert runner.inputs(stage)["config"]["crop_padding_fallbacks"] == []
    select_config = runner.inputs("select")["config"]
    assert select_config["max_context_padding"] == runner.cfg.clip_padding
    assert select_config["visual_join_tolerance"] is None
    rows = [
        {
            "id": key,
            "track_id": "same",
            "start": i,
            "end": i + 1,
            "character_name": "甲",
        }
        for i, key in enumerate(("a", "b"))
    ]
    assert module.selection_candidates(rows, runner.cfg) == rows


def test_text_previews_use_utterance_ids(tmp_path: Path, synthetic: Path) -> None:
    runner = module.FilmRunner(configuration(tmp_path, synthetic))
    runner.run_stage("prepare")
    runner.save(
        "transcripts/merged.json",
        [{"id": "audio_1", "start": 0.0, "end": 3.0, "text": "你好。", "doubts": []}],
    )
    runner.run_stage("match")
    index = read_json(runner.root / "review" / "text.index.json")
    for key, item in index.items():
        record = item["record"]
        assert Path(record["preview"]).name == f"{key}.mp4"
        assert Path(record["audio_preview"]).name == f"{key}.wav"
        audio, _ = sf.read(record["audio_preview"])
        assert np.sqrt(np.mean(audio**2)) > 0.01
        decoded = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                record["preview"],
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-",
            ]
        )
        assert np.sqrt(np.mean(np.frombuffer(decoded, dtype="<f4") ** 2)) > 0.01


def test_prepare_saves_scene_body_not_header_and_respects_night_boundary(
    tmp_path: Path, synthetic: Path
) -> None:
    cfg = configuration(tmp_path, synthetic)
    script = Path(read_json(Path(cfg.pipeline.film_expansion.manifest))["script_path"])
    script.write_text(
        "1. 山道 白天\n甲：你好。\n甲拿起信封。\n2. 宿舍 晚上\n乙：来吧。\n",
        encoding="utf-8",
    )
    runner = module.FilmRunner(cfg)
    runner.run_stage("prepare")
    scenes = runner.load("script/scenes.json")
    assert "甲拿起信封" in scenes["1"]
    assert "来吧" not in scenes["1"]
    assert "来吧" in scenes["2"]


@pytest.mark.parametrize("use_llm", [False, True])
def test_ocr_source_reaches_text_matching_without_asr(
    tmp_path: Path, synthetic: Path, monkeypatch: pytest.MonkeyPatch, use_llm: bool
) -> None:
    cfg = configuration(tmp_path, synthetic)
    cfg.pipeline.film_expansion.transcription_source = "ocr"
    cfg.pipeline.film_expansion.ocr.cleanup.anchor_min_han = 2
    cfg.pipeline.film_expansion.ocr.save_crops = False
    cfg.pipeline.film_expansion.text_llm.ocr_cleanup = use_llm
    cfg.pipeline.film_expansion.text_llm.script_match = use_llm
    if use_llm:
        script = Path(
            read_json(Path(cfg.pipeline.film_expansion.manifest))["script_path"]
        )
        script.write_text("1. 房间 白天\n甲：你好。\n", encoding="utf-8")
        cfg.pipeline.film_expansion.ocr.cleanup.min_support = 3
        import json

        class Backend:
            def complete(self, messages: Any, **kwargs: Any) -> Any:
                task = messages[-1]["content"]
                evidence = json.loads(task.split("依据: ", 1)[1])
                if "任务: ocr_cleanup" in task:
                    payload = {
                        "decisions": [
                            {
                                "id": r["id"],
                                "action": "keep",
                                "text": r["text"],
                                "evidence_text": r["text"],
                            }
                            for r in evidence["targets"]
                        ]
                    }
                else:
                    line = evidence["script_lines"][0]
                    payload = {
                        "matches": [
                            {
                                "id": r["id"],
                                "kind": "dialogue",
                                "script_indices": [line["index"]],
                                "raw_line_ids": [],
                                "evidence_quote": "",
                                "scene_id": line["scene_id"],
                                "speaker": line["speaker"],
                            }
                            for r in evidence["observed"]
                        ]
                    }
                return SimpleNamespace(content=json.dumps(payload))

        monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-test-key")
        monkeypatch.setattr(
            "src.data.film_expansion.annotation.DeepSeekBackend", lambda cfg: Backend()
        )
    manifest = Path(cfg.pipeline.film_expansion.manifest)
    write_json(manifest, {**read_json(manifest), "subtitle_roi": [0.0, 0.0, 1.0, 1.0]})

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("OCR 路径不得加载 ASR 或 VAD")

    def scan(source: Any, output: Path, ranges: Any, roi: Any, config: Any) -> Any:
        samples = [
            {
                "id": f"sample_{i + 1:05d}",
                "time": 0.5 + i * 0.5,
                "range_index": 0,
                "text": "你好",
                "boxes": [
                    {
                        "text": "你好",
                        "score": 0.99,
                        "box": [[20, 40], [80, 40], [80, 90], [20, 90]],
                    }
                ],
            }
            for i in range(2)
        ]
        output.mkdir(parents=True, exist_ok=True)
        (output / "samples.jsonl").write_text(
            "\n".join(__import__("json").dumps(s) for s in samples)
        )
        write_json(output / "summary.json", {"crop_width": 100})
        return samples, {"crop_width": 100}

    monkeypatch.setattr(module, "scan_subtitles", scan)
    monkeypatch.setattr(module, "ocr_model_signature", lambda: {"model": "fake-ocr"})
    monkeypatch.setattr(module, "Transcriber", forbidden)
    monkeypatch.setattr(module, "speech_ranges", forbidden)
    runner = module.FilmRunner(cfg)
    runner.run_stage("prepare")
    runner.run_stage("transcribe")
    merged = runner.load("transcripts/merged.json")
    assert len(merged) == 1 and merged[0]["text"] == "你好"
    assert merged[0]["doubts"] == (["insufficient_repeated_text"] if use_llm else [])
    assert merged[0]["time_scope"] == "subtitle_display_search_window"
    assert merged[0]["start"] == 0.0 and merged[0]["end"] == 2.5
    assert runner.state.valid("transcribe", runner.inputs("transcribe"))
    runner.run_stage("match")
    assert runner.load("script/timeline.json")[0]["text"] == "你好"
    if use_llm:
        assert (
            runner.load("script/timeline.json")[0]["semantic_match"]["kind"]
            == "dialogue"
        )
        assert runner.load("transcripts/ocr/llm_review.json")
        assert runner.load("script/timeline.json")[0]["doubts"] == []
    runner.cfg.ocr.cleanup.min_support += 1
    assert not runner.state.valid("transcribe", runner.inputs("transcribe"))


def test_nonoverlapping_supplement_is_not_lost() -> None:
    from src.data.film_expansion.transcription import merge_transcripts

    rows = [
        {"id": "main", "start": 0, "end": 1, "text": "你好", "category": "vad"},
        {"id": "scan", "start": 2, "end": 3, "text": "再见", "category": "supplement"},
    ]
    assert [row["id"] for row in merge_transcripts(rows)] == ["main", "scan"]


def test_unlocalized_sentences_are_not_duplicated_as_ready_utterances(
    tmp_path: Path, synthetic: Path
) -> None:
    runner = module.FilmRunner(configuration(tmp_path, synthetic))
    runner.run_stage("prepare")
    runner.save(
        "transcripts/merged.json",
        [
            {
                "id": "audio_1",
                "start": 0.0,
                "end": 3.0,
                "text": "你好。再见。",
                "doubts": [],
            }
        ],
    )
    runner.run_stage("match")
    rows = runner.load("script/timeline.json")
    assert len(rows) == 1, (
        "one unlocalized recording must not become several full-span clips"
    )
    assert rows[0]["status"] == "pending"
    assert "utterance_localization_required" in rows[0]["doubts"]


def test_complete_pipeline_wait_resume_and_revision(
    tmp_path: Path, synthetic: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = configuration(tmp_path, synthetic)

    class FakeTranscriber:
        def __init__(self, cfg: Any) -> None:
            pass

        def transcribe(self, path: Path) -> str:
            return "你好。"

        def close(self) -> None:
            pass

    class FakeAligner:
        def __init__(self, cfg: Any) -> None:
            pass

        def _ensure_model_loaded(self) -> None:
            pass

        def align(self, path: Path, text: str) -> list[dict[str, Any]]:
            return [
                {"text": "你", "start": 0.5, "end": 1.0},
                {"text": "好", "start": 1.0, "end": 2.1},
            ]

    class Detector:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    class Backend:
        def complete(self, messages: Any, **kwargs: Any) -> Any:
            task = messages[-1]["content"]
            content = (
                '{"traits":["谨慎"]}'
                if "任务: traits" in task
                else '{"scene_summary":"甲打招呼。"}'
                if "任务: scene" in task
                else '{"current_emotion":"平静"}'
            )
            return SimpleNamespace(content=content)

    monkeypatch.setattr(module, "Transcriber", FakeTranscriber)
    monkeypatch.setattr(module, "ASRAligner", FakeAligner)
    monkeypatch.setattr(module, "speech_ranges", lambda *args: ([[0.0, 3.0]], [], ""))
    monkeypatch.setattr(module, "create_landmarker", lambda cfg: Detector())
    monkeypatch.setattr(module, "create_embedding_session", lambda cfg: object())
    monkeypatch.setattr(
        module,
        "detect_faces",
        lambda *args: [{"bbox": [0.2, 0.2, 0.8, 0.8], "variant": "full"}],
    )
    monkeypatch.setattr(
        module,
        "embed_candidate",
        lambda *args: (np.ones(16, np.float32), np.zeros((112, 112, 3), np.uint8)),
    )
    monkeypatch.setattr(
        "src.data.film_expansion.annotation.DeepSeekBackend", lambda cfg: Backend()
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-test-key")
    cfg.pipeline.film_expansion.allow_unreviewed_drafts = True
    reference = tmp_path / "reference.npz"
    np.savez(reference, embedding=np.ones(16, np.float32))
    manifest_path = Path(cfg.pipeline.film_expansion.manifest)
    write_json(
        manifest_path,
        {
            **read_json(manifest_path),
            "face_references": [
                {
                    "character_name": "甲",
                    "confirmed": True,
                    "embedding_path": str(reference),
                }
            ],
        },
    )
    assert execute(cfg) == 2
    root = tmp_path / "work" / "test_movie"
    assert not (tmp_path / "exports" / "test_movie" / "manifest.json").exists()
    drafts = read_json(root / "annotations" / "final.json")
    assert len(drafts) == 1 and drafts[0]["naming_status"] == "pending"
    cut = read_json(root / "review/cut.index.json")[drafts[0]["id"]]["record"]
    assert (Path(cut["preview"]) / f"{drafts[0]['id']}_original.mp4").is_file()
    preview = Path(drafts[0]["preview"])
    assert (preview / f"{drafts[0]['id']}.mp4").is_file()
    assert (preview / "context.json").is_file()
    approve(root, "clip")
    assert execute(cfg) == 2
    assert not (tmp_path / "exports" / "test_movie" / "manifest.json").exists()
    approve(root, "naming_batch")
    assert execute(cfg) == 2
    clips = read_json(root / "annotations" / "final.json")
    assert len(clips) == 1 and clips[0]["status"] == "pending"
    approve(root, "clip")
    assert execute(cfg) == 0
    published = tmp_path / "exports" / "test_movie"
    manifest = read_json(published / "manifest.json")
    assert manifest["clips"][0]["revision"] == 1
    assert len(list((published / "raw").iterdir())) == 1
    before = manifest["clips"]
    assert execute(cfg) == 0
    assert read_json(published / "manifest.json")["clips"] == before
    rows = read_json(root / "annotations" / "final.json")
    rows[0]["context"]["character_overview"]["current_emotion"] = "开心"
    pub = Publisher(published)
    second = pub.publish(
        synthetic,
        rows,
        {r["id"]: r["context"] for r in rows},
        read_json(root / "source.json"),
        cfg.pipeline.film_expansion,
    )
    assert second["clips"][0]["revision"] == 2
    assert second["clips"][0]["replaces"].endswith("_r1")
    assert len(list((published / "raw").iterdir())) == 1
    assert list((published / "history").rglob("*_r1"))


def test_stale_review_file_is_rejected(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path)
    old = store.export(
        "cluster",
        {"cluster_003": {"prefill": {"character_name": "甲"}, "evidence": 1}},
        {"character_name": ""},
    )
    store.export(
        "cluster",
        {"cluster_003": {"prefill": {"character_name": "甲"}, "evidence": 2}},
        {"character_name": ""},
    )
    with pytest.raises(ValueError, match="版本过期"):
        store.import_file("cluster", old)


def test_text_review_persists_without_mutating_automatic_evidence(
    tmp_path: Path, synthetic: Path
) -> None:
    cfg = configuration(tmp_path, synthetic)
    runner = module.FilmRunner(cfg)
    runner.run_stage("prepare")
    runner.save(
        "transcripts/merged.json",
        [
            {
                "id": "audio_1",
                "start": 0.0,
                "end": 3.0,
                "text": "你号。",
                "doubts": ["script_unmatched"],
            }
        ],
    )
    runner.run_stage("match")
    index = read_json(runner.root / "review" / "text.index.json")
    path = runner.root / "review" / f"text_{digest(index)}.json"
    template = read_json(path)
    row = next(iter(template.values()))
    row.update(
        status="approved", current_line="你好。", character_name="甲", scene_id="0"
    )
    write_json(path, template)
    runner.reviews.import_file("text", path)
    runner.run_stage("match")
    corrected = runner.load("script/timeline.json")[0]
    assert corrected["human_verified"] and corrected["text"] == "你好。"
    assert (
        next(iter(read_json(runner.root / "review" / "text.index.json").values()))[
            "record"
        ]["source"]["text"]
        == "你号。"
    )


def test_word_occlusion_drops_entire_name_and_requires_pause(tmp_path: Path) -> None:
    audio = tmp_path / "quiet.wav"
    sf.write(audio, np.zeros(64000, np.float32), 16000)
    text = "伊谷春，你过来一下。"
    alignment = [
        {"text": c, "start": a, "end": b}
        for c, a, b in [
            ("伊", 0.1, 0.3),
            ("谷", 0.3, 0.5),
            ("春", 0.5, 0.7),
            ("你", 1.0, 1.2),
            ("过", 1.3, 1.6),
            ("来", 1.6, 1.9),
            ("一", 2.0, 2.3),
            ("下", 2.3, 2.6),
        ]
    ]
    words = aligned_words(text, alignment, ["伊谷春"])
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "min_pause": 0.06,
            "pause_rms": 0.02,
            "clip_padding": 0.2,
            "min_duration": 1,
            "max_duration": 30,
        }
    )
    specs, reasons = safe_clips(
        text, words, visible_start=0.4, visible_end=3.0, audio=audio, cfg=cfg
    )
    assert not reasons and specs[0]["text"] == "你过来一下。"
    with pytest.raises(ValueError, match="发音词内"):
        manual_clip(
            text, words, start=0.4, end=3.0, visible_start=0.0, visible_end=3.0, cfg=cfg
        )
    sf.write(audio, np.ones(64000, np.float32) * 0.2, 16000)
    assert safe_clips(
        text, words, visible_start=0.4, visible_end=3.0, audio=audio, cfg=cfg
    )[1] == ["unsafe_start"]


def test_publish_interruption_recovers_and_corruption_is_reencoded(
    tmp_path: Path, synthetic: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.data.film_expansion import export as export_module
    from src.data.film_expansion.records import file_digest
    from src.data.preprocess import ClipPreprocessor

    cfg = configuration(tmp_path, synthetic).pipeline.film_expansion
    spec = {
        "id": "clip_000001",
        "start": 0.2,
        "end": 2.7,
        "crop_box": [0.1, 0.1, 0.9, 0.9],
        "text": "你好。",
        "speaker": "甲",
        "scene_id": 0,
        "utterance_ids": ["utterance_1"],
        "status": "approved",
    }
    context = {
        "current_line": "你好。",
        "dialogue_context": "",
        "character_overview": {
            "name": "甲",
            "traits": ["谨慎"],
            "current_emotion": "平静",
        },
    }
    source = {
        "film_id": "test_movie",
        "source_version": "one",
        "video_sha256": file_digest(synthetic),
    }
    publisher = Publisher(tmp_path / "delivery")
    first = publisher.publish(synthetic, [spec], {spec["id"]: context}, source, cfg)
    original_replace = export_module.os.replace
    context["character_overview"]["current_emotion"] = "开心"

    def fail_raw_move(source_path: Any, target_path: Any) -> None:
        if Path(target_path) == publisher.root / "raw":
            raise OSError("simulated interruption")
        original_replace(source_path, target_path)

    monkeypatch.setattr(export_module.os, "replace", fail_raw_move)
    with pytest.raises(OSError, match="interruption"):
        publisher.publish(synthetic, [spec], {spec["id"]: context}, source, cfg)
    assert publisher.journal.exists()
    processor = object.__new__(ClipPreprocessor)
    with pytest.raises(RuntimeError, match="事务尚未完成"):
        processor._scan_clips(publisher.root / "raw")
    monkeypatch.setattr(export_module.os, "replace", original_replace)
    publisher.recover()
    second = read_json(publisher.root / "manifest.json")
    assert not publisher.journal.exists()
    assert second["clips"][0]["revision"] == first["clips"][0]["revision"] + 1
    delivered = publisher.root / second["clips"][0]["path"]
    (delivered / "context.json").write_text("{}")
    repaired = publisher.publish(synthetic, [spec], {spec["id"]: context}, source, cfg)
    assert repaired["clips"][0]["revision"] == 2
    assert (
        read_json(publisher.root / repaired["clips"][0]["path"] / "context.json")
        == context
    )


def test_long_speech_splits_only_at_confirmed_gaps(tmp_path: Path) -> None:
    from omegaconf import OmegaConf

    audio = tmp_path / "quiet.wav"
    sf.write(audio, np.zeros(640000, np.float32), 16000)
    words = [
        {"text": c, "left": i, "right": i + 1, "start": start, "end": end}
        for i, (c, start, end) in enumerate(
            [("甲", 0.5, 15.0), ("乙", 16.0, 28.0), ("丙", 29.0, 39.0)]
        )
    ]
    cfg = OmegaConf.create(
        {
            "min_pause": 0.06,
            "pause_rms": 0.02,
            "clip_padding": 0.2,
            "min_duration": 1.0,
            "max_duration": 30.0,
        }
    )
    clips, doubts = safe_clips(
        "甲乙丙", words, visible_start=0.0, visible_end=40.0, audio=audio, cfg=cfg
    )
    assert not doubts and [r["text"] for r in clips] == ["甲乙", "丙"]
    assert all(r["end"] - r["start"] <= 30 for r in clips)
    sf.write(audio, np.ones(640000, np.float32) * 0.2, 16000)
    assert safe_clips(
        "甲乙丙", words, visible_start=0.0, visible_end=40.0, audio=audio, cfg=cfg
    )[1] == ["no_safe_long_split"]


def test_overlapping_subtitle_windows_are_aligned_jointly(
    tmp_path: Path, synthetic: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = configuration(tmp_path, synthetic)
    runner = module.FilmRunner(cfg)
    runner.run_stage("prepare")
    runner.save(
        "script/timeline.json",
        [
            {
                "id": "u1",
                "text": "你好",
                "start": 0.0,
                "end": 2.5,
                "status": "ready",
                "speaker": "甲",
                "scene_id": 1,
            },
            {
                "id": "u2",
                "text": "再见",
                "start": 1.0,
                "end": 3.0,
                "status": "ready",
                "speaker": "甲",
                "scene_id": 1,
            },
        ],
    )
    calls = []

    class Aligner:
        def __init__(self, cfg: Any) -> None:
            pass

        def _ensure_model_loaded(self) -> None:
            pass

        def align(self, path: Path, text: str) -> list[dict[str, Any]]:
            calls.append(text)
            return [
                {"text": c, "start": i * 0.3 + 0.1, "end": i * 0.3 + 0.3}
                for i, c in enumerate(text)
                if c.isalnum()
            ]

    monkeypatch.setattr(module, "ASRAligner", Aligner)
    monkeypatch.setattr(runner, "inputs", lambda stage: {"model": "fake"})
    runner.align()
    assert len(calls) == 1
    rows = runner.load("alignment/timeline.json")
    assert rows[0]["alignment"][-1]["end"] <= rows[1]["alignment"][0]["start"]
