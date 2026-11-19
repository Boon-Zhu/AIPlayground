"""无需真实权重的影片恢复、复核、音频及几何行为验证。"""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from src.data.film_expansion.audio import complement, windows
from src.data.film_expansion.identity import cluster_embeddings, vote_names
from src.data.film_expansion.records import IdRegistry, read_json, write_json
from src.data.film_expansion.review import ReviewStore
from src.data.film_expansion.script_matching import match_lines
from src.data.film_expansion.state import StageState
from src.data.film_expansion.tracking import Tracker, associate, split_crops
from src.data.film_expansion.transcription import merge_transcripts
from src.data.face_cluster import average_linkage_clusters
from src.data.script_parse import ScriptLine


def test_ids_and_cache_require_complete_artifacts(tmp_path: Path) -> None:
    registry = IdRegistry(tmp_path / "ids.json")
    a = registry.get("clip", ["source", 1])
    registry.get("clip", ["source", 0])
    assert IdRegistry(tmp_path / "ids.json").get("clip", ["source", 1]) == a
    state = StageState(tmp_path)
    file = tmp_path / "result.json"
    write_json(file, {"done": True})
    state.record("stage", {"input": 1}, [file], status="complete")
    assert state.valid("stage", {"input": 1})
    assert not state.valid("stage", {"input": 2})
    write_json(file, {"changed": True})
    assert not state.valid("stage", {"input": 1})
    state.record("stage", {"input": 1}, [file], status="failed")
    assert not state.valid("stage", {"input": 1})


def test_review_pending_and_version_change(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path)
    record = {"evidence": "a", "prefill": {"character_name": "甲"}}
    template = store.export("cluster", {"cluster_003": record}, {"character_name": ""})
    assert read_json(template)["cluster_003"]["character_name"] == "甲"
    write_json(template, {"cluster_003": {"status": "pending", "character_name": ""}})
    store.import_file("cluster", template)
    assert store.decision("cluster", "cluster_003", record)["status"] == "pending"
    assert not store.decision("cluster", "cluster_003", {**record, "evidence": "b"})
    write_json(template, {"cluster_003": {"status": "approved", "character_name": ""}})
    with pytest.raises(ValueError, match="不能为空"):
        store.import_file("cluster", template)


def test_asr_overlap_dedup_and_conflict() -> None:
    rows = [
        {"id": "a", "start": 0, "end": 30, "text": "你过来一下"},
        {"id": "b", "start": 29, "end": 50, "text": "一下。好"},
    ]
    merged = merge_transcripts(rows)
    assert merged[0]["text"] == "你过来一下。好"
    rows[1]["text"] = "别走"
    assert all("overlap_conflict" in r["doubts"] for r in merge_transcripts(rows))


def test_overlapping_supplement_is_evidence_not_another_utterance() -> None:
    rows = [
        {"id": "main", "start": 1, "end": 3, "text": "完整问句？", "category": "vad"},
        {
            "id": "scan",
            "start": 2,
            "end": 8,
            "text": "半句话。另一句。",
            "category": "supplement",
        },
    ]
    merged = merge_transcripts(rows)
    assert len(merged) == 1
    assert merged[0]["alternate_transcripts"][0]["id"] == "scan"
    assert "supplement_overlap_requires_localization" in merged[0]["doubts"]


def test_windows_cover_vad_negative_and_respect_limit() -> None:
    assert complement([[1, 4], [3, 5]], 10) == [[0, 1], [5, 10]]
    segments = windows([[0, 70]], limit=30, overlap=1)
    assert segments == [[0, 30], [29, 59], [58, 70]]
    with pytest.raises(ValueError):
        windows([[0, 10]], limit=1, overlap=1)


def test_geometry_ambiguity_does_not_continue() -> None:
    cfg = OmegaConf.create({"association_iou": 0.25, "ambiguity_margin": 0.1})
    previous = {"a": [0.0, 0.0, 1.0, 1.0], "b": [0.0, 0.0, 1.0, 1.0]}
    assert not associate(previous, [[0, 0, 1, 1]], cfg)
    assert associate({"a": [0, 0, 1, 1]}, [[0, 0, 1, 1]], cfg) == {0: "a"}


def test_crop_collision_bounded() -> None:
    cfg = OmegaConf.create(
        {"crop_padding": 0.25, "max_split_depth": 2, "min_track_frames": 1}
    )
    frames = [
        {
            "time": i,
            "end": i + 1,
            "bbox": [0.1, 0.1, 0.5, 0.5],
            "detection_index": 0,
            "frame": {
                "faces": [
                    {"bbox": [0.1, 0.1, 0.5, 0.5]},
                    {"bbox": [0.4, 0.1, 0.6, 0.5]},
                ]
            },
        }
        for i in range(8)
    ]
    result = split_crops(frames, cfg)
    assert len(result) <= 4
    assert all(r["status"] == "crop_collision" for r in result)


def test_average_linkage_matches_existing_and_budget() -> None:
    vectors = np.random.default_rng(7).normal(size=(20, 16)).astype(np.float32)
    expected = average_linkage_clusters(vectors, cos_threshold=0.3)
    actual = cluster_embeddings(vectors, threshold=0.3, max_matrix_bytes=100000)
    assert all(
        (expected[i] == expected[j]) == (actual[i] == actual[j])
        for i in range(20)
        for j in range(20)
    )
    with pytest.raises(MemoryError):
        cluster_embeddings(vectors, threshold=0.3, max_matrix_bytes=1)


def test_votes_do_not_duplicate_split_utterance() -> None:
    cfg = OmegaConf.create({"naming_threshold": 0.45, "naming_consistency": 0.6})
    common = {
        "utterance_id": "same",
        "cluster": 0,
        "speaker": "甲",
        "score": 0.9,
        "doubts": [],
        "original_single_face": True,
        "speaking_verified": True,
        "basis": "verified_audio_visual",
    }
    _, diagnostics = vote_names([common, common], cfg, ["甲"])
    assert diagnostics["0"]["votes"] == {"甲": 1}
    assert not vote_names([{**common, "doubts": ["conflict"]}], cfg, ["甲"])[0]


def test_repeated_short_script_lines_are_pending() -> None:
    lines = [
        ScriptLine(index=i, scene_id=i, scene_header="", speaker="甲", text="好")
        for i in range(2)
    ]
    cfg = OmegaConf.create(
        {
            "anchor_min_chars": 8,
            "anchor_threshold": 0.8,
            "match_margin": 0.1,
            "match_threshold": 0.45,
            "match_window": 100,
            "short_min_chars": 3,
            "short_context_window": 3,
        }
    )
    assert "script_ambiguous" in match_lines([{"text": "好"}], lines, cfg)[0]["doubts"]


def test_missing_face_and_shot_cut_end_track() -> None:
    cfg = OmegaConf.create(
        {
            "scene_size": [4, 4],
            "scene_difference": 0.18,
            "association_iou": 0.25,
            "ambiguity_margin": 0.1,
            "overlap_iou": 0.1,
        }
    )
    tracker = Tracker(cfg)
    image = np.zeros((20, 20, 3), np.uint8)
    faces = [{"bbox": [0.1, 0.1, 0.5, 0.5]}]
    first = tracker.step(image, faces, time=0.0, end=0.04)
    tracker.step(image, [], time=0.04, end=0.08)
    after = tracker.step(image, faces, time=0.08, end=0.12)
    assert first["tracks"].keys() != after["tracks"].keys()
    cut = tracker.step(np.full_like(image, 255), faces, time=0.12, end=0.16)
    assert cut["cut"] and cut["tracks"].keys() != after["tracks"].keys()
    assert tracker.tracks[next(iter(after["tracks"]))]["termination"] == "shot_cut"


def test_visible_listener_cannot_name_cluster_from_script_cooccurrence() -> None:
    cfg = OmegaConf.create({"naming_threshold": 0.5, "naming_consistency": 0.65})
    evidence = [
        {
            "utterance_id": "u1",
            "cluster": 0,
            "speaker": "伊谷春",
            "score": 1.0,
            "doubts": [],
            "original_single_face": True,
            "speaking_verified": True,
            "basis": "script_alignment_single_detected_face_requires_sampling",
        }
    ]
    assert vote_names(evidence, cfg, ["伊谷春"])[0] == {}


def test_independent_reference_can_name_multiple_clusters_and_abstain() -> None:
    from src.data.film_expansion.identity import match_references

    vectors = np.asarray([[1.0, 0.0, 0.0], [0.99, 0.01, 0.0], [0.0, 0.0, 1.0]])
    references = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    cfg = OmegaConf.create({"reference_threshold": 0.3, "reference_margin": 0.05})
    names, diagnostics = match_references(
        vectors, [0, 1, 2], references, ["辛小丰", "伊谷春"], cfg
    )
    assert names == {0: "辛小丰", 1: "辛小丰"}
    assert diagnostics["2"]["members"][0]["reference_name"] == ""
    assert not match_references(vectors, [0, 1, 2], np.empty((0, 3)), [], cfg)[0]


def test_alignment_review_uses_exact_pcm_and_keeps_pending_rows(tmp_path: Path) -> None:
    import wave

    from omegaconf import OmegaConf

    audio = tmp_path / "audio/source.wav"
    audio.parent.mkdir()
    samples = np.arange(1600, dtype="<i2")
    with wave.open(str(audio), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(samples.tobytes())
    rows = [
        {
            "id": "u1",
            "status": "ready",
            "text": "来",
            "alignment": [{"start": 0.025, "end": 0.050}],
        },
        {"id": "u2", "status": "pending", "text": "好"},
        {
            "id": "u3",
            "status": "ready",
            "text": "走",
            "alignment": [{"start": 0.1, "end": 0.1}],
        },
    ]
    cfg = OmegaConf.create({"sample_rate": 16000})
    page, excerpt = ReviewStore(tmp_path).alignment_page(
        rows, Path("unused"), "source-hash", cfg
    )
    with wave.open(str(excerpt), "rb") as stream:
        assert stream.getframerate() == 16000
        assert stream.readframes(1600) == samples[400:800].tobytes()
    contents = page.read_text(encoding="utf-8")
    assert "## u2" in contents and "## u3" in contents
    assert "时长为零" in contents
    assert str(excerpt.relative_to(page.parent)) in contents


def test_original_previews_share_completed_encoding_and_survive_retry(
    tmp_path: Path, monkeypatch
) -> None:
    from src.data.film_expansion import export

    cache = tmp_path / "originals"
    cut = tmp_path / "cut.mp4"
    final = tmp_path / "final.mp4"
    cfg = OmegaConf.create(
        {"cpu_workers": 1, "crf": 18, "preset": "fast", "audio_bitrate": "128k"}
    )
    spec = {"start": 0.1, "end": 2.0}
    calls = []

    def encode(source, target, spec, cfg, *, crop):
        assert not crop
        calls.append(cfg.crf)
        target.write_bytes(f"encoded-{cfg.crf}".encode())
        if len(calls) == 1:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(export, "encode", encode)

    def preview(path):
        export.review_preview(Path("source"), path, spec, cfg, cache, "sha")

    with pytest.raises(RuntimeError, match="interrupted"):
        preview(cut)
    assert not cut.exists() and not list(cache.glob("*.mp4"))
    preview(cut)
    preview(final)
    assert cut.samefile(final)
    assert calls == [18, 18]
    cfg.crf = 21
    preview(cut)
    assert cut.read_bytes() == b"encoded-21" and final.read_bytes() == b"encoded-18"


def test_review_restores_only_the_exact_unimported_template(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path)
    fields = {"notes": ""}
    a = {"clip_1": {"evidence": "a"}}
    b = {"clip_1": {"evidence": "b"}}
    first = store.export("clip", a, fields)
    opinion = {"clip_1": {"status": "approved", "notes": "现场核实"}}
    write_json(first, opinion)
    second = store.export("clip", b, fields)
    assert first != second
    assert read_json(second)["clip_1"] == {"status": "", "notes": ""}
    assert store.export("clip", a, fields) == first
    assert read_json(first) == opinion
    assert not store.decision("clip", "clip_1", a)


def test_crop_review_restores_corruption_and_uses_current_crop(
    tmp_path: Path, monkeypatch
) -> None:
    from src.data.film_expansion import export

    calls = []

    def encode(source, target, spec, cfg, *, crop):
        assert crop
        calls.append(spec["crop_box"])
        target.write_bytes(bytes([len(calls)]))
        if len(calls) == 1:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(export, "encode", encode)
    cfg = OmegaConf.create(
        {"cpu_workers": 1, "crf": 18, "preset": "fast", "audio_bitrate": "128k"}
    )
    spec = {"start": 0.0, "end": 1.0, "crop_box": [0, 0, 1, 1]}
    target = tmp_path / "cut.mp4"
    target.write_bytes(b"legacy-truncated")

    def render():
        export.review_preview(
            Path("source"),
            target,
            spec,
            cfg,
            tmp_path / "cache",
            "source-sha",
            crop=True,
        )

    with pytest.raises(RuntimeError, match="interrupted"):
        render()
    assert target.read_bytes() == b"legacy-truncated"
    render()
    assert target.read_bytes() == bytes([2])
    target.write_bytes(b"corrupt")
    render()
    assert target.read_bytes() == bytes([3])
    spec["crop_box"] = [0.1, 0.2, 0.5, 0.9]
    render()
    assert target.read_bytes() == bytes([4])
    render()
    assert len(calls) == 4
