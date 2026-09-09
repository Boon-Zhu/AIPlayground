"""EmotionTalk 导入器测试（真实文件系统 + mock ffprobe，无真实媒体依赖）。

覆盖 docs/plans/emotiontalk-import-plan.md §5.3：产物/硬链接/labels schema、
标记剥离、幂等/force、零删除、预检 fail-fast、组计数校验、media_check、
transcript 差异 WARNING、dry-run、报告。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf

from src.data.emotiontalk_import import (
    EmotionTalkImportError,
    EmotionTalkImporter,
)


# ---------------------------------------------------------------------------
# 迷你场景工厂
# ---------------------------------------------------------------------------

# 两个 utterance：G00001（val 组）下两说话人各一句
STEMS = [
    "G00001/G00001_01/G00001_01_01/G00001_01_01_001",
    "G00001/G00001_01/G00001_01_02/G00001_01_02_002",
]


def _annotators(emotion: str, *, continuous: bool = False) -> dict[str, object]:
    """构造 5 名标注者明细（A~E）。"""
    out: dict[str, object] = {}
    for key in ("A", "B", "C", "D", "E"):
        entry: dict[str, object] = {
            "emotion": emotion,
            "Confidence_degree": "7" if key in ("A", "C", "E") else "9",
        }
        if continuous:
            entry["Continuous_label"] = 0
        out[key] = entry
    return out


def _write_utterance(
    source_root: Path,
    stem: str,
    *,
    text_content: str = "这是测试台词。",
    audio_content: str | None = None,
    emotions: dict[str, str] | None = None,
) -> None:
    """在 source_root 写四模态 JSON + wav + mp4（内容任意，ffprobe 已 mock）。"""
    emotions = emotions or {
        "text": "happy",
        "audio": "neutral",
        "video": "happy",
        "multimodal": "neutral",
    }
    speaker = stem.split("/")[2].split("_")[-1]
    audio_content = audio_content if audio_content is not None else text_content

    def _save(path: Path, obj: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")

    for modality, rel_dir, extra in (
        ("text", "Text/json", {"content": text_content}),
        (
            "audio",
            "Audio/json",
            {
                "content": audio_content,
                "paragraphs": {
                    "startTime": 1.2,
                    "endTime": 3.4,
                    "duration": 2.2,
                },
                "sourceAttr": {
                    "emo_cap": "情绪放松",
                    "spe_cap": "音色明亮",
                    "style_cap": "语速适中",
                    "caption_1": "明亮",
                    "caption_2": "平稳",
                    "caption_3": "自然",
                    "caption_4": "清晰",
                    "caption_5": "轻松",
                },
            },
        ),
        ("video", "Video/json", {}),
        ("multimodal", "Multimodal/json", {}),
    ):
        block: dict[str, object] = {
            "data": _annotators(
                emotions[modality], continuous=(modality == "multimodal")
            ),
            "speaker_id": speaker,
            "emotion_result": emotions[modality],
        }
        if modality in ("text", "audio"):
            block["file_name"] = f"{stem}.txt"
        if modality == "audio":
            block["file_path"] = f"{stem}.wav"
        if modality in ("video", "multimodal"):
            block["file_name"] = f"{stem}.mp4"
        if modality == "multimodal":
            block["Continuous label_result"] = 0.0
        block.update(extra)
        _save(source_root / rel_dir / f"{stem}.json", block)

    (source_root / "Audio" / "wav" / f"{stem}.wav").parent.mkdir(
        parents=True, exist_ok=True
    )
    (source_root / "Audio" / "wav" / f"{stem}.wav").write_bytes(b"fake-wav")
    (source_root / "Multimodal" / "mp4" / f"{stem}.mp4").parent.mkdir(
        parents=True, exist_ok=True
    )
    (source_root / "Multimodal" / "mp4" / f"{stem}.mp4").write_bytes(b"fake-mp4")


def _make_scene(tmp_path: Path) -> Path:
    """构造两 utterance 的迷你 EmotionTalk 源树，返回 source_root。"""
    source_root = tmp_path / "Emotiontalk"
    for stem in STEMS:
        _write_utterance(source_root, stem)
    return source_root


def _make_cfg(tmp_path: Path, **overrides: object) -> DictConfig:
    """构造 emotiontalk 配置（OmegaConf DictConfig）。"""
    base: dict[str, object] = {
        "source_root": str(tmp_path / "Emotiontalk"),
        "output_dir": str(tmp_path / "raw_out"),
        "id_prefix": "etk",
        "media_check": True,
        "force": False,
        "ffprobe_workers": 4,
        "ffprobe_timeout": 5.0,
        "expected_group_counts": {"G00001": len(STEMS)},
    }
    base.update(overrides)
    return OmegaConf.create(base)


@pytest.fixture(autouse=True)
def _probe_ok_true(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认媒体通过 ffprobe（测试媒体为假内容，禁止真实调用）。"""
    monkeypatch.setattr(
        "src.data.emotiontalk_import._probe_media_ok",
        lambda path, timeout, require_audio=False: True,
    )


def _assert_clip(
    output_dir: Path,
    clip_id: str,
    source_root: Path,
    stem: str,
    transcript: str,
) -> dict[str, Any]:
    """断言单条产物完整且 labels 可解析，返回 labels。"""
    dst = output_dir / clip_id
    assert (dst / "video.mp4").is_file()
    assert (dst / "audio.wav").is_file()
    assert (dst / "transcript.txt").is_file()
    assert (dst / "labels.json").is_file()
    assert (dst / "transcript.txt").read_text(encoding="utf-8") == transcript
    assert (
        os.stat(dst / "video.mp4").st_ino
        == (source_root / "Multimodal" / "mp4" / f"{stem}.mp4").stat().st_ino
    )
    assert (
        os.stat(dst / "audio.wav").st_ino
        == (source_root / "Audio" / "wav" / f"{stem}.wav").stat().st_ino
    )
    return json.loads((dst / "labels.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 导入产物
# ---------------------------------------------------------------------------


def test_import_creates_clips_hardlinks_and_labels(tmp_path: Path) -> None:
    source_root = _make_scene(tmp_path)
    cfg = _make_cfg(tmp_path)
    report = EmotionTalkImporter(cfg).run()

    assert report["total_rows"] == 2
    assert report["created"] == 2
    assert report["skipped"] == 0
    assert report["failed"] == 0
    assert report["corrupt_skipped"] == 0
    assert report["errors"] == []
    assert report["group_counts"] == {"G00001": 2}

    labels = _assert_clip(
        tmp_path / "raw_out",
        "etk_G00001_01_01_001",
        source_root,
        STEMS[0],
        "这是测试台词。",
    )
    assert labels["clip_id"] == "etk_G00001_01_01_001"
    assert labels["speaker_id"] == "01"
    assert labels["split"] == "val"  # G00001 → val
    assert labels["source"]["dialogue"] == "G00001_01"
    assert labels["source"]["video"].startswith("Multimodal/mp4/")
    assert labels["modalities"]["text"]["emotion_result"] == "happy"
    assert labels["modalities"]["audio"]["emotion_result"] == "neutral"
    assert labels["modalities"]["multimodal"]["Continuous label_result"] == 0.0
    assert set(labels["modalities"]["text"]["annotators"]) == {"A", "B", "C", "D", "E"}
    assert labels["modalities"]["text"]["annotators"]["A"]["Confidence_degree"] == 7
    assert labels["paragraphs"] == {
        "startTime": 1.2,
        "endTime": 3.4,
        "duration": 2.2,
    }
    assert labels["sourceAttr"]["caption_5"] == "轻松"

    report_path = tmp_path / "Emotiontalk" / "import_report.json"
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8"))["created"] == 2


def test_transcript_markers_stripped(tmp_path: Path) -> None:
    source_root = _make_scene(tmp_path)
    _write_utterance(
        source_root,
        "G00001/G00001_01/G00001_01_01/G00001_01_01_001",
        text_content="行[over/]行行[/over]【laughing】那您说[interrupted]。",
    )
    cfg = _make_cfg(tmp_path)
    EmotionTalkImporter(cfg).run()
    transcript = (
        tmp_path / "raw_out" / "etk_G00001_01_01_001" / "transcript.txt"
    ).read_text(encoding="utf-8")
    assert transcript == "行行行那您说。"


def test_rerun_all_skipped(tmp_path: Path) -> None:
    _make_scene(tmp_path)
    cfg = _make_cfg(tmp_path)
    first = EmotionTalkImporter(cfg).run()
    second = EmotionTalkImporter(cfg).run()
    assert first["created"] == 2
    assert second["skipped"] == 2
    assert second["created"] == 0
    assert second["failed"] == 0


def test_force_rebuilds_after_source_change(tmp_path: Path) -> None:
    source_root = _make_scene(tmp_path)
    cfg = _make_cfg(tmp_path)
    EmotionTalkImporter(cfg).run()

    # 修改源 Text JSON emotion_result → labels 期望变化
    stem = STEMS[0]
    path = source_root / "Text" / "json" / f"{stem}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["emotion_result"] = "sad"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    report = EmotionTalkImporter(cfg).run()  # 不 --force
    assert report["failed"] == 1
    assert report["errors"][0]["reason"].startswith("目标产物不完整或内容不一致")

    cfg2 = _make_cfg(tmp_path, force=True)
    report = EmotionTalkImporter(cfg2).run()
    assert report["created"] == 2
    labels = json.loads(
        (tmp_path / "raw_out" / "etk_G00001_01_01_001" / "labels.json").read_text(
            encoding="utf-8"
        )
    )
    assert labels["modalities"]["text"]["emotion_result"] == "sad"


def test_force_preserves_unknown_files_and_other_datasets(tmp_path: Path) -> None:
    _make_scene(tmp_path)
    output_dir = tmp_path / "raw_out"
    cfg = _make_cfg(tmp_path)
    EmotionTalkImporter(cfg).run()

    clip_dir = output_dir / "etk_G00001_01_01_001"
    unknown = clip_dir / "unknown.txt"
    unknown.write_text("keep", encoding="utf-8")
    other = output_dir / "cs2_video_0001_0001"
    other.mkdir()
    (other / "video.mp4").write_bytes(b"other-dataset")

    cfg2 = _make_cfg(tmp_path, force=True)
    report = EmotionTalkImporter(cfg2).run()
    assert report["created"] == 2
    assert unknown.is_file()  # E-8：零删除
    assert (other / "video.mp4").is_file()  # raw 根其他数据集不受影响


# ---------------------------------------------------------------------------
# 预检 fail-fast
# ---------------------------------------------------------------------------


def test_preflight_missing_media_fails_fast(tmp_path: Path) -> None:
    source_root = _make_scene(tmp_path)
    wav = source_root / "Audio" / "wav" / f"{STEMS[0]}.wav"
    wav.unlink()
    with pytest.raises(EmotionTalkImportError, match="缺失媒体/标注文件"):
        EmotionTalkImporter(_make_cfg(tmp_path)).run()


def test_group_count_mismatch_fails_fast(tmp_path: Path) -> None:
    _make_scene(tmp_path)
    cfg = _make_cfg(tmp_path, expected_group_counts={"G00001": 999})
    with pytest.raises(EmotionTalkImportError, match="录制组计数与官方划分不一致"):
        EmotionTalkImporter(cfg).run()


# ---------------------------------------------------------------------------
# media_check
# ---------------------------------------------------------------------------


def test_media_check_corrupt_rows_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_scene(tmp_path)
    monkeypatch.setattr(
        "src.data.emotiontalk_import._probe_media_ok",
        lambda path, timeout, require_audio=False: False,
    )
    report = EmotionTalkImporter(_make_cfg(tmp_path)).run()
    assert report["corrupt_skipped"] == 2
    assert report["created"] == 0
    assert not (tmp_path / "raw_out" / "etk_G00001_01_01_001").exists()


def test_media_check_not_retriggered_on_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_scene(tmp_path)
    EmotionTalkImporter(_make_cfg(tmp_path)).run()
    calls: list[bool] = []

    def _counting_probe(
        path: Path, timeout: float, require_audio: bool = False
    ) -> bool:
        calls.append(require_audio)
        return True

    monkeypatch.setattr("src.data.emotiontalk_import._probe_media_ok", _counting_probe)
    report = EmotionTalkImporter(_make_cfg(tmp_path)).run()
    assert report["skipped"] == 2
    assert calls == []  # 完成行重跑不再触发 ffprobe


# ---------------------------------------------------------------------------
# WARNING / dry-run
# ---------------------------------------------------------------------------


def test_transcript_diff_recorded_as_warning(tmp_path: Path) -> None:
    source_root = _make_scene(tmp_path)
    _write_utterance(
        source_root,
        "G00001/G00001_01/G00001_01_01/G00001_01_01_001",
        text_content="这是测试台词。",
        audio_content="这是【laughing】不同内容。",
    )
    report = EmotionTalkImporter(_make_cfg(tmp_path)).run()
    assert len(report["warnings"]) == 1
    assert report["warnings"][0]["reason"] == "transcript_diff_text_audio"
    assert report["created"] == 2  # 差异不阻塞


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    _make_scene(tmp_path)
    report = EmotionTalkImporter(_make_cfg(tmp_path)).run(dry_run=True)
    assert report["created"] == 2
    assert not (tmp_path / "raw_out").exists()
    assert not (tmp_path / "Emotiontalk" / "import_report.json").exists()
