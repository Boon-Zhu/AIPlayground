"""CH-SIMS v2 导入器测试（真实文件系统 + mock ffprobe，无真实视频依赖）。

覆盖 docs/plans/ch-sims-import-plan.md §五：产物/硬链接、垃圾与无 meta 计数、
幂等/force、ffprobe corrupt、预检 fail-fast、legacy 清理安全语义、
dry-run 零变更、报告与退出码。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TypedDict

import pytest
from omegaconf import DictConfig, OmegaConf

from src.data.ch_sims_import import ChSimsImportError, ChSimsImporter


# ---------------------------------------------------------------------------
# 夹具与工厂
# ---------------------------------------------------------------------------


class Scene(TypedDict):
    """迷你场景句柄。"""

    raw_root: Path
    meta_path: Path
    rows: list[tuple[str, str, str]]


@pytest.fixture(autouse=True)
def _probe_ok_true(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认所有源 mp4 通过 ffprobe（测试文件为假内容，禁止真实调用）。"""
    monkeypatch.setattr("src.data.ch_sims_import._probe_ok", lambda path, timeout: True)


def _write_source(root: Path, video_id: str, clip_id: str, payload: bytes) -> Path:
    """在 Raw 树中写一个源 mp4（内容任意，ffprobe 已 mock）。"""
    video_dir = root / video_id
    video_dir.mkdir(parents=True, exist_ok=True)
    path = video_dir / f"{clip_id}.mp4"
    path.write_bytes(payload)
    return path


def _make_scene(tmp_path: Path) -> Scene:
    """构造 Raw + meta.csv 迷你场景：2 个 video、共 3 个片段。"""
    raw_root = tmp_path / "Raw"
    rows = [
        ("video_0001", "0001", "我不想嫁给李茶"),
        ("video_0001", "0002", "你这是嫁入豪门啊！"),
        ("aqgy3_0006", "00002", "我低血糖吃块糖"),
    ]
    for i, (video_id, clip_id, _text) in enumerate(rows):
        _write_source(raw_root, video_id, clip_id, f"fake-mp4-{i}".encode())
    meta_path = tmp_path / "meta.csv"
    meta_path.write_text(
        "video_id,clip_id,text,label,annotation,mode\n"
        + "\n".join(f"{v},{c},{t},0.0,Neutral,train" for v, c, t in rows),
        encoding="utf-8",
    )
    return Scene(raw_root=raw_root, meta_path=meta_path, rows=rows)


def _make_cfg(tmp_path: Path, **overrides: object) -> DictConfig:
    """构造 ch_sims 配置（OmegaConf DictConfig）。"""
    base = {
        "meta_csv": str(tmp_path / "meta.csv"),
        "raw_root": str(tmp_path / "Raw"),
        "output_dir": str(tmp_path / "raw_out"),
        "processed_dir": str(tmp_path / "processed_out"),
        "id_prefix": "cs2",
        "cleanup_legacy": True,
        "force": False,
        "ffprobe_workers": 4,
        "ffprobe_timeout": 5.0,
    }
    base.update(overrides)
    return OmegaConf.create(base)


def _assert_clip(output_dir: Path, clip_id: str, source: Path, text: str) -> None:
    """断言单条产物完整：video.mp4 与源同 inode、transcript 内容一致。"""
    dst_dir = output_dir / clip_id
    assert (dst_dir / "video.mp4").is_file()
    assert (dst_dir / "transcript.txt").is_file()
    assert (dst_dir / "transcript.txt").read_text(encoding="utf-8") == text
    assert os.stat(dst_dir / "video.mp4").st_ino == source.stat().st_ino


# ---------------------------------------------------------------------------
# 导入产物
# ---------------------------------------------------------------------------


def test_import_creates_clips_and_hardlinks(tmp_path: Path) -> None:
    scene = _make_scene(tmp_path)
    cfg = _make_cfg(tmp_path)
    report = ChSimsImporter(cfg).run()

    assert report["total_rows"] == 3
    assert report["created"] == 3
    assert report["skipped"] == 0
    assert report["failed"] == 0
    assert report["corrupt_skipped"] == 0
    assert report["junk_ignored"] == 0
    assert report["unannotated_ignored"] == 0
    assert report["errors"] == []

    expected = {
        "cs2_video_0001_0001": ("video_0001", "0001", "我不想嫁给李茶"),
        "cs2_video_0001_0002": ("video_0001", "0002", "你这是嫁入豪门啊！"),
        "cs2_aqgy3_0006_00002": ("aqgy3_0006", "00002", "我低血糖吃块糖"),
    }
    for clip_id, (video_id, source_clip, text) in expected.items():
        source = scene["raw_root"] / video_id / f"{source_clip}.mp4"
        _assert_clip(tmp_path / "raw_out", clip_id, source, text)

    report_path = tmp_path / "import_report.json"
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8"))["created"] == 3


def test_ignores_junk_and_unannotated_mp4(tmp_path: Path) -> None:
    scene = _make_scene(tmp_path)
    raw_root = scene["raw_root"]
    junk = raw_root / "video_0001" / "._0001.mp4"
    junk.write_bytes(b"junk")
    extra = raw_root / "video_0001" / "9999.mp4"
    extra.write_bytes(b"extra")

    report = ChSimsImporter(_make_cfg(tmp_path)).run()
    assert report["created"] == 3
    assert report["junk_ignored"] == 1
    assert report["unannotated_ignored"] == 1
    assert not (tmp_path / "raw_out" / "cs2_video_0001_9999").exists()


# ---------------------------------------------------------------------------
# 幂等 / force
# ---------------------------------------------------------------------------


def test_rerun_skips_all_and_skips_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_scene(tmp_path)
    cfg = _make_cfg(tmp_path)
    assert ChSimsImporter(cfg).run()["created"] == 3

    def _fail_if_called(path: Path, timeout: float) -> bool:
        raise AssertionError("已完成行重跑不应触发 ffprobe")

    monkeypatch.setattr("src.data.ch_sims_import._probe_ok", _fail_if_called)
    report = ChSimsImporter(_make_cfg(tmp_path)).run()
    assert report["created"] == 0
    assert report["skipped"] == 3
    assert report["failed"] == 0


def test_mismatch_requires_force(tmp_path: Path) -> None:
    scene = _make_scene(tmp_path)
    cfg = _make_cfg(tmp_path)
    assert ChSimsImporter(cfg).run()["created"] == 3

    target = tmp_path / "raw_out" / "cs2_video_0001_0001" / "transcript.txt"
    target.write_text("篡改后的台词", encoding="utf-8")

    report = ChSimsImporter(_make_cfg(tmp_path)).run()
    assert report["created"] == 0
    assert report["skipped"] == 2
    assert report["failed"] == 1
    assert "不一致" in report["errors"][0]["reason"]

    report = ChSimsImporter(_make_cfg(tmp_path, force=True)).run()
    assert report["created"] == 3
    source = scene["raw_root"] / "video_0001" / "0001.mp4"
    _assert_clip(tmp_path / "raw_out", "cs2_video_0001_0001", source, "我不想嫁给李茶")


# ---------------------------------------------------------------------------
# ffprobe corrupt（C-7）
# ---------------------------------------------------------------------------


def test_corrupt_source_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_scene(tmp_path)

    def _probe_selective(path: Path, timeout: float) -> bool:
        return not str(path).endswith("00002.mp4")

    monkeypatch.setattr("src.data.ch_sims_import._probe_ok", _probe_selective)
    report = ChSimsImporter(_make_cfg(tmp_path)).run()

    assert report["created"] == 2
    assert report["corrupt_skipped"] == 1
    assert report["failed"] == 0
    assert len(report["errors"]) == 1
    assert report["errors"][0]["clip_id"] == "cs2_aqgy3_0006_00002"
    assert report["errors"][0]["reason"].startswith("corrupt:")
    assert not (tmp_path / "raw_out" / "cs2_aqgy3_0006_00002").exists()


# ---------------------------------------------------------------------------
# 预检 fail-fast
# ---------------------------------------------------------------------------


def test_missing_source_fails_preflight_without_mutation(tmp_path: Path) -> None:
    scene = _make_scene(tmp_path)
    (scene["raw_root"] / "video_0001" / "0001.mp4").unlink()
    processed = tmp_path / "processed_out"
    (processed / "0001").mkdir(parents=True)
    (processed / "0001" / "x.npy").write_bytes(b"x")

    with pytest.raises(ChSimsImportError, match="缺失/空源"):
        ChSimsImporter(_make_cfg(tmp_path)).run()

    assert not (tmp_path / "raw_out").exists()
    assert (processed / "0001" / "x.npy").is_file()
    assert not (tmp_path / "import_report.json").exists()


def test_empty_text_and_duplicate_rows_fail_preflight(tmp_path: Path) -> None:
    scene = _make_scene(tmp_path)
    meta = scene["meta_path"]
    meta.write_text(
        "video_id,clip_id,text\n"
        "video_0001,0001,我不想嫁给李茶\n"
        "video_0001,0001,我不想嫁给李茶\n",
        encoding="utf-8",
    )
    with pytest.raises(ChSimsImportError, match="重复"):
        ChSimsImporter(_make_cfg(tmp_path)).run()

    meta.write_text("video_id,clip_id,text\nvideo_0001,0001,\n", encoding="utf-8")
    with pytest.raises(ChSimsImportError, match="空 text"):
        ChSimsImporter(_make_cfg(tmp_path)).run()


def test_invalid_id_prefix_raises(tmp_path: Path) -> None:
    with pytest.raises(ChSimsImportError, match="id_prefix"):
        ChSimsImporter(_make_cfg(tmp_path, id_prefix="cs 2!"))


# ---------------------------------------------------------------------------
# legacy 清理（C-4/C-6）
# ---------------------------------------------------------------------------


def test_cleanup_skips_root_with_unknown_entries(tmp_path: Path) -> None:
    _make_scene(tmp_path)
    raw_out = tmp_path / "raw_out"
    processed = tmp_path / "processed_out"
    (raw_out / "0003").mkdir(parents=True)
    (raw_out / "video_0001").mkdir()
    (raw_out / "keepme").mkdir()
    (processed / "0001").mkdir(parents=True)
    (processed / "preprocess_checkpoint.json").write_text("[]", encoding="utf-8")
    (processed / "unknown.txt").write_text("x", encoding="utf-8")

    report = ChSimsImporter(_make_cfg(tmp_path)).run()

    assert report["cleaned"]["raw"] == []
    assert report["cleaned"]["processed"] == []
    assert (raw_out / "0003").is_dir()
    assert (raw_out / "video_0001").is_dir()
    assert (processed / "0001").is_dir()
    assert (processed / "unknown.txt").is_file()


def test_cleanup_removes_only_allowlisted_legacy(tmp_path: Path) -> None:
    _make_scene(tmp_path)
    raw_out = tmp_path / "raw_out"
    processed = tmp_path / "processed_out"
    (raw_out / "0003").mkdir(parents=True)
    (raw_out / "0002").mkdir()
    (processed / "0001").mkdir(parents=True)
    (processed / "0001" / "x.npy").write_bytes(b"x")
    (processed / "0005").mkdir()
    (processed / "preprocess_checkpoint.json").write_text("[]", encoding="utf-8")
    (processed / "preprocess_report.json").write_text("{}", encoding="utf-8")

    report = ChSimsImporter(_make_cfg(tmp_path)).run()

    assert report["cleaned"]["raw"] == ["0002", "0003"]
    assert sorted(report["cleaned"]["processed"]) == [
        "0001",
        "0005",
        "preprocess_checkpoint.json",
        "preprocess_report.json",
    ]
    assert not (raw_out / "0002").exists()
    assert not (raw_out / "0003").exists()
    assert not processed.exists() or list(processed.iterdir()) == []


# ---------------------------------------------------------------------------
# dry-run 与报告/退出码
# ---------------------------------------------------------------------------


def test_dry_run_makes_no_changes(tmp_path: Path) -> None:
    _make_scene(tmp_path)
    processed = tmp_path / "processed_out"
    (processed / "0001").mkdir(parents=True)
    (processed / "0001" / "x.npy").write_bytes(b"x")

    report = ChSimsImporter(_make_cfg(tmp_path)).run(dry_run=True)

    assert report["created"] == 3
    assert report["cleaned"]["processed"] == ["0001"]
    assert not (tmp_path / "raw_out").exists()
    assert (processed / "0001" / "x.npy").is_file()
    assert not (tmp_path / "import_report.json").exists()


def test_cli_exit_code_reflects_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_scene(tmp_path)
    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(
        "ch_sims:\n"
        f"  meta_csv: {tmp_path / 'meta.csv'}\n"
        f"  raw_root: {tmp_path / 'Raw'}\n"
        f"  output_dir: {tmp_path / 'raw_out'}\n"
        f"  processed_dir: {tmp_path / 'processed_out'}\n"
        "  id_prefix: cs2\n"
        "  cleanup_legacy: true\n"
        "  force: false\n"
        "  ffprobe_workers: 2\n"
        "  ffprobe_timeout: 5.0\n",
        encoding="utf-8",
    )

    def _probe_selective(path: Path, timeout: float) -> bool:
        return not str(path).endswith("0001.mp4")

    monkeypatch.setattr("src.data.ch_sims_import._probe_ok", _probe_selective)
    monkeypatch.setattr(sys, "argv", ["ch_sims_import", "--cfg", str(cfg_path)])
    from src.data.ch_sims_import import main

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    report_path = tmp_path / "import_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["corrupt_skipped"] == 1
    assert report["created"] == 2


def test_cli_dry_run_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_scene(tmp_path)
    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(
        "ch_sims:\n"
        f"  meta_csv: {tmp_path / 'meta.csv'}\n"
        f"  raw_root: {tmp_path / 'Raw'}\n"
        f"  output_dir: {tmp_path / 'raw_out'}\n"
        f"  processed_dir: {tmp_path / 'processed_out'}\n"
        "  id_prefix: cs2\n"
        "  cleanup_legacy: true\n"
        "  force: false\n"
        "  ffprobe_workers: 2\n"
        "  ffprobe_timeout: 5.0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["ch_sims_import", "--cfg", str(cfg_path), "--dry-run"],
    )
    from src.data.ch_sims_import import main

    main()
    assert not (tmp_path / "raw_out").exists()
    assert not (tmp_path / "import_report.json").exists()
