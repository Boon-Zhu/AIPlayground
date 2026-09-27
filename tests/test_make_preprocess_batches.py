"""批次农场脚本测试（纯函数 + tmp_path 假 raw 目录）。

覆盖：批次映射与组全覆盖校验、硬链接农场与幂等（含新增文件补链）、必备文件校验、
CLI 的 dry-run / 构建 / 清理 / 未知批次退出码。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "make_preprocess_batches.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("make_preprocess_batches", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod() -> Any:
    return _load_module()


def _make_raw(root: Path) -> None:
    """构造覆盖 B1/B2/B4/B5 的最小假 raw 目录。"""
    clips = {
        "etk_G00002_01_01_001": ("video.mp4", "transcript.txt", "audio.wav"),
        "etk_G00007_01_01_001": ("video.mp4", "transcript.txt"),
        "etk_G00001_01_01_001": ("video.mp4", "transcript.txt", "audio.wav"),
        "cs2_video_0001_0001": ("video.mp4", "transcript.txt"),
        "cncvs_s00001_001_00001": (
            "video.mp4",
            "transcript.txt",
            "audio.wav",
            "context.json",
        ),
    }
    for clip_id, files in clips.items():
        d = root / clip_id
        d.mkdir(parents=True, exist_ok=True)
        for filename in files:
            (d / filename).write_text("x", encoding="utf-8")


# ---------------------------------------------------------------------------
# 批次定义
# ---------------------------------------------------------------------------


class TestCollectIds:
    def test_maps_sources_to_batches(self, mod, tmp_path) -> None:
        raw = tmp_path / "raw"
        _make_raw(raw)

        batches = mod.collect_ids(raw)

        assert batches["B1"] == ["etk_G00002_01_01_001"]
        assert batches["B2"] == ["etk_G00007_01_01_001"]
        assert batches["B3"] == []
        assert batches["B4"] == ["cs2_video_0001_0001", "etk_G00001_01_01_001"]
        assert batches["B5"] == ["cncvs_s00001_001_00001"]

    def test_unassigned_etk_group_raises(self, mod, tmp_path) -> None:
        raw = tmp_path / "raw"
        (raw / "etk_G00099_01_01_001").mkdir(parents=True)

        with pytest.raises(ValueError, match="未分配批次"):
            mod.collect_ids(raw)


# ---------------------------------------------------------------------------
# 农场
# ---------------------------------------------------------------------------


class TestBuildFarm:
    def test_links_files_and_is_idempotent(self, mod, tmp_path) -> None:
        raw = tmp_path / "raw"
        _make_raw(raw)
        clip_id = "etk_G00002_01_01_001"
        shard = tmp_path / "shards" / "B1"

        created, skipped = mod.build_farm(raw, shard, [clip_id])
        assert (created, skipped) == (3, 0)  # video + transcript + audio
        linked = shard / clip_id / "video.mp4"
        assert linked.stat().st_ino == (raw / clip_id / "video.mp4").stat().st_ino

        created, skipped = mod.build_farm(raw, shard, [clip_id])
        assert (created, skipped) == (0, 3)

    def test_picks_up_newly_added_files(self, mod, tmp_path) -> None:
        """补齐 context.json 后重跑应补链（用户稍后补齐 cs2_video 上下文场景）。"""
        raw = tmp_path / "raw"
        _make_raw(raw)
        clip_id = "cs2_video_0001_0001"
        shard = tmp_path / "shards" / "B4"
        mod.build_farm(raw, shard, [clip_id])

        (raw / clip_id / "context.json").write_text("{}", encoding="utf-8")
        created, skipped = mod.build_farm(raw, shard, [clip_id])

        assert (created, skipped) == (1, 2)
        assert (shard / clip_id / "context.json").is_file()

    def test_dry_run_creates_nothing(self, mod, tmp_path) -> None:
        raw = tmp_path / "raw"
        _make_raw(raw)
        shard = tmp_path / "shards" / "B1"

        created, _ = mod.build_farm(raw, shard, ["etk_G00002_01_01_001"], dry_run=True)

        assert created == 3
        assert not shard.exists()


class TestVerifyFarm:
    def test_reports_missing_required_files(self, mod, tmp_path) -> None:
        raw = tmp_path / "raw"
        _make_raw(raw)
        shard = tmp_path / "shards" / "B1"
        good = "etk_G00002_01_01_001"
        bad = "etk_G00007_01_01_001"
        mod.build_farm(raw, shard, [good, bad])
        (shard / bad / "transcript.txt").unlink()

        assert mod.verify_farm(shard, [good, bad]) == [bad]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCli:
    def test_dry_run_prints_commands_without_writing(
        self, mod, tmp_path, monkeypatch, capsys
    ) -> None:
        raw = tmp_path / "raw"
        _make_raw(raw)
        shards = tmp_path / "shards"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "make_preprocess_batches",
                "--raw-root",
                str(raw),
                "--shards-root",
                str(shards),
                "--dry-run",
            ],
        )

        mod.main()

        out = capsys.readouterr().out
        assert "--mode split --video-workers 6 --audio-workers 1" in out
        assert not shards.exists()

    def test_build_then_clean(self, mod, tmp_path, monkeypatch) -> None:
        raw = tmp_path / "raw"
        _make_raw(raw)
        shards = tmp_path / "shards"
        processed = tmp_path / "processed"
        base_argv = [
            "make_preprocess_batches",
            "--raw-root",
            str(raw),
            "--shards-root",
            str(shards),
            "--processed-root",
            str(processed),
            "--batches",
            "B1,B5",
        ]
        monkeypatch.setattr(sys, "argv", base_argv)
        mod.main()

        assert json.loads((shards / "B1" / "clip_ids.json").read_text()) == [
            "etk_G00002_01_01_001"
        ]
        assert (shards / "batches_manifest.json").is_file()
        manifest = json.loads((shards / "batches_manifest.json").read_text())
        assert manifest["batches"]["B5"]["clips"] == 1
        assert manifest["batches"]["B1"]["missing_required"] == []

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "make_preprocess_batches",
                "--raw-root",
                str(raw),
                "--shards-root",
                str(shards),
                "--batches",
                "B1",
                "--clean",
            ],
        )
        mod.main()

        assert not (shards / "B1").exists()
        assert (shards / "B5").exists()

    def test_unknown_batch_exits_nonzero(self, mod, tmp_path, monkeypatch) -> None:
        raw = tmp_path / "raw"
        _make_raw(raw)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "make_preprocess_batches",
                "--raw-root",
                str(raw),
                "--shards-root",
                str(tmp_path / "shards"),
                "--batches",
                "B9",
            ],
        )

        with pytest.raises(SystemExit) as excinfo:
            mod.main()

        assert excinfo.value.code == 1
