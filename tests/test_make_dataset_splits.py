"""全量 splits 脚本测试（纯函数 + tmp_path 假 processed 目录）。

覆盖：etk 录制组映射、CN-CVS 说话人清单解析、cs2_video mode 解析、时长/清单排除、
未登记来源 fail-fast，以及端到端 CLI（硬链接扁平根目录 + splits.json + manifest）。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "make_dataset_splits.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("make_dataset_splits", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclass 解析字符串注解时需要模块已在 sys.modules 中
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod() -> Any:
    return _load_module()


_PREPROCESS_RESULTS: dict[tuple[Path, str], str] = {}


@pytest.fixture(autouse=True)
def lifecycle_interface_fixture(mod, monkeypatch):
    """划分规则单测在公开接口注入结果；真实来源映射另有端到端覆盖。"""
    from types import SimpleNamespace
    from unittest.mock import Mock
    from src.data.preprocess_lifecycle import BatchResult, ClipResult

    _PREPROCESS_RESULTS.clear()

    def query(root):
        return BatchResult(
            "fixture",
            "fixture",
            {
                cid: ClipResult(cid, outcome, (), True, {}, {})
                for (path, cid), outcome in _PREPROCESS_RESULTS.items()
                if path == Path(root).resolve()
            },
        )

    monkeypatch.setattr(mod, "read_batch", query)
    publisher = Mock()
    monkeypatch.setattr(mod, "register_selection", publisher)
    return SimpleNamespace(publisher=publisher)


def _write_clip(mod: Any, root: Path, batch: str, clip_id: str) -> Path:
    """在 {batch}/{clip_id}/ 下写出四件套占位文件。"""
    clip_dir = root / batch / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    for suffix in mod.REQUIRED_SUFFIXES:
        (clip_dir / f"{clip_id}{suffix}").write_bytes(b"x")
    _PREPROCESS_RESULTS[(clip_dir.parent.resolve(), clip_id)] = "success"
    return clip_dir


def _make_cncvs_manifest(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "speakers": [
                    {"spkid": "s00001", "split": "train", "clips": []},
                    {"spkid": "s00002", "split": "val", "clips": []},
                    {"spkid": "s00003", "split": "test", "clips": []},
                ]
            }
        ),
        encoding="utf-8",
    )


def _make_cs2_meta(path: Path) -> None:
    path.write_text(
        "video_id,clip_id,text,mode\n"
        "video_0001,0001,台词 A,train\n"
        "video_0001,0002,台词 B,valid\n"
        "video_0002,0007,台词 C,test\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 划分规则
# ---------------------------------------------------------------------------


class TestEtkSplit:
    @pytest.mark.parametrize(
        ("clip_id", "expected"),
        [
            ("etk_G00002_01_01_001", "train"),
            ("etk_G00014_01_01_001", "train"),
            ("etk_G00001_01_01_001", "val"),
            ("etk_G00012_01_01_001", "val"),
            ("etk_G00003_01_01_001", "test"),
            ("etk_G00015_01_01_001", "test"),
            ("etk_G00099_01_01_001", None),
            ("cncvs_s00001_001_00001", None),
        ],
    )
    def test_maps_recording_group(
        self, mod: Any, clip_id: str, expected: str | None
    ) -> None:
        assert mod.etk_split(clip_id) == expected


class TestCnCvsManifest:
    def test_reads_speaker_split(self, mod: Any, tmp_path: Path) -> None:
        manifest = tmp_path / "manifest.json"
        _make_cncvs_manifest(manifest)

        mapping = mod.load_cncvs_speaker_splits(manifest)

        assert mapping == {"s00001": "train", "s00002": "val", "s00003": "test"}

    def test_unknown_split_raises(self, mod: Any, tmp_path: Path) -> None:
        manifest = tmp_path / "manifest.json"
        manifest.write_text(
            json.dumps({"speakers": [{"spkid": "s00001", "split": "valid"}]}),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="未知 split"):
            mod.load_cncvs_speaker_splits(manifest)

    def test_missing_speakers_raises(self, mod: Any, tmp_path: Path) -> None:
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"totals": {}}), encoding="utf-8")

        with pytest.raises(ValueError, match="缺少 speakers"):
            mod.load_cncvs_speaker_splits(manifest)


class TestCs2Meta:
    def test_normalizes_valid_to_val(self, mod: Any, tmp_path: Path) -> None:
        meta = tmp_path / "meta.csv"
        _make_cs2_meta(meta)

        mapping = mod.load_cs2_mode_splits(meta)

        assert mapping[("video_0001", "0001")] == "train"
        assert mapping[("video_0001", "0002")] == "val"
        assert mapping[("video_0002", "0007")] == "test"

    def test_missing_column_raises(self, mod: Any, tmp_path: Path) -> None:
        meta = tmp_path / "meta.csv"
        meta.write_text("video_id,clip_id\nv,1\n", encoding="utf-8")

        with pytest.raises(ValueError, match="缺少列"):
            mod.load_cs2_mode_splits(meta)

    def test_unknown_mode_raises(self, mod: Any, tmp_path: Path) -> None:
        meta = tmp_path / "meta.csv"
        meta.write_text("video_id,clip_id,mode\nv,1,dev\n", encoding="utf-8")

        with pytest.raises(ValueError, match="未知 mode"):
            mod.load_cs2_mode_splits(meta)


class TestResolveSplit:
    def test_resolves_three_sources(self, mod: Any, tmp_path: Path) -> None:
        cncvs = {"s00002": "val"}
        cs2 = {("video_0001", "0002"): "val"}
        clips = [
            mod.Clip("etk_G00003_01_01_001", "etk", tmp_path, 1.0),
            mod.Clip("cncvs_s00002_001_00001", "cncvs", tmp_path, 1.0),
            mod.Clip("cs2_video_0001_0002", "cs2", tmp_path, 1.0),
        ]

        assert [mod.resolve_split(clip, cncvs, cs2) for clip in clips] == [
            "test",
            "val",
            "val",
        ]

    def test_unknown_source_returns_none(self, mod: Any, tmp_path: Path) -> None:
        clip = mod.Clip("other_001", "other", tmp_path, 1.0)

        assert mod.resolve_split(clip, {}, {}) is None


class TestPartitionExcluded:
    def test_excludes_over_limit_and_explicit(self, mod: Any, tmp_path: Path) -> None:
        normal = mod.Clip("etk_G00002_01_01_001", "etk", tmp_path, 12.0)
        long_clip = mod.Clip("cncvs_s00001_001_00005", "cncvs", tmp_path, 103.96)
        listed = mod.Clip("etk_G00001_01_01_001", "etk", tmp_path, 8.0)

        kept, excluded = mod.partition_excluded(
            [normal, long_clip, listed],
            max_audio_seconds=30.0,
            explicit={listed.clip_id},
        )

        assert [clip.clip_id for clip in kept] == [normal.clip_id]
        assert [item["clip_id"] for item in excluded["duration_over_limit"]] == [
            long_clip.clip_id
        ]
        assert [item["clip_id"] for item in excluded["explicit"]] == [listed.clip_id]

    def test_disabled_check_keeps_everything(self, mod: Any, tmp_path: Path) -> None:
        long_clip = mod.Clip("cncvs_s00001_001_00005", "cncvs", tmp_path, 103.96)

        kept, excluded = mod.partition_excluded(
            [long_clip], max_audio_seconds=None, explicit=set()
        )

        assert kept == [long_clip]
        assert excluded["duration_over_limit"] == []


class TestAssignSplits:
    def test_assigns_by_source_rules(self, mod: Any, tmp_path: Path) -> None:
        clips = [
            mod.Clip("etk_G00002_01_01_001", "etk", tmp_path, 1.0),
            mod.Clip("etk_G00001_01_01_001", "etk", tmp_path, 1.0),
            mod.Clip("cncvs_s00003_001_00001", "cncvs", tmp_path, 1.0),
            mod.Clip("cs2_video_0001_0001", "cs2", tmp_path, 1.0),
        ]

        splits = mod.assign_splits(
            clips, {"s00003": "test"}, {("video_0001", "0001"): "train"}
        )

        assert splits["train"] == ["cs2_video_0001_0001", "etk_G00002_01_01_001"]
        assert splits["val"] == ["etk_G00001_01_01_001"]
        assert splits["test"] == ["cncvs_s00003_001_00001"]

    def test_unresolved_clip_raises(self, mod: Any, tmp_path: Path) -> None:
        clips = [mod.Clip("etk_G00099_01_01_001", "etk", tmp_path, 1.0)]

        with pytest.raises(ValueError, match="无法确定划分"):
            mod.assign_splits(clips, {}, {})


class TestLoadExcludeFile:
    def test_accepts_object_and_array(self, mod: Any, tmp_path: Path) -> None:
        obj = tmp_path / "a.json"
        obj.write_text(json.dumps({"clip_ids": ["a", "b"]}), encoding="utf-8")
        arr = tmp_path / "b.json"
        arr.write_text(json.dumps(["c"]), encoding="utf-8")

        assert mod.load_exclude_file(obj) == {"a", "b"}
        assert mod.load_exclude_file(arr) == {"c"}

    def test_rejects_bad_payload(self, mod: Any, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"clip_ids": [1, 2]}), encoding="utf-8")

        with pytest.raises(ValueError, match="字符串数组"):
            mod.load_exclude_file(bad)


# ---------------------------------------------------------------------------
# 端到端 CLI
# ---------------------------------------------------------------------------


class TestCli:
    def _prepare(
        self, mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[Path, Path, Path, Path]:
        source = tmp_path / "processed"
        _write_clip(mod, source, "B1", "etk_G00002_01_01_001")
        _write_clip(mod, source, "B2", "etk_G00001_01_01_001")
        _write_clip(mod, source, "B4", "cs2_video_0001_0002")
        _write_clip(mod, source, "B5", "cncvs_s00002_001_00001")
        _write_clip(mod, source, "B5", "cncvs_s00001_001_00099")
        manifest = tmp_path / "cncvs.json"
        _make_cncvs_manifest(manifest)
        meta = tmp_path / "meta.csv"
        _make_cs2_meta(meta)
        # 占位 wav 不是真音频：替换时长读取，00099 模拟超 30s 片段
        monkeypatch.setattr(
            mod,
            "vocals_duration",
            lambda path: 40.0 if path.name.endswith("00099_vocals.wav") else 10.0,
        )
        return source, manifest, meta, tmp_path / "full"

    def test_builds_flat_root_and_splits(
        self, mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source, manifest, meta, out = self._prepare(mod, tmp_path, monkeypatch)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "make_dataset_splits.py",
                "--out",
                str(out),
                "--source-root",
                str(source),
                "--cncvs-manifest",
                str(manifest),
                "--cs2-meta",
                str(meta),
            ],
        )

        mod.main()

        splits = json.loads((out / "splits.json").read_text(encoding="utf-8"))
        assert splits == {
            "train": ["etk_G00002_01_01_001"],
            # meta.csv 的 "valid" 归一化为 val
            "val": [
                "cncvs_s00002_001_00001",
                "cs2_video_0001_0002",
                "etk_G00001_01_01_001",
            ],
            "test": [],
        }
        # 硬链接：同盘零额外占用
        src_file = (
            source / "B1" / "etk_G00002_01_01_001" / "etk_G00002_01_01_001_vocals.wav"
        )
        dst_file = out / "etk_G00002_01_01_001" / "etk_G00002_01_01_001_vocals.wav"
        assert dst_file.stat().st_ino == src_file.stat().st_ino
        # 超时长片段被排除且未建链接
        assert not (out / "cncvs_s00001_001_00099").exists()
        payload = json.loads(
            (out / "dataset_manifest.json").read_text(encoding="utf-8")
        )
        assert payload["counts"]["total"] == 4
        assert payload["counts"]["by_source"] == {"cncvs": 1, "cs2": 1, "etk": 2}
        assert payload["counts"]["by_split"] == {"train": 1, "val": 3, "test": 0}
        assert [
            item["clip_id"] for item in payload["excluded"]["duration_over_limit"]
        ] == ["cncvs_s00001_001_00099"]

    def test_dry_run_writes_nothing(
        self, mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source, manifest, meta, out = self._prepare(mod, tmp_path, monkeypatch)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "make_dataset_splits.py",
                "--out",
                str(out),
                "--source-root",
                str(source),
                "--cncvs-manifest",
                str(manifest),
                "--cs2-meta",
                str(meta),
                "--dry-run",
            ],
        )

        mod.main()

        assert not out.exists()

    def test_unknown_source_exits(
        self, mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source, manifest, meta, out = self._prepare(mod, tmp_path, monkeypatch)
        _write_clip(mod, source, "B1", "other_00001")
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "make_dataset_splits.py",
                "--out",
                str(out),
                "--source-root",
                str(source),
                "--cncvs-manifest",
                str(manifest),
                "--cs2-meta",
                str(meta),
            ],
        )

        with pytest.raises(SystemExit) as excinfo:
            mod.main()

        assert excinfo.value.code == 1

    def test_exclude_file_removes_clip(
        self, mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source, manifest, meta, out = self._prepare(mod, tmp_path, monkeypatch)
        exclude = tmp_path / "exclude.json"
        exclude.write_text(
            json.dumps({"clip_ids": ["cs2_video_0001_0002"]}), encoding="utf-8"
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "make_dataset_splits.py",
                "--out",
                str(out),
                "--source-root",
                str(source),
                "--cncvs-manifest",
                str(manifest),
                "--cs2-meta",
                str(meta),
                "--exclude-file",
                str(exclude),
            ],
        )

        mod.main()

        splits = json.loads((out / "splits.json").read_text(encoding="utf-8"))
        assert "cs2_video_0001_0002" not in splits["val"]
        payload = json.loads(
            (out / "dataset_manifest.json").read_text(encoding="utf-8")
        )
        assert payload["excluded"]["explicit"] == [
            {"clip_id": "cs2_video_0001_0002", "reason": "exclude_file"}
        ]
