"""CN-CVS/Speech 导入器测试（真实文件系统 + 合成源树，无真实媒体依赖）。

覆盖 docs/plans/cn-cvs-import-plan.md §七：选人规则（门槛/配额/停止条件/
确定性/前缀稳定）、空转写跳过、重复记录去重、4 产物与硬链接、context.json
（±2 句与边界）、集中清单（schema/两版 URL/字节幂等/与 raw 双向一致）、
clip_id 校验、幂等与 --force、inode WARNING、dry-run、预检 fail-fast。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf

from src.data.cn_cvs_import import CnCvsImportError, CnCvsImporter


# ---------------------------------------------------------------------------
# 迷你源树工厂
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """一次测试的路径集合。"""

    source_root: Path
    metadata_root: Path
    output_dir: Path
    manifest_path: Path
    report_path: Path


@pytest.fixture
def layout(tmp_path: Path) -> Layout:
    """构造空的源树 / metadata / 输出路径。"""
    source_root = tmp_path / "speech"
    metadata_root = tmp_path / "metadata"
    output_dir = tmp_path / "raw"
    source_root.mkdir(parents=True)
    (metadata_root / "speech" / "data").mkdir(parents=True)
    return Layout(
        source_root=source_root,
        metadata_root=metadata_root,
        output_dir=output_dir,
        manifest_path=tmp_path / "manifest.json",
        report_path=tmp_path / "report.json",
    )


def _cfg(layout: Layout, **overrides: object) -> DictConfig:
    """默认配置：目标 8s、配额/门槛 4s、关闭 ffprobe（合成媒体不可解码）。"""
    data: dict[str, object] = {
        "source_root": str(layout.source_root),
        "metadata_root": str(layout.metadata_root),
        "output_dir": str(layout.output_dir),
        "manifest_path": str(layout.manifest_path),
        "report_path": str(layout.report_path),
        "id_prefix": "cncvs",
        "target_hours": 8.0 / 3600.0,
        "selection_rule": "cncvs-speech-v1",
        "quota_seconds": 1000.0,
        "min_usable_seconds": 1.0,
        "context_neighbors": 2,
        "media_check": False,
        "force": False,
        "ffprobe_workers": 2,
        "ffprobe_timeout": 5.0,
    }
    data.update(overrides)
    return OmegaConf.create(data)


def _add_clip(
    layout: Layout,
    spk: str,
    vid: str,
    utt: str,
    *,
    t: float = 1.0,
    ss: float = 0.0,
    transcript: str | None = None,
    empty_transcript: bool = False,
) -> None:
    """写入单个 clip 的五模态文件（媒体内容为占位字节）。"""
    for modality, suffix in (("video", ".mp4"), ("audio", ".wav"), ("txt", ".txt")):
        path = layout.source_root / spk / modality / f"{spk}_{vid}_{utt}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        if modality == "txt":
            if empty_transcript:
                path.write_text("", encoding="utf-8")
            else:
                text = transcript if transcript is not None else f"台词{vid}_{utt}"
                path.write_text(f"{text}\npin1 yin1\n", encoding="utf-8")
        else:
            path.write_bytes(b"x" * 16)
    for modality, suffix in (("roi", ".json"), ("landmark", "_landmark.npy")):
        path = layout.source_root / spk / modality / f"{spk}_{vid}_{utt}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}")

    meta_dir = layout.metadata_root / "speech" / "data" / spk
    meta_dir.mkdir(parents=True, exist_ok=True)


def _dedupe_records(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """按 videoid 去重（保留首次出现）。"""
    seen: set[str] = set()
    out: list[dict[str, object]] = []
    for record in records:
        videoid = str(record["videoid"])
        if videoid in seen:
            continue
        seen.add(videoid)
        out.append(record)
    return out


def _write_speaker_jsons(
    layout: Layout,
    spk: str,
    records: list[dict[str, object]],
) -> None:
    """写落盘版说话人 JSON + 官方 metadata JSON（URL 故意不同）。"""
    (layout.source_root / spk / f"{spk}.json").write_text(
        json.dumps(records, ensure_ascii=False), encoding="utf-8"
    )
    meta_dir = layout.metadata_root / "speech" / "data" / spk
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_records = [
        {
            **record,
            "videourl": str(record["videourl"]).replace("/released/", "/metadata/"),
        }
        for record in _dedupe_records(records)
    ]
    (meta_dir / f"{spk}.json").write_text(
        json.dumps(meta_records, ensure_ascii=False), encoding="utf-8"
    )


def _utt(uttid: str, ss: float, t: float) -> dict[str, object]:
    """构造一条 uttlist 记录（帧号按源 25fps 推导）。"""
    return {
        "uttid": uttid,
        "ss": ss,
        "t": t,
        "video_frame_ss": round(ss * 25),
        "video_frame_ed": round((ss + t) * 25),
    }


def _make_speaker(
    layout: Layout,
    spk: str,
    utts: list[tuple[str, float]],
    *,
    vid: str = "001",
    empty_utts: list[tuple[str, float]] | None = None,
    start_ss: float = 0.0,
    duplicate_first_record: bool = False,
) -> None:
    """把一个源视频写入说话人（同一 spk 多次调用即为追加源视频）。"""
    released_path = layout.source_root / spk / f"{spk}.json"
    records: list[dict[str, object]] = (
        json.loads(released_path.read_text(encoding="utf-8"))
        if released_path.is_file()
        else []
    )
    uttlist: list[dict[str, object]] = []
    ss = start_ss
    for uttid, t in utts:
        _add_clip(layout, spk, vid, uttid, t=t, ss=ss, transcript=f"台词{spk}_{uttid}")
        uttlist.append(_utt(uttid, ss, t))
        ss += t
    for uttid, t in empty_utts or []:
        _add_clip(layout, spk, vid, uttid, t=t, ss=ss, empty_transcript=True)
        uttlist.append(_utt(uttid, ss, t))
        ss += t
    records.append(
        {
            "spkid": spk,
            "videoid": vid,
            "videourl": f"https://example.com/released/{spk}_{vid}",
            "uttlist": uttlist,
        }
    )
    records = _dedupe_records(records)
    if duplicate_first_record and records:
        records = [records[0], *records]
    _write_speaker_jsons(layout, spk, records)


# ---------------------------------------------------------------------------
# 1. 选人规则（N-2）
# ---------------------------------------------------------------------------


class TestSelection:
    def test_floor_and_quota(self, layout: Layout) -> None:
        """可用时长 < 门槛不入池；单人贡献不超过配额。"""
        _make_speaker(layout, "s00001", [("00001", 3.0)])  # 3s < 4s 门槛
        _make_speaker(layout, "s00002", [("00001", 3.0), ("00002", 3.0)])  # 可用 6s
        importer = CnCvsImporter(
            _cfg(layout, min_usable_seconds=4.0, quota_seconds=4.0)
        )
        selection = importer._select_speakers(importer._scan_speakers())
        assert [s.spkid for s in selection] == ["s00002"]
        assert selection[0].selected_seconds == 3.0  # 加第 2 条会超过 4s 配额

    def test_stop_condition_and_reason(self, layout: Layout) -> None:
        """累计达到 target_hours 后停止选人（每人配额内最多 4s）。"""
        for index in range(1, 6):
            _make_speaker(layout, f"s{index:05d}", [("00001", 2.0), ("00002", 2.0)])
        importer = CnCvsImporter(_cfg(layout))
        selection = importer._select_speakers(importer._scan_speakers())
        total = sum(s.selected_seconds for s in selection)
        assert total >= 8.0
        assert total <= 8.0 + 4.0  # 末位说话人允许超出（最少一条 clip 的粒度）
        assert len(selection) == 2

    def test_deterministic_and_prefix_stable(self, layout: Layout) -> None:
        """同配置两次选人一致；小目标名单是大目标名单的前缀子集。"""
        for index in range(1, 9):
            _make_speaker(layout, f"s{index:05d}", [("00001", 4.0)])
        small = CnCvsImporter(_cfg(layout, target_hours=8.0 / 3600.0))
        large = CnCvsImporter(_cfg(layout, target_hours=16.0 / 3600.0))
        first = [s.spkid for s in small._select_speakers(small._scan_speakers())]
        second = [s.spkid for s in small._select_speakers(small._scan_speakers())]
        bigger = [s.spkid for s in large._select_speakers(large._scan_speakers())]
        assert first == second
        assert set(first) <= set(bigger)

    def test_split_assignment_is_per_speaker(self, layout: Layout) -> None:
        """N-10：按 spkid 升序 i%10 划分，说话人不跨 split。"""
        for index in range(1, 13):
            _make_speaker(layout, f"s{index:05d}", [("00001", 4.0)])
        importer = CnCvsImporter(_cfg(layout, target_hours=48.0 / 3600.0))
        selection = importer._select_speakers(importer._scan_speakers())
        by_split: dict[str, list[str]] = {}
        for entry in selection:
            by_split.setdefault(entry.split, []).append(entry.spkid)
        assert sorted(by_split["val"]) == ["s00009"]
        assert sorted(by_split["test"]) == ["s00010"]
        assert len(by_split["train"]) == 10


# ---------------------------------------------------------------------------
# 2. 空转写（N-12）与重复记录（N-8 前置）
# ---------------------------------------------------------------------------


class TestSourceQuirks:
    def test_empty_transcript_skipped(self, layout: Layout) -> None:
        """空转写不计入可用时长、不产生 raw 目录、计入报告。"""
        _make_speaker(
            layout,
            "s00001",
            [("00001", 2.0), ("00002", 2.0), ("00003", 2.0)],
            empty_utts=[("00004", 5.0)],
        )
        importer = CnCvsImporter(_cfg(layout))
        report = importer.run()
        assert report["created"] == 3
        assert report["empty_transcript_skipped"] == 1
        assert not (layout.output_dir / "cncvs_s00001_001_00004").exists()

    def test_duplicate_record_deduped(self, layout: Layout) -> None:
        """s00841 型重复记录：同一 (videoid, uttid) 只导入一次。"""
        _make_speaker(
            layout,
            "s00001",
            [("00001", 2.0), ("00002", 2.0)],
            duplicate_first_record=True,
        )
        importer = CnCvsImporter(_cfg(layout))
        report = importer.run()
        assert report["created"] == 2
        assert report["failed"] == 0


# ---------------------------------------------------------------------------
# 3. 产物（N-6）与 context.json（N-7）
# ---------------------------------------------------------------------------


class TestProducts:
    def test_four_products_and_hardlink(self, layout: Layout) -> None:
        """4 产物齐全、无 labels.json、媒体与源 inode 一致。"""
        _make_speaker(layout, "s00001", [("00001", 2.0), ("00002", 2.0)])
        CnCvsImporter(_cfg(layout)).run()
        clip_dir = layout.output_dir / "cncvs_s00001_001_00001"
        assert sorted(p.name for p in clip_dir.iterdir()) == [
            "audio.wav",
            "context.json",
            "transcript.txt",
            "video.mp4",
        ]
        for name, modality, suffix in (
            ("video.mp4", "video", ".mp4"),
            ("audio.wav", "audio", ".wav"),
        ):
            source = (
                layout.source_root / "s00001" / modality / f"s00001_001_00001{suffix}"
            )
            assert os.stat(clip_dir / name).st_ino == os.stat(source).st_ino

    def test_transcript_first_line_only(self, layout: Layout) -> None:
        """源 txt 第 2 行是拼音，不进 transcript.txt。"""
        _make_speaker(layout, "s00001", [("00001", 2.0)])
        CnCvsImporter(_cfg(layout)).run()
        text = (
            layout.output_dir / "cncvs_s00001_001_00001" / "transcript.txt"
        ).read_text(encoding="utf-8")
        assert text == "台词s00001_00001"
        assert "pin1" not in text

    def test_context_neighbors_and_boundaries(self, layout: Layout) -> None:
        """±2 句上下文：中段四行、首句只有后文、末句只有前文。"""
        utts = [(f"{i:05d}", 1.0) for i in range(1, 7)]
        _make_speaker(layout, "s00001", utts)
        CnCvsImporter(_cfg(layout)).run()

        def _context(utt: str) -> str:
            path = layout.output_dir / f"cncvs_s00001_001_{utt}" / "context.json"
            return json.loads(path.read_text(encoding="utf-8"))["dialogue_context"]

        assert _context("00001").splitlines() == [
            "【后1】台词s00001_00002",
            "【后2】台词s00001_00003",
        ]
        assert _context("00003").splitlines() == [
            "【前2】台词s00001_00001",
            "【前1】台词s00001_00002",
            "【后1】台词s00001_00004",
            "【后2】台词s00001_00005",
        ]
        assert _context("00006").splitlines() == [
            "【前2】台词s00001_00004",
            "【前1】台词s00001_00005",
        ]

    def test_context_not_crossing_source_video(self, layout: Layout) -> None:
        """上下文不跨 videoid；character_overview 留空（不调用 LLM）。"""
        _make_speaker(layout, "s00001", [("00001", 1.0)], vid="001")
        _make_speaker(layout, "s00001", [("00001", 1.0)], vid="002")
        CnCvsImporter(_cfg(layout)).run()
        first = json.loads(
            (layout.output_dir / "cncvs_s00001_001_00001" / "context.json").read_text(
                encoding="utf-8"
            )
        )
        second = json.loads(
            (layout.output_dir / "cncvs_s00001_002_00001" / "context.json").read_text(
                encoding="utf-8"
            )
        )
        assert first["dialogue_context"] == ""
        assert second["dialogue_context"] == ""
        assert first["character_overview"] == ""
        assert first["current_line"] == "台词s00001_00001"


# ---------------------------------------------------------------------------
# 4. 集中清单（N-8 = B）
# ---------------------------------------------------------------------------


class TestManifest:
    def _run(self, layout: Layout, **overrides: Any) -> dict[str, Any]:
        _make_speaker(layout, "s00001", [("00001", 2.0), ("00002", 2.0)])
        _make_speaker(layout, "s00002", [("00001", 2.0), ("00002", 2.0)])
        CnCvsImporter(_cfg(layout, **overrides)).run()
        return json.loads(layout.manifest_path.read_text(encoding="utf-8"))

    def test_schema_and_sources(self, layout: Layout) -> None:
        """清单 schema、sources 按源视频去重、两版 URL 并存。"""
        manifest = self._run(layout)
        assert manifest["rule"] == "cncvs-speech-v1"
        assert list(manifest["sources"]) == ["s00001_001", "s00002_001"]
        entry = manifest["sources"]["s00001_001"]
        assert entry["videourl_released"].endswith("released/s00001_001")
        assert entry["videourl_metadata"].endswith("metadata/s00001_001")
        assert manifest["totals"]["speakers"] == 2
        assert manifest["totals"]["clips"] == 4
        speaker = next(s for s in manifest["speakers"] if s["spkid"] == "s00001")
        assert [c["clip_id"] for c in speaker["clips"]] == [
            "cncvs_s00001_001_00001",
            "cncvs_s00001_001_00002",
        ]
        assert speaker["clips"][0]["source_fps"] == 25
        assert manifest["splits"]["train"]["clips"] == 4

    def test_manifest_matches_raw_and_is_byte_stable(self, layout: Layout) -> None:
        """清单与 raw 双向一致；重跑（skip）后清单字节一致。"""
        manifest = self._run(layout)
        clip_ids = [c["clip_id"] for s in manifest["speakers"] for c in s["clips"]]
        assert sorted(p.name for p in layout.output_dir.iterdir()) == sorted(clip_ids)
        before = layout.manifest_path.read_bytes()
        CnCvsImporter(_cfg(layout)).run()
        assert layout.manifest_path.read_bytes() == before


# ---------------------------------------------------------------------------
# 5. clip_id 与预检 fail-fast
# ---------------------------------------------------------------------------


class TestPreflight:
    def test_invalid_prefix_rejected(self, layout: Layout) -> None:
        with pytest.raises(CnCvsImportError, match="id_prefix"):
            CnCvsImporter(_cfg(layout, id_prefix="cn-cvs"))

    def test_unknown_rule_rejected(self, layout: Layout) -> None:
        with pytest.raises(CnCvsImportError, match="选人规则"):
            CnCvsImporter(_cfg(layout, selection_rule="cncvs-speech-v2"))

    def test_missing_modality_fails_fast(self, layout: Layout) -> None:
        _make_speaker(layout, "s00001", [("00001", 4.0)])
        for path in (layout.source_root / "s00001" / "roi").iterdir():
            path.unlink()
        (layout.source_root / "s00001" / "roi").rmdir()
        with pytest.raises(CnCvsImportError, match="缺少模态目录"):
            CnCvsImporter(_cfg(layout)).run()

    def test_metadata_json_missing_fails_fast(self, layout: Layout) -> None:
        _make_speaker(layout, "s00001", [("00001", 4.0)])
        (layout.metadata_root / "speech" / "data" / "s00001" / "s00001.json").unlink()
        with pytest.raises(CnCvsImportError, match="官方 metadata JSON 缺失"):
            CnCvsImporter(_cfg(layout)).run()

    def test_media_set_mismatch_fails_fast(self, layout: Layout) -> None:
        _make_speaker(layout, "s00001", [("00001", 4.0)])
        (layout.source_root / "s00001" / "video" / "s00001_001_00002.mp4").write_bytes(
            b"y" * 16
        )
        with pytest.raises(CnCvsImportError, match="文件集合与 metadata JSON 不一致"):
            CnCvsImporter(_cfg(layout)).run()


# ---------------------------------------------------------------------------
# 6. 幂等 / --force / dry-run（N-11）
# ---------------------------------------------------------------------------


class TestIdempotency:
    def test_second_run_all_skipped(self, layout: Layout) -> None:
        _make_speaker(layout, "s00001", [("00001", 2.0), ("00002", 2.0)])
        first = CnCvsImporter(_cfg(layout)).run()
        second = CnCvsImporter(_cfg(layout)).run()
        assert first["created"] == 2
        assert second["created"] == 0
        assert second["skipped"] == 2

    def test_content_mismatch_errors_without_force(self, layout: Layout) -> None:
        """产物内容不一致且未 --force → error（不覆盖）。"""
        _make_speaker(layout, "s00001", [("00001", 2.0)])
        CnCvsImporter(_cfg(layout)).run()
        target = layout.output_dir / "cncvs_s00001_001_00001" / "transcript.txt"
        target.write_text("被手工改过", encoding="utf-8")
        report = CnCvsImporter(_cfg(layout)).run()
        assert report["failed"] == 1
        assert report["created"] == 0
        assert target.read_text(encoding="utf-8") == "被手工改过"
        forced = CnCvsImporter(_cfg(layout, force=True)).run()
        assert forced["created"] == 1
        assert target.read_text(encoding="utf-8") == "台词s00001_00001"

    def test_incomplete_products_error_without_force(self, layout: Layout) -> None:
        _make_speaker(layout, "s00001", [("00001", 2.0)])
        CnCvsImporter(_cfg(layout)).run()
        (layout.output_dir / "cncvs_s00001_001_00001" / "context.json").unlink()
        report = CnCvsImporter(_cfg(layout)).run()
        assert report["failed"] == 1
        forced = CnCvsImporter(_cfg(layout, force=True)).run()
        assert forced["created"] == 1

    def test_inode_mismatch_only_warns(self, layout: Layout) -> None:
        """媒体被替换为拷贝（inode 不同）→ WARNING，不阻塞不删除。"""
        _make_speaker(layout, "s00001", [("00001", 2.0)])
        CnCvsImporter(_cfg(layout)).run()
        local = layout.output_dir / "cncvs_s00001_001_00001" / "video.mp4"
        content = local.read_bytes()
        local.unlink()
        local.write_bytes(content)
        report = CnCvsImporter(_cfg(layout)).run()
        assert report["skipped"] == 1
        assert report["media_inode_warnings"] == 1
        assert report["failed"] == 0

    def test_dry_run_writes_nothing(self, layout: Layout) -> None:
        _make_speaker(layout, "s00001", [("00001", 2.0), ("00002", 2.0)])
        report = CnCvsImporter(_cfg(layout)).run(dry_run=True)
        assert report["created"] == 2
        assert not layout.output_dir.exists()
        assert not layout.manifest_path.exists()
        assert not layout.report_path.exists()

    def test_report_written_on_real_run(self, layout: Layout) -> None:
        _make_speaker(layout, "s00001", [("00001", 2.0)])
        CnCvsImporter(_cfg(layout)).run()
        report = json.loads(layout.report_path.read_text(encoding="utf-8"))
        assert report["created"] == 1
        assert report["dry_run"] is False
        assert report["total_speakers"] == 1

    def test_manifest_reuse_with_multiple_videos(self, layout: Layout) -> None:
        """多源视频说话人复用清单需按 (videoid, uttid) 匹配（回归）。"""
        _make_speaker(layout, "s00001", [("00001", 2.0)], vid="001")
        _make_speaker(layout, "s00001", [("00001", 2.0)], vid="002")
        first = CnCvsImporter(_cfg(layout)).run()
        second = CnCvsImporter(_cfg(layout)).run()
        assert first["created"] == 2
        assert second["skipped"] == 2
        assert second["selection_source"] == "manifest"

    def test_rebuild_selection_ignores_manifest(self, layout: Layout) -> None:
        """--rebuild-selection 强制重算选人（来源标记为 computed）。"""
        _make_speaker(layout, "s00001", [("00001", 2.0)])
        CnCvsImporter(_cfg(layout)).run()
        report = CnCvsImporter(_cfg(layout)).run(rebuild_selection=True)
        assert report["selection_source"] == "computed"
        assert report["skipped"] == 1


# ---------------------------------------------------------------------------
# 7. media_check（ffprobe）分支
# ---------------------------------------------------------------------------


class TestMediaCheck:
    def test_corrupt_media_skipped(
        self, layout: Layout, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ffprobe 失败 → corrupt，不建目录（不写半成品）。"""
        _make_speaker(layout, "s00001", [("00001", 2.0)])
        monkeypatch.setattr(
            "src.data.cn_cvs_import._probe_media_ok", lambda *a, **k: False
        )
        report = CnCvsImporter(_cfg(layout, media_check=True)).run()
        assert report["failed"] == 1
        assert report["created"] == 0
        assert not layout.output_dir.exists()

    def test_healthy_media_imported(
        self, layout: Layout, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _make_speaker(layout, "s00001", [("00001", 2.0)])
        monkeypatch.setattr(
            "src.data.cn_cvs_import._probe_media_ok", lambda *a, **k: True
        )
        report = CnCvsImporter(_cfg(layout, media_check=True)).run()
        assert report["created"] == 1
        assert report["failed"] == 0
