"""CN-CVS/Speech 导入器：逐句片段 + 独立语音 → data/raw/。

把 CN-CVS/Speech 已切分好的说话人树整理为管线消费的 {clip_id}/ 目录：
video.mp4 + audio.wav + transcript.txt + context.json。clip_id 采用
「数据集前缀 + 来源 ID」溯源命名（ADR 0005，N-5）：
{id_prefix}_{spkid}_{videoid}_{uttid}。

行为要点（docs/plans/cn-cvs-import-plan.md，决策 N-1…N-12）：
  - 选人规则 cncvs-speech-v1（N-2）：候选池 = 可用时长 ≥ min_usable_seconds，
    按 md5(spkid) 升序取人，每人配额 quota_seconds（按 videoid/ss 升序取整
    clip，不切分），累计到 target_hours；split 按 spkid 升序 i % 10 分配
    （N-10：80/10/10）。
  - 每 clip 4 产物（N-6）：video.mp4 / audio.wav 硬链接（CN-CVS mp4 无音轨，
    audio.wav 是唯一语音源，ADR 0006/E-9）；transcript.txt 取源 txt 第一行；
    context.json 为同源 ±2 句上下文，character_overview 留空、不调用 LLM（N-7）。
  - 溯源与 split 不落 per-clip labels.json，改为批次级集中清单
    cncvs_speech_v1_manifest.json（N-8 = 方案 B）。
  - 空转写 clip 选人时不计入时长、导入时跳过（N-12 = 方案 a）。
  - 幂等/零删除（N-11，沿用 E-8）：4 产物齐全且 transcript/context 内容一致
    → skip；--force 只重建本 clip 的 4 产物；媒体硬链接 inode 不一致只记
    warning，不删除、不阻塞。
  - 报告 JSON 写到 report_path。

Usage:
    # CLI
    python -m src.data.cn_cvs_import [--cfg configs/pipeline/default.yaml]

    # Python API
    from omegaconf import OmegaConf
    from src.data.cn_cvs_import import CnCvsImporter
    cfg = OmegaConf.load("configs/pipeline/default.yaml")
    report = CnCvsImporter(cfg.cncvs).run()
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class CnCvsImportError(Exception):
    """CN-CVS 导入过程中不可恢复的错误（预检 fail-fast）。"""


class _RowError(Exception):
    """单条数据错误（隔离进报告，不中断整批）。"""


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")
_RULE_VERSION = "cncvs-speech-v1"
_REPORT_FILENAME = "import_report.json"
_MANIFEST_FILENAME = "cncvs_speech_v1_manifest.json"
_TMP_SUFFIX = ".cncvs_tmp"

#: 源树模态目录（预检需要齐备）
_MODALITIES: tuple[tuple[str, str], ...] = (
    ("video", ".mp4"),
    ("audio", ".wav"),
    ("txt", ".txt"),
    ("landmark", "_landmark.npy"),
    ("roi", ".json"),
)

#: 每 clip 产物（N-6：不含 labels.json）
_PRODUCTS = ("video.mp4", "audio.wav", "transcript.txt", "context.json")

#: CN-CVS 源视频帧率（`ss == video_frame_ss / 25`）
_SOURCE_FPS = 25

#: 空转写判定阈值：源 txt 0 字节 / 仅换行（全量核实：209 个空转写均满足）
_EMPTY_TRANSCRIPT_MAX_BYTES = 1

#: 训练窗口口径（B3-16/B3-30：90 帧 @30fps、stride 45，仅用于清单统计）
_WINDOW_SEQ_LEN = 90
_WINDOW_STRIDE = 45
_TARGET_FPS = 30


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _clip_id(id_prefix: str, spkid: str, videoid: str, uttid: str) -> str:
    """拼接 clip_id（N-5）。"""
    return f"{id_prefix}_{spkid}_{videoid}_{uttid}"


def _count_windows(t_seconds: float) -> int:
    """按训练窗口口径估算 clip 的窗口数（仅用于清单统计，非训练契约实现）。"""
    total = round(t_seconds * _TARGET_FPS)
    if total < _WINDOW_SEQ_LEN:
        return 1
    starts = list(range(0, total - _WINDOW_SEQ_LEN + 1, _WINDOW_STRIDE))
    tail = total - _WINDOW_SEQ_LEN
    tail_aligned = tail - tail % 3
    if tail_aligned not in starts:
        starts.append(tail_aligned)
    return len(starts)


def _probe_media_ok(path: Path, timeout: float, *, require_audio: bool) -> bool:
    """ffprobe 校验媒体：可打开、时长 > 0、存在所需流（E-9 语义）。

    Args:
        path: 源媒体路径。
        timeout: 单条 ffprobe 超时（秒）。
        require_audio: True 时要求音频流（wav）；False 时要求视频流
            （CN-CVS mp4 无音轨，是官方规格，不作失败条件）。

    Returns:
        True 表示容器可读且满足流/时长要求。
    """
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    try:
        info = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return False
    duration = info.get("format", {}).get("duration")
    try:
        if duration is None or float(duration) <= 0.0:
            return False
    except (TypeError, ValueError):
        return False
    codec_types = [s.get("codec_type") for s in info.get("streams", [])]
    wanted = "audio" if require_audio else "video"
    return wanted in codec_types


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipRecord:
    """源树中的一个片段（已按 (videoid, uttid) 去重）。"""

    spkid: str
    videoid: str
    uttid: str
    ss: float
    t: float
    video_frame_ss: int
    video_frame_ed: int
    transcript: str

    @property
    def stem(self) -> str:
        """源文件主干名 `{spkid}_{videoid}_{uttid}`。"""
        return f"{self.spkid}_{self.videoid}_{self.uttid}"


@dataclass(frozen=True)
class SpeakerData:
    """单个说话人的源数据（clip 已按 (videoid, ss) 升序）。"""

    spkid: str
    clips: tuple[ClipRecord, ...]
    usable_seconds: float
    empty_clips: int
    empty_seconds: float
    released_urls: dict[str, str]
    metadata_urls: dict[str, str]


@dataclass(frozen=True)
class SpeakerSelection:
    """选人结果（N-2 规则输出）。"""

    spkid: str
    split: str
    usable_seconds: float
    selected_seconds: float
    clips: tuple[ClipRecord, ...]


@dataclass(frozen=True)
class ImportRow:
    """一条待导入记录（clip + 派生文本）。"""

    clip_id: str
    clip: ClipRecord
    context_text: str


# ---------------------------------------------------------------------------
# 导入器
# ---------------------------------------------------------------------------


class CnCvsImporter:
    """CN-CVS/Speech 整理器：源说话人树 → data/raw 契约目录。"""

    def __init__(self, cfg: DictConfig) -> None:
        """存储配置并校验关键值。

        Args:
            cfg: pipeline 配置的 cncvs 节。
        """
        self._source_root = Path(str(cfg.get("source_root", "")))
        self._metadata_root = Path(str(cfg.get("metadata_root", "")))
        self._output_dir = Path(str(cfg.get("output_dir", "")))
        self._manifest_path = Path(
            str(cfg.get("manifest_path", f"data/cn-cvs/{_MANIFEST_FILENAME}"))
        )
        self._report_path = Path(
            str(cfg.get("report_path", f"data/cn-cvs/{_REPORT_FILENAME}"))
        )
        self._id_prefix = str(cfg.get("id_prefix", "cncvs"))
        self._target_hours = float(cfg.get("target_hours", 10.0))
        self._selection_rule = str(cfg.get("selection_rule", _RULE_VERSION))
        self._quota_seconds = float(cfg.get("quota_seconds", 300.0))
        self._min_usable_seconds = float(cfg.get("min_usable_seconds", 300.0))
        self._context_neighbors = int(cfg.get("context_neighbors", 2))
        self._media_check = bool(cfg.get("media_check", True))
        self._force = bool(cfg.get("force", False))
        self._workers = int(cfg.get("ffprobe_workers", 8))
        self._timeout = float(cfg.get("ffprobe_timeout", 10.0))

        for name, value in (
            ("source_root", self._source_root),
            ("metadata_root", self._metadata_root),
            ("output_dir", self._output_dir),
            ("manifest_path", self._manifest_path),
            ("report_path", self._report_path),
        ):
            if not str(value):
                raise CnCvsImportError(f"配置缺少 cncvs.{name}")
        if not _ID_RE.fullmatch(self._id_prefix):
            raise CnCvsImportError(
                f"id_prefix 必须匹配 [A-Za-z0-9_]+，当前: {self._id_prefix!r}"
            )
        if self._selection_rule != _RULE_VERSION:
            raise CnCvsImportError(
                f"未实现的选人规则: {self._selection_rule!r}（当前支持 {_RULE_VERSION}）"
            )
        if self._target_hours <= 0:
            raise CnCvsImportError(f"target_hours 必须 > 0，当前: {self._target_hours}")
        if self._quota_seconds <= 0:
            raise CnCvsImportError(
                f"quota_seconds 必须 > 0，当前: {self._quota_seconds}"
            )
        if self._min_usable_seconds < 0:
            raise CnCvsImportError(
                f"min_usable_seconds 必须 >= 0，当前: {self._min_usable_seconds}"
            )
        if self._context_neighbors < 0:
            raise CnCvsImportError(
                f"context_neighbors 必须 >= 0，当前: {self._context_neighbors}"
            )
        if self._workers < 1:
            raise CnCvsImportError(f"ffprobe_workers 必须 >= 1，当前: {self._workers}")
        if self._timeout <= 0:
            raise CnCvsImportError(f"ffprobe_timeout 必须 > 0，当前: {self._timeout}")

    # ---- 主流程 -----------------------------------------------------------

    def run(
        self,
        dry_run: bool = False,
        *,
        rebuild_selection: bool = False,
    ) -> dict[str, Any]:
        """执行导入（预检 → 选人 → 分类 → 探针 → 导入 → 清单 + 报告）。

        Args:
            dry_run: True 时不写任何文件、不改任何目录（ffprobe 为只读）。
            rebuild_selection: True 时忽略已有清单，强制按规则重算选人。

        Returns:
            报告 dict；dry_run 时清单/报告均不入盘。
        """
        speakers = self._scan_speakers()
        speakers_by_id = {s.spkid: s for s in speakers}
        selection, selection_source = self._resolve_selection(
            speakers, rebuild=rebuild_selection
        )
        rows = self._build_rows(speakers, selection)

        pending, skipped, mismatch, warnings = self._classify(rows)
        created = 0
        failed = 0
        errors: list[dict[str, str]] = []

        for row in mismatch:
            failed += 1
            errors.append(
                {
                    "clip_id": row.clip_id,
                    "source": row.clip.stem,
                    "reason": "目标产物不完整或内容不一致（使用 --force 重建）",
                }
            )

        if dry_run:
            created = len(pending)
        else:
            todo = pending
            if self._media_check:
                corrupt = self._probe_pending(todo)
                for row in todo:
                    if row.clip_id in corrupt:
                        failed += 1
                        errors.append(
                            {
                                "clip_id": row.clip_id,
                                "source": row.clip.stem,
                                "reason": "corrupt: ffprobe 校验失败"
                                "（不可解码/时长无效/流缺失）",
                            }
                        )
                todo = [row for row in todo if row.clip_id not in corrupt]

            for row in tqdm(todo, desc="导入", disable=not todo):
                try:
                    self._import_row(row)
                    created += 1
                except Exception as e:  # noqa: BLE001 - 单条错误隔离进报告
                    failed += 1
                    errors.append(
                        {
                            "clip_id": row.clip_id,
                            "source": row.clip.stem,
                            "reason": f"{type(e).__name__}: {e}",
                        }
                    )
                warnings.extend(self._inode_warnings(row))

        manifest = self._build_manifest(selection, speakers)
        report: dict[str, Any] = {
            "source_root": str(self._source_root),
            "output_dir": str(self._output_dir),
            "manifest_path": str(self._manifest_path),
            "rule": self._selection_rule,
            "selection_source": selection_source,
            "target_hours": self._target_hours,
            "quota_seconds": self._quota_seconds,
            "min_usable_seconds": self._min_usable_seconds,
            "dry_run": dry_run,
            "total_speakers": len(selection),
            "total_clips": sum(len(s.clips) for s in selection),
            "total_hours": round(
                sum(s.selected_seconds for s in selection) / 3600.0, 2
            ),
            "created": created,
            "skipped": skipped,
            "failed": failed,
            "empty_transcript_skipped": sum(
                speakers_by_id[s.spkid].empty_clips for s in selection
            ),
            "media_inode_warnings": len(warnings),
            "split_stats": manifest["splits"],
            "errors": errors,
        }
        if not dry_run:
            self._write_json(self._manifest_path, manifest)
            self._write_json(self._report_path, report)
        return report

    # ---- 源树扫描与预检 ---------------------------------------------------

    def _scan_speakers(self) -> list[SpeakerData]:
        """扫描 source_root 并做预检（fail-fast）。

        Returns:
            说话人列表（按 spkid 升序）。

        Raises:
            CnCvsImportError: 目录结构缺失、模态文件集合与 metadata JSON 不一致、
                官方 metadata JSON 缺失。
        """
        if not self._source_root.is_dir():
            raise CnCvsImportError(f"source_root 不存在: {self._source_root}")
        if not self._metadata_root.is_dir():
            raise CnCvsImportError(f"metadata_root 不存在: {self._metadata_root}")

        speakers: list[SpeakerData] = []
        problems: list[str] = []
        for spkdir in sorted(p for p in self._source_root.iterdir() if p.is_dir()):
            spkid = spkdir.name
            missing_dirs = [
                name for name, _suffix in _MODALITIES if not (spkdir / name).is_dir()
            ]
            if missing_dirs:
                problems.append(f"{spkid}: 缺少模态目录 {missing_dirs}")
                continue

            expected = self._read_uttlist(spkdir, spkid, problems)
            if expected is None:
                continue
            local_problems: list[str] = []
            for name, suffix in _MODALITIES:
                actual = self._scan_modality(spkdir / name, spkid, suffix)
                if actual != set(expected):
                    local_problems.append(
                        f"{spkid}/{name}: 文件集合与 metadata JSON 不一致"
                        f"（多 {len(actual - set(expected))} / 少 "
                        f"{len(set(expected) - actual)}）"
                    )
            if local_problems:
                problems.extend(local_problems)
                continue

            metadata_urls = self._read_metadata_urls(spkid)
            speakers.append(
                self._build_speaker_data(spkdir, spkid, expected, metadata_urls)
            )

        if problems:
            preview = "\n".join(problems[:20])
            raise CnCvsImportError(
                f"预检发现 {len(problems)} 个问题（前 20）:\n{preview}"
            )
        if not speakers:
            raise CnCvsImportError(f"source_root 下没有说话人目录: {self._source_root}")
        logger.info("扫描到 %d 个说话人", len(speakers))
        return speakers

    def _read_uttlist(
        self, spkdir: Path, spkid: str, problems: list[str]
    ) -> dict[str, tuple[str, str, float, float, int, int]] | None:
        """读取说话人 JSON，返回去重后的 `{videoid}_{uttid}` → 元数据映射。"""
        json_path = spkdir / f"{spkid}.json"
        if not json_path.is_file():
            problems.append(f"{spkid}: 缺少说话人 JSON {json_path.name}")
            return None
        try:
            records = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            problems.append(f"{spkid}: 说话人 JSON 无法解析（{e}）")
            return None
        if not isinstance(records, list):
            problems.append(f"{spkid}: 说话人 JSON 顶层不是列表")
            return None

        expected: dict[str, tuple[str, str, float, float, int, int]] = {}
        for record in records:
            videoid = str(record.get("videoid", ""))
            for utt in record.get("uttlist", []):
                key = f"{videoid}_{utt['uttid']}"
                if key in expected:
                    continue  # s00841 型重复记录：同一 (videoid, uttid) 只保留一次
                expected[key] = (
                    videoid,
                    str(utt["uttid"]),
                    float(utt["ss"]),
                    float(utt["t"]),
                    int(utt["video_frame_ss"]),
                    int(utt["video_frame_ed"]),
                )
        return expected

    @staticmethod
    def _scan_modality(directory: Path, spkid: str, suffix: str) -> set[str]:
        """扫描单模态目录，返回去掉 `{spkid}_` 前缀与后缀的集合。"""
        prefix = f"{spkid}_"
        names: set[str] = set()
        for entry in os.scandir(directory):
            name = entry.name
            if not name.endswith(suffix):
                continue
            stem = name[: -len(suffix)]
            names.add(stem[len(prefix) :] if stem.startswith(prefix) else stem)
        return names

    def _read_metadata_urls(self, spkid: str) -> dict[str, str]:
        """读取官方 metadata 的 `videoid → videourl`（duplicate 取首次出现）。"""
        path = self._metadata_root / "speech" / "data" / spkid / f"{spkid}.json"
        if not path.is_file():
            raise CnCvsImportError(f"官方 metadata JSON 缺失: {path}")
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise CnCvsImportError(f"官方 metadata JSON 无法解析: {path}（{e}）") from e
        urls: dict[str, str] = {}
        for record in records:
            videoid = str(record.get("videoid", ""))
            urls.setdefault(videoid, str(record.get("videourl", "")))
        return urls

    def _build_speaker_data(
        self,
        spkdir: Path,
        spkid: str,
        expected: dict[str, tuple[str, str, float, float, int, int]],
        metadata_urls: dict[str, str],
    ) -> SpeakerData:
        """读取该说话人全部 clip 的转写，切分可用 / 空转写两部分。"""
        clips: list[ClipRecord] = []
        empty_clips = 0
        empty_seconds = 0.0
        for videoid, uttid, ss, t, frame_ss, frame_ed in expected.values():
            txt_path = spkdir / "txt" / f"{spkid}_{videoid}_{uttid}.txt"
            try:
                size = txt_path.stat().st_size
            except OSError as e:
                raise CnCvsImportError(f"transcript 缺失或不可读: {txt_path}") from e
            if size <= _EMPTY_TRANSCRIPT_MAX_BYTES:
                empty_clips += 1
                empty_seconds += t
                continue
            transcript = self._read_transcript(txt_path)
            if not transcript:
                empty_clips += 1
                empty_seconds += t
                continue
            clips.append(
                ClipRecord(
                    spkid=spkid,
                    videoid=videoid,
                    uttid=uttid,
                    ss=ss,
                    t=t,
                    video_frame_ss=frame_ss,
                    video_frame_ed=frame_ed,
                    transcript=transcript,
                )
            )
        clips.sort(key=lambda c: (c.videoid, c.ss, c.uttid))
        released_urls = self._read_released_urls(spkdir, spkid)
        return SpeakerData(
            spkid=spkid,
            clips=tuple(clips),
            usable_seconds=sum(c.t for c in clips),
            empty_clips=empty_clips,
            empty_seconds=empty_seconds,
            released_urls=released_urls,
            metadata_urls=metadata_urls,
        )

    @staticmethod
    def _read_transcript(path: Path) -> str:
        """读取源 txt 第一行并 strip（第二行是拼音，不进入 transcript.txt）。"""
        try:
            with path.open("r", encoding="utf-8") as handle:
                return handle.readline().strip()
        except OSError as e:
            raise CnCvsImportError(f"transcript 不可读: {path}") from e

    @staticmethod
    def _read_released_urls(spkdir: Path, spkid: str) -> dict[str, str]:
        """读取落盘版说话人 JSON 的 `videoid → videourl`（N-8 溯源字段）。"""
        records = json.loads((spkdir / f"{spkid}.json").read_text(encoding="utf-8"))
        urls: dict[str, str] = {}
        for record in records:
            videoid = str(record.get("videoid", ""))
            urls.setdefault(videoid, str(record.get("videourl", "")))
        return urls

    # ---- 选人（N-2 / N-10） ----------------------------------------------

    def _resolve_selection(
        self, speakers: list[SpeakerData], *, rebuild: bool
    ) -> tuple[list[SpeakerSelection], str]:
        """读取已有清单或按规则重算选人结果。"""
        if not rebuild:
            reused = self._load_selection_from_manifest(speakers)
            if reused is not None:
                logger.info("复用已有清单的选人结果: %s", self._manifest_path)
                return reused, "manifest"
        return self._select_speakers(speakers), "computed"

    def _load_selection_from_manifest(
        self, speakers: list[SpeakerData]
    ) -> list[SpeakerSelection] | None:
        """从清单复用选人结果（规则/参数一致才复用）。"""
        if not self._manifest_path.is_file():
            return None
        try:
            manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        params = manifest.get("params", {})
        same = (
            manifest.get("rule") == self._selection_rule
            and params.get("target_hours") == self._target_hours
            and params.get("quota_seconds") == self._quota_seconds
            and params.get("min_usable_seconds") == self._min_usable_seconds
            and manifest.get("source_root") == str(self._source_root)
        )
        if not same:
            logger.info("清单参数与当前配置不一致，重新计算选人")
            return None

        by_id = {s.spkid: s for s in speakers}
        selection: list[SpeakerSelection] = []
        for entry in manifest.get("speakers", []):
            spkid = str(entry.get("spkid", ""))
            speaker = by_id.get(spkid)
            if speaker is None:
                logger.info("清单中的说话人 %s 已不在源树，重新计算选人", spkid)
                return None
            # ⚠️ 必须按 (videoid, uttid) 匹配：多源视频说话人的 uttid 会从 00001 重新计数
            wanted = {
                (str(c.get("videoid")), str(c.get("uttid")))
                for c in entry.get("clips", [])
            }
            clips = tuple(c for c in speaker.clips if (c.videoid, c.uttid) in wanted)
            if len(clips) != len(wanted):
                logger.info("清单与源树的 clip 集合不一致（%s），重新计算选人", spkid)
                return None
            selection.append(
                SpeakerSelection(
                    spkid=spkid,
                    split=str(entry.get("split", "train")),
                    usable_seconds=float(entry.get("usable_seconds", 0.0)),
                    selected_seconds=float(entry.get("selected_seconds", 0.0)),
                    clips=clips,
                )
            )
        return selection or None

    def _select_speakers(self, speakers: list[SpeakerData]) -> list[SpeakerSelection]:
        """按 cncvs-speech-v1 规则选人（N-2）并分配 split（N-10）。"""
        pool = [s for s in speakers if s.usable_seconds >= self._min_usable_seconds]
        pool.sort(key=lambda s: hashlib.md5(s.spkid.encode("utf-8")).hexdigest())
        target_seconds = self._target_hours * 3600.0

        selected: list[tuple[SpeakerData, tuple[ClipRecord, ...], float]] = []
        total = 0.0
        for speaker in pool:
            picked: list[ClipRecord] = []
            picked_seconds = 0.0
            for clip in speaker.clips:
                if picked_seconds + clip.t > self._quota_seconds:
                    break
                picked.append(clip)
                picked_seconds += clip.t
            if not picked:
                continue
            selected.append((speaker, tuple(picked), picked_seconds))
            total += picked_seconds
            if total >= target_seconds:
                break

        ordered = sorted(selected, key=lambda item: item[0].spkid)
        splits = {
            item[0].spkid: self._split_for(index) for index, item in enumerate(ordered)
        }
        return [
            SpeakerSelection(
                spkid=speaker.spkid,
                split=splits[speaker.spkid],
                usable_seconds=speaker.usable_seconds,
                selected_seconds=picked_seconds,
                clips=picked,
            )
            for speaker, picked, picked_seconds in selected
        ]

    @staticmethod
    def _split_for(index: int) -> str:
        """N-10：按 spkid 升序的序号做 80/10/10 划分（余 8 → val，余 9 → test）。"""
        if index % 10 == 8:
            return "val"
        if index % 10 == 9:
            return "test"
        return "train"

    # ---- 行构造（context.json，N-7） --------------------------------------

    def _build_rows(
        self, speakers: list[SpeakerData], selection: list[SpeakerSelection]
    ) -> list[ImportRow]:
        """构造导入行：clip + 同源 ±N 句上下文（N-7）。"""
        by_id = {s.spkid: s for s in speakers}
        rows: list[ImportRow] = []
        for entry in selection:
            speaker = by_id[entry.spkid]
            by_video: dict[str, list[ClipRecord]] = {}
            for clip in speaker.clips:
                by_video.setdefault(clip.videoid, []).append(clip)
            for clip in entry.clips:
                rows.append(
                    ImportRow(
                        clip_id=_clip_id(
                            self._id_prefix, clip.spkid, clip.videoid, clip.uttid
                        ),
                        clip=clip,
                        context_text=self._render_context(
                            by_video.get(clip.videoid, []), clip
                        ),
                    )
                )
        return rows

    def _render_context(self, siblings: list[ClipRecord], clip: ClipRecord) -> str:
        """渲染 `context.json`（dialogue_context 取同源 ±N 句，character_overview 留空）。"""
        index = next((i for i, c in enumerate(siblings) if c.uttid == clip.uttid), None)
        if index is None:
            raise CnCvsImportError(f"同源 clip 列表缺少自身（源树异常）: {clip.stem}")
        lines: list[str] = []
        for offset in range(self._context_neighbors, 0, -1):
            if index - offset >= 0:
                lines.append(f"【前{offset}】{siblings[index - offset].transcript}")
        for offset in range(1, self._context_neighbors + 1):
            if index + offset < len(siblings):
                lines.append(f"【后{offset}】{siblings[index + offset].transcript}")
        document = {
            "current_line": clip.transcript,
            "dialogue_context": "\n".join(lines),
            "character_overview": "",
        }
        return json.dumps(document, ensure_ascii=False, indent=2)

    # ---- 分类 / 探针 / 导入 ----------------------------------------------

    def _classify(
        self, rows: list[ImportRow]
    ) -> tuple[list[ImportRow], int, list[ImportRow], list[dict[str, str]]]:
        """按目标产物状态分类：pending、skipped、mismatch、WARNING。"""
        pending: list[ImportRow] = []
        mismatch: list[ImportRow] = []
        warnings: list[dict[str, str]] = []
        skipped = 0
        for row in rows:
            dst = self._output_dir / row.clip_id
            complete = all((dst / name).is_file() for name in _PRODUCTS)
            any_present = dst.exists()
            if complete and not self._force:
                local_transcript = (
                    (dst / "transcript.txt").read_text(encoding="utf-8").strip()
                )
                local_context = (
                    (dst / "context.json").read_text(encoding="utf-8").strip()
                )
                if (
                    local_transcript == row.clip.transcript.strip()
                    and local_context == row.context_text.strip()
                ):
                    skipped += 1
                    warnings.extend(self._inode_warnings(row))
                    continue
                mismatch.append(row)
                continue
            if any_present and not self._force:
                mismatch.append(row)
                continue
            pending.append(row)
        return pending, skipped, mismatch, warnings

    def _probe_pending(self, rows: list[ImportRow]) -> set[str]:
        """并行 ffprobe 待导入行；返回校验失败的 clip_id 集合。"""
        targets: list[tuple[str, Path, bool]] = []
        for row in rows:
            targets.append((row.clip_id, self._source_path(row.clip, "video"), False))
            targets.append((row.clip_id, self._source_path(row.clip, "audio"), True))
        bad: set[str] = set()
        with ThreadPoolExecutor(max_workers=self._workers) as pool:
            futures = {
                pool.submit(
                    _probe_media_ok, path, self._timeout, require_audio=req
                ): cid
                for cid, path, req in targets
            }
            for future, cid in futures.items():
                try:
                    ok = future.result()
                except Exception:  # noqa: BLE001 - 探针异常按失败处理
                    ok = False
                if not ok:
                    bad.add(cid)
        return bad

    def _import_row(self, row: ImportRow) -> None:
        """导入单条：建目录、硬链接媒体、写 transcript.txt + context.json。

        零删除（N-11/E-8）：--force 只覆盖本 clip 的 4 个产物；失败保留已建
        部分产物（重跑 error + --force 自愈）；仅清理本工具命名空间的临时文件。
        """
        dst = self._output_dir / row.clip_id
        dst.mkdir(parents=True, exist_ok=True)
        for tmp in dst.glob(f"*{_TMP_SUFFIX}"):
            try:
                tmp.unlink()
            except OSError:
                pass

        tmp_files: list[Path] = []
        try:
            for name, source in (
                ("video.mp4", self._source_path(row.clip, "video")),
                ("audio.wav", self._source_path(row.clip, "audio")),
            ):
                tmp = dst / f".{name}{_TMP_SUFFIX}"
                os.link(str(source), str(tmp))
                tmp_files.append(tmp)
                os.replace(str(tmp), str(dst / name))

            for name, content in (
                ("transcript.txt", row.clip.transcript),
                ("context.json", row.context_text),
            ):
                tmp = dst / f".{name}{_TMP_SUFFIX}"
                tmp.write_text(content, encoding="utf-8")
                tmp_files.append(tmp)
                os.replace(str(tmp), str(dst / name))
        except Exception:
            for tmp in tmp_files:
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass
            raise

    def _source_path(self, clip: ClipRecord, modality: str) -> Path:
        """源媒体路径（modality ∈ {video, audio, txt}）。"""
        suffix = {"video": ".mp4", "audio": ".wav", "txt": ".txt"}[modality]
        return self._source_root / clip.spkid / modality / f"{clip.stem}{suffix}"

    def _inode_warnings(self, row: ImportRow) -> list[dict[str, str]]:
        """校验媒体硬链接 inode；不一致只记 WARNING（N-11，不阻塞不删除）。"""
        warnings: list[dict[str, str]] = []
        dst = self._output_dir / row.clip_id
        for name, modality in (("video.mp4", "video"), ("audio.wav", "audio")):
            local = dst / name
            if not local.is_file():
                continue
            try:
                local_stat = local.stat()
                source_stat = self._source_path(row.clip, modality).stat()
            except OSError:
                continue
            if (local_stat.st_dev, local_stat.st_ino) != (
                source_stat.st_dev,
                source_stat.st_ino,
            ):
                warnings.append(
                    {
                        "clip_id": row.clip_id,
                        "reason": f"{name} 与源文件 inode 不一致（可能是拷贝副本）",
                    }
                )
        return warnings

    # ---- 清单与报告 -------------------------------------------------------

    def _build_manifest(
        self,
        selection: list[SpeakerSelection],
        speakers: list[SpeakerData],
    ) -> dict[str, Any]:
        """构造集中清单（N-8 = 方案 B，§5.4 schema）。"""
        by_id = {s.spkid: s for s in speakers}
        split_stats: dict[str, dict[str, Any]] = {}
        speaker_entries: list[dict[str, Any]] = []
        sources: dict[str, dict[str, str]] = {}
        total_seconds = 0.0
        total_windows = 0
        for entry in selection:
            speaker = by_id[entry.spkid]
            split = split_stats.setdefault(
                entry.split, {"speakers": 0, "clips": 0, "seconds": 0.0, "windows": 0}
            )
            clips: list[dict[str, Any]] = []
            for clip in entry.clips:
                clip_id = _clip_id(
                    self._id_prefix, clip.spkid, clip.videoid, clip.uttid
                )
                clips.append(
                    {
                        "clip_id": clip_id,
                        "videoid": clip.videoid,
                        "uttid": clip.uttid,
                        "ss": clip.ss,
                        "t": clip.t,
                        "video_frame_ss": clip.video_frame_ss,
                        "video_frame_ed": clip.video_frame_ed,
                        "source_fps": _SOURCE_FPS,
                    }
                )
                key = f"{clip.spkid}_{clip.videoid}"
                sources.setdefault(
                    key,
                    {
                        "videourl_released": speaker.released_urls.get(
                            clip.videoid, ""
                        ),
                        "videourl_metadata": speaker.metadata_urls.get(
                            clip.videoid, ""
                        ),
                    },
                )
            windows = sum(_count_windows(c.t) for c in entry.clips)
            speaker_entries.append(
                {
                    "spkid": entry.spkid,
                    "split": entry.split,
                    "usable_seconds": round(entry.usable_seconds, 3),
                    "selected_seconds": round(entry.selected_seconds, 3),
                    "clips": clips,
                }
            )
            split["speakers"] += 1
            split["clips"] += len(entry.clips)
            split["seconds"] += entry.selected_seconds
            split["windows"] += windows
            total_seconds += entry.selected_seconds
            total_windows += windows

        splits = {
            name: {
                "speakers": stats["speakers"],
                "clips": stats["clips"],
                "hours": round(stats["seconds"] / 3600.0, 2),
                "windows": stats["windows"],
            }
            for name, stats in sorted(split_stats.items())
        }
        return {
            "rule": self._selection_rule,
            "source_root": str(self._source_root),
            "metadata_root": str(self._metadata_root),
            "params": {
                "target_hours": self._target_hours,
                "quota_seconds": self._quota_seconds,
                "min_usable_seconds": self._min_usable_seconds,
                "context_neighbors": self._context_neighbors,
            },
            "totals": {
                "speakers": len(selection),
                "clips": sum(len(s.clips) for s in selection),
                "seconds": round(total_seconds, 3),
                "hours": round(total_seconds / 3600.0, 2),
                "windows": total_windows,
            },
            "splits": splits,
            "sources": {key: sources[key] for key in sorted(sources)},
            "speakers": speaker_entries,
        }

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        """固定键序写入 JSON（重跑字节一致）。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CN-CVS/Speech 导入：逐句片段 + 独立语音 → data/raw/{clip_id}/",
    )
    parser.add_argument(
        "--cfg",
        default="configs/pipeline/default.yaml",
        help="管线配置文件路径",
    )
    parser.add_argument("--source_root", default=None, help="CN-CVS/Speech 源根目录")
    parser.add_argument("--metadata_root", default=None, help="官方 metadata 根目录")
    parser.add_argument(
        "--output_dir", default=None, help="输出根目录（默认: data/raw）"
    )
    parser.add_argument("--manifest_path", default=None, help="集中清单输出路径")
    parser.add_argument("--id_prefix", default=None, help="clip_id 数据集前缀")
    parser.add_argument(
        "--target_hours", default=None, type=float, help="选人目标时长（小时）"
    )
    parser.add_argument(
        "--rebuild-selection",
        action="store_true",
        help="忽略已有清单，强制按规则重算选人",
    )
    parser.add_argument(
        "--no-media-check", action="store_true", help="跳过 ffprobe 媒体预检"
    )
    parser.add_argument("--force", action="store_true", help="重建已存在的完整产物")
    parser.add_argument("--dry-run", action="store_true", help="只读预演，不写文件")
    return parser


def main() -> None:
    """CLI 入口（G9: CLI 参数覆盖 YAML 默认值）。"""
    args = _build_cli_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not os.path.isfile(args.cfg):
        print(f"错误: 配置文件不存在: {args.cfg}", file=sys.stderr)
        sys.exit(1)
    cfg = OmegaConf.load(args.cfg)
    if "cncvs" not in cfg:
        print(f"错误: 配置文件缺少 cncvs 节: {args.cfg}", file=sys.stderr)
        sys.exit(1)
    cfg_dict = cast(dict[str, Any], OmegaConf.to_container(cfg.cncvs, resolve=True))
    cli_overrides = {
        "source_root": args.source_root,
        "metadata_root": args.metadata_root,
        "output_dir": args.output_dir,
        "manifest_path": args.manifest_path,
        "id_prefix": args.id_prefix,
        "target_hours": args.target_hours,
    }
    cfg_dict.update({k: v for k, v in cli_overrides.items() if v is not None})
    if args.no_media_check:
        cfg_dict["media_check"] = False
    if args.force:
        cfg_dict["force"] = True
    final_cfg = cast(DictConfig, OmegaConf.create(cfg_dict))

    try:
        report = CnCvsImporter(final_cfg).run(
            dry_run=args.dry_run, rebuild_selection=args.rebuild_selection
        )
    except CnCvsImportError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)

    prefix = "dry-run: 将创建" if args.dry_run else "完成:"
    print(
        f"{prefix} {report['created']}，跳过 {report['skipped']}，失败 "
        f"{report['failed']}，空转写跳过 {report['empty_transcript_skipped']}，"
        f"WARNING {report['media_inode_warnings']}"
    )
    print(
        f"选人: {report['total_speakers']} 说话人 / {report['total_clips']} clip / "
        f"{report['total_hours']}h（来源: {report['selection_source']}）"
    )
    for err in report["errors"][:10]:
        print(f"  [{err['clip_id']}] {err['reason']} ({err['source']})")
    if report["errors"]:
        print(
            f"错误明细: 共 {len(report['errors'])} 条，见 {report['manifest_path']} 同级报告"
        )
    sys.exit(1 if report["failed"] > 0 else 0)


if __name__ == "__main__":
    main()
