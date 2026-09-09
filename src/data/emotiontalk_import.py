"""EmotionTalk 导入器：四模态 JSON + wav + mp4 → data/raw/。

将 EmotionTalk 的 19,250 条 utterance（含四模态逐句标注与媒体）整理为
管线消费的 {clip_id}/ 目录：video.mp4 + audio.wav + transcript.txt +
labels.json。clip_id 采用「数据集前缀 + 来源 ID」溯源命名
（ADR 0005，E-3）：{id_prefix}_{组}_{场次}_{说话人}_{句号}。

行为要点（docs/plans/emotiontalk-import-plan.md，决策 E-1…E-9）：
  - video.mp4 / audio.wav 硬链接落盘（E-1/ADR 0006：audio.wav 为可选语音源，
    Etk mp4 音轨为静音占位）；transcript.txt 取自 Text JSON content，
    剥离全部 [...]/【...】 标记后 trim（E-4）。
  - labels.json 为四模态标注归一产物（E-2/E-5）：保留官方字段名、数值类型
    归一、内置官方 split（E-7，按录制组推导 + 15 组计数强校验）。
  - 零删除（E-8）：不清理 raw 根与其他数据集；--force 仅覆盖本 clip 的
    4 个产物；失败不回滚已建部分产物，由重跑 error + --force 自愈。
  - media_check：对待创建/--force 行并行 ffprobe（E-9 语义：mp4 不要求有效
    音轨，静音是 Etk 规格；wav 为真实语音源）。
  - 报告 JSON 写到 source_root 同目录 import_report.json。

Usage:
    # CLI
    python -m src.data.emotiontalk_import [--cfg configs/pipeline/default.yaml]

    # Python API
    from omegaconf import OmegaConf
    from src.data.emotiontalk_import import EmotionTalkImporter
    cfg = OmegaConf.load("configs/pipeline/default.yaml")
    report = EmotionTalkImporter(cfg.emotiontalk).run()
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class EmotionTalkImportError(Exception):
    """EmotionTalk 导入过程中不可恢复的错误（预检 fail-fast）。"""


class _RowError(Exception):
    """单条数据错误（隔离进报告，不中断整批）。"""


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")
_REPORT_FILENAME = "import_report.json"
_MARKER_RE = re.compile(r"\[[^\]]*\]|【[^】]*】")
_ANNOTATOR_KEYS = ("A", "B", "C", "D", "E")

# E-7：官方划分按录制组推导（README 统计实测一致，2026-09-05）
_VAL_GROUPS = frozenset({"G00001", "G00012"})
_TEST_GROUPS = frozenset({"G00003", "G00015"})

# E-7：15 组预期 utterance 计数（fail-fast 强校验基准）
_GROUP_EXPECTED_COUNTS: dict[str, int] = {
    "G00001": 840,
    "G00002": 903,
    "G00003": 793,
    "G00004": 1429,
    "G00005": 1055,
    "G00006": 1573,
    "G00007": 1813,
    "G00008": 1608,
    "G00009": 1648,
    "G00010": 1368,
    "G00011": 1154,
    "G00012": 1068,
    "G00013": 1383,
    "G00014": 1479,
    "G00015": 1136,
}

# 模态 → 源目录名（source_root 下）
_MODALITY_DIRS = {
    "text": "Text/json",
    "audio": "Audio/json",
    "video": "Video/json",
    "multimodal": "Multimodal/json",
}


def _derive_split(group: str) -> str:
    """按录制组推导官方划分（E-7）。"""
    if group in _VAL_GROUPS:
        return "val"
    if group in _TEST_GROUPS:
        return "test"
    return "train"


def _clean_transcript(content: str) -> str:
    """剥离转录中的全部非言语/重叠标记后 trim（E-4）。"""
    return _MARKER_RE.sub("", content).strip()


def _to_int(value: Any, field: str) -> int:
    """数值归一：Confidence_degree / Continuous_label → int。"""
    try:
        return int(value)
    except (TypeError, ValueError) as e:
        raise _RowError(f"字段 {field} 无法归一为 int: {value!r}") from e


def _to_float(value: Any, field: str) -> float:
    """数值归一：时间戳 / Continuous label_result → float。"""
    try:
        return float(value)
    except (TypeError, ValueError) as e:
        raise _RowError(f"字段 {field} 无法归一为 float: {value!r}") from e


# ---------------------------------------------------------------------------
# ffprobe 探针（media_check，E-9 语义）
# ---------------------------------------------------------------------------


def _probe_media_ok(path: Path, timeout: float, *, require_audio: bool = False) -> bool:
    """ffprobe 校验媒体：可打开、时长 > 0；按需要求存在音频流。

    Args:
        path: 源媒体路径。
        timeout: 单条 ffprobe 超时（秒）。
        require_audio: True 时要求存在音频流（wav）；False 时仅要求
            存在视频流（Etk mp4 静音音轨不计入，静音是官方规格）。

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
# 导入器
# ---------------------------------------------------------------------------


class EmotionTalkImporter:
    """EmotionTalk 整理器：四模态 JSON + 媒体 → data/raw 契约目录。"""

    def __init__(self, cfg: DictConfig) -> None:
        """存储配置并校验关键值。

        Args:
            cfg: pipeline 配置的 emotiontalk 节。
        """
        self._source_root = Path(str(cfg.get("source_root", "")))
        self._output_dir = Path(str(cfg.get("output_dir", "")))
        self._id_prefix = str(cfg.get("id_prefix", "etk"))
        self._media_check = bool(cfg.get("media_check", True))
        self._force = bool(cfg.get("force", False))
        self._workers = int(cfg.get("ffprobe_workers", 8))
        self._timeout = float(cfg.get("ffprobe_timeout", 10.0))
        expected = cfg.get("expected_group_counts", None)
        self._expected_counts: dict[str, int] = (
            dict(expected) if expected is not None else dict(_GROUP_EXPECTED_COUNTS)
        )

        for name, value in (
            ("source_root", self._source_root),
            ("output_dir", self._output_dir),
        ):
            if not str(value):
                raise EmotionTalkImportError(f"配置缺少 emotiontalk.{name}")
        if not _ID_RE.fullmatch(self._id_prefix):
            raise EmotionTalkImportError(
                f"id_prefix 必须匹配 [A-Za-z0-9_]+，当前: {self._id_prefix!r}"
            )
        if self._workers < 1:
            raise EmotionTalkImportError(
                f"ffprobe_workers 必须 >= 1，当前: {self._workers}"
            )
        if self._timeout <= 0:
            raise EmotionTalkImportError(
                f"ffprobe_timeout 必须 > 0，当前: {self._timeout}"
            )

    # ---- 主流程 -----------------------------------------------------------

    def run(self, dry_run: bool = False) -> dict[str, Any]:
        """执行导入（预检 → 分类 → 探针 → 导入 → 报告）。

        Args:
            dry_run: True 时不写任何文件、不改任何目录（ffprobe 为只读）。

        Returns:
            报告 dict；dry_run 时报告不入盘，计数为“将执行”的计划值。
        """
        rows = self._scan_stems()
        self._preflight(rows)

        pending, skipped, mismatch, warnings = self._classify_rows(rows)
        corrupt = self._probe_pending(pending)

        created = 0
        failed = 0
        corrupt_skipped = 0
        errors: list[dict[str, str]] = []

        for row in mismatch:
            failed += 1
            errors.append(
                {
                    "clip_id": row["clip_id_out"],
                    "source": row["stem"],
                    "reason": "目标产物不完整或内容不一致（使用 --force 重建）",
                }
            )

        todo = [row for row in pending if row["clip_id_out"] not in corrupt]
        for row in tqdm(todo, desc="导入", disable=dry_run or not todo):
            if dry_run:
                created += 1
                continue
            try:
                self._import_row(row)
                created += 1
            except Exception as e:  # noqa: BLE001 - 单条错误隔离进报告
                failed += 1
                errors.append(
                    {
                        "clip_id": row["clip_id_out"],
                        "source": row["stem"],
                        "reason": f"{type(e).__name__}: {e}",
                    }
                )

        for row in pending:
            if row["clip_id_out"] in corrupt:
                corrupt_skipped += 1
                errors.append(
                    {
                        "clip_id": row["clip_id_out"],
                        "source": row["stem"],
                        "reason": "corrupt: ffprobe 校验失败（不可解码/时长无效/流缺失）",
                    }
                )

        group_counts = self._count_groups(rows)
        report: dict[str, Any] = {
            "source_root": str(self._source_root),
            "output_dir": str(self._output_dir),
            "total_rows": len(rows),
            "created": created,
            "skipped": skipped,
            "failed": failed,
            "corrupt_skipped": corrupt_skipped,
            "warnings": warnings,
            "group_counts": group_counts,
            "errors": errors,
        }
        if not dry_run:
            report_path = self._source_root / _REPORT_FILENAME
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return report

    # ---- 扫描与预检 -------------------------------------------------------

    def _scan_stems(self) -> list[dict[str, Any]]:
        """扫描 Audio/json 树，构造六文件齐备的 source 行（fail-fast）。"""
        audio_json_root = self._source_root / "Audio" / "json"
        if not audio_json_root.is_dir():
            raise EmotionTalkImportError(
                f"source_root 缺少 Audio/json 目录: {audio_json_root}"
            )

        rows: list[dict[str, Any]] = []
        for json_path in sorted(audio_json_root.rglob("*.json")):
            rel = json_path.relative_to(audio_json_root)
            stem = str(rel.with_suffix("")).replace(os.sep, "/")
            parts = stem.split("/")
            if len(parts) != 4:
                raise EmotionTalkImportError(
                    f"Audio/json 下出现非 4 层结构 JSON（{len(parts)} 段）: {stem}"
                )
            group, dialogue, speaker_dir, utterance = parts
            sources: dict[str, Path] = {
                "audio_json": json_path,
                "audio_wav": self._source_root / "Audio" / "wav" / f"{stem}.wav",
                "video_mp4": self._source_root / "Multimodal" / "mp4" / f"{stem}.mp4",
            }
            for modality, rel_dir in _MODALITY_DIRS.items():
                sources[f"{modality}_json"] = (
                    self._source_root / rel_dir / f"{stem}.json"
                )
            rows.append(
                {
                    "stem": stem,
                    "group": group,
                    "dialogue": dialogue,
                    "speaker_dir": speaker_dir,
                    "utterance": utterance,
                    "clip_id_out": f"{self._id_prefix}_{utterance}",
                    "sources": sources,
                }
            )

        missing: list[str] = []
        for row in rows:
            for name, path in row["sources"].items():
                if not path.is_file():
                    missing.append(f"{row['stem']} [{name}]: {path}")
        if missing:
            preview = "\n".join(missing[:20])
            raise EmotionTalkImportError(
                f"存在 {len(missing)} 个缺失媒体/标注文件（前 20）:\n{preview}"
            )
        return rows

    def _preflight(self, rows: list[dict[str, Any]]) -> None:
        """预检（fail-fast）：ID 合法/唯一、录制组计数符合官方推导。"""
        ids = [r["clip_id_out"] for r in rows]
        bad_ids = [i for i in ids if not _ID_RE.fullmatch(i)]
        if bad_ids:
            raise EmotionTalkImportError(
                f"生成 clip_id 非法（{bad_ids[:20]}…共 {len(bad_ids)}）"
            )
        seen: set[str] = set()
        dupes: list[str] = []
        for i in ids:
            if i in seen:
                dupes.append(i)
            else:
                seen.add(i)
        if dupes:
            raise EmotionTalkImportError(
                f"生成 clip_id 重复（{dupes[:20]}…共 {len(dupes)}），源树异常"
            )

        actual = self._count_groups(rows)
        for group, expected in sorted(self._expected_counts.items()):
            if actual.get(group, 0) != expected:
                raise EmotionTalkImportError(
                    f"录制组计数与官方划分不一致: {group} 实际 {actual.get(group, 0)}"
                    f"，预期 {expected}（源树不完整或已更新）"
                )

    @staticmethod
    def _count_groups(rows: list[dict[str, Any]]) -> dict[str, int]:
        """按录制组统计 utterance 数。"""
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["group"]] = counts.get(row["group"], 0) + 1
        return {k: counts[k] for k in sorted(counts)}

    # ---- 标注归一 ---------------------------------------------------------

    def _load_annotations(self, row: dict[str, Any]) -> dict[str, Any]:
        """读取四模态 JSON，归一为 labels 结构（E-5）。

        Returns:
            labels dict（含 clip_id/split/source/modalities/paragraphs/sourceAttr）。

        Raises:
            _RowError: 结构/类型/一致性校验失败。
        """
        sources = row["sources"]
        raw: dict[str, dict[str, Any]] = {}
        for modality in ("text", "audio", "video", "multimodal"):
            path = sources[f"{modality}_json"]
            try:
                raw[modality] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                raise _RowError(f"{modality} JSON 无法读取/解析: {path}") from e

        # speaker_id 一致性：四模态一致且等于说话人目录尾段
        speaker_ids = {
            raw[m].get("speaker_id") for m in ("text", "audio", "video", "multimodal")
        }
        if len(speaker_ids) != 1:
            raise _RowError(f"speaker_id 四模态不一致: {speaker_ids}")
        speaker_id = str(next(iter(speaker_ids)))
        dir_speaker = row["speaker_dir"].split("_")[-1]
        if speaker_id != dir_speaker:
            raise _RowError(
                f"speaker_id {speaker_id!r} 与目录 {row['speaker_dir']!r} 不一致"
            )

        modalities: dict[str, Any] = {}
        for modality in ("text", "audio", "video", "multimodal"):
            block = raw[modality]
            data = block.get("data")
            if not isinstance(data, dict) or set(data) != set(_ANNOTATOR_KEYS):
                raise _RowError(
                    f"{modality} data 缺少 5 名标注者 A~E: {sorted(data or {})}"
                )
            emotion_result = block.get("emotion_result")
            if not isinstance(emotion_result, str) or not emotion_result:
                raise _RowError(f"{modality} emotion_result 缺失或为空")

            annotators: dict[str, Any] = {}
            for key in _ANNOTATOR_KEYS:
                ann = data[key]
                if not isinstance(ann, dict):
                    raise _RowError(f"{modality} 标注者 {key} 非对象")
                emotion = ann.get("emotion")
                if not isinstance(emotion, str) or not emotion:
                    raise _RowError(f"{modality} 标注者 {key} emotion 缺失或为空")
                entry: dict[str, Any] = {
                    "emotion": emotion,
                    "Confidence_degree": _to_int(
                        ann.get("Confidence_degree"),
                        f"{modality}.data.{key}.Confidence_degree",
                    ),
                }
                if modality == "multimodal":
                    entry["Continuous_label"] = _to_int(
                        ann.get("Continuous_label"),
                        f"{modality}.data.{key}.Continuous_label",
                    )
                annotators[key] = entry

            modal_out: dict[str, Any] = {
                "emotion_result": emotion_result,
                "annotators": annotators,
            }
            if modality == "multimodal":
                modal_out["Continuous label_result"] = _to_float(
                    block.get("Continuous label_result"),
                    "multimodal.Continuous label_result",
                )
            modalities[modality] = modal_out

        audio = raw["audio"]
        paragraphs = audio.get("paragraphs")
        if not isinstance(paragraphs, dict):
            raise _RowError("audio paragraphs 缺失")
        paragraphs_out = {
            name: _to_float(paragraphs.get(name), f"paragraphs.{name}")
            for name in ("startTime", "endTime", "duration")
        }

        source_attr = audio.get("sourceAttr")
        if not isinstance(source_attr, dict):
            raise _RowError("audio sourceAttr 缺失")
        source_attr_out: dict[str, str] = {}
        for name in (
            "emo_cap",
            "spe_cap",
            "style_cap",
            "caption_1",
            "caption_2",
            "caption_3",
            "caption_4",
            "caption_5",
        ):
            value = source_attr.get(name)
            if not isinstance(value, str):
                raise _RowError(f"sourceAttr.{name} 缺失或非字符串")
            source_attr_out[name] = value

        stem = row["stem"]
        video_rel = f"Multimodal/mp4/{stem}.mp4"
        audio_rel = f"Audio/wav/{stem}.wav"
        return {
            "clip_id": row["clip_id_out"],
            "speaker_id": speaker_id,
            "split": _derive_split(row["group"]),
            "source": {
                "group": row["group"],
                "dialogue": row["dialogue"],
                "speaker_dir": row["speaker_dir"],
                "utterance": row["utterance"],
                "video": video_rel,
                "audio": audio_rel,
            },
            "modalities": modalities,
            "paragraphs": paragraphs_out,
            "sourceAttr": source_attr_out,
        }

    def _render_texts(self, row: dict[str, Any]) -> tuple[str, str, bool]:
        """渲染 transcript 与 labels 文本，并报告 Text↔Audio 转录差异（E-4）。

        Returns:
            (transcript_text, labels_text, transcript_diff)。
        """
        labels = self._load_annotations(row)
        text_content = json.loads(
            row["sources"]["text_json"].read_text(encoding="utf-8")
        ).get("content", "")
        audio_content = json.loads(
            row["sources"]["audio_json"].read_text(encoding="utf-8")
        ).get("content", "")
        transcript = _clean_transcript(str(text_content))
        audio_clean = _clean_transcript(str(audio_content))
        if not transcript:
            raise _RowError("transcript 清洗后为空（content 缺失或全为标记）")
        labels_text = json.dumps(labels, ensure_ascii=False, indent=2)
        return transcript, labels_text, transcript != audio_clean

    # ---- 分类 / 探针 / 导入 ----------------------------------------------

    def _classify_rows(
        self, rows: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]], list[dict[str, str]]]:
        """按目标产物状态分类：pending（创建/重建）、skipped、mismatch、warnings。"""
        pending: list[dict[str, Any]] = []
        mismatch: list[dict[str, Any]] = []
        warnings: list[dict[str, str]] = []
        skipped = 0
        for row in rows:
            dst = self._output_dir / row["clip_id_out"]
            product_names = (
                "video.mp4",
                "audio.wav",
                "transcript.txt",
                "labels.json",
            )
            present = [dst / name for name in product_names]
            complete = all(p.is_file() for p in present)
            any_present = any(p.exists() for p in present)

            if complete and not self._force:
                try:
                    transcript, labels_text, diff = self._render_texts(row)
                except _RowError:
                    # 源标注损坏：按 mismatch 处理，记 error 并提示 --force 无意义，
                    # 但源 JSON 不可用无法重建——直接进 mismatch 由导入报错。
                    mismatch.append(row)
                    continue
                local_transcript = (
                    (dst / "transcript.txt").read_text(encoding="utf-8").strip()
                )
                local_labels = (dst / "labels.json").read_text(encoding="utf-8").strip()
                if local_transcript == transcript and local_labels == labels_text:
                    skipped += 1
                    if diff:
                        warnings.append(
                            {
                                "clip_id": row["clip_id_out"],
                                "reason": "transcript_diff_text_audio",
                            }
                        )
                    continue
                # 内容不一致且未 --force → mismatch
                mismatch.append(row)
                continue

            if any_present and not self._force:
                mismatch.append(row)
                continue

            # 预取该行的 transcript 差异 WARNING（渲染校验也会提前暴露源损坏）
            try:
                _transcript, _labels_text, diff = self._render_texts(row)
                if diff:
                    warnings.append(
                        {
                            "clip_id": row["clip_id_out"],
                            "reason": "transcript_diff_text_audio",
                        }
                    )
            except _RowError:
                mismatch.append(row)
                continue
            pending.append(row)
        return pending, skipped, mismatch, warnings

    def _probe_pending(self, pending: list[dict[str, Any]]) -> set[str]:
        """对待创建/重建行并行 ffprobe，返回不合格 clip_id 集合（media_check）。"""
        if not self._media_check or not pending:
            return set()

        def _ok(row: dict[str, Any]) -> bool:
            return _probe_media_ok(
                row["sources"]["video_mp4"], self._timeout, require_audio=False
            ) and _probe_media_ok(
                row["sources"]["audio_wav"], self._timeout, require_audio=True
            )

        corrupt: set[str] = set()
        with ThreadPoolExecutor(max_workers=self._workers) as executor:
            futures = {executor.submit(_ok, row): row for row in pending}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    ok = future.result()
                except Exception:  # noqa: BLE001 - 探针异常按不合格处理
                    ok = False
                if not ok:
                    corrupt.add(row["clip_id_out"])
        return corrupt

    def _import_row(self, row: dict[str, Any]) -> None:
        """导入单条：建目录、硬链接媒体、写 transcript.txt + labels.json。

        零删除（E-8）：--force 仅覆盖本 clip 的 4 个产物；失败保留已建
        部分产物（重跑 error + --force 自愈）；仅清理本方法创建的 *.etk_tmp。
        """
        transcript, labels_text, _diff = self._render_texts(row)
        dst = self._output_dir / row["clip_id_out"]
        dst.mkdir(parents=True, exist_ok=True)

        # 清理本工具命名空间的崩溃残留临时文件（点隐藏文件，不影响其他数据）
        for tmp in dst.glob("*.etk_tmp"):
            try:
                tmp.unlink()
            except OSError:
                pass

        tmp_files: list[Path] = []
        try:
            for name, source in (
                ("video.mp4", row["sources"]["video_mp4"]),
                ("audio.wav", row["sources"]["audio_wav"]),
            ):
                tmp = dst / f".{name}.etk_tmp"
                os.link(str(source), str(tmp))
                tmp_files.append(tmp)
                os.replace(str(tmp), str(dst / name))

            for name, content in (
                ("transcript.txt", transcript),
                ("labels.json", labels_text),
            ):
                tmp = dst / f".{name}.etk_tmp"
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EmotionTalk 导入：四模态 JSON + 媒体 → data/raw/{clip_id}/",
    )
    parser.add_argument(
        "--cfg",
        default="configs/pipeline/default.yaml",
        help="管线配置文件路径",
    )
    parser.add_argument("--source_root", default=None, help="EmotionTalk 源根目录")
    parser.add_argument(
        "--output_dir", default=None, help="输出根目录（默认: data/raw）"
    )
    parser.add_argument("--id_prefix", default=None, help="clip_id 数据集前缀")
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
    if "emotiontalk" not in cfg:
        print(f"错误: 配置文件缺少 emotiontalk 节: {args.cfg}", file=sys.stderr)
        sys.exit(1)
    cfg_dict = cast(
        dict[str, Any], OmegaConf.to_container(cfg.emotiontalk, resolve=True)
    )
    cli_overrides = {
        "source_root": args.source_root,
        "output_dir": args.output_dir,
        "id_prefix": args.id_prefix,
    }
    cfg_dict.update({k: v for k, v in cli_overrides.items() if v is not None})
    if args.no_media_check:
        cfg_dict["media_check"] = False
    if args.force:
        cfg_dict["force"] = True
    final_cfg = cast(DictConfig, OmegaConf.create(cfg_dict))

    try:
        report = EmotionTalkImporter(final_cfg).run(dry_run=args.dry_run)
    except EmotionTalkImportError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print(
            "dry-run: 将创建 %d，跳过 %d，失败 %d，损坏 %d，WARNING %d"
            % (
                report["created"],
                report["skipped"],
                report["failed"],
                report["corrupt_skipped"],
                len(report["warnings"]),
            )
        )
        return

    print(
        f"完成: {report['created']} 创建, {report['skipped']} 跳过, "
        f"{report['failed']} 失败, {report['corrupt_skipped']} 损坏跳过, "
        f"WARNING {len(report['warnings'])}"
    )
    for err in report["errors"][:10]:
        print(f"  [{err['clip_id']}] {err['reason']} ({err['source']})")
    if report["errors"]:
        print(f"错误明细: 共 {len(report['errors'])} 条，见 import_report.json")
    sys.exit(1 if report["failed"] > 0 or report["corrupt_skipped"] > 0 else 0)


if __name__ == "__main__":
    main()
