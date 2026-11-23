"""生成全量数据集的扁平根目录与训练 splits（按 preprocess-production-run-plan §一 规则）。

为什么需要本脚本：
  - 阶段 2（``train_transformer.py``）的 ``discover_clip_ids`` 只扫描 ``data_dir`` 下**一层**
    ``{clip_id}/``，而 preprocess 产物按批次保存在 ``data/processed/{B1..B5}/{clip_id}/``，
    嵌套结构不能直接喂给阶段 2（docs/reports/training-smoke-validation.md §9.1）；
  - §一 规定了来源级划分：etk 录制组固定、cs2_video 用 ``meta.csv`` 的 ``mode``、
    CN-CVS 用说话人清单 ``cncvs_speech_v1_manifest.json`` 的 ``split``。

本脚本做四件事：
  1. 扫描 ``data/processed/{批次}/{clip_id}/``，通过生命周期模块确认成功并筛出四件套齐全的片段；
  2. 用**同盘硬链接**拼成 ``{clip_id}/`` 直接位于根目录的扁平结构（跨文件系统退化为复制）；
  3. 按 §一 规则写出 ``splits.json``（无随机性，可复现）；
  4. 写出 ``dataset_manifest.json``：来源/划分计数、排除片段与原因。

排除规则：
  - **时长超限（硬性）**：``_vocals.wav`` 时长 > ``--max-audio-seconds``（默认 30.0，与
    ``configs/model/default.yaml`` 的 ``max_audio_duration`` 一致）会让 feature_extract 抛
    ``ValueError``，必须在生成 splits 前排除（training-smoke-validation.md §5.1）；
  - **追加排除（可选）**：``--exclude-file`` 指向 JSON（``{"clip_ids": [...]}`` 或 ``["..."]``），
    用于排除 alignment 末尾越界等质量问题片段（同报告 §5.2）。

Usage:
    python scripts/make_dataset_splits.py --out data/full --dry-run
    python scripts/make_dataset_splits.py --out data/full
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.preprocess_lifecycle import read_batch, register_selection  # noqa: E402

logger = logging.getLogger("make_dataset_splits")

#: 进入训练的必备文件（四件套；codes/audio_features 由 feature_extract 现场产出）
REQUIRED_SUFFIXES = (
    "_blendshape.npy",
    "_vocals.wav",
    "_alignment.json",
    "_summary.json",
)

#: splits 名称（与 train_transformer.py 的 T-10 fail-fast 契约一致）
SPLIT_NAMES = ("train", "val", "test")

#: §一 的 etk 录制组固定划分（组级，不拆组）
ETK_GROUP_SPLIT: dict[str, str] = {
    **dict.fromkeys(
        (
            "G00002",
            "G00004",
            "G00005",
            "G00006",
            "G00007",
            "G00008",
            "G00009",
            "G00010",
            "G00011",
            "G00013",
            "G00014",
        ),
        "train",
    ),
    **dict.fromkeys(("G00001", "G00012"), "val"),
    **dict.fromkeys(("G00003", "G00015"), "test"),
}

#: cs2_video ``meta.csv`` 的 ``mode`` → splits 名称归一化（``valid`` → ``val``）
CS2_MODE_SPLIT: dict[str, str] = {"train": "train", "valid": "val", "test": "test"}


@dataclass(frozen=True)
class Clip:
    """一个候选片段及其来源、音频时长。"""

    clip_id: str
    source: str
    path: Path
    vocals_seconds: float | None


def _source(clip_id: str) -> str:
    """按 clip_id 前缀判定来源（与 §一 的三来源口径一致）。"""
    if clip_id.startswith("etk_"):
        return "etk"
    if clip_id.startswith("cncvs_"):
        return "cncvs"
    if clip_id.startswith("cs2_video_"):
        return "cs2"
    return "other"


def vocals_duration(path: Path) -> float:
    """读取 wav 时长（只读头，不整文件解码）。"""
    return float(soundfile.info(str(path)).duration)


def scan_clips(source_root: Path, *, check_duration: bool = True) -> list[Clip]:
    """扫描 ``{批次}/{clip_id}/``，返回四件套齐全的候选片段。"""
    clips: list[Clip] = []
    seen: set[str] = set()
    for batch_dir in sorted(
        p for p in source_root.iterdir() if p.is_dir() and not p.name.startswith(".")
    ):
        batch = read_batch(batch_dir)
        for clip_dir in sorted(
            p for p in batch_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
        ):
            clip_id = clip_dir.name
            result = batch.clips.get(clip_id)
            if result is None or result.outcome != "success":
                logger.warning("排除未确认预处理成功的片段: %s", clip_dir)
                continue
            if not all(
                (clip_dir / f"{clip_id}{suffix}").is_file()
                for suffix in REQUIRED_SUFFIXES
            ):
                continue
            if clip_id in seen:
                raise ValueError(f"多个源批次含重复片段 ID: {clip_id}")
            seen.add(clip_id)
            seconds = (
                vocals_duration(clip_dir / f"{clip_id}_vocals.wav")
                if check_duration
                else None
            )
            clips.append(
                Clip(
                    clip_id=clip_id,
                    source=_source(clip_id),
                    path=clip_dir,
                    vocals_seconds=seconds,
                )
            )
    return clips


def etk_split(clip_id: str) -> str | None:
    """etk 按录制组映射；未登记的组返回 None（由调用方 fail-fast）。"""
    match = re.match(r"etk_(G\d+)", clip_id)
    if match is None:
        return None
    return ETK_GROUP_SPLIT.get(match.group(1))


def load_cncvs_speaker_splits(manifest_path: Path) -> dict[str, str]:
    """读取 CN-CVS 说话人清单的 ``split``（说话人级划分）。"""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    speakers = payload.get("speakers")
    if not isinstance(speakers, list):
        raise ValueError(f"CN-CVS 清单缺少 speakers 列表: {manifest_path}")
    mapping: dict[str, str] = {}
    for entry in speakers:
        spkid = str(entry.get("spkid", "")).strip()
        split = str(entry.get("split", "")).strip()
        if not spkid:
            raise ValueError(f"CN-CVS 清单存在空 spkid: {manifest_path}")
        if split not in SPLIT_NAMES:
            raise ValueError(f"CN-CVS 清单含未知 split: {spkid}={split!r}")
        mapping[spkid] = split
    return mapping


def load_cs2_mode_splits(meta_path: Path) -> dict[tuple[str, str], str]:
    """读取 cs2_video ``meta.csv`` 的 ``mode``，键为 (video_id, clip_id)。"""
    mapping: dict[tuple[str, str], str] = {}
    with meta_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = [
            name for name in ("video_id", "clip_id", "mode") if name not in fields
        ]
        if missing:
            raise ValueError(f"cs2_video meta.csv 缺少列 {missing}: {meta_path}")
        for row in reader:
            mode = row["mode"].strip()
            if mode not in CS2_MODE_SPLIT:
                raise ValueError(f"cs2_video meta.csv 含未知 mode: {mode!r}")
            key = (row["video_id"].strip(), row["clip_id"].strip())
            mapping[key] = CS2_MODE_SPLIT[mode]
    return mapping


def resolve_split(
    clip: Clip,
    cncvs_speakers: dict[str, str],
    cs2_modes: dict[tuple[str, str], str],
) -> str | None:
    """按来源规则解析单条片段所属 split；无法解析返回 None。"""
    if clip.source == "etk":
        return etk_split(clip.clip_id)
    if clip.source == "cncvs":
        match = re.match(r"cncvs_(s\d+)", clip.clip_id)
        return cncvs_speakers.get(match.group(1)) if match else None
    if clip.source == "cs2":
        match = re.match(r"cs2_(.+)_(\d+)$", clip.clip_id)
        return cs2_modes.get((match.group(1), match.group(2))) if match else None
    return None


def partition_excluded(
    clips: list[Clip],
    *,
    max_audio_seconds: float | None,
    explicit: set[str],
) -> tuple[list[Clip], dict[str, list[dict[str, object]]]]:
    """按排除规则切分片段，返回（保留, 排除明细）。"""
    kept: list[Clip] = []
    over_limit: list[dict[str, object]] = []
    explicit_hits: list[dict[str, object]] = []
    for clip in clips:
        if clip.clip_id in explicit:
            explicit_hits.append({"clip_id": clip.clip_id, "reason": "exclude_file"})
            continue
        if (
            max_audio_seconds is not None
            and clip.vocals_seconds is not None
            and clip.vocals_seconds > max_audio_seconds
        ):
            over_limit.append(
                {
                    "clip_id": clip.clip_id,
                    "vocals_seconds": round(clip.vocals_seconds, 2),
                    "reason": f"vocals 时长超过 {max_audio_seconds} s（B3-8 上限）",
                }
            )
            continue
        kept.append(clip)
    return kept, {"duration_over_limit": over_limit, "explicit": explicit_hits}


def assign_splits(
    clips: list[Clip],
    cncvs_speakers: dict[str, str],
    cs2_modes: dict[tuple[str, str], str],
) -> dict[str, list[str]]:
    """按 §一 规则生成 splits；任一片段无法解析即 fail-fast。"""
    splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    unresolved: list[str] = []
    for clip in sorted(clips, key=lambda item: item.clip_id):
        split = resolve_split(clip, cncvs_speakers, cs2_modes)
        if split is None:
            unresolved.append(clip.clip_id)
            continue
        splits[split].append(clip.clip_id)
    if unresolved:
        sample = "、".join(unresolved[:5])
        raise ValueError(
            f"{len(unresolved)} 条片段无法确定划分（来源未登记或 ID 格式异常），示例：{sample}"
        )
    return splits


def link_clips(clips: list[Clip], out_root: Path) -> tuple[int, int]:
    """硬链接片段文件到扁平根目录；返回（硬链接数, 复制数）。"""
    linked = 0
    copied = 0
    for clip in clips:
        clip_dir = out_root / clip.clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        for suffix in REQUIRED_SUFFIXES:
            src = clip.path / f"{clip.clip_id}{suffix}"
            dst = clip_dir / f"{clip.clip_id}{suffix}"
            if not src.is_file() or dst.exists():
                continue
            try:
                os.link(src, dst)
                linked += 1
            except OSError as exc:  # 跨文件系统（EXDEV）或无硬链接支持时退化为复制
                logger.warning("硬链接失败改为复制：%s（%s）", src, exc)
                shutil.copy2(src, dst)
                copied += 1
    return linked, copied


def load_exclude_file(path: Path) -> set[str]:
    """读取追加排除清单（``{"clip_ids": [...]}`` 或 ``[...]``）。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        values = payload.get("clip_ids", [])
    elif isinstance(payload, list):
        values = payload
    else:
        raise ValueError(f"排除清单格式不支持（需对象或数组）: {path}")
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        raise ValueError(f"排除清单 clip_ids 必须为字符串数组: {path}")
    return {value.strip() for value in values if value.strip()}


def _counts(clips: list[Clip], splits: dict[str, list[str]]) -> dict[str, object]:
    by_source = Counter(clip.source for clip in clips)
    by_split = {name: len(splits[name]) for name in SPLIT_NAMES}
    split_of = {clip_id: name for name, ids in splits.items() for clip_id in ids}
    by_source_split: dict[str, int] = defaultdict(int)
    for clip in clips:
        by_source_split[f"{clip.source}/{split_of[clip.clip_id]}"] += 1
    return {
        "total": len(clips),
        "by_source": dict(sorted(by_source.items())),
        "by_split": by_split,
        "by_source_split": dict(sorted(by_source_split.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="生成全量数据集的扁平根目录与训练 splits（§一 规则）"
    )
    parser.add_argument("--out", required=True, help="输出扁平根目录，如 data/full")
    parser.add_argument(
        "--source-root",
        default="data/processed",
        help="preprocess 产物根目录（B1..B5）",
    )
    parser.add_argument(
        "--cncvs-manifest",
        default="data/cn-cvs/cncvs_speech_v1_manifest.json",
        help="CN-CVS 说话人清单（提供说话人级 split）",
    )
    parser.add_argument(
        "--cs2-meta",
        default="data/ch-simsv2s/meta.csv",
        help="cs2_video meta.csv（提供 mode 级 split）",
    )
    parser.add_argument(
        "--max-audio-seconds",
        type=float,
        default=30.0,
        help="音频时长上限（超过即排除，默认与 max_audio_duration 一致）",
    )
    parser.add_argument(
        "--no-duration-check",
        action="store_true",
        help="跳过时长扫描（仅当已确认无超限片段时使用）",
    )
    parser.add_argument("--exclude-file", help="追加排除清单 JSON（clip_ids 数组）")
    parser.add_argument(
        "--no-link", action="store_true", help="只写 splits/manifest，不建扁平根目录"
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印计划不落盘")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    source_root = Path(args.source_root)
    out_root = Path(args.out)
    cncvs_manifest = Path(args.cncvs_manifest)
    cs2_meta = Path(args.cs2_meta)

    if not source_root.is_dir():
        print(f"错误: preprocess 产物目录不存在: {source_root}", file=sys.stderr)
        sys.exit(1)
    for path in (cncvs_manifest, cs2_meta):
        if not path.is_file():
            print(f"错误: 划分依据文件不存在: {path}", file=sys.stderr)
            sys.exit(1)

    try:
        cncvs_speakers = load_cncvs_speaker_splits(cncvs_manifest)
        cs2_modes = load_cs2_mode_splits(cs2_meta)
        explicit = (
            load_exclude_file(Path(args.exclude_file)) if args.exclude_file else set()
        )
        clips = scan_clips(source_root, check_duration=not args.no_duration_check)
        kept, excluded = partition_excluded(
            clips,
            max_audio_seconds=None
            if args.no_duration_check
            else args.max_audio_seconds,
            explicit=explicit,
        )
        splits = assign_splits(kept, cncvs_speakers, cs2_modes)
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)

    counts = _counts(kept, splits)
    print(
        f"候选片段 {len(clips)} 条，排除 {len(clips) - len(kept)} 条，进入训练 {len(kept)} 条"
    )
    print("  来源：" + ", ".join(f"{k}={v}" for k, v in counts["by_source"].items()))
    print("  划分：" + ", ".join(f"{k}={v}" for k, v in counts["by_split"].items()))
    print(
        "  来源×划分："
        + ", ".join(f"{k}={v}" for k, v in counts["by_source_split"].items())
    )
    if excluded["duration_over_limit"]:
        print(
            f"  超时长排除 {len(excluded['duration_over_limit'])} 条（详见 manifest）"
        )
    if excluded["explicit"]:
        print(f"  清单排除 {len(excluded['explicit'])} 条")
    if args.dry_run:
        print("[dry-run] 未创建任何文件")
        return

    if out_root.exists():
        parser.error("新派生数据集必须使用新的输出目录；已有结果保持原位")
    out_root.mkdir(parents=True, exist_ok=False)
    linked = copied = 0
    if not args.no_link:
        linked, copied = link_clips(kept, out_root)
        print(f"扁平根目录：硬链接 {linked} 个文件，复制 {copied} 个文件 → {out_root}")

    if not args.no_link:
        register_selection(out_root, {clip.clip_id: clip.path.parent for clip in kept})
    manifest = {
        "source_root": str(source_root),
        "out_root": str(out_root),
        "linked": not args.no_link,
        "rules": {
            "etk_groups": ETK_GROUP_SPLIT,
            "cs2_mode": CS2_MODE_SPLIT,
            "cncvs_manifest": str(cncvs_manifest),
            "cs2_meta": str(cs2_meta),
        },
        "max_audio_seconds": None if args.no_duration_check else args.max_audio_seconds,
        "counts": counts,
        "excluded": excluded,
    }
    (out_root / "splits.json").write_text(
        json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_root / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"清单：{out_root / 'dataset_manifest.json'}")
    print(f"splits：{out_root / 'splits.json'}")


if __name__ == "__main__":
    main()
