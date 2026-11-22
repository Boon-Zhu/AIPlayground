"""生成本地训练冒烟子集（L2/L3）：三来源分层抽样 + 硬链接扁平根目录 + 分层 splits。

背景：训练脚本验证顺序 L0 → L1 → Lp → L2 → L3 见
docs/plans/training-scripts-plan.md §十一 / §十三 与本仓库的验证约定。

本脚本做三件事：
  1. 从 ``data/processed/{B1..B5}/{clip_id}/`` 中通过生命周期模块确认成功并筛选四件套完整的片段；
  2. 按来源（etk / cncvs / cs2）与片段长度分桶（T<90 / 90<=T<=180 / T>180）分层抽样，
     并在来源内轮转分组（etk 录制组 / cncvs 说话人 / cs2 视频）以避免单组主导；
  3. 用**同盘硬链接**把片段媒体文件拼成 ``{clip_id}/`` 直接位于根目录
     的扁平结构（阶段 2 的 ``discover_clip_ids`` 只扫一层），并写出
     ``smoke_manifest.json`` 与 ``splits.json``。

硬链接不占额外空间；feature_extract 的原子写（tmp + os.replace）不会改动源文件。

Usage:
    python scripts/make_smoke_subset.py --size 36   --out data/smoke_l2 --seed 42
    python scripts/make_smoke_subset.py --size 2400 --out data/smoke_l3 --seed 42
    python scripts/make_smoke_subset.py --size 2400 --out data/smoke_l3 --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.preprocess_lifecycle import read_batch, register_selection  # noqa: E402

logger = logging.getLogger("make_smoke_subset")

#: 进入 L2/L3 的必备文件（四件套；codes/audio_features 由 feature_extract 现场产出）
REQUIRED_SUFFIXES = (
    "_blendshape.npy",
    "_vocals.wav",
    "_alignment.json",
    "_summary.json",
)
#: 长度分桶（帧，30 FPS）：T<90 走 zero-pad 单窗口
BUCKETS = ("short", "medium", "long")


@dataclass(frozen=True)
class Clip:
    """一个候选片段。"""

    clip_id: str
    source: str
    group: str
    frames: int
    bucket: str
    path: Path


def _source(clip_id: str) -> str:
    if clip_id.startswith("etk_"):
        return "etk"
    if clip_id.startswith("cncvs_"):
        return "cncvs"
    if clip_id.startswith("cs2_"):
        return "cs2"
    return "other"


def _group(clip_id: str, source: str) -> str:
    """来源内分组键：etk 录制组 / cncvs 说话人 / cs2 视频。"""
    if source == "etk":
        match = re.match(r"etk_(G\d+)", clip_id)
    elif source == "cncvs":
        match = re.match(r"cncvs_(s\d+)", clip_id)
    elif source == "cs2":
        match = re.match(r"cs2_video_(\d+)", clip_id)
    else:
        match = None
    return match.group(1) if match else clip_id


def _bucket(frames: int) -> str:
    if frames < 90:
        return "short"
    if frames <= 180:
        return "medium"
    return "long"


def _read_frames(blendshape_path: Path) -> int:
    """只读 .npy 头拿到 T，避免整文件载入。"""
    with open(blendshape_path, "rb") as handle:
        np.lib.format.read_magic(handle)
        shape, _, _ = np.lib.format.read_array_header_1_0(handle)
    return int(shape[0])


def scan_clips(source_root: Path) -> dict[str, list[Clip]]:
    """扫描 {batch}/{clip_id}/，返回按来源分组的候选片段。"""
    by_source: dict[str, list[Clip]] = defaultdict(list)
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
            source = _source(clip_id)
            frames = _read_frames(clip_dir / f"{clip_id}_blendshape.npy")
            by_source[source].append(
                Clip(
                    clip_id=clip_id,
                    source=source,
                    group=_group(clip_id, source),
                    frames=frames,
                    bucket=_bucket(frames),
                    path=clip_dir,
                )
            )
    return dict(by_source)


def _largest_remainder(weights: dict[str, float], total: int) -> dict[str, int]:
    """按最大余数法把 total 分配到各键。"""
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        return {key: 0 for key in weights}
    raw = {key: total * value / weight_sum for key, value in weights.items()}
    quota = {key: int(value) for key, value in raw.items()}
    rest = total - sum(quota.values())
    for key in sorted(raw, key=lambda k: raw[k] - int(raw[k]), reverse=True):
        if rest <= 0:
            break
        quota[key] += 1
        rest -= 1
    return quota


def _pick_stratified(
    candidates: list[Clip], quota: int, rng: random.Random
) -> list[Clip]:
    """来源内按长度桶分层 + 组轮转抽样。"""
    if quota <= 0 or not candidates:
        return []
    by_bucket: dict[str, list[Clip]] = defaultdict(list)
    for clip in candidates:
        by_bucket[clip.bucket].append(clip)

    bucket_quota = _largest_remainder(
        {bucket: float(len(clips)) for bucket, clips in by_bucket.items()}, quota
    )
    # 保证每个非空桶至少 1 条（quota 足够时），否则短板覆盖不到
    if quota >= len(by_bucket):
        for bucket in sorted(by_bucket):
            if bucket_quota.get(bucket, 0) == 0:
                donor = max(bucket_quota, key=lambda key: bucket_quota[key])
                if bucket_quota[donor] > 1:
                    bucket_quota[donor] -= 1
                    bucket_quota[bucket] = 1

    picked: list[Clip] = []
    for bucket in sorted(by_bucket):
        need = bucket_quota.get(bucket, 0)
        groups: dict[str, list[Clip]] = defaultdict(list)
        for clip in sorted(by_bucket[bucket], key=lambda c: (c.group, c.clip_id)):
            groups[clip.group].append(clip)
        keys = sorted(groups)
        rng.shuffle(keys)
        while need > 0:
            moved = False
            for key in keys:
                if need == 0:
                    break
                if groups[key]:
                    picked.append(groups[key].pop(0))
                    need -= 1
                    moved = True
            if not moved:
                break

    # 保险：桶配额受整数量化影响可能少选，用剩余候补齐
    if len(picked) < quota:
        chosen = {clip.clip_id for clip in picked}
        rest = sorted(
            (clip for clip in candidates if clip.clip_id not in chosen),
            key=lambda c: (c.bucket, c.group, c.clip_id),
        )
        picked.extend(rest[: quota - len(picked)])
    return picked[:quota]


def select(
    by_source: dict[str, list[Clip]], size: int, ratios: dict[str, float], seed: int
) -> list[Clip]:
    """按来源比例抽样，来源内再做分层与组轮转。"""
    available = {key: value for key, value in by_source.items() if value}
    weights = {key: ratios.get(key, 0.0) for key in available}
    if sum(weights.values()) <= 0:
        weights = {key: 1.0 for key in available}
    quota = _largest_remainder(weights, size)
    # 比例未覆盖到的来源也至少给 1 条，保证三来源都进入冒烟
    for key in sorted(available):
        if quota.get(key, 0) == 0:
            donor = max(quota, key=lambda k: quota[k])
            if quota[donor] > 1:
                quota[donor] -= 1
                quota[key] = 1

    rng = random.Random(seed)
    picked: list[Clip] = []
    for key in sorted(available):
        picked.extend(_pick_stratified(available[key], quota.get(key, 0), rng))
    return picked


def make_splits(clips: list[Clip], seed: int) -> dict[str, list[str]]:
    """来源内分层 80/10/10；来源规模足够时保证 val/test 非空。"""
    rng = random.Random(seed + 1)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    by_source: dict[str, list[Clip]] = defaultdict(list)
    for clip in clips:
        by_source[clip.source].append(clip)
    for source in sorted(by_source):
        items = sorted(by_source[source], key=lambda c: c.clip_id)
        rng.shuffle(items)
        n = len(items)
        n_val = max(1, int(0.1 * n)) if n >= 2 else 0
        n_test = max(1, int(0.1 * n)) if n - n_val >= 2 else 0
        n_train = n - n_val - n_test
        splits["train"].extend(c.clip_id for c in items[:n_train])
        splits["val"].extend(c.clip_id for c in items[n_train : n_train + n_val])
        splits["test"].extend(c.clip_id for c in items[n_train + n_val :])
    return splits


def link_clips(clips: list[Clip], out_root: Path) -> int:
    """硬链接片段文件到扁平根目录；返回新建的片段目录数。"""
    created = 0
    for clip in clips:
        clip_dir = out_root / clip.clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        created += 1
        for suffix in REQUIRED_SUFFIXES:
            src = clip.path / f"{clip.clip_id}{suffix}"
            dst = clip_dir / f"{clip.clip_id}{suffix}"
            if not src.is_file() or dst.exists():
                continue
            os.link(src, dst)
    return created


def _parse_ratios(text: str) -> dict[str, float]:
    ratios: dict[str, float] = {}
    for part in text.split(","):
        key, _, value = part.partition("=")
        ratios[key.strip()] = float(value)
    return ratios


def prune_splits(out_root: Path) -> None:
    """从 splits 中剔除 feature_extract 失败（缺 codes/audio_features）的片段。

    feature_extract 可能因音频超过 30s 上限等原因失败；失败的片段会被阶段 2 的
    ``discover_clip_ids`` 跳过，若仍留在 splits 中会触发 T-10 fail-fast。
    """
    splits_path = out_root / "splits.json"
    splits: dict[str, list[str]] = json.loads(splits_path.read_text(encoding="utf-8"))
    failed = sorted(
        clip_dir.name
        for clip_dir in out_root.iterdir()
        if clip_dir.is_dir()
        and not clip_dir.name.startswith(".")
        and not (
            (clip_dir / f"{clip_dir.name}_audio_features.pt").is_file()
            and (clip_dir / f"{clip_dir.name}_codes.npy").is_file()
        )
    )
    failed_set = set(failed)
    pruned = {
        key: [clip_id for clip_id in value if clip_id in failed_set]
        for key, value in splits.items()
    }
    remaining = {
        key: [clip_id for clip_id in value if clip_id not in failed_set]
        for key, value in splits.items()
    }
    for key in ("train", "val", "test"):
        if not remaining[key]:
            raise ValueError(f"prune 后 splits.{key} 为空，请补选片段")
    splits_path.write_text(
        json.dumps(remaining, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_root / "feature_extract_failures.json").write_text(
        json.dumps(
            {"failed": failed, "removed_from_splits": pruned},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"feature_extract 失败片段 {len(failed)} 条：{failed}")
    print("已从 splits 剔除：" + ", ".join(f"{k}={len(v)}" for k, v in pruned.items()))
    print("剩余 splits：" + ", ".join(f"{k}={len(v)}" for k, v in remaining.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="生成本地训练冒烟子集（L2/L3）")
    parser.add_argument("--out", required=True, help="输出扁平根目录，如 data/smoke_l2")
    parser.add_argument("--size", type=int, help="目标片段数（--prune 时不需要）")
    parser.add_argument(
        "--source-root", default="data/processed", help="preprocess 产物根目录"
    )
    parser.add_argument("--seed", type=int, default=42, help="抽样种子（可复现）")
    parser.add_argument(
        "--ratios",
        default="etk=0.583,cncvs=0.267,cs2=0.150",
        help="来源比例（默认按全量自然比例，cs2 略微上采样以保证验证集覆盖）",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="剔除 feature_extract 失败片段后重写 splits（在 feature_extract 之后运行）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印计划不建链接")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    source_root = Path(args.source_root)
    out_root = Path(args.out)

    if args.prune:
        prune_splits(out_root)
        return
    if args.size is None:
        parser.error("--size 为必填（--prune 时除外）")

    ratios = _parse_ratios(args.ratios)

    by_source = scan_clips(source_root)
    total_available = sum(len(v) for v in by_source.values())
    logger.info(
        "候选片段："
        + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_source.items()))
        + f"（合计 {total_available}）"
    )
    clips = select(by_source, args.size, ratios, args.seed)
    splits = make_splits(clips, args.seed)

    counts: dict[str, int] = defaultdict(int)
    bucket_counts: dict[str, int] = defaultdict(int)
    for clip in clips:
        counts[clip.source] += 1
        bucket_counts[f"{clip.source}/{clip.bucket}"] += 1

    print(f"选中 {len(clips)} 条：")
    for source in sorted(counts):
        detail = " ".join(f"{b}={bucket_counts[f'{source}/{b}']}" for b in BUCKETS)
        print(f"  {source:6s} {counts[source]:5d}   {detail}")
    print("splits：" + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    if args.dry_run:
        print("[dry-run] 未创建任何文件")
        return

    if out_root.exists():
        parser.error("新派生数据集必须使用新的输出目录；已有结果保持原位")
    out_root.mkdir(parents=True, exist_ok=False)
    created = link_clips(clips, out_root)
    register_selection(out_root, {clip.clip_id: clip.path.parent for clip in clips})
    manifest = {
        "source_root": str(source_root),
        "out_root": str(out_root),
        "size": len(clips),
        "seed": args.seed,
        "ratios": ratios,
        "counts": dict(sorted(counts.items())),
        "buckets": dict(sorted(bucket_counts.items())),
        "splits": splits,
        "clips": [
            {
                "clip_id": clip.clip_id,
                "source": clip.source,
                "group": clip.group,
                "frames": clip.frames,
                "bucket": clip.bucket,
            }
            for clip in sorted(clips, key=lambda c: c.clip_id)
        ],
    }
    (out_root / "smoke_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_root / "splits.json").write_text(
        json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已建 {created} 个片段目录 → {out_root}")
    print(f"清单：{out_root / 'smoke_manifest.json'}")
    print(f"splits：{out_root / 'splits.json'}")


if __name__ == "__main__":
    main()
