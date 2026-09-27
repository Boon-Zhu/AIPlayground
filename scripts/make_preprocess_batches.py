"""生成 preprocess 生产批次：ID 清单 + 硬链接输入农场 + 运行命令。

批次划分见 docs/plans/preprocess-production-run-plan.md §三：

| 批 | 内容 | clip 数（2026-09-24 口径） |
|----|------|------|
| B1 | etk train G00002/04/05/06 | 4,960 |
| B2 | etk train G00007/08/09 | 5,069 |
| B3 | etk train G00010/11/13/14 | 5,384 |
| B4 | etk val/test G00001/03/12/15 + cs2_video 全量 | 6,193 |
| B5 | CN-CVS 全量 | 7,476 |

产出的农场用**同盘硬链接**（不占数据空间）；中间产物只落在农场目录，`data/raw` 始终只读。
脚本幂等：重复运行只补建缺失文件，并刷新每个批次的 `clip_ids.json`。

Usage:
    python scripts/make_preprocess_batches.py --dry-run      # 只看计划
    python scripts/make_preprocess_batches.py                # 建农场 + 打印命令
    python scripts/make_preprocess_batches.py --clean        # 删除所选批次的农场
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

logger = logging.getLogger("make_preprocess_batches")

#: 农场需要的文件（存在才链接）。labels.json 等标注不参与 preprocess 链路，不复制。
FARM_FILES = ("video.mp4", "transcript.txt", "audio.wav", "context.json")
#: 必备文件（缺失即该 clip 无法被 preprocess 消费）
REQUIRED_FILES = ("video.mp4", "transcript.txt")
#: etk 组 → 批次（其余组不得遗漏；脚本会校验 15 组全覆盖）
BATCH_ETK_GROUPS: dict[str, tuple[int, ...]] = {
    "B1": (2, 4, 5, 6),
    "B2": (7, 8, 9),
    "B3": (10, 11, 13, 14),
    "B4": (1, 3, 12, 15),
    "B5": (),
}
#: cs2_video / CN-CVS 各归入哪一批
CS2VIDEO_BATCH = "B4"
CNCVS_BATCH = "B5"
MANIFEST_NAME = "batches_manifest.json"


# ---------------------------------------------------------------------------
# 批次定义
# ---------------------------------------------------------------------------


def _etk_group(clip_id: str) -> str | None:
    """etk_G00002_13_08_013 → G00002。"""
    parts = clip_id.split("_")
    if len(parts) >= 2 and parts[0] == "etk" and parts[1].startswith("G"):
        return parts[1]
    return None


def collect_ids(raw_root: Path) -> dict[str, list[str]]:
    """扫描 raw_root，返回 {批次: [clip_id]}（按文件名排序）。"""
    etk_by_group: dict[str, list[str]] = {}
    cs2video: list[str] = []
    cncvs: list[str] = []
    for entry in sorted(raw_root.iterdir()):
        if not entry.is_dir():
            continue
        name = entry.name
        if name.startswith("etk_"):
            group = _etk_group(name)
            if group is None:
                raise ValueError(f"无法解析 etk 组名: {name}")
            etk_by_group.setdefault(group, []).append(name)
        elif name.startswith("cs2_video_"):
            cs2video.append(name)
        elif name.startswith("cncvs_"):
            cncvs.append(name)

    batches: dict[str, list[str]] = {name: [] for name in BATCH_ETK_GROUPS}
    for batch, groups in BATCH_ETK_GROUPS.items():
        for group_number in groups:
            group_name = f"G{group_number:05d}"
            batches[batch].extend(etk_by_group.get(group_name, []))
    batches[CS2VIDEO_BATCH].extend(cs2video)
    batches[CNCVS_BATCH].extend(cncvs)

    missing_groups = sorted(
        set(etk_by_group)
        - {f"G{n:05d}" for groups in BATCH_ETK_GROUPS.values() for n in groups}
    )
    if missing_groups:
        raise ValueError(f"以下 etk 组未分配批次: {missing_groups}")
    return {name: sorted(ids) for name, ids in batches.items()}


# ---------------------------------------------------------------------------
# 农场
# ---------------------------------------------------------------------------


def _link_or_copy(source: Path, target: Path) -> bool:
    """硬链接；跨设备时回退 copy2。返回是否新建。"""
    if target.exists():
        return False
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno != 18:  # EXDEV
            raise
        shutil.copy2(source, target)
    return True


def build_farm(
    raw_root: Path,
    shard_root: Path,
    clip_ids: list[str],
    *,
    force: bool = False,
    dry_run: bool = False,
) -> tuple[int, int]:
    """为单个批次建农场；返回 (新建文件数, 跳过文件数)。"""
    created = skipped = 0
    for clip_id in clip_ids:
        source_dir = raw_root / clip_id
        target_dir = shard_root / clip_id
        if not dry_run:
            target_dir.mkdir(parents=True, exist_ok=True)
        for filename in FARM_FILES:
            source = source_dir / filename
            if not source.is_file():
                continue
            target = target_dir / filename
            if dry_run:
                created += 1
                continue
            if force and target.exists():
                target.unlink()
            if _link_or_copy(source, target):
                created += 1
            else:
                skipped += 1
    return created, skipped


def verify_farm(shard_root: Path, clip_ids: list[str]) -> list[str]:
    """返回缺失必备文件的 clip_id 列表。"""
    missing: list[str] = []
    for clip_id in clip_ids:
        clip_dir = shard_root / clip_id
        if not all((clip_dir / name).is_file() for name in REQUIRED_FILES):
            missing.append(clip_id)
    return missing


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_commands(
    batches: dict[str, list[str]],
    shards_root: Path,
    processed_root: Path,
    video_workers: int,
    audio_workers: int,
) -> None:
    print("\n运行命令（每批一条，逐批执行；同命令重跑即续跑）：")
    for batch, ids in batches.items():
        print(
            f"# {batch}（{len(ids)} clip）\n"
            f"python -m src.data.preprocess {shards_root / batch} "
            f"-o {processed_root / batch} "
            f"--mode split --video-workers {video_workers} --audio-workers {audio_workers}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 preprocess 生产批次与输入农场")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--shards-root", default="data/raw_shards")
    parser.add_argument("--processed-root", default="data/processed")
    parser.add_argument("--batches", default="B1,B2,B3,B4,B5")
    parser.add_argument("--video-workers", type=int, default=6)
    parser.add_argument("--audio-workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不落盘")
    parser.add_argument("--force", action="store_true", help="重建已存在的链接/副本")
    parser.add_argument("--clean", action="store_true", help="删除所选批次的农场后退出")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    raw_root = Path(args.raw_root)
    shards_root = Path(args.shards_root)
    processed_root = Path(args.processed_root)
    if not raw_root.is_dir():
        print(f"错误: raw 目录不存在: {raw_root}", file=sys.stderr)
        sys.exit(1)

    selected = [b.strip() for b in args.batches.split(",") if b.strip()]
    unknown = [b for b in selected if b not in BATCH_ETK_GROUPS]
    if unknown:
        print(
            f"错误: 未知批次 {unknown}，可选 {list(BATCH_ETK_GROUPS)}", file=sys.stderr
        )
        sys.exit(1)

    if args.clean:
        for batch in selected:
            shard_root = shards_root / batch
            if shard_root.exists():
                shutil.rmtree(shard_root)
                logger.info("已删除农场: %s", shard_root)
            else:
                logger.info("农场不存在，跳过: %s", shard_root)
        return

    all_batches = collect_ids(raw_root)
    batches = {batch: all_batches[batch] for batch in selected}
    for batch, ids in batches.items():
        logger.info("%s: %d clip", batch, len(ids))

    manifest: dict[str, object] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_root": str(raw_root),
        "shards_root": str(shards_root),
        "dry_run": args.dry_run,
        "batches": {},
    }
    verify_failed = False
    for batch, ids in batches.items():
        shard_root = shards_root / batch
        created, skipped = build_farm(
            raw_root, shard_root, ids, force=args.force, dry_run=args.dry_run
        )
        missing = [] if args.dry_run else verify_farm(shard_root, ids)
        verify_failed = verify_failed or bool(missing)
        logger.info(
            "%s: 农场文件 新建 %d / 跳过 %d%s",
            batch,
            created,
            skipped,
            "" if args.dry_run else f"，缺必备文件 {len(missing)}",
        )
        if missing:
            logger.error("%s: 缺必备文件的样例: %s", batch, ", ".join(missing[:5]))
        if not args.dry_run:
            (shard_root / "clip_ids.json").write_text(
                json.dumps(ids, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        assert isinstance(manifest["batches"], dict)
        manifest["batches"][batch] = {
            "clips": len(ids),
            "missing_required": missing,
            "shard_root": str(shard_root),
            "output_root": str(processed_root / batch),
        }

    if not args.dry_run:
        shards_root.mkdir(parents=True, exist_ok=True)
        (shards_root / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("批次清单已写入: %s", shards_root / MANIFEST_NAME)

    _print_commands(
        batches, shards_root, processed_root, args.video_workers, args.audio_workers
    )
    if verify_failed:
        print(
            "\n存在缺必备文件的 clip（见上文 ERROR），请检查后再跑批。", file=sys.stderr
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
