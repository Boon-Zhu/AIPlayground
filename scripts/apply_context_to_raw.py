"""把第 2 层新产物（剧本路线 + 网页端 AI 路线）写入 ``data/raw/{clip}/context.json``。

`context.json` 是 `preprocess.py` 的**可选输入**；2026-09-13 的 P5 旧产物虽结构通过校验，
但**内容可靠性已被人工复核否决**（计划 §12.19），因此用本脚本做一次覆盖。

安全措施（写 `data/raw` 属不可逆操作，必须可回滚）：

1. 覆盖前把旧文件**备份**到 `data/context/cs2_video/raw_backup_p5/`（保留片段目录结构）；
2. 写入前逐个跑 `validate_context`（含 `current_line` 与 `transcript.txt` 逐字一致），
   不通过的**不写**并计入报告；
3. `--dry-run` 只看计划不落盘；
4. 默认**保留**「有旧产物但没有新产物」的片段（`--prune-stale` 才把它们也移入备份并从
   `data/raw` 移除）——因为 P5 产物不可靠，推荐加该开关，但由使用者决定。

Usage:
    python scripts/apply_context_to_raw.py --dry-run
    python scripts/apply_context_to_raw.py
    python scripts/apply_context_to_raw.py --prune-stale
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.context_generate import (
    CONTEXT_FILENAME,
    TRANSCRIPT_FILENAME,
    validate_context,
)

logger = logging.getLogger("apply_context_to_raw")

CONTEXTS_DIRNAME = "contexts"
BACKUP_DIRNAME = "raw_backup_p5"
REPORT_FILENAME = "raw_apply_report.json"


def collect_sources(contexts_root: Path) -> dict[str, Path]:
    """收集新产物：``{clip_id: path}``（剧本路线与网页端 AI 路线同目录）。"""
    sources: dict[str, Path] = {}
    for family_dir in sorted(p for p in contexts_root.iterdir() if p.is_dir()):
        for path in sorted(family_dir.glob("*.json")):
            sources[path.stem] = path
    return sources


def iter_existing(raw_root: Path, prefix: str = "cs2_video") -> list[Path]:
    """`data/raw` 下**已存在**的 context.json 路径。"""
    return sorted(raw_root.glob(f"{prefix}_*/{CONTEXT_FILENAME}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="把第 2 层产物写入 data/raw（先备份）")
    parser.add_argument("--cfg", default="configs/pipeline/default.yaml")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--context-root", default="data/context/cs2_video")
    parser.add_argument(
        "--backup-root", default=None, help="默认 {context_root}/raw_backup_p5"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--prune-stale",
        action="store_true",
        help="把「有旧产物但无新产物」的旧文件也移入备份并从 data/raw 移除",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    raw_root = Path(args.raw_root)
    context_root = Path(args.context_root)
    sources = collect_sources(context_root / "script_context" / CONTEXTS_DIRNAME)
    backup_root = Path(args.backup_root or context_root / BACKUP_DIRNAME)
    existing = iter_existing(raw_root)
    logger.info(
        "新产物 %d 个；data/raw 现有 context.json %d 个", len(sources), len(existing)
    )

    replaced, created, invalid = 0, 0, {}
    stale: list[str] = []
    for clip_id, source in sorted(sources.items()):
        payload = json.loads(source.read_text(encoding="utf-8"))
        transcript = raw_root / clip_id / TRANSCRIPT_FILENAME
        expected = (
            transcript.read_text(encoding="utf-8").strip()
            if transcript.is_file()
            else None
        )
        errors = validate_context(payload, expected_line=expected)
        if errors:
            invalid[clip_id] = errors
            continue
        target = raw_root / clip_id / CONTEXT_FILENAME
        if args.dry_run:
            replaced += int(target.is_file())
            created += int(not target.is_file())
            continue
        if target.is_file():
            backup = backup_root / clip_id / CONTEXT_FILENAME
            backup.parent.mkdir(parents=True, exist_ok=True)
            # 备份**只写一次**：重跑时不能用新内容覆盖已有备份（那会把 P5 原件丢掉）
            if not backup.is_file():
                shutil.copy2(target, backup)
            replaced += 1
        else:
            created += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    covered = set(sources)
    for path in existing:
        clip_id = path.parent.name
        if clip_id not in covered:
            stale.append(clip_id)
    if args.prune_stale and not args.dry_run:
        for clip_id in stale:
            source_path = raw_root / clip_id / CONTEXT_FILENAME
            backup = backup_root / clip_id / CONTEXT_FILENAME
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.is_file():
                # 已有备份：内容相同就直接删源文件；不同则另存，确保不丢任何版本
                if source_path.read_bytes() == backup.read_bytes():
                    source_path.unlink()
                else:
                    shutil.move(
                        str(source_path), str(backup.with_suffix(".stale.json"))
                    )
            else:
                shutil.move(str(source_path), str(backup))

    report = {
        "dry_run": args.dry_run,
        "prune_stale": args.prune_stale,
        "new_payloads": len(sources),
        "replaced": replaced,
        "created": created,
        "invalid": invalid,
        "stale_in_raw": stale,
        "backup_root": str(backup_root),
    }
    if not args.dry_run:
        (context_root / REPORT_FILENAME).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    logger.info(
        "覆盖 %d / 新建 %d / 校验不过 %d / 残留旧产物 %d%s",
        replaced,
        created,
        len(invalid),
        len(stale),
        "（dry-run）" if args.dry_run else f"（旧文件已备份到 {backup_root}）",
    )
    if stale:
        print(
            f"残留（有旧产物、无新产物）：{len(stale)} 条"
            + ("，已移入备份" if args.prune_stale and not args.dry_run else "")
        )
        print("  样例:", ", ".join(clip[-4:] for clip in stale[:10]))


if __name__ == "__main__":
    main()
