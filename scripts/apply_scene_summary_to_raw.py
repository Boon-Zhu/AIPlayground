"""把场次情节概述（scene_summary）幂等写入 context.json。

2026-09-23：确定性摘要需要「场次情节概述」作为长上下文；该内容已由剧本路线产出
（``script_context/summary_{family}.json``），但未写入 ``context.json``。本脚本按
``plan_{family}.json`` 的 clip→场次映射，把概述补写进：

1. 源头真值：``data/context/cs2_video/script_context/contexts/{family}/{clip}.json``
2. 现行产物：``data/raw/{clip}/context.json``

安全措施：写入前 ``validate_context`` 校验；原文件先备份（只备份一次，重跑不覆盖）；
``--dry-run`` 只看计划；已相同的条目跳过（幂等）。

Usage:
    python scripts/apply_scene_summary_to_raw.py --dry-run
    python scripts/apply_scene_summary_to_raw.py
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.context_generate import validate_context

logger = logging.getLogger("apply_scene_summary")

CONTEXTS_DIRNAME = "script_context/contexts"
REPORT_FILENAME = "scene_summary_apply_report.json"


def collect_scene_summaries(context_root: Path) -> dict[str, str]:
    """从 plan_*/summary_* 汇总 ``{clip_id: scene_summary}``。

    Args:
        context_root: data/context/cs2_video。

    Returns:
        clip_id → 场次情节概述；无概述的 clip 不出现在结果中。
    """
    script_root = context_root / "script_context"
    summaries: dict[str, dict[str, str]] = {}
    for path in sorted(script_root.glob("summary_*.json")):
        family = path.stem.replace("summary_", "")
        data = json.loads(path.read_text(encoding="utf-8"))
        summaries[family] = {
            str(scene_id): str((payload or {}).get("summary") or "")
            for scene_id, payload in data.items()
        }

    mapping: dict[str, str] = {}
    for path in sorted(script_root.glob("plan_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        family = str(data.get("family_id") or "")
        for clip_id, record in (data.get("plan") or {}).items():
            if not isinstance(record, dict):
                continue
            scene_id = record.get("scene_id")
            if scene_id is None:
                continue
            text = summaries.get(family, {}).get(str(scene_id), "").strip()
            if text:
                mapping[clip_id] = text
    return mapping


def apply_to_payload(
    payload: dict[str, object], scene_summary: str
) -> tuple[dict[str, object], bool]:
    """把 scene_summary 写入 payload（副本），返回 (新 payload, 是否有变化)。"""
    overview = payload.get("character_overview")
    if not isinstance(overview, dict):
        return payload, False
    if str(overview.get("scene_summary") or "") == scene_summary:
        return payload, False
    new_payload = dict(payload)
    new_overview = dict(overview)
    new_overview["scene_summary"] = scene_summary
    new_payload["character_overview"] = new_overview
    return new_payload, True


def _backup_once(source: Path, backup: Path) -> None:
    """备份原文件；已存在备份时不覆盖（重跑安全）。"""
    if backup.is_file():
        return
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, backup)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="把 scene_summary 幂等写入 context.json"
    )
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--context-root", default="data/context/cs2_video")
    parser.add_argument("--prefix", default="cs2_video")
    parser.add_argument(
        "--backup-root",
        default=None,
        help="默认 {context_root}/raw_backup_scene_summary",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    raw_root = Path(args.raw_root)
    context_root = Path(args.context_root)
    backup_root = Path(args.backup_root or context_root / "raw_backup_scene_summary")

    scene_map = collect_scene_summaries(context_root)
    logger.info("可补写 scene_summary 的 clip：%d", len(scene_map))

    stats = {
        "scanned_raw": 0,
        "patched_raw": 0,
        "skipped_raw": 0,
        "patched_source": 0,
        "invalid": {},
        "no_scene_summary": 0,
        "dry_run": args.dry_run,
        "backup_root": str(backup_root),
    }

    targets: list[tuple[str, Path, bool]] = []
    for clip_id in sorted(scene_map):
        targets.append((clip_id, raw_root / clip_id / "context.json", True))
        family = "_".join(clip_id.split("_")[:3])
        targets.append(
            (
                clip_id,
                context_root / CONTEXTS_DIRNAME / family / f"{clip_id}.json",
                False,
            )
        )

    for clip_id, path, is_raw in targets:
        if not path.is_file():
            continue
        if is_raw:
            stats["scanned_raw"] += 1
        payload = json.loads(path.read_text(encoding="utf-8"))
        new_payload, changed = apply_to_payload(payload, scene_map[clip_id])
        if not changed:
            if is_raw:
                stats["skipped_raw"] += 1
            continue
        if is_raw:
            transcript = raw_root / clip_id / "transcript.txt"
            expected = (
                transcript.read_text(encoding="utf-8").strip()
                if transcript.is_file()
                else None
            )
            errors = validate_context(new_payload, expected_line=expected)
            if errors:
                stats["invalid"][clip_id] = errors
                continue
        if args.dry_run:
            if is_raw:
                stats["patched_raw"] += 1
            else:
                stats["patched_source"] += 1
            continue
        if is_raw:
            _backup_once(path, backup_root / clip_id / "context.json")
            stats["patched_raw"] += 1
        else:
            stats["patched_source"] += 1
        path.write_text(
            json.dumps(new_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    # 统计 raw 中未获得 scene_summary 的入口
    for path in sorted(raw_root.glob(f"{args.prefix}_*/context.json")):
        if path.parent.name not in scene_map:
            stats["no_scene_summary"] += 1

    if not args.dry_run:
        (context_root / REPORT_FILENAME).write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    logger.info(
        "raw 扫描 %d / 补写 %d / 已是最新 %d / 源头补写 %d / 校验不过 %d / 无概述 %d%s",
        stats["scanned_raw"],
        stats["patched_raw"],
        stats["skipped_raw"],
        stats["patched_source"],
        len(stats["invalid"]),
        stats["no_scene_summary"],
        "（dry-run）" if args.dry_run else "",
    )


if __name__ == "__main__":
    main()
