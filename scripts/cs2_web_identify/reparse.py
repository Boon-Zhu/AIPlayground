"""离线重解析已落盘结果：用当前解析器把 raw_body 再算一遍。

用途：解析器修好后（拒模板行、补右括号、clip_id 归一、来源回填），不必重跑豆包，
直接把历史结果升级一遍，并统计哪些片段仍然没有可用答案（需要补跑）。

用法：python scripts/cs2_web_identify/reparse.py [--dry-run]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import drive  # noqa: E402
from parse_answer import lookup_entry  # noqa: E402

OUT_ROOT = REPO / "data/context/cs2_video/web_ai"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    upgraded = 0
    filled = 0
    still_missing: list[str] = []
    for path in sorted(glob.glob(str(OUT_ROOT / "cs2_video_*" / "*.json"))):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        clip_id = payload["clip_id"]
        body = payload.get("raw_body") or ""
        before_title = ((payload.get("answer") or {}).get("source") or {}).get("title")
        found = lookup_entry(body, clip_id)
        if found is None:
            answer = None
        else:
            entry, source = found
            answer = {
                "source": source.get("source") if isinstance(source, dict) else None,
                "source_confidence": (
                    source.get("source_confidence")
                    if isinstance(source, dict)
                    else None
                ),
                "evidence": source.get("evidence")
                if isinstance(source, dict)
                else None,
                "speaker": entry.get("speaker"),
                "scene": entry.get("scene"),
                "context_json": {
                    "current_line": entry.get("current_line"),
                    "dialogue_context": "",
                    "character_overview": entry.get("character_overview"),
                },
                "abstain": source.get("abstain") if isinstance(source, dict) else None,
                "abstain_reason": (
                    source.get("abstain_reason") if isinstance(source, dict) else None
                ),
            }
            answer = drive.fill_source(answer, payload["family"])
        if answer is None:
            # 解析不出新结果时，也把旧结果里「模板来源」换成家族级已知出处
            old = payload.get("answer")
            if old:
                fixed = drive.fill_source(old, payload["family"])
                if fixed != old and not args.dry_run:
                    drive.save(
                        clip_id,
                        payload.get("status", "ok"),
                        body,
                        payload.get("conversation_url"),
                        payload.get("batch_key"),
                        fixed,
                        payload.get("parse_mode"),
                    )
                if fixed != old:
                    filled += 1
            if payload.get("status") != "ok":
                still_missing.append(clip_id)
            continue
        after_title = (answer.get("source") or {}).get("title")
        if payload.get("status") != "ok":
            upgraded += 1
        if before_title != after_title:
            filled += 1
        if not args.dry_run:
            drive.save(
                clip_id,
                "ok",
                body,
                payload.get("conversation_url"),
                payload.get("batch_key"),
                answer,
                "ndjson",
            )
    print(f"解析成功并改写：{upgraded} 条状态升级、{filled} 条来源校正")
    print(f"仍无可用答案（需补跑）{len(still_missing)} 条：{still_missing[:12]}")


if __name__ == "__main__":
    main()
