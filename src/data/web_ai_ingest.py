"""网页端 AI 产物的回收与归一化（第 2 层「无剧本家族」路线）。

输入是 `data/context/cs2_video/web_ai/{family}/{clip_id}.json` —— 用户从网页端 AI
（豆包）逐片段保存的原始响应，结构为「外层元数据 + ``answer.context_json``」。
三字段虽已齐全，但**不能直接当 `context.json` 用**：

| 问题 | 实测 | 处置 |
|---|---|---|
| `current_line` 与 ASR 转写有标点/同音字差异 | 52/681（8%） | **一律改用 `transcript.txt`**（合同要求逐字一致） |
| `dialogue_context` 为空 | 679/681 | **由相邻片段的转写 + 说话人标签确定性填充** |
| 角色名带括号补充/称呼别名 | 常见（`甄嬛（莞贵人）`、`华妃`/`年世兰`） | 归一化 + 可选 `name_aliases.json` 人工映射 |
| 少数文件缺 `traits` | 4/681 | 按**角色级聚合**该角色其余片段的 traits 补齐 |
| 外层元数据（`conversation_url`/`raw_body`…） | 全部 | 不进入 `context.json`（只保留三字段） |

产出（与剧本路线同一交付目录，便于统一送 `preprocess`）：

```
script_context/contexts/{family}/{clip_id}.json    最终 context.json
script_context/web_ai_report.json                  逐家族回收统计
script_context/web_ai_conflicts.json               人脸簇内「名字冲突」→ 人工复核清单
```

`current_line`/`dialogue_context` **不采信模型输出**是刻意的：前者必须与数据契约逐字
一致，后者用相邻片段即可确定性得到（计划 §12.26/§12.37）。

Usage:
    python -m src.data.web_ai_ingest --families cs2_video_0024 --dry-run
    python -m src.data.web_ai_ingest
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from src.data.script_context import (
    CLUSTERS_FILENAME,
    CONTEXTS_DIRNAME,
    load_face_clusters,
    validate_contexts,
    write_contexts,
    write_json,
)

logger = logging.getLogger(__name__)

WEB_AI_DIRNAME = "web_ai"
REPORT_FILENAME = "web_ai_report.json"
CONFLICTS_FILENAME = "web_ai_conflicts.json"
CHECKLIST_FILENAME = "web_ai_checklist.json"
ALIASES_FILENAME = "name_aliases.json"
CLIP_OVERRIDES_FILENAME = "clip_overrides.json"
TRANSCRIPT_FILENAME = "transcript.txt"
PARENTHETICAL = re.compile(r"[（(][^）)]*[）)]")
#: 角色完全查不到任何 traits 时的兜底（诚实标注，并在报告里计数）
UNKNOWN_TRAITS = ("身份未确认",)
DEFAULT_NEIGHBOR_SPAN = 2


def normalize_name(raw: str, *, aliases: dict[str, str] | None = None) -> str:
    """归一化角色名：去空白/间隔号、去括号补充（`甄嬛（莞贵人）`→`甄嬛`）、套用别名表。

    间隔号（`吉米・托马斯`）与全角空格是排版差异，归一后才不会在冲突清单里误报。
    """
    name = PARENTHETICAL.sub("", str(raw or "")).strip()
    name = re.sub(r"[\s\u3000]+", "", name)
    name = name.replace("・", "").replace("·", "")
    if aliases and name in aliases:
        return str(aliases[name])
    return name


def load_aliases(path: Path) -> dict[str, dict[str, str]]:
    """读别名表：``{family: {别名: 标准名}}``；``"*"`` 键为全家族通用别名。"""
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    return {
        str(family): {str(key): str(value) for key, value in mapping.items()}
        for family, mapping in payload.items()
        if isinstance(mapping, dict)
    }


def load_clip_overrides(path: Path) -> dict[str, str]:
    """读「逐片段角色名覆盖表」：``{clip_id: 正确角色名}``。

    人工复核发现**单个片段名字标错**时用它——比别名更强的覆盖，优先级最高
    （别名解决「同一角色的不同称呼」，覆盖表解决「这个片段根本不是那个人」）。
    """
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    return {
        str(clip): str(name)
        for clip, name in payload.items()
        if not str(clip).startswith("_") and str(name).strip()
    }


def family_clip_ids(raw_root: Path, family_id: str) -> list[str]:
    """家族内按序号升序的片段 id（`dialogue_context` 按它取邻居）。"""

    def sort_key(path: Path) -> tuple[int, str]:
        suffix = path.name.rsplit("_", 1)[-1]
        return (int(suffix), path.name) if suffix.isdigit() else (10**9, path.name)

    return [
        entry.name
        for entry in sorted(
            (path for path in raw_root.glob(f"{family_id}_*") if path.is_dir()),
            key=sort_key,
        )
    ]


def read_transcript(raw_root: Path, clip_id: str) -> str:
    """读片段的当前台词（`transcript.txt`，权威来源）。"""
    path = raw_root / clip_id / TRANSCRIPT_FILENAME
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def build_dialogue_context(
    clip_id: str,
    clips: list[str],
    names: dict[str, str],
    *,
    raw_root: Path,
    span: int = DEFAULT_NEIGHBOR_SPAN,
) -> str:
    """用相邻片段的转写拼「对话上下文」（带说话人标签）。

    说话人取同家族的网页端 AI 标注（未知名写「未知」）。这是**确定性**的，
    不必让模型再编一遍——它给的 `dialogue_context` 实测 99.7% 为空。
    """
    if clip_id not in clips:
        return ""
    index = clips.index(clip_id)
    window = clips[max(0, index - span) : index + span + 1]
    lines = []
    for other in window:
        line = read_transcript(raw_root, other)
        if not line:
            continue
        speaker = names.get(other) or ""
        lines.append(
            f"{'未知' if not speaker or speaker == 'unknown' else speaker}：{line}"
        )
    return "；".join(lines)


def aggregate_role_traits(entries: list[dict[str, Any]]) -> dict[str, list[str]]:
    """按角色聚合 traits：同一角色在家族内取**出现最多的那组标签**。

    为什么不是逐片段各用各的：`traits` 是角色属性，逐片段会随场次漂移
    （剧本路线实测过同一角色漂出 38 组标签）；聚合后同角色保持一致。
    并列时取更长的那组（信息更多）。
    """
    votes: dict[str, Counter[tuple[str, ...]]] = defaultdict(Counter)
    for entry in entries:
        name = str(entry.get("name") or "")
        traits = entry.get("traits")
        if not name or name == "unknown" or not isinstance(traits, list) or not traits:
            continue
        votes[name][tuple(str(item) for item in traits)] += 1
    return {
        name: list(max(counter.items(), key=lambda pair: (pair[1], len(pair[0])))[0])
        for name, counter in votes.items()
    }


def read_web_ai_records(
    web_dir: Path, family_id: str
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """读家族的网页端 AI 产物，返回 ``(可用记录, 跳过原因)``。

    记录结构：``{clip_id: {"name": str, "traits": list|None, "emotion": str, "status": str}}``。
    """
    records: dict[str, dict[str, Any]] = {}
    skipped: dict[str, str] = {}
    family_dir = web_dir / family_id
    if not family_dir.is_dir():
        raise FileNotFoundError(f"没有网页端 AI 产物目录: {family_dir}")
    for path in sorted(family_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        clip_id = str(payload.get("clip_id") or path.stem)
        status = str(payload.get("status") or "")
        answer = payload.get("answer") or {}
        context = answer.get("context_json") if isinstance(answer, dict) else None
        if not isinstance(context, dict):
            skipped[clip_id] = f"no_context_json(status={status or 'unknown'})"
            continue
        if status and status != "ok":
            skipped[clip_id] = f"status={status}"
            continue
        overview = context.get("character_overview")
        overview = overview if isinstance(overview, dict) else {}
        traits = overview.get("traits")
        records[clip_id] = {
            "name": str(overview.get("name") or "").strip(),
            "traits": traits if isinstance(traits, list) else None,
            "emotion": str(overview.get("current_emotion") or "").strip(),
            "status": status,
        }
    return records, skipped


def cast_names(record: dict[str, Any]) -> set[str]:
    """家族卡司里的角色/演员名（括号两侧都收），用于「名字是否在卡司内」的提示。"""
    from src.data.script_parse import cast_names_from_record

    return set(cast_names_from_record(record))


def ingest_family(
    family_id: str,
    *,
    web_dir: Path,
    raw_root: Path,
    aliases: dict[str, str] | None = None,
    clip_overrides: dict[str, str] | None = None,
    span: int = DEFAULT_NEIGHBOR_SPAN,
    cast: set[str] | None = None,
    cluster_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """回收一个家族：归一化 → 填上下文 → 聚合 traits → 组装 ``context.json``。

    Returns:
        ``(payloads, stats, conflicts)``。``conflicts`` = 「同一人脸簇里出现 ≥2 个
        归一化后仍不同的角色名」，供人工复核（可写 `name_aliases.json` 归一）。
    """
    records, skipped = read_web_ai_records(web_dir, family_id)
    clips = family_clip_ids(raw_root, family_id)
    names = {
        clip_id: normalize_name(record["name"], aliases=aliases) or "unknown"
        for clip_id, record in records.items()
    }
    # 人工覆盖优先级最高：别名先跑（解决同名不同写法），覆盖表后跑（解决「标错人」）
    for clip_id, fixed in (clip_overrides or {}).items():
        if clip_id in names:
            names[clip_id] = str(fixed).strip()
    role_traits = aggregate_role_traits(
        [
            {"name": names[clip_id], "traits": record["traits"]}
            for clip_id, record in records.items()
        ]
    )
    payloads: dict[str, dict[str, Any]] = {}
    outside_cast: list[str] = []
    empty_emotion: list[str] = []
    stats: dict[str, Any] = {
        "files": len(records) + len(skipped),
        "ok": len(records),
        "skipped": skipped,
        "current_line_from_transcript": 0,
        "names_normalized": 0,
        "unknown": 0,
        "traits_from_role": 0,
        "traits_per_clip": 0,
        "traits_fallback": 0,
        "name_overridden": 0,
    }
    for clip_id, record in records.items():
        if clip_overrides and clip_id in clip_overrides:
            stats["name_overridden"] += 1
        elif str(record["name"]).strip() != names[clip_id]:
            stats["names_normalized"] += 1
        name = names[clip_id]
        if name == "unknown":
            stats["unknown"] += 1
        elif cast is not None and name not in cast:
            outside_cast.append(name)
        traits = role_traits.get(name)
        if traits:
            stats["traits_from_role"] += 1
        elif record["traits"]:
            traits = [str(item) for item in record["traits"]]
            stats["traits_per_clip"] += 1
        else:
            traits = list(UNKNOWN_TRAITS)
            stats["traits_fallback"] += 1
        transcript = read_transcript(raw_root, clip_id)
        if not transcript:
            skipped[clip_id] = "missing_transcript"
            continue
        if not record["emotion"]:
            empty_emotion.append(clip_id)
        payloads[clip_id] = {
            "current_line": transcript,  # 用 ASR 转写，不采信模型改写
            "dialogue_context": build_dialogue_context(
                clip_id, clips, names, raw_root=raw_root, span=span
            ),
            "character_overview": {
                "name": name,
                "traits": traits,
                "current_emotion": record["emotion"],
            },
        }
        stats["current_line_from_transcript"] += 1
    stats["names_outside_cast"] = sorted(set(outside_cast))
    stats["empty_emotion"] = empty_emotion

    conflicts: list[dict[str, Any]] = []
    if cluster_path is not None:
        clip_to_cluster = load_face_clusters(cluster_path, family_id)
        by_cluster: dict[int, dict[str, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for clip_id, payload in payloads.items():
            cluster = clip_to_cluster.get(clip_id)
            if cluster is None:
                continue
            by_cluster[cluster][payload["character_overview"]["name"]].append(clip_id)
        for cluster, composition in sorted(by_cluster.items()):
            if len([key for key in composition if key != "unknown"]) > 1:
                conflicts.append(
                    {
                        "family": family_id,
                        "cluster_id": cluster,
                        "composition": {
                            key: len(value) for key, value in composition.items()
                        },
                        "clips": {
                            key: sorted(value) for key, value in composition.items()
                        },
                    }
                )
    return payloads, stats, conflicts


def suggest_aliases(conflicts: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """从冲突簇里挑出「明显是同一人的不同写法」，给出可直接使用的别名映射。

    判定：同一簇内两个名字**互为子串**（`福贵`/`徐福贵`、`马飞`/`成年马飞`、
    `老胡`/`胡主任` 之外的情况），取**出现次数多**的那个作标准名；
    次数相同取更长的（信息更全）。这样人工只需复核剩下那些「真的不是同一个人」的簇
    （如 `黄沧海`/`梁杰瑞`）。
    """
    suggestions: dict[str, dict[str, str]] = {}
    for row in conflicts:
        composition = row.get("composition") or {}
        names = [name for name in composition if name != "unknown"]
        for i, left in enumerate(names):
            for right in names[i + 1 :]:
                if not (left in right or right in left):
                    continue
                canonical = (
                    left
                    if (composition[left], len(left))
                    >= (composition[right], len(right))
                    else right
                )
                alias = right if canonical == left else left
                suggestions.setdefault(str(row["family"]), {})[alias] = canonical
    return suggestions


def run_ingest(
    family_ids: list[str],
    *,
    web_dir: Path,
    raw_root: Path,
    context_root: Path,
    deliver_root: Path,
    alias_path: Path,
    override_path: Path | None = None,
    out_dir: Path | None = None,
    span: int = DEFAULT_NEIGHBOR_SPAN,
    dry_run: bool = False,
) -> dict[str, Any]:
    """对一批家族做回收；非 dry-run 时写出 ``context.json`` 与两份报告。"""
    aliases_all = load_aliases(alias_path)
    overrides_all = load_clip_overrides(override_path) if override_path else {}
    classifications = json.loads(
        (context_root / "family_classification.json").read_text(encoding="utf-8")
    )
    targets = out_dir or deliver_root / CONTEXTS_DIRNAME
    cluster_path = context_root / CLUSTERS_FILENAME
    report: dict[str, Any] = {}
    all_conflicts: list[dict[str, Any]] = []
    checklist: list[dict[str, Any]] = []
    totals: Counter[str] = Counter()
    for family_id in family_ids:
        aliases = dict(aliases_all.get("*", {}))
        aliases.update(aliases_all.get(family_id, {}))
        try:
            payloads, stats, conflicts = ingest_family(
                family_id,
                web_dir=web_dir,
                raw_root=raw_root,
                aliases=aliases or None,
                clip_overrides=overrides_all or None,
                span=span,
                cast=cast_names(classifications.get(family_id, {})),
                cluster_path=cluster_path,
            )
        except FileNotFoundError:
            logger.warning("%s: 没有网页端 AI 产物，跳过", family_id)
            continue
        all_conflicts.extend(conflicts)
        # 抽检清单：家族内「只被 1 个片段使用」的角色名（无法用簇交叉验证，风险最高）
        name_counts = Counter(
            payload["character_overview"]["name"]
            for payload in payloads.values()
            if payload["character_overview"]["name"] != "unknown"
        )
        for clip_id, payload in sorted(payloads.items()):
            name = payload["character_overview"]["name"]
            if name != "unknown" and name_counts[name] == 1:
                checklist.append(
                    {
                        "clip_id": clip_id,
                        "family": family_id,
                        "name": name,
                        "still": str(
                            context_root
                            / "layer2_identify"
                            / family_id
                            / f"{clip_id}.jpg"
                        ),
                        "transcript": payload["current_line"],
                        "current_emotion": payload["character_overview"][
                            "current_emotion"
                        ],
                    }
                )
        if not dry_run:
            write_contexts(payloads, targets / family_id)
            validation = validate_contexts(payloads, raw_root)
            stats["validate_failures"] = {
                clip: errors for clip, errors in validation.items() if errors
            }
            stats["written"] = len(payloads)
        report[family_id] = stats
        totals["families"] += 1
        totals["payloads"] += len(payloads)
        totals["conflicts"] += len(conflicts)
        totals["unknown"] += int(stats["unknown"])
        totals["traits_fallback"] += int(stats["traits_fallback"])
        totals["names_normalized"] += int(stats["names_normalized"])
        totals["name_overridden"] += int(stats["name_overridden"])
        logger.info(
            "[ingest] %s: 片段 %d（未知 %d、traits 兜底 %d、名冲突簇 %d）%s",
            family_id,
            len(payloads),
            stats["unknown"],
            stats["traits_fallback"],
            len(conflicts),
            "（dry-run 未落盘）" if dry_run else "",
        )
    if not dry_run:
        write_json(
            deliver_root / REPORT_FILENAME, {"totals": dict(totals), "families": report}
        )
        write_json(
            deliver_root / CONFLICTS_FILENAME,
            {
                "_note": "同一人脸簇内出现多个不同角色名 → 人工复核；可用 name_aliases.json 归一",
                "totals": {"conflicts": len(all_conflicts)},
                "suggested_aliases": suggest_aliases(all_conflicts),
                "conflicts": all_conflicts,
            },
        )
        write_json(
            context_root / CHECKLIST_FILENAME,
            {
                "_note": "抽检清单：家族内只出现一次的角色名（无对照、错了看不出来），"
                "按家族排序；确认有误时写入 clip_overrides.json 后重跑",
                "totals": {"isolated_names": len(checklist)},
                "items": checklist,
            },
        )
    return {"totals": dict(totals), "families": report, "conflicts": all_conflicts}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="网页端 AI 产物回收（无剧本家族的第 2 层上下文）",
    )
    parser.add_argument("--cfg", default="configs/pipeline/default.yaml")
    parser.add_argument(
        "--families", default=None, help="逗号分隔；默认全部有产物的家族"
    )
    parser.add_argument("--web-dir", default=None, help="网页端 AI 产物目录")
    parser.add_argument("--raw-root", default=None, help="片段根目录")
    parser.add_argument("--context-root", default=None, help="共享产物目录")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="context.json 输出目录（默认 script_context/contexts）",
    )
    parser.add_argument(
        "--span", type=int, default=DEFAULT_NEIGHBOR_SPAN, help="对话上下文前后各取几句"
    )
    parser.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    return parser


def main() -> None:
    """CLI 入口。"""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    args = _build_parser().parse_args()
    node = OmegaConf.load(args.cfg).script_context
    context_root = Path(args.context_root or node.context_root)
    deliver_root = Path(node.output_root)  # 与剧本路线同一交付目录
    web_dir = Path(args.web_dir or context_root / WEB_AI_DIRNAME)
    raw_root = Path(args.raw_root or node.raw_root)
    families = (
        [item.strip() for item in args.families.split(",") if item.strip()]
        if args.families
        else sorted(path.name for path in web_dir.glob("cs2_video_*") if path.is_dir())
    )
    result = run_ingest(
        families,
        web_dir=web_dir,
        raw_root=raw_root,
        context_root=context_root,
        deliver_root=deliver_root,
        alias_path=context_root / ALIASES_FILENAME,
        override_path=context_root / CLIP_OVERRIDES_FILENAME,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        span=args.span,
        dry_run=args.dry_run,
    )
    totals = result["totals"]
    print(
        f"[ingest] {totals.get('families', 0)} 家族 / {totals.get('payloads', 0)} 片段｜"
        f"unknown {totals.get('unknown', 0)}｜traits 兜底 {totals.get('traits_fallback', 0)}｜"
        f"名冲突簇 {totals.get('conflicts', 0)}｜名字归一化 {totals.get('names_normalized', 0)}｜"
        f"人工覆盖 {totals.get('name_overridden', 0)}"
        + ("（dry-run：未写文件）" if args.dry_run else f" → {deliver_root}")
    )
    if result["conflicts"] and not args.dry_run:
        print(f"  人工复核清单：{deliver_root / CONFLICTS_FILENAME}")


if __name__ == "__main__":
    main()
