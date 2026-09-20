"""从豆包网页导出的会话正文里抽出该片段的 JSON 回答并存盘。

用法：python scripts/cs2_web_identify/parse_answer.py <raw_dump.txt> <clip_id>

输入 raw_dump.txt 是 `agent-browser eval "document.body.innerText"` 的原始输出
（首尾带 JSON 引号、内部 \\n 转义）。输出写到
data/context/cs2_video/web_ai/{family}/{clip_id}.json。
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data/raw"
OUT_ROOT = REPO / "data/context/cs2_video/web_ai"
FAMILY_CLASSIFICATION = REPO / "data/context/cs2_video/family_classification.json"


def decode_dump(text: str) -> str:
    """把 eval 输出的 JSON 字符串还原成纯文本。"""
    text = text.strip()
    if text.startswith('"'):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    return text


def _balanced_from(text: str, start: int) -> str | None:
    """从 text[start] 的 `{` 起找括号平衡的子串（跳过字符串内的括号）。"""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def last_json_object(text: str) -> str | None:
    """取最后一个「含 source 字段」的顶层 JSON 对象。

    提示词模板自身也是合法 JSON，但它在会话里更靠前；真正的回答在后面。
    从后往前找，返回第一个既能解析、又带 `source` 键的对象。
    """
    fallback: str | None = None
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for start in reversed(starts):
        candidate = _balanced_from(text, start)
        if candidate is None:
            continue
        try:
            parsed = json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(parsed, dict)
            and "source" in parsed
            and ("abstain" in parsed or "results" in parsed or "speaker" in parsed)
        ):
            return candidate
        if fallback is None:
            fallback = candidate
    return fallback


def parse_ndjson(seg: str, clip_ids: list[str]) -> dict | None:
    """解析「每行一条 JSON」的批量格式（NDJSON）。

    比一个大 JSON 稳健得多：某一行写坏只影响那一条，别的行照样能解析。
    单行还会做「补右括号」修复——实测模型常把 `scene` 的收尾括号吞掉。
    """
    source_line: dict | None = None
    entries: dict[str, dict] = {}
    for line in seg.splitlines():
        line = line.strip()
        if len(line) < 2 or not line.startswith("{") or not line.endswith("}"):
            continue
        obj = _loads_lenient(line)
        if obj is None:
            continue
        if is_template_obj(obj):
            continue  # 提示词模板里的示例行，不能当结果
        clip_id = obj.get("clip_id")
        if isinstance(clip_id, str) and clip_id:
            entries[clip_id] = to_entry(obj)
        elif "source" in obj or "title" in obj:
            source_line = to_source(obj)
    if not keys_covered(set(entries), clip_ids):
        return None
    by_key = {canonical_key(c): obj for c, obj in entries.items()}
    results = [by_key[canonical_key(c)] for c in clip_ids]
    if source_line is None:
        # 模型偷懒没写 source 行：逐条结果仍可用，出处由调用方按家族回填
        return {"source": None, "results": results, "_source_missing": True}
    return {**source_line, "results": results}


def is_template_obj(obj: dict) -> bool:
    """判断一行是不是提示词模板里的示例（不是模型给的结果）。"""
    title = obj.get("title")
    if isinstance(obj.get("source"), dict):
        title = obj["source"].get("title")
    clip_id = obj.get("clip_id")
    character = obj.get("character")
    return bool(
        title in TEMPLATE_TITLES
        or (isinstance(clip_id, str) and clip_id == "原样复制我给的编号")
        or character in TEMPLATE_SPEAKERS
    )


def parse_ndjson_entries(seg: str) -> tuple[dict | None, dict[str, dict]]:
    """只做解析、不做覆盖率校验，返回 (source, {归一化 clip_key: 条目})。"""
    source_line: dict | None = None
    entries: dict[str, dict] = {}
    for line in seg.splitlines():
        line = line.strip()
        if len(line) < 2 or not line.startswith("{") or not line.endswith("}"):
            continue
        obj = _loads_lenient(line)
        if obj is None or is_template_obj(obj):
            continue
        clip_id = obj.get("clip_id")
        if isinstance(clip_id, str) and clip_id:
            entries[canonical_key(clip_id)] = to_entry(obj)
        elif "source" in obj or "title" in obj:
            source_line = to_source(obj)
    return source_line, entries


def lookup_entry(seg: str, clip_id: str) -> tuple[dict, dict | None] | None:
    """在正文里找**某一片段**的结果（不要求整批覆盖），返回 (条目, source)。

    用于离线重解析：会话正文里可能混进别的片段号，用覆盖率校验会误判成失败。
    """
    key = canonical_key(clip_id)
    source_line, entries = parse_ndjson_entries(seg)
    if key in entries:
        return entries[key], source_line
    candidate = last_json_object(seg)
    if candidate is not None:
        try:
            answer = json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            answer = None
        if isinstance(answer, dict) and not is_prompt_template(answer):
            results = answer.get("results")
            if isinstance(results, list):
                for row in results:
                    if (
                        isinstance(row, dict)
                        and canonical_key(str(row.get("clip_id"))) == key
                    ):
                        return to_entry(row), answer
    return None


def _loads_lenient(line: str) -> dict | None:
    """容忍「少写若干右括号」的 JSON 行（实测最常见的一种坏法）。"""
    for extra in range(4):
        try:
            obj = json.loads(line + "}" * extra, strict=False)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _pick(mapping: dict, *keys: str) -> object:
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return None


def to_entry(obj: dict) -> dict:
    """把一行 clip 结果归一成 {clip_id, current_line, speaker, scene, character_overview}。

    兼容三种写法：扁平行（新提示词）、嵌套行、以及「character_overview 被错放进
    scene 里」的嵌套坏行。
    """
    if "speaker" in obj or "scene" in obj:
        scene = obj.get("scene") or {}
        overview = (
            obj.get("character_overview") or scene.get("character_overview") or {}
        )
        scene = {k: v for k, v in scene.items() if k != "character_overview"}
        return {
            "clip_id": obj.get("clip_id"),
            "current_line": obj.get("current_line"),
            "speaker": obj.get("speaker") or {},
            "scene": scene,
            "character_overview": overview,
        }
    return {
        "clip_id": obj.get("clip_id"),
        "current_line": obj.get("current_line"),
        "speaker": {
            "character": obj.get("character"),
            "actor": obj.get("actor"),
            "basis": obj.get("basis"),
            "confidence": _pick(obj, "speaker_confidence", "confidence"),
        },
        "scene": {
            "location": obj.get("location"),
            "participants": obj.get("participants"),
            "situation": obj.get("situation"),
        },
        "character_overview": {
            "name": _pick(obj, "name", "character"),
            "traits": obj.get("traits"),
            "current_emotion": obj.get("current_emotion"),
        },
    }


def to_source(obj: dict) -> dict:
    """把一行 source 归一成 {source, source_confidence, evidence, abstain...}。"""
    if "source" in obj:
        return obj
    return {
        "source": {
            "title": obj.get("title"),
            "year": obj.get("year"),
            "medium": obj.get("medium"),
            "series": obj.get("series"),
        },
        "source_confidence": obj.get("source_confidence"),
        "evidence": {
            "visual": obj.get("visual"),
            "dialogue": obj.get("dialogue"),
            "external": obj.get("external"),
        },
        "abstain": obj.get("abstain"),
        "abstain_reason": obj.get("abstain_reason"),
    }


def parse_response(seg: str, clip_ids: list[str]) -> tuple[dict | None, str | None]:
    """按「整块 JSON → NDJSON → 字段级抢救」三级降级解析。返回 (answer, 模式)。"""
    candidate = last_json_object(seg)
    if candidate is not None:
        try:
            answer = json.loads(candidate, strict=False)
        except json.JSONDecodeError:
            answer = None
        if isinstance(answer, dict) and not is_prompt_template(answer):
            if len(clip_ids) == 1:
                if "speaker" in answer:
                    return answer, "json"
            else:
                results = answer.get("results")
                if isinstance(results, list):
                    got = {r.get("clip_id") for r in results if isinstance(r, dict)}
                    if keys_covered({g for g in got if isinstance(g, str)}, clip_ids):
                        return answer, "json"
    answer = parse_ndjson(seg, clip_ids)
    if answer is not None:
        return answer, "ndjson"
    if len(clip_ids) > 1:
        answer = salvage_answer(seg, clip_ids)
        if answer is not None:
            return answer, "salvaged"
    return None, None


TEMPLATE_TITLES = {"作品名", "备选作品"}
TEMPLATE_SPEAKERS = {"角色名 或 unknown", "说话人角色名（与 speaker.character 一致）"}


def _grab(text: str, pattern: str) -> str | None:
    match = re.search(pattern, text)
    return match.group(1) if match else None


def canonical_key(clip_id: str) -> str:
    """把 clip_id 归一成「家族号#片段号」的整数形式，用于宽松匹配。

    2026-09-19 实测：豆包会把 `cs2_video_0024_0001` 抄成 `cs2_video_0024_001`
    （少一个 0）。这类写法不影响语义，归一后再比对即可。
    """
    match = re.match(r"cs2_video_(\d+)_(\d+)\s*$", clip_id.strip())
    if match:
        return f"cs2_video_{int(match.group(1))}_{int(match.group(2))}"
    return clip_id.strip()


def keys_covered(got: set[str], clip_ids: list[str]) -> bool:
    wanted = {canonical_key(c) for c in clip_ids}
    return wanted.issubset({canonical_key(g) for g in got})


def salvage_answer(seg: str, clip_ids: list[str]) -> dict | None:
    """兜底：模型把 JSON 括号写坏时，按字段名逐条抠出来。

    2026-09-19 实测过这种坏法：《流浪地球》一批 4 张的回复里 `scene` 没闭合就写了
    `character_overview`，导致整块 JSON 解析失败（但字段本身都在）。
    这里按 `"clip_id"` 切段、按字段名抓值，至少把逐条结果救回来。
    救回来的结果会带 `_salvaged: true`，便于事后复核。
    """
    positions = [
        (m.start(), m.group(1))
        for m in re.finditer(r'"clip_id"\s*:\s*"(cs2_video_\d+_\d+)"', seg)
    ]
    if not positions:
        return None
    # source 要从「最后一条 source 行」往后取，否则会抓到提示词模板里的示例值
    source_start = seg.rfind('"type":"source"')
    prefix = (
        seg[source_start : positions[0][0]]
        if 0 <= source_start < positions[0][0]
        else seg[: positions[0][0]]
    )
    results = []
    for index, (start, clip_id) in enumerate(positions):
        end = positions[index + 1][0] if index + 1 < len(positions) else len(seg)
        chunk = seg[start:end]
        results.append(
            {
                "clip_id": clip_id,
                "current_line": _grab(chunk, r'"current_line"\s*:\s*"([^"]*)"'),
                "speaker": {
                    "character": _grab(chunk, r'"character"\s*:\s*"([^"]*)"'),
                    "actor": _grab(chunk, r'"actor"\s*:\s*"([^"]*)"'),
                    "basis": _grab(chunk, r'"basis"\s*:\s*"([^"]*)"'),
                    "confidence": _grab(chunk, r'"confidence"\s*:\s*"([^"]*)"'),
                },
                "scene": {
                    "location": _grab(chunk, r'"location"\s*:\s*"([^"]*)"'),
                    "situation": _grab(chunk, r'"situation"\s*:\s*"([^"]*)"'),
                },
                "character_overview": {
                    "name": _grab(chunk, r'"name"\s*:\s*"([^"]*)"'),
                    "current_emotion": _grab(
                        chunk, r'"current_emotion"\s*:\s*"([^"]*)"'
                    ),
                },
            }
        )
    got = {r["clip_id"] for r in results}
    if not keys_covered(got, clip_ids):
        return None
    ndjson_source, _entries = parse_ndjson_entries(seg)
    if ndjson_source is not None:
        # 正文里同时有真 source 行和模板行时，以「非模板」的那条为准
        return {**ndjson_source, "results": results, "_salvaged": True}
    return {
        "source": {"title": _grab(prefix, r'"title"\s*:\s*"([^"]*)"')},
        "source_confidence": _grab(prefix, r'"source_confidence"\s*:\s*"([^"]*)"'),
        "results": results,
        "abstain": None,
        "abstain_reason": None,
        "_salvaged": True,
    }


def is_prompt_template(answer: object) -> bool:
    """识别「解析到的其实是提示词模板」这种误判。"""
    if not isinstance(answer, dict):
        return False
    source = answer.get("source")
    speaker = answer.get("speaker")
    title = source.get("title") if isinstance(source, dict) else None
    character = speaker.get("character") if isinstance(speaker, dict) else None
    return title in TEMPLATE_TITLES or character in TEMPLATE_SPEAKERS


def main() -> None:
    raw_path = Path(sys.argv[1])
    clip_id = sys.argv[2]
    family = clip_id.rsplit("_", 1)[0]

    text = decode_dump(raw_path.read_text(encoding="utf-8"))
    payload: dict[str, object] = {"clip_id": clip_id, "family": family}
    transcript_path = RAW / clip_id / "transcript.txt"
    if transcript_path.exists():
        payload["transcript"] = transcript_path.read_text(encoding="utf-8").strip()
    classifications = json.loads(FAMILY_CLASSIFICATION.read_text(encoding="utf-8"))
    payload["known_source"] = classifications.get(family, {}).get("source")

    index = text.rfind("共用时")
    answer, mode = parse_response(text[index:] if index >= 0 else text, [clip_id])
    payload["status"] = "ok" if answer else "nojson"
    payload["parse_mode"] = mode
    payload["raw_body"] = text
    payload["answer"] = answer
    if answer is None:
        payload["parse_error"] = "no JSON object found"

    out_dir = OUT_ROOT / family
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{clip_id}.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    answer = payload.get("answer")
    summary = "FAIL"
    if isinstance(answer, dict):
        source = answer.get("source") or {}
        speaker = answer.get("speaker") or {}
        title = source.get("title") if isinstance(source, dict) else source
        summary = f"{title} / {speaker.get('character')} / {speaker.get('actor')}"
    print(f"{clip_id}: {summary} -> {out_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
