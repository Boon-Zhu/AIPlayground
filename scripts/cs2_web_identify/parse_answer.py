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
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(parsed, dict)
            and "source" in parsed
            and "speaker" in parsed
            and "abstain" in parsed
        ):
            return candidate
        if fallback is None:
            fallback = candidate
    return fallback


TEMPLATE_TITLES = {"作品名", "备选作品"}
TEMPLATE_SPEAKERS = {"角色名 或 unknown", "说话人角色名（与 speaker.character 一致）"}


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
    candidate = last_json_object(text[index:]) if index >= 0 else last_json_object(text)
    if candidate is not None:
        try:
            if is_prompt_template(json.loads(candidate)):
                candidate = None
        except json.JSONDecodeError:  # pragma: no cover - 兜底
            pass
    payload["status"] = "ok" if candidate else "nojson"
    payload["raw_body"] = text
    if candidate is None:
        payload["parse_error"] = "no JSON object found"
        payload["answer"] = None
    else:
        try:
            payload["answer"] = json.loads(candidate)
        except json.JSONDecodeError as exc:  # pragma: no cover - 兜底
            payload["parse_error"] = str(exc)
            payload["answer_raw"] = candidate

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
