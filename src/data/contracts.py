"""原始片段共享契约；不加载模型，不执行媒体处理。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

CONTRACT_VERSION = "film-raw-v1"


@dataclass(frozen=True)
class ContractIssue:
    """入口自行决定错误/诊断的处置方式。"""

    field: str
    message: str
    severity: Literal["error", "warning"] = "error"


def validate_context_payload(
    payload: Any,
    *,
    expected_line: str | None = None,
    require_dialogue: bool = True,
) -> list[ContractIssue]:
    """校验完整 context；无相邻台词的影片片段允许空对话上下文。"""
    issues: list[ContractIssue] = []

    def error(field: str, message: str) -> None:
        issues.append(ContractIssue(field, message))

    if not isinstance(payload, dict):
        return [ContractIssue("context", "顶层必须是 JSON 对象")]
    for field in ("current_line", "dialogue_context", "character_overview"):
        if field not in payload:
            error(field, f"缺少字段: {field}")
    if issues:
        return issues
    line = payload["current_line"]
    if not isinstance(line, str) or not line.strip():
        error("current_line", "current_line 必须是非空字符串")
    elif expected_line is not None and line != expected_line:
        error("current_line", "current_line 与 transcript.txt 不一致")
    dialogue = payload["dialogue_context"]
    if not isinstance(dialogue, str):
        error("dialogue_context", "dialogue_context 必须是字符串")
    elif require_dialogue and not dialogue.strip():
        error("dialogue_context", "dialogue_context 不能为空")
    overview = payload["character_overview"]
    if not isinstance(overview, dict):
        error(
            "character_overview",
            "character_overview 必须是嵌套对象（不是 JSON 字符串）",
        )
        return issues
    required = {"name", "traits", "current_emotion"}
    optional = {"background", "notes", "scene_summary"}
    extra = set(overview) - required - optional
    if extra:
        error("character_overview", f"character_overview 含多余字段: {sorted(extra)}")
    for field in ("name", "traits", "current_emotion"):
        if field not in overview:
            error(field, f"character_overview 缺少字段: {field}")
    for field in ("name", "current_emotion", "background", "notes", "scene_summary"):
        if field not in required and field not in overview:
            continue
        value = overview.get(field)
        if not isinstance(value, str) or not value.strip():
            suffix = " 若存在" if field in optional else " "
            error(
                field,
                f"character_overview.{field}{suffix}必须是非空字符串",
            )
    traits = overview.get("traits")
    if not isinstance(traits, list) or not traits:
        error("traits", "character_overview.traits 必须是非空字符串列表")
    elif not all(isinstance(item, str) and item.strip() for item in traits):
        error("traits", "character_overview.traits 元素必须是非空字符串")
    return issues


def validate_raw_clip(
    directory: Path, *, mode: Literal["legacy", "film"], version: str | None = None
) -> list[ContractIssue]:
    """基础文件/字段校验；历史诊断不改变消费者处置。"""
    issues: list[ContractIssue] = []
    if version is not None and version != CONTRACT_VERSION:
        return [ContractIssue("contract_version", f"不支持的契约版本: {version}")]
    for name in ("video.mp4", "transcript.txt"):
        if not (directory / name).is_file():
            issues.append(ContractIssue(name, f"缺少 {name}"))
    transcript_path = directory / "transcript.txt"
    transcript = ""
    if transcript_path.is_file():
        try:
            transcript = transcript_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            issues.append(ContractIssue("transcript.txt", str(exc)))
        if not transcript:
            issues.append(ContractIssue("transcript.txt", "transcript.txt 为空"))
    path = directory / "context.json"
    if not path.exists():
        if mode == "film":
            issues.append(ContractIssue("context.json", "缺少 context.json"))
        return issues
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        issues.append(
            ContractIssue(
                "context.json", str(exc), "error" if mode == "film" else "warning"
            )
        )
        return issues
    if mode == "film":
        issues.extend(
            validate_context_payload(
                payload, expected_line=transcript, require_dialogue=False
            )
        )
    elif not isinstance(payload, dict):
        issues.append(ContractIssue("context.json", "顶层必须是 JSON 对象", "warning"))
    else:
        for key, types in (
            ("dialogue_context", (str,)),
            ("character_overview", (str, dict)),
        ):
            if key in payload and not isinstance(payload[key], types):
                issues.append(ContractIssue(key, f"历史字段类型异常: {key}", "warning"))
    return issues
