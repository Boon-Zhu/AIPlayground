"""确定性对话上下文与可缓存的 LLM 标注初稿。"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from src.data.context_generate import DeepSeekBackend, parse_json_content
from src.data.script_parse import (
    ScriptLine,
    is_dialogue,
    normalize_speaker,
    normalize_text,
    speaker_roster,
)

from .records import digest, read_json, write_json


@lru_cache(maxsize=1024)
def _is_stage_direction(suffix: str) -> bool:
    """只接受含明确谓语结构的无括号舞台提示；单个称谓仍保留原标签。"""
    import jieba.posseg

    parts = list(jieba.posseg.cut(suffix, HMM=False))
    if len(parts) < 2:
        return False
    first, second = parts[:2]
    # 拿起、走过来、翻着、递上等动词短语；不把名词开头的亲属/职务当成动作。
    if first.flag == "v" and second.flag in {"ul", "uz", "ug", "f", "t", "v"}:
        return True
    # “忽然发怒”“异常开心”“冷静地开口”等修饰谓语。
    if first.flag == "d" and len(first.word) >= 2:
        return any(part.flag in {"v", "a"} for part in parts[1:])
    return first.flag == "a" and second.word == "地" and len(parts) > 2


class AnnotationConfigurationError(RuntimeError):
    """共用标注配置故障，应停止阶段而非逐片段反复尝试。"""


class AnnotationInputTooLarge(ValueError):
    """完整请求已超过输入预算，尚未发送到模型。"""


class Annotator:
    """角色/场次结果复用，片段情绪随最终范围变化重新生成。"""

    def __init__(self, root: Path, cfg: DictConfig, backend: Any | None = None) -> None:
        self.root = root / "annotations"
        self.cfg = cfg
        self.backend = backend

    def generate(self, kind: str, evidence: Any) -> Any:
        """只按给定文本生成初稿，不声称看过实际表演。"""
        signature = digest(
            {
                "kind": kind,
                "evidence": evidence,
                "model": self.cfg.model,
                "prompt": self.cfg.annotation_prompt_version,
                "parameters": [
                    self.cfg.annotation_max_tokens,
                    self.cfg.annotation_temperature,
                    self.cfg.annotation_max_input_chars,
                ],
            }
        )
        path = self.root / "cache" / f"{signature}.json"
        if path.exists():
            return read_json(path)
        serialized = json.dumps(evidence, ensure_ascii=False)
        if len(serialized) > int(self.cfg.annotation_max_input_chars):
            raise AnnotationInputTooLarge(
                f"标注依据 {len(serialized)} 字符超过预算，需要显式分批，不截断 JSON 或剧本"
            )
        if self.backend is None:
            if not os.environ.get(str(self.cfg.api_key_env)):
                raise AnnotationConfigurationError(
                    f"缺少 LLM 环境变量 {self.cfg.api_key_env}"
                )
            self.backend = DeepSeekBackend(self.cfg)
        schemas = {
            "ocr_cleanup": '{"decisions":[{"id":"输入编号","action":"keep/drop/uncertain","text":"已有文字","evidence_text":"逐字识别证据","reason":"理由"}]}',
            "script_match": '{"matches":[{"id":"输入编号","kind":"dialogue/non_dialogue/uncertain/multi_speaker","script_indices":[],"raw_line_ids":[],"evidence_quote":"逐字剧本原文","scene_id":0,"speaker":"角色名","reason":"理由"}]}',
            "traits": '{"traits":["性格标签"]}',
            "scene": '{"scene_summary":"3～5句场次情节概述"}',
            "emotion": '{"current_emotion":"当前情绪，可描述变化"}',
        }
        instructions = {
            "ocr_cleanup": "处理 targets 中的 OCR 疑点，neighbors 仅供上下文。每个目标恰好返回一次。keep 只能选择已有识别版本，或从同一版本中删去混入的背景文字，text 必须是 evidence_text 的连续子串，evidence_text 必须逐字来自该目标 variants 或 raw_texts。不得纠错造字、拼接不同版本、补造台词或改变否定词。单字感叹和数字英文也可能是有效字幕，不可仅因长度排除。明确是背景噪声可 drop，无法判断用 uncertain，drop/uncertain 的 text 保留原文。剧本和 match_suggestions 只是参考，不得据此补写 OCR 未识别到的字。只看过文字，不能声称听过音频。",
            "script_match": "联合核对连续 observed 台词与候选剧本，逐条返回且不得改写观察文本或生成时间坐标。scene_anchors 和相邻场次提供连续情节线索；人名、称呼、短句在多处出现时，必须结合邻句消歧，不得仅因文字相同跳到远场。材料不足时返回 uncertain，允许放弃；不要为了覆盖而强配。同一剧本行可对应多个字幕条目。dialogue 优先引用 script_indices；若发言仅在动作原文中，引用 raw_line_ids，evidence_quote 必须逐字含有角色名和发言依据，speaker 必须来自 known_speakers。不能把自报姓名当作对方发言，不能仅凭姓名推断说话人。说明文字用 non_dialogue，必须引用原文行和逐字原句；多人发言用 multi_speaker，并引用至少两个角色的解析行。无法确认用 uncertain。候选剧本可能不含正确答案，禁止强配。",
            "traits": "汇总该角色在所提供剧本全部场次中的台词及动作，整理为 3–6 个跨场次稳定的性格标签。合并近义标签，不按场次分别累积，不把单句语气或当前情绪当作稳定性格。证据不足时保守描述，不为凑数量编造。",
            "scene": "依据完整场次剧本描述谁与谁、地点、事件与转折。actual_lines 只是本次处理的局部观测，不能据此宣称整场仅有这些台词。区分剧本参考与实际观察。",
            "emotion": "只分析 name 指定的当前说话人说当前台词时的情绪，结合情节和对话上下文。没有音画证据时不声称观察到具体表演，不把对方的情绪写给当前说话人。",
        }
        messages = [
            {
                "role": "system",
                "content": "根据给定剧本参考和已确认台词生成中文结构化标注初稿。只输出 JSON。不得捏造未提供的表演、实际发言或剧情，不将角色观点当作客观事实。"
                + instructions[kind],
            },
            {
                "role": "user",
                "content": f"任务: {kind}，结构: {schemas[kind]}\n依据: {serialized}",
            },
        ]
        result = self.backend.complete(
            messages,
            max_tokens=int(self.cfg.annotation_max_tokens),
            temperature=float(self.cfg.annotation_temperature),
            thinking=False,
            reasoning_effort=None,
        )
        payload = parse_json_content(result.content)
        write_json(path, payload)
        write_json(
            path.with_suffix(".evidence.json"),
            {
                "kind": kind,
                "messages": messages,
                "usage": getattr(result, "usage", None),
                "model": self.cfg.model,
                "prompt_version": self.cfg.annotation_prompt_version,
            },
        )
        return payload

    def context(
        self,
        clip: dict[str, Any],
        timeline: list[dict[str, Any]],
        scenes: dict[str, str] | None = None,
        script_lines: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """同场次前后实际台词，角色性格与场次情节概述按证据复用。"""
        same_scene = [
            r
            for r in timeline
            if r.get("scene_id") == clip["scene_id"]
            and r.get("speaker")
            and r.get("status") == "ready"
        ]
        positions = [
            i for i, r in enumerate(same_scene) if r["id"] in clip["utterance_ids"]
        ]
        if not positions:
            raise ValueError("片段缺少可靠场次/台词关联")
        first, last = min(positions), max(positions)
        span = int(self.cfg.neighbor_span)
        before = same_scene[max(0, first - span) : first]
        after = same_scene[last + 1 : last + 1 + span]
        parsed = [ScriptLine(**r) for r in script_lines or []]
        name = normalize_text(clip["speaker"])
        roster = speaker_roster(parsed)
        script_speakers = {}
        for label in {r.speaker for r in parsed}:
            raw = normalize_text(label)
            base = normalize_speaker(label, roster)
            if (
                base
                and raw != base
                and raw.startswith(base)
                and _is_stage_direction(raw[len(base) :])
            ):
                script_speakers[label] = base
            else:
                script_speakers[label] = raw
        role_script = [
            {"scene_id": r.scene_id, "index": r.index, "text": r.text}
            for r in parsed
            if script_speakers[r.speaker] == name
        ]
        # 优先匹配更长的角色标签。动作行同时提到本人和亲属时仍可保留原文。
        related = {
            label for label in script_speakers.values() if label.startswith(name)
        }
        mentions = re.compile(
            "|".join(
                re.escape(label)
                for label in sorted(
                    related | {name}, key=lambda label: (-len(label), label)
                )
            )
        )
        role_actions = [
            {"scene_id": scene_id, "text": line}
            for scene_id, text in (scenes or {}).items()
            for line in text.splitlines()
            if is_dialogue(line) is None
            and name in mentions.findall(normalize_text(line))
        ]
        dialogue_sources = {"before": "actual", "after": "actual"}
        indices = [
            int(r["script_index"])
            for r in same_scene[first : last + 1]
            if r.get("script_index") is not None
        ]
        if clip.get("words"):
            prefix = clip["source_text"][
                : clip["words"][clip["word_start"]]["left"]
            ].strip("，。！？；、,.!?; \n")
            suffix = clip["source_text"][
                clip["words"][clip["word_end"]]["right"] :
            ].strip("，。！？；、,.!?; \n")
            if prefix:
                before = before[-max(0, span - 1) :] if span > 1 else []
                before.append({"speaker": clip["speaker"], "text": prefix})
            if suffix:
                after = [{"speaker": clip["speaker"], "text": suffix}] + after[
                    : max(0, span - 1)
                ]
        if indices and self.cfg.get("script_dialogue_fallback", False):
            matching = [r for r in parsed if r.scene_id == clip["scene_id"]]
            if not before:
                before = [
                    {"speaker": script_speakers[r.speaker], "text": r.text}
                    for r in matching
                    if r.index < min(indices) and script_speakers[r.speaker]
                ][-span:]
                dialogue_sources["before"] = "script_reference"
            if not after:
                after = [
                    {"speaker": script_speakers[r.speaker], "text": r.text}
                    for r in matching
                    if r.index > max(indices) and script_speakers[r.speaker]
                ][:span]
                dialogue_sources["after"] = "script_reference"
        dialogue = "\n".join(f"{r['speaker']}：{r['text']}" for r in before + after)
        role_lines = [
            r["text"]
            for r in timeline
            if r.get("speaker") == clip["speaker"] and r.get("status") == "ready"
        ]
        role = self.generate(
            "traits",
            {
                "name": clip["speaker"],
                "lines": role_lines,
                "script_lines": role_script,
                "script_actions": role_actions,
            },
        )
        scene = self.generate(
            "scene",
            {
                "actual_lines": [
                    {"speaker": r["speaker"], "text": r["text"]} for r in same_scene
                ],
                "script": (scenes or {}).get(str(clip["scene_id"]), ""),
                "actual_lines_are_partial": True,
                "scene_id": clip["scene_id"],
            },
        )
        emotion = self.generate(
            "emotion",
            {
                "current_line": clip["text"],
                "name": clip["speaker"],
                "dialogue_context": dialogue,
                "dialogue_sources": dialogue_sources,
                "scene_summary": scene.get("scene_summary"),
                "traits": role.get("traits"),
            },
        )
        write_json(
            self.root / "context_evidence" / f"{clip['id']}.json",
            {
                "dialogue_sources": dialogue_sources,
                "role_script_lines": role_script,
                "role_script_actions": role_actions,
                "scene_script_chars": len(
                    (scenes or {}).get(str(clip["scene_id"]), "")
                ),
            },
        )
        return {
            "current_line": clip["text"],
            "dialogue_context": dialogue,
            "character_overview": {
                "name": clip["speaker"],
                "traits": role.get("traits"),
                "current_emotion": emotion.get("current_emotion"),
                "scene_summary": scene.get("scene_summary"),
            },
        }
