"""确定性对话上下文与可缓存的 LLM 标注初稿。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from src.data.context_generate import DeepSeekBackend, parse_json_content

from .records import digest, read_json, write_json


class AnnotationConfigurationError(RuntimeError):
    """共用标注配置故障，应停止阶段而非逐片段反复尝试。"""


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
            }
        )
        path = self.root / "cache" / f"{signature}.json"
        if path.exists():
            return read_json(path)
        if self.backend is None:
            if not os.environ.get(str(self.cfg.api_key_env)):
                raise AnnotationConfigurationError(
                    f"缺少 LLM 环境变量 {self.cfg.api_key_env}"
                )
            self.backend = DeepSeekBackend(self.cfg)
        schemas = {
            "traits": '{"traits":["性格标签"]}',
            "scene": '{"scene_summary":"3～5句场次情节概述"}',
            "emotion": '{"current_emotion":"当前情绪，可描述变化"}',
        }
        result = self.backend.complete(
            [
                {
                    "role": "system",
                    "content": "根据已确认台词生成中文结构化标注初稿。只输出 JSON。不得捏造未提供的表演或把推测当事实。",
                },
                {
                    "role": "user",
                    "content": f"任务: {kind}，结构: {schemas[kind]}\n依据: {json.dumps(evidence, ensure_ascii=False)[: int(self.cfg.annotation_max_input_chars)]}",
                },
            ],
            max_tokens=int(self.cfg.annotation_max_tokens),
            temperature=float(self.cfg.annotation_temperature),
            thinking=False,
            reasoning_effort=None,
        )
        payload = parse_json_content(result.content)
        write_json(path, payload)
        return payload

    def context(
        self,
        clip: dict[str, Any],
        timeline: list[dict[str, Any]],
        scenes: dict[str, str] | None = None,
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
        dialogue = "\n".join(f"{r['speaker']}：{r['text']}" for r in before + after)
        role_lines = [
            r["text"]
            for r in timeline
            if r.get("speaker") == clip["speaker"] and r.get("status") == "ready"
        ]
        role = self.generate("traits", {"name": clip["speaker"], "lines": role_lines})
        scene = self.generate(
            "scene",
            {
                "actual_lines": [
                    {"speaker": r["speaker"], "text": r["text"]} for r in same_scene
                ],
                "script": (scenes or {}).get(str(clip["scene_id"]), ""),
            },
        )
        emotion = self.generate(
            "emotion",
            {
                "current_line": clip["text"],
                "dialogue_context": dialogue,
                "scene_summary": scene.get("scene_summary"),
                "traits": role.get("traits"),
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
