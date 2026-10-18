"""完整剧本证据、参考对话上下文及标注预算的离线检查。"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

from src.data.film_expansion.annotation import Annotator
from scripts.experiments.film_expansion.probe_film_script_llm import validate_matches


class Backend:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: Any, **kwargs: Any) -> Any:
        user = messages[-1]["content"]
        evidence = json.loads(user.split("依据: ", 1)[1])
        kind = user.split("任务: ", 1)[1].split("，", 1)[0]
        self.calls.append({"kind": kind, "evidence": evidence})
        payload = (
            {"traits": ["谨慎"]}
            if kind == "traits"
            else {"scene_summary": "甲与乙商量事情。"}
            if kind == "scene"
            else {"current_emotion": "谨慎地试探。"}
        )
        return SimpleNamespace(
            content=json.dumps(payload, ensure_ascii=False), usage=None
        )


def config() -> Any:
    return OmegaConf.create(
        {
            "model": "fake",
            "annotation_prompt_version": "test",
            "annotation_max_tokens": 512,
            "annotation_temperature": 0.0,
            "annotation_max_input_chars": 48000,
            "neighbor_span": 2,
            "script_dialogue_fallback": True,
        }
    )


def test_context_uses_complete_scene_and_cross_scene_role_evidence(
    tmp_path: Path,
) -> None:
    backend = Backend()
    clip = {
        "id": "c1",
        "speaker": "甲",
        "scene_id": 1,
        "text": "你好",
        "utterance_ids": ["u1"],
    }
    timeline = [
        {
            "id": "u1",
            "speaker": "甲",
            "scene_id": 1,
            "text": "你好",
            "status": "ready",
            "script_index": 1,
        }
    ]
    lines = [
        {
            "index": i,
            "scene_id": scene,
            "scene_header": "场次",
            "speaker": role,
            "text": text,
        }
        for i, scene, role, text in [
            (0, 1, "乙", "前一句"),
            (1, 1, "甲", "你好"),
            (2, 1, "乙", "后一句"),
            (3, 2, "甲", "另一场的台词"),
        ]
    ]
    scenes = {
        "1": "甲紧握信封。\n乙：前一句\n甲：你好\n乙：后一句",
        "2": "甲：另一场的台词",
    }
    context = Annotator(tmp_path, config(), backend).context(
        clip, timeline, scenes, lines
    )
    traits, scene, emotion = backend.calls
    assert len(traits["evidence"]["script_lines"]) == 2
    assert traits["evidence"]["script_actions"] == [
        {"scene_id": "1", "text": "甲紧握信封。"}
    ]
    assert scene["evidence"]["script"] == scenes["1"]
    assert context["current_line"] == "你好"
    assert context["dialogue_context"] == "乙：前一句\n乙：后一句"
    assert emotion["evidence"]["name"] == "甲"
    assert emotion["evidence"]["dialogue_sources"] == {
        "before": "script_reference",
        "after": "script_reference",
    }


def test_budget_exceeded_does_not_silently_cut_script_or_call_api(
    tmp_path: Path,
) -> None:
    backend = Backend()
    cfg = config()
    cfg.annotation_max_input_chars = 8
    with pytest.raises(ValueError, match="不截断"):
        Annotator(tmp_path, cfg, backend).generate(
            "scene", {"script": "完整且很长的原文。"}
        )
    assert not backend.calls


def test_cache_changes_with_generation_parameters(tmp_path: Path) -> None:
    backend = Backend()
    cfg = config()
    annotator = Annotator(tmp_path, cfg, backend)
    annotator.generate("scene", {"script": "甲打招呼。"})
    annotator.generate("scene", {"script": "甲打招呼。"})
    assert len(backend.calls) == 1
    cfg.annotation_temperature = 0.5
    annotator.generate("scene", {"script": "甲打招呼。"})
    assert len(backend.calls) == 2


def test_semantic_inline_dialogue_requires_exact_raw_quote_and_valid_reference() -> (
    None
):
    observed = [{"id": "s1"}]
    raw = [
        {
            "id": "scene_19_line_003",
            "scene_id": 19,
            "text": "伊谷春向大家自我介绍：伊谷春。新来的警长。",
        }
    ]
    result = {
        "matches": [
            {
                "id": "s1",
                "kind": "dialogue",
                "script_indices": [],
                "raw_line_ids": ["scene_19_line_003"],
                "evidence_quote": raw[0]["text"],
                "scene_id": 19,
                "speaker": "伊谷春",
            }
        ]
    }
    assert not validate_matches(result, observed, [], raw, ["伊谷春"])
    result["matches"][0]["evidence_quote"] = "剧本里没有的句子"
    assert validate_matches(result, observed, [], raw, ["伊谷春"])
    result["matches"][0]["raw_line_ids"] = ["invented"]
    assert validate_matches(result, observed, [], raw, ["伊谷春"])
