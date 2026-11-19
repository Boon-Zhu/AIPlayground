"""LLM 文本核对的证据约束、失败保留与连续批次检查。"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from omegaconf import OmegaConf

from src.data.film_expansion.annotation import Annotator
from src.data.film_expansion.text_llm import (
    cleanup_ocr,
    semantic_match,
    validate_matches,
)
from src.data.script_parse import ScriptLine


class Responses(Annotator):
    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def generate(self, kind: str, evidence: Any) -> Any:
        return self.payload


def settings() -> Any:
    return OmegaConf.create(
        {
            "batch_size": 16,
            "max_gap": 15,
            "scene_count": 3,
            "protected_chars": ["不", "没"],
        }
    )


def candidate() -> dict[str, Any]:
    return {
        "id": "s1",
        "start": 1,
        "end": 3,
        "text": "到地儿再开吧XJ0087",
        "variants": {"到地儿再开吧XJ0087": 1},
        "raw_texts": ["到地儿再开吧XJ0087"],
        "reasons": ["insufficient_repeated_text"],
        "doubts": ["insufficient_repeated_text"],
        "status": "pending",
    }


def test_ocr_removes_attested_suffix_without_rewriting_or_time_changes(
    tmp_path: Path,
) -> None:
    source = candidate()
    response = Responses(
        {
            "decisions": [
                {
                    "id": "s1",
                    "action": "keep",
                    "text": "到地儿再开吧",
                    "evidence_text": source["text"],
                    "reason": "尾部车牌",
                }
            ]
        }
    )
    row = cleanup_ocr([source], response, settings(), tmp_path)[0]
    assert row["text"] == "到地儿再开吧"
    assert row["start"] == 1 and row["end"] == 3 and row["doubts"] == []
    assert source["text"].endswith("XJ0087") and source["doubts"]
    response.payload["decisions"][0]["text"] = "到地方再开吧"
    assert cleanup_ocr([source], response, settings(), tmp_path)[0] == source


def test_ocr_cannot_delete_negation(tmp_path: Path) -> None:
    source = candidate()
    source.update(text="不准走", variants={"不准走": 1}, raw_texts=["不准走"])
    response = Responses(
        {
            "decisions": [
                {
                    "id": "s1",
                    "action": "keep",
                    "text": "准走",
                    "evidence_text": "不准走",
                }
            ]
        }
    )
    assert cleanup_ocr([source], response, settings(), tmp_path)[0] == source


def test_semantic_reference_resolves_rule_doubt_but_keeps_ocr_doubt(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "id": "s1",
            "text": "你好吗",
            "start": 1,
            "end": 3,
            "doubts": ["script_unmatched", "insufficient_repeated_text"],
        }
    ]
    payload = {
        "matches": [
            {
                "id": "s1",
                "kind": "dialogue",
                "script_indices": [0],
                "raw_line_ids": [],
                "evidence_quote": "",
                "scene_id": 1,
                "speaker": "甲",
            }
        ]
    }
    lines = [
        ScriptLine(
            index=0, scene_id=1, scene_header="场次", speaker="甲", text="你好吗"
        )
    ]
    row = semantic_match(
        rows, lines, {"1": "甲：你好吗"}, Responses(payload), settings(), tmp_path
    )[0]
    assert row["speaker"] == "甲" and row["script_index"] == 0
    assert row["doubts"] == ["insufficient_repeated_text"]
    payload["matches"][0]["script_indices"] = [999]
    row = semantic_match(
        rows, lines, {"1": "甲：你好吗"}, Responses(payload), settings(), tmp_path
    )[0]
    assert "semantic_review_failed" in row["doubts"] and "speaker" not in row


def test_single_speaker_cannot_cite_multiple_roles_or_missing_rows() -> None:
    observed = [{"id": "s1"}, {"id": "s2"}]
    supplied = [
        {"index": 0, "scene_id": 1, "speaker": "甲"},
        {"index": 1, "scene_id": 1, "speaker": "乙"},
    ]
    payload = {
        "matches": [
            {
                "id": "s1",
                "kind": "dialogue",
                "script_indices": [0, 1],
                "raw_line_ids": [],
                "evidence_quote": "",
                "scene_id": 1,
                "speaker": "甲",
            }
        ]
    }
    errors = validate_matches(payload, observed, supplied)
    assert len(errors) == 2


def test_retrieval_includes_neighbor_of_strong_scene_anchor(tmp_path: Path) -> None:
    cfg = settings()
    cfg.scene_neighbor_radius = 1
    cfg.anchor_min_chars = 4
    captured = []

    class Capture(Responses):
        def generate(self, kind: str, evidence: Any) -> Any:
            captured.append(evidence)
            return {
                "matches": [
                    {
                        "id": row["id"],
                        "kind": "uncertain",
                        "script_indices": [],
                        "raw_line_ids": [],
                        "evidence_quote": "",
                        "speaker": "",
                        "scene_id": None,
                    }
                    for row in evidence["observed"]
                ]
            }

    rows = [
        {"id": str(i), "text": text, "start": i, "end": i + 1, "doubts": []}
        for i, text in enumerate(
            ["宿安水库凶杀案", "西陇市宿安县宿安水库灭门悬案", "阿道"]
        )
    ]
    scenes = {
        "56": "宿安水库凶杀案。西陇市宿安县宿安水库灭门悬案。",
        "57": "辛小丰：阿道",
        "135": "嫌犯：阿道",
        "143": "杨自道：阿道",
    }
    lines = [
        ScriptLine(index=i, scene_id=scene, scene_header="", speaker=role, text="阿道")
        for i, scene, role in [(0, 57, "辛小丰"), (1, 135, "嫌犯"), (2, 143, "杨自道")]
    ]
    semantic_match(rows, lines, scenes, Capture({}), cfg, tmp_path)
    assert any(row["scene_id"] == 57 for row in captured[0]["raw_script_lines"])


def test_ocr_review_sees_script_but_preserves_semantic_doubts(tmp_path: Path) -> None:
    row = candidate()
    row.update(
        scene_id=57,
        semantic_match={"kind": "uncertain"},
        doubts=[*row["doubts"], "semantic_uncertain"],
    )
    captured = []

    class Capture(Responses):
        def generate(self, kind: str, evidence: Any) -> Any:
            captured.append(evidence)
            return {
                "decisions": [
                    {
                        "id": "s1",
                        "action": "keep",
                        "text": row["text"],
                        "evidence_text": row["text"],
                    }
                ]
            }

    result = cleanup_ocr(
        [row], Capture({}), settings(), tmp_path, {"57": "辛小丰疾步归来，喊阿道。"}
    )[0]
    assert captured[0]["script_scenes"][0]["raw_text"] == "辛小丰疾步归来，喊阿道。"
    assert result["doubts"] == ["semantic_uncertain"]


def test_valid_sibling_survives_bad_citations_and_duplicate_ids(tmp_path: Path) -> None:
    lines = [
        ScriptLine(index=0, scene_id=1, scene_header="", speaker="甲", text="你看看"),
        ScriptLine(index=1, scene_id=1, scene_header="", speaker="乙", text="来看看"),
    ]
    ids = ["wrong_speaker", "valid", "bad_quote", "duplicate", "missing"]
    rows = [
        {
            "id": uid,
            "text": "你看看",
            "start": i,
            "end": i + 1,
            "doubts": ["script_unmatched"],
        }
        for i, uid in enumerate(ids)
    ]
    decision = {
        "kind": "dialogue",
        "speaker": "甲",
        "scene_id": 1,
        "script_indices": [0],
        "raw_line_ids": ["scene_1_line_001"],
        "evidence_quote": "甲：你看看",
    }
    matches = [
        {**decision, "id": "wrong_speaker", "speaker": "乙"},
        {**decision, "id": "valid"},
        {**decision, "id": "bad_quote", "evidence_quote": "虚构证据"},
        {**decision, "id": "duplicate"},
        {**decision, "id": "duplicate"},
    ]

    def replay(items):
        return semantic_match(
            rows,
            lines,
            {"1": "甲：你看看\n乙：来看看"},
            Responses({"matches": items}),
            settings(),
            tmp_path,
        )

    result = replay(matches)
    assert [r["id"] for r in result if not r["doubts"]] == ["valid"]
    assert all(
        "semantic_review_failed" in r["doubts"] for r in result if r["id"] != "valid"
    )
    for invalid in (None, {**decision, "id": "stranger"}):
        assert all(
            "semantic_review_failed" in r["doubts"] for r in replay([*matches, invalid])
        )


def test_semantic_budget_retrieves_complete_scenes_for_smaller_batches(
    tmp_path: Path,
) -> None:
    cfg = settings()
    cfg.scene_count = 1
    cfg.scene_neighbor_radius = 0
    names = ["东门口集合", "西海岸再会"]
    lines = [
        ScriptLine(index=i, scene_id=i + 1, scene_header="", speaker="甲", text=name)
        for i, name in enumerate(names)
    ]
    scenes = {
        str(i + 1): f"甲：{name}\n" + "场景描述。" * 80 for i, name in enumerate(names)
    }
    rows = [
        {"id": str(i), "text": name, "start": i, "end": i + 1, "doubts": []}
        for i, name in enumerate(names)
    ]

    class Backend:
        def complete(self, messages, **kwargs):
            evidence = json.loads(messages[-1]["content"].split("\n依据: ", 1)[1])
            targets = evidence["observed"]
            assert len(targets) == 1
            i = int(targets[0]["id"])
            assert evidence["raw_script_lines"][-1]["text"] == "场景描述。" * 80
            assert evidence["neighboring_observations_for_context_only"] == [
                {"id": str(1 - i), "text": names[1 - i]}
            ]
            payload = {
                "matches": [
                    {
                        "id": str(i),
                        "kind": "dialogue",
                        "speaker": "甲",
                        "scene_id": i + 1,
                        "script_indices": [i],
                        "raw_line_ids": [f"scene_{i + 1}_line_001"],
                        "evidence_quote": "甲：" + names[i],
                    }
                ]
            }
            return SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))

    config = OmegaConf.create(
        {
            "annotation_max_input_chars": 1250,
            "model": "local",
            "annotation_prompt_version": "1",
            "annotation_max_tokens": 128,
            "annotation_temperature": 0,
        }
    )
    annotator = Annotator(tmp_path, config, Backend())
    result = semantic_match(rows, lines, scenes, annotator, cfg, tmp_path)
    assert [r.get("speaker") for r in result] == ["甲", "甲"]
    config.annotation_max_input_chars = 100
    result = semantic_match(rows, lines, scenes, annotator, cfg, tmp_path)
    assert all("semantic_review_failed" in r["doubts"] for r in result)
