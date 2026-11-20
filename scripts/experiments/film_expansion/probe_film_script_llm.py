"""完整剧本 context 对照与 OCR—剧本语义匹配小样本；不发布训练数据。"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import hydra
from omegaconf import DictConfig, OmegaConf

from src.data.context_generate import DeepSeekBackend, parse_json_content
from src.data.film_expansion.annotation import Annotator
from src.data.film_expansion.records import digest, read_json, write_json
from src.data.film_expansion.script_matching import match_lines
from src.data.film_expansion.text_llm import validate_matches
from src.data.script_parse import (
    normalize_speaker,
    normalize_text,
    parse_script,
    scene_blocks,
    similarity,
    speaker_roster,
)


class RecordingBackend:
    """缓存真实请求与响应，保留用量和计时，不记录密钥。"""

    def __init__(self, cfg: DictConfig, output: Path) -> None:
        self.backend = DeepSeekBackend(cfg)
        self.output = output
        self.records: list[dict[str, Any]] = []
        self.model = str(cfg.model)

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        signature = digest(
            {"model": self.model, "messages": messages, "parameters": kwargs}
        )
        path = self.output / "calls" / f"{signature}.json"
        if path.exists():
            row = read_json(path)
            self.records.append({**row, "cache_hit": True})
            return SimpleNamespace(content=row["content"], usage=row["usage"])
        write_json(
            path.with_suffix(".request.json"),
            {"model": self.model, "messages": messages, "parameters": kwargs},
        )
        began = time.perf_counter()
        response = self.backend.complete(messages, **kwargs)
        row = {
            "model": self.model,
            "messages": messages,
            "parameters": kwargs,
            "content": response.content,
            "usage": response.usage,
            "wall_seconds": time.perf_counter() - began,
        }
        write_json(path, row)
        self.records.append({**row, "cache_hit": False})
        print(
            json.dumps(
                {
                    "call": len(self.records),
                    "wall_seconds": row["wall_seconds"],
                    "usage": row["usage"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return response


@hydra.main(
    config_path="../../../configs/pipeline",
    config_name="film_script_llm_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """所有实际调用写入独立实验目录，原 context 和复核决定保持只读。"""
    cfg = cast(DictConfig, OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)))
    output = Path(str(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml")
    script = Path(str(cfg.script))
    parsed = parse_script(script)
    blocks, headers = scene_blocks(script)
    roster = speaker_roster(parsed)
    serialized = [asdict(r) for r in parsed]
    oldroot = Path(str(cfg.clip_root))
    clip = next(
        r
        for r in read_json(oldroot / "candidates/clips.json")
        if r["id"] == cfg.clip_id
    )
    timeline = read_json(oldroot / "alignment/timeline.json")
    observed = read_json(Path(str(cfg.ocr_root)) / "transcripts/merged.json")
    rules = match_lines(observed, parsed, cfg.film_expansion)
    ranges = read_json(Path(str(cfg.ocr_root)) / "source.json")["processing_ranges"]
    summary: dict[str, Any] = {
        "scene_count": len(blocks),
        "script_lines": len(parsed),
        "scene_34_chars": len(blocks[34]),
        "scene_34_lines": sum(r.scene_id == 34 for r in parsed),
        "role_script_lines": sum(
            normalize_speaker(r.speaker, roster) == clip["speaker"] for r in parsed
        ),
        "ocr_candidates": len(observed),
        "rules_pending": sum(bool(r["doubts"]) for r in rules),
    }
    write_json(output / "preflight.json", summary)
    write_json(output / "rules.json", rules)
    if cfg.prepare_only:
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return
    llm_cfg = cast(
        DictConfig, OmegaConf.merge(cfg.context_generate, cfg.film_expansion)
    )
    backend = RecordingBackend(llm_cfg, output)
    contexts = {}
    for variant, scene_reference, line_reference, fallback in [
        ("header_only", {str(k): v for k, v in headers.items()}, None, False),
        ("full_script", {str(k): v for k, v in blocks.items()}, serialized, True),
    ]:
        variant_cfg = cast(
            DictConfig,
            OmegaConf.merge(
                llm_cfg,
                {
                    "script_dialogue_fallback": fallback,
                    "annotation_prompt_version": str(llm_cfg.annotation_prompt_version)
                    + "-"
                    + variant,
                },
            ),
        )
        context = Annotator(output / variant, variant_cfg, backend=backend).context(
            clip, timeline, scene_reference, line_reference
        )
        contexts[variant] = context
        write_json(output / f"context_{variant}.json", context)
    semantic = []
    for low, high in ranges:
        selected = [
            r for r in observed if r["first_seen"] >= low and r["last_seen"] < high
        ]
        scores = []
        for scene_id, block in blocks.items():
            scene_lines = [r for r in parsed if r.scene_id == scene_id]
            score = sum(
                max(
                    [similarity(r["text"], line.text) for line in scene_lines]
                    + [
                        1.0
                        if normalize_text(r["text"]) in normalize_text(block)
                        else 0.0
                    ]
                )
                for r in selected
            )
            scores.append((score, scene_id))
        scenes = [
            scene
            for _, scene in sorted(scores, reverse=True)[
                : int(cfg.semantic_scene_count)
            ]
        ]
        supplied = [
            {
                "index": r.index,
                "scene_id": r.scene_id,
                "speaker": normalize_speaker(r.speaker, roster),
                "text": r.text,
            }
            for r in parsed
            if r.scene_id in scenes
        ]
        evidence = {
            "observed": [
                {"id": r["id"], "text": r["text"], "ocr_variants": r["variants"]}
                for r in selected
            ],
            "script_scenes": [
                {"scene_id": scene, "header": headers[scene], "raw_text": blocks[scene]}
                for scene in scenes
            ],
            "script_lines": supplied,
        }
        raw_lines = [
            {
                "id": f"scene_{scene}_line_{index + 1:03d}",
                "scene_id": scene,
                "text": line,
            }
            for scene in scenes
            for index, line in enumerate(blocks[scene].splitlines())
        ]
        evidence.update(raw_script_lines=raw_lines, known_speakers=roster)
        messages = [
            {
                "role": "system",
                "content": "你是剧本与成片字幕核对助手。观察文本来自影片 OCR，剧本只作参考。联合考虑连续字幕与剧本动作，判断角色、场次、说明性文字及多句对应关系；同一剧本行可对应多个观察条目。不能把角色自报姓名当作对方发言，不能仅凭姓名推断发言。不得改写观察文本、补造发言或生成时间坐标。只输出 JSON。",
            },
            {
                "role": "user",
                "content": "逐条返回 matches，每条必须包含 id、kind（dialogue/non_dialogue/uncertain/multi_speaker）、script_indices、raw_line_ids、evidence_quote、scene_id、speaker、reason。dialogue 优先引用解析行；动作行中包含发言而没有解析行时，可以 script_indices=[]，必须给 raw_line_ids 及逐字 evidence_quote，引用要包含角色名和发言动作；speaker 从 known_speakers 选。non_dialogue 也必须引用说明文字所在的原文行和逐字原句。说明文字不要当发言，无法确认就 uncertain。每个观察 id 恰好返回一次。\n版本："
                + str(cfg.semantic_prompt_version)
                + "\n依据："
                + json.dumps(evidence, ensure_ascii=False),
            },
        ]
        result = backend.complete(
            messages,
            max_tokens=int(cfg.semantic_max_tokens),
            temperature=0.0,
            thinking=False,
            reasoning_effort=None,
        )
        payload = parse_json_content(result.content)
        semantic.append(
            {
                "range": [low, high],
                "candidate_scenes": scenes,
                "evidence": evidence,
                "result": payload,
                "validation_errors": validate_matches(
                    payload, selected, supplied, raw_lines, roster
                ),
            }
        )
        write_json(output / "semantic.json", semantic)
    usage = {
        key: sum((r.get("usage") or {}).get(key, 0) or 0 for r in backend.records)
        for key in ["prompt_tokens", "completion_tokens", "total_tokens"]
    }
    summary.update(
        actual_calls=sum(not r["cache_hit"] for r in backend.records),
        reused_calls=sum(r["cache_hit"] for r in backend.records),
        usage=usage,
        api_wall_seconds=sum(
            r["wall_seconds"] for r in backend.records if not r["cache_hit"]
        ),
        semantic_validation_errors=sum(len(r["validation_errors"]) for r in semantic),
    )
    completed_calls = [
        read_json(path)
        for path in (output / "calls").glob("*.json")
        if not path.name.endswith(".request.json")
    ]
    summary.update(
        cumulative_calls=len(completed_calls),
        cumulative_api_wall_seconds=sum(r["wall_seconds"] for r in completed_calls),
        cumulative_usage={
            key: sum((r.get("usage") or {}).get(key, 0) or 0 for r in completed_calls)
            for key in ["prompt_tokens", "completion_tokens", "total_tokens"]
        },
    )
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
