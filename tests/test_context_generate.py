"""cs2_video 背景上下文生成测试（纯函数 + Mock 后端）。

测试策略：外部依赖（ffmpeg / DeepSeek API）全部替换为 stub，只在 tmp_path 下落盘。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from omegaconf import DictConfig, OmegaConf

from src.data import context_generate as cg


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def default_cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "api_base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "model": "deepseek-flash",
            "raw_root": "data/raw",
            "family_prefix": "cs2_video",
            "output_root": "data/context/cs2_video",
            "layer1": {
                "n_frames": 4,
                "detail": "original",
                "thinking": "enabled",
                "reasoning_effort": "high",
                "max_tokens": 4096,
            },
            "layer2": {
                "neighbor_span": 2,
                "thinking": "disabled",
                "max_tokens": 1024,
                "temperature": 0.0,
            },
            "review": {
                "vote_rounds": 2,
                "n_frames": 4,
                "detail": "original",
                "thinking": "enabled",
                "reasoning_effort": "low",
                "max_tokens": 8192,
            },
            "verify": {
                "enabled": True,
                "searches_per_family": 4,
                "max_results": 4,
                "key_file": None,
                "api_key_env": "TAVILY_API_KEY",
                "thinking": "disabled",
                "reasoning_effort": None,
                "max_tokens": 1024,
                "timeout": 30.0,
            },
            "selective_b": {
                "enabled": True,
                "detail": "original",
                "confidence_threshold": 0.7,
                "max_ratio": 0.15,
            },
            "requests_per_second": 5,
            "timeout": 120.0,
            "max_retries": 3,
            "retry_delay": 1.0,
        }
    )


def make_family(root: Path, family_id: str, lines: list[str]) -> None:
    """在 root 下建一个家族，片段 id 形如 {family_id}_0001。"""
    for index, line in enumerate(lines, start=1):
        clip_dir = root / f"{family_id}_{index:04d}"
        clip_dir.mkdir(parents=True)
        (clip_dir / cg.TRANSCRIPT_FILENAME).write_text(line, encoding="utf-8")
        (clip_dir / cg.VIDEO_FILENAME).write_bytes(b"")


class FakeBackend:
    """按顺序返回预设响应的假后端（元素为 Exception 时抛出）。"""

    def __init__(self, responses: list[Any]) -> None:
        self._responses: list[Any] = [
            item
            if isinstance(item, Exception)
            else json.dumps(item, ensure_ascii=False)
            for item in responses
        ]
        self.calls: list[dict[str, Any]] = []
        self.usage: dict[str, Any] | None = {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        }

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float | None,
        thinking: bool,
        reasoning_effort: str | None,
    ) -> cg.CompletionResult:
        self.calls.append(
            {
                "messages": messages,
                "thinking": thinking,
                "reasoning_effort": reasoning_effort,
            }
        )
        effect = self._responses.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return cg.CompletionResult(content=effect, usage=self.usage)


@pytest.fixture
def no_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_extract(video_path: Path, out_path: Path, **_: Any) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-jpeg")
        return out_path

    monkeypatch.setattr(cg, "extract_frame", fake_extract)


# ---------------------------------------------------------------------------
# 扫描 / 抽帧
# ---------------------------------------------------------------------------


def test_family_id_of() -> None:
    assert cg.family_id_of("cs2_video_0001_0002") == "cs2_video_0001"
    assert cg.family_id_of("cs2_video_xjzw_00001") == "cs2_video_xjzw"
    assert cg.family_id_of("nofamily") == "nofamily"


def test_scan_families_groups_and_sorts(tmp_path: Path) -> None:
    make_family(tmp_path, "cs2_video_0002", ["a", "b"])
    make_family(tmp_path, "cs2_video_0001", ["x", "y", "z"])
    (tmp_path / "unrelated").mkdir()

    families = cg.scan_families(tmp_path)

    assert [f.family_id for f in families] == ["cs2_video_0001", "cs2_video_0002"]
    assert families[0].n_clips == 3
    assert families[0].clips[0].clip_id == "cs2_video_0001_0001"
    assert families[0].clips[-1].clip_id == "cs2_video_0001_0003"


def test_select_frame_positions_includes_endpoints() -> None:
    assert cg.select_frame_positions(35, 4) == [0, 11, 22, 34]
    assert cg.select_frame_positions(3, 4) == [0, 1, 2]
    assert cg.select_frame_positions(0, 4) == []
    assert cg.select_frame_positions(10, 1) == [0]
    assert cg.select_frame_positions(4, 4) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# 暂缓策略 / 规范化
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("category", "multi_story", "source_known", "deferred", "reason"),
    [
        ("film_or_tv", False, True, False, None),
        ("film_or_tv", False, False, True, cg.DEFER_SOURCE_UNIDENTIFIED),
        ("variety", False, True, True, cg.DEFER_VARIETY),
        ("short_drama", False, True, True, cg.DEFER_BRAND_MULTI_STORY),
        ("film_or_tv", True, True, True, cg.DEFER_BRAND_MULTI_STORY),
        ("unknown", False, True, True, cg.DEFER_SOURCE_UNIDENTIFIED),
    ],
)
def test_resolve_deferral(
    category: str,
    multi_story: bool,
    source_known: bool,
    deferred: bool,
    reason: str | None,
) -> None:
    assert cg.resolve_deferral(category, multi_story, source_known) == (
        deferred,
        reason,
    )


def test_normalize_classification_coerces_invalid_values() -> None:
    record = cg.normalize_classification(
        "cs2_video_0001",
        {"category": "bogus", "confidence": "sure", "source": "", "cast": "x"},
        n_clips=7,
    )
    assert record["category"] == cg.CATEGORY_UNKNOWN
    assert record["confidence"] == "low"
    assert record["deferred"] is True
    assert record["defer_reason"] == cg.DEFER_SOURCE_UNIDENTIFIED
    assert record["cast"] == []
    assert record["n_clips"] == 7


def test_provenance_markdown_contains_key_facts() -> None:
    record = cg.normalize_classification(
        "cs2_video_0057",
        {
            "category": "short_drama",
            "confidence": "high",
            "multi_story": True,
            "source": "陈翔六点半",
            "cast": ["陈翔"],
            "evidence": {"visual": ["片头水印"], "text": ["开锁公司"]},
        },
        n_clips=25,
    )
    md = cg.render_provenance_markdown(record)
    assert "陈翔六点半" in md
    assert "止步第 1 层" in md
    assert "片头水印" in md


# ---------------------------------------------------------------------------
# 校验 / 装配
# ---------------------------------------------------------------------------


def _valid_payload() -> dict[str, Any]:
    return {
        "current_line": "你好",
        "dialogue_context": "甲：你好",
        "character_overview": {
            "name": "甲",
            "traits": ["爽朗"],
            "current_emotion": "平静",
        },
    }


def test_validate_context_accepts_valid() -> None:
    assert cg.validate_context(_valid_payload(), expected_line="你好") == []


def test_validate_context_rejects_missing_and_wrong_types() -> None:
    assert cg.validate_context("not-a-dict")

    missing = _valid_payload()
    del missing["dialogue_context"]
    assert any("dialogue_context" in e for e in cg.validate_context(missing))

    stringified = _valid_payload()
    stringified["character_overview"] = json.dumps(
        stringified["character_overview"], ensure_ascii=False
    )
    assert any("嵌套对象" in e for e in cg.validate_context(stringified))

    extra = _valid_payload()
    extra["character_overview"]["unsupported_field"] = "x"
    assert any("多余字段" in e for e in cg.validate_context(extra))

    assert any(
        "不一致" in e
        for e in cg.validate_context(_valid_payload(), expected_line="别的台词")
    )


def test_validate_context_accepts_optional_scene_summary() -> None:
    """scene_summary 为可选字段（2026-09-23）：存在时须为非空字符串。"""
    payload = _valid_payload()
    payload["character_overview"]["scene_summary"] = "王多鱼在餐厅向金先生推销自己。"
    assert cg.validate_context(payload, expected_line="你好") == []


def test_validate_context_rejects_bad_scene_summary() -> None:
    for bad in ("", None, 123):
        payload = _valid_payload()
        payload["character_overview"]["scene_summary"] = bad
        assert any("scene_summary" in e for e in cg.validate_context(payload))


def test_assemble_context_keeps_script_side_line() -> None:
    llm_out = {
        "dialogue_context": "甲：你好",
        "character_overview": {
            "name": "甲",
            "traits": ["x"],
            "current_emotion": "平静",
        },
        "confidence": 0.9,
    }
    payload = cg.assemble_context(llm_out, "原始台词")
    assert payload["current_line"] == "原始台词"
    assert set(payload) == set(cg.CONTEXT_FIELDS)


def test_parse_json_content_strips_fences() -> None:
    assert cg.parse_json_content('{"a": 1}') == {"a": 1}
    assert cg.parse_json_content('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        cg.parse_json_content("[1, 2]")


def test_complete_json_retries_on_malformed_content() -> None:
    """首轮返回半截 JSON 时提升 max_tokens 重试（0060 复核失败场景）。"""
    backend = FakeBackend(['{"chosen": "半截', {"chosen": "A"}])
    backend.max_tokens_ceiling = 16384  # type: ignore[attr-defined]

    payload, usage = cg._complete_json(
        backend,
        [{"role": "user", "content": "x"}],
        max_tokens=2048,
        temperature=None,
        thinking=True,
        reasoning_effort="low",
    )

    assert payload == {"chosen": "A"}
    assert usage is not None
    assert len(backend.calls) == 2


def test_complete_json_raises_after_retries() -> None:
    backend = FakeBackend(['{"broken', '{"still broken'])
    backend.max_tokens_ceiling = 8192  # type: ignore[attr-defined]

    with pytest.raises(ValueError, match="无法解析为 JSON"):
        cg._complete_json(
            backend,
            [{"role": "user", "content": "x"}],
            max_tokens=2048,
            temperature=None,
            thinking=True,
            reasoning_effort="low",
        )


def test_encode_image_data_url(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"\x89PNG")
    assert cg.encode_image_data_url(image).startswith("data:image/png;base64,")


# ---------------------------------------------------------------------------
# 第 1 层
# ---------------------------------------------------------------------------


def test_run_layer1_writes_classification_and_provenance(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二", "三", "四", "五"])
    make_family(raw_root, "cs2_video_0045", ["一", "二", "三", "四", "五"])
    out_root = tmp_path / "out"

    backend = FakeBackend(
        [
            {
                "category": "film_or_tv",
                "source": "电影《测试》",
                "confidence": "high",
                "multi_story": False,
                "cast": ["甲", "乙"],
                "cast_on_screen": [
                    {"name": "甲", "frame": 1, "cue": "短发"},
                    {"name": "乙", "frame": 2, "cue": "眼镜"},
                ],
                "candidates": [{"source": "备选", "why_not": "主演不符"}],
                "evidence": {"visual": ["台标"], "text": ["甲"]},
            },
            {
                "category": "film_or_tv",
                "source": "电影《测试》",
                "confidence": "high",
                "multi_story": False,
                "cast": ["甲", "乙"],
                "cast_on_screen": [
                    {"name": "甲", "frame": 1, "cue": "短发"},
                    {"name": "乙", "frame": 3, "cue": "眼镜"},
                ],
                "candidates": [],
                "evidence": {"visual": ["台标"], "text": ["甲"]},
            },
            {
                "category": "variety",
                "source": "《某综艺》",
                "confidence": "high",
                "multi_story": False,
                "cast": [],
                "cast_on_screen": [],
                "candidates": [],
                "evidence": {"visual": [], "text": []},
            },
            {
                "category": "variety",
                "source": "《某综艺》",
                "confidence": "high",
                "multi_story": False,
                "cast": [],
                "cast_on_screen": [],
                "candidates": [],
                "evidence": {"visual": [], "text": []},
            },
        ]
    )

    families = cg.scan_families(raw_root)
    records = cg.run_layer1(
        families,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert records["cs2_video_0001"]["deferred"] is False
    assert records["cs2_video_0001"]["verified_confidence"] == "high"
    assert records["cs2_video_0001"]["agreement"] is True
    assert records["cs2_video_0045"]["deferred"] is True
    assert records["cs2_video_0045"]["verified_confidence"] == "low"
    assert (out_root / cg.CLASSIFICATION_FILENAME).is_file()
    assert (out_root / "source_provenance" / "cs2_video_0001.md").is_file()
    # 第 1 层开启 reasoning
    assert backend.calls[0]["thinking"] is True
    assert backend.calls[0]["reasoning_effort"] == "high"
    # 每家族 4 帧
    frame_dir = out_root / "frames" / "cs2_video_0001"
    assert len(list(frame_dir.glob("*.jpg"))) == 4
    # 双通道：第二组帧另存 pass2/
    assert list((frame_dir / "pass2").glob("*.jpg"))
    # usage 落盘
    usage = json.loads(
        (out_root / cg.USAGE_LAYER1_FILENAME).read_text(encoding="utf-8")
    )
    assert usage["totals"]["total_tokens"] == 150 * len(backend.calls)


def test_run_layer1_dry_run_makes_no_calls(
    tmp_path: Path, default_cfg: DictConfig
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二"])
    out_root = tmp_path / "out"

    records = cg.run_layer1(
        cg.scan_families(raw_root),
        default_cfg,
        backend=None,
        out_root=out_root,
        dry_run=True,
        force=False,
    )
    assert records == {}
    assert not out_root.exists()


def _classification_response(source: str) -> dict[str, Any]:
    return {
        "category": "film_or_tv",
        "source": source,
        "confidence": "high",
        "multi_story": False,
        "cast": ["甲", "乙"],
        "cast_on_screen": [
            {"name": "甲", "frame": 1, "cue": "短发"},
            {"name": "乙", "frame": 3, "cue": "眼镜"},
        ],
        "candidates": [],
        "evidence": {},
    }


def test_run_layer1_force_keeps_other_families(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    """--force 只重跑选中的家族，不能清空其它家族。"""
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二", "三", "四", "五"])
    make_family(raw_root, "cs2_video_0002", ["一", "二", "三", "四", "五"])
    out_root = tmp_path / "out"
    families = cg.scan_families(raw_root)

    cg.run_layer1(
        families,
        default_cfg,
        backend=FakeBackend(
            [
                _classification_response("第一版"),
                _classification_response("第一版"),
                _classification_response("第二版"),
                _classification_response("第二版"),
            ]
        ),
        out_root=out_root,
        dry_run=False,
        force=False,
    )
    cg.run_layer1(
        [families[0]],
        default_cfg,
        backend=FakeBackend(
            [
                _classification_response("第一版-重跑"),
                _classification_response("第一版-重跑"),
            ]
        ),
        out_root=out_root,
        dry_run=False,
        force=True,
    )

    data = json.loads(
        (out_root / cg.CLASSIFICATION_FILENAME).read_text(encoding="utf-8")
    )
    assert data["cs2_video_0001"]["source"] == "第一版-重跑"
    assert data["cs2_video_0002"]["source"] == "第二版"


def test_run_layer1_isolates_family_failure(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    """单个家族失败不中断整批，错误单独落盘。"""
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一"])
    make_family(raw_root, "cs2_video_0002", ["一"])
    out_root = tmp_path / "out"

    records = cg.run_layer1(
        cg.scan_families(raw_root),
        default_cfg,
        backend=FakeBackend(
            [
                RuntimeError("boom"),
                _classification_response("OK"),
                _classification_response("OK"),
            ]
        ),
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert "cs2_video_0001" not in records
    assert records["cs2_video_0002"]["source"] == "OK"
    errors = json.loads(
        (out_root / cg.CLASSIFICATION_ERRORS_FILENAME).read_text(encoding="utf-8")
    )
    assert "boom" in errors["cs2_video_0001"]


# ---------------------------------------------------------------------------
# 第 2 层
# ---------------------------------------------------------------------------


def _film_record(family_id: str, n_clips: int) -> dict[str, Any]:
    """已通过双通道、可直接进入第 2 层的家族记录。"""
    raw = {
        "category": "film_or_tv",
        "source": "电影《测试》",
        "confidence": "high",
        "multi_story": False,
        "cast": ["甲", "乙"],
        "cast_on_screen": [
            {"name": "甲", "frame": 1, "cue": "短发"},
            {"name": "乙", "frame": 3, "cue": "眼镜"},
        ],
        "candidates": [],
        "evidence": {},
    }
    first = cg.normalize_classification(family_id, raw, n_clips=n_clips)
    second = cg.normalize_classification(family_id, raw, n_clips=n_clips)
    return cg.apply_verification(first, second)


def test_run_layer2_writes_valid_context_and_skips_deferred(
    tmp_path: Path, default_cfg: DictConfig
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["第一句", "第二句", "第三句"])
    make_family(raw_root, "cs2_video_0045", ["综艺一", "综艺二"])
    out_root = tmp_path / "out"

    records = {
        "cs2_video_0001": _film_record("cs2_video_0001", 3),
        "cs2_video_0045": cg.normalize_classification(
            "cs2_video_0045",
            {"category": "variety", "confidence": "high", "source": "综艺"},
            n_clips=2,
        ),
    }
    backend = FakeBackend(
        [
            {
                "dialogue_context": f"甲：{line}",
                "character_overview": {
                    "name": "甲",
                    "traits": ["沉稳"],
                    "current_emotion": "平静",
                },
                "confidence": 0.9,
                "needs_frame": False,
            }
            for line in ("第一句", "第二句", "第三句")
        ]
    )

    qa = cg.run_layer2(
        cg.scan_families(raw_root),
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    for clip in ("0001", "0002", "0003"):
        path = raw_root / f"cs2_video_0001_{clip}" / cg.CONTEXT_FILENAME
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert cg.validate_context(payload) == []
    # 综艺家族止步第 1 层
    assert not (raw_root / "cs2_video_0045_0001" / cg.CONTEXT_FILENAME).exists()
    assert qa["cs2_video_0001_0001"]["status"] == "ok"
    # 第 2 层关闭 thinking
    assert backend.calls[0]["thinking"] is False
    # qa_report.json 落盘且内容可读
    qa_path = out_root / cg.QA_REPORT_FILENAME
    assert qa_path.is_file()
    assert (
        json.loads(qa_path.read_text(encoding="utf-8"))["cs2_video_0001_0001"]["status"]
        == "ok"
    )


def test_run_layer2_is_idempotent(tmp_path: Path, default_cfg: DictConfig) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["唯一一句"])
    out_root = tmp_path / "out"
    records = {"cs2_video_0001": _film_record("cs2_video_0001", 1)}

    response = {
        "dialogue_context": "甲：唯一一句",
        "character_overview": {
            "name": "甲",
            "traits": ["x"],
            "current_emotion": "平静",
        },
        "confidence": 0.9,
    }
    backend = FakeBackend([response, response])
    families = cg.scan_families(raw_root)

    cg.run_layer2(
        families,
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )
    cg.run_layer2(
        families,
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )
    # 第二次运行命中幂等，只消费了 1 次 backend 调用
    assert len(backend.calls) == 1


def test_run_layer2_isolates_clip_failure(
    tmp_path: Path, default_cfg: DictConfig
) -> None:
    """单个片段失败不中断家族，后续片段照常产出。"""
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["第一句", "第二句"])
    out_root = tmp_path / "out"
    records = {"cs2_video_0001": _film_record("cs2_video_0001", 2)}
    good = {
        "dialogue_context": "甲：第二句",
        "character_overview": {
            "name": "甲",
            "traits": ["x"],
            "current_emotion": "平静",
        },
        "confidence": 0.9,
    }
    backend = FakeBackend([RuntimeError("boom"), good])

    qa = cg.run_layer2(
        cg.scan_families(raw_root),
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert qa["cs2_video_0001_0001"]["status"] == "error"
    assert qa["cs2_video_0001_0002"]["status"] == "ok"
    assert (raw_root / "cs2_video_0001_0002" / cg.CONTEXT_FILENAME).is_file()
    # qa_report 在家族处理完后增量落盘
    assert (out_root / cg.QA_REPORT_FILENAME).is_file()


def test_run_layer2_skips_pending_review(
    tmp_path: Path, default_cfg: DictConfig
) -> None:
    """待 P3 复核的家族不得提前生成 context.json。"""
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["唯一一句"])
    out_root = tmp_path / "out"
    record = _film_record("cs2_video_0001", 1)
    record["review_status"] = "pending"
    backend = FakeBackend([])

    cg.run_layer2(
        cg.scan_families(raw_root),
        {"cs2_video_0001": record},
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert backend.calls == []
    assert not (raw_root / "cs2_video_0001_0001" / cg.CONTEXT_FILENAME).exists()


# ---------------------------------------------------------------------------
# 校验 CLI 辅助
# ---------------------------------------------------------------------------


def test_run_validate_reports_errors(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["台词一", "台词二"])

    good = raw_root / "cs2_video_0001_0001" / cg.CONTEXT_FILENAME
    good.write_text(json.dumps(_valid_payload(), ensure_ascii=False), encoding="utf-8")
    bad = raw_root / "cs2_video_0001_0002" / cg.CONTEXT_FILENAME
    bad.write_text('{"current_line": "x"}', encoding="utf-8")

    report = cg.run_validate(cg.scan_families(raw_root))
    assert report["cs2_video_0001_0001"]["ok"] is False  # 台词不匹配
    assert report["cs2_video_0001_0002"]["ok"] is False


# ---------------------------------------------------------------------------
# ffmpeg（真实调用，缺 ffmpeg 时跳过）
# ---------------------------------------------------------------------------

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe 不可用",
)


def _make_tiny_video(path: Path, *, seconds: float = 1.0) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size=64x48:rate=10",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


@requires_ffmpeg
def test_probe_duration_and_extract_frame(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    _make_tiny_video(video, seconds=1.0)

    duration = cg.probe_duration_seconds(video)
    assert 0.5 <= duration <= 2.0

    frame = cg.extract_frame(video, tmp_path / "frames" / "mid.jpg")
    assert frame.is_file()
    assert frame.stat().st_size > 0
    # 编码回 data URL 可读（覆盖抽帧 → 内联的完整链路）
    assert cg.encode_image_data_url(frame).startswith("data:image/jpeg;base64,")


# ---------------------------------------------------------------------------
# 限流
# ---------------------------------------------------------------------------


def test_rate_limiter_enforces_interval() -> None:
    limiter = cg.RateLimiter(20.0)  # 最小间隔 0.05s
    start = time.monotonic()
    limiter.acquire()
    limiter.acquire()
    assert time.monotonic() - start >= 0.04


def test_rate_limiter_disabled_is_immediate() -> None:
    limiter = cg.RateLimiter(None)
    start = time.monotonic()
    for _ in range(3):
        limiter.acquire()
    assert time.monotonic() - start < 0.1


# ---------------------------------------------------------------------------
# 后端（Mock openai.OpenAI）
# ---------------------------------------------------------------------------


class _StubCompletions:
    def __init__(self, effects: list[Any]) -> None:
        self._effects = list(effects)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        effect = self._effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


class _StubClient:
    def __init__(self, effects: list[Any]) -> None:
        self.completions = _StubCompletions(effects)
        self.chat = types.SimpleNamespace(completions=self.completions)


def _chat_response(content: str) -> Any:
    message = types.SimpleNamespace(content=content)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


def _empty_chat_response(reasoning: str = "长思维链") -> Any:
    message = types.SimpleNamespace(content=None, reasoning_content=reasoning)
    choice = types.SimpleNamespace(message=message, finish_reason="length")
    return types.SimpleNamespace(choices=[choice])


def _truncated_chat_response(content: str = '{"category": "film_or_tv",') -> Any:
    """被 max_tokens 截断：content 非空但不是完整 JSON。"""
    message = types.SimpleNamespace(content=content)
    choice = types.SimpleNamespace(message=message, finish_reason="length")
    return types.SimpleNamespace(choices=[choice])


def _http_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.deepseek.com/chat/completions")


@pytest.fixture
def backend(default_cfg: DictConfig) -> cg.DeepSeekBackend:
    return cg.DeepSeekBackend(default_cfg)


def test_complete_disables_thinking_and_keeps_temperature(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    client = _StubClient([_chat_response('{"ok": 1}')])
    monkeypatch.setattr(openai, "OpenAI", lambda **_: client)

    result = backend.complete(
        [{"role": "user", "content": "x"}],
        max_tokens=128,
        temperature=0.0,
        thinking=False,
        reasoning_effort=None,
    )

    assert result.content == '{"ok": 1}'
    assert result.usage is None
    kwargs = client.completions.calls[0]
    assert kwargs["model"] == "deepseek-flash"
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert kwargs["temperature"] == 0.0
    assert "reasoning_effort" not in kwargs


def test_complete_enables_thinking_and_drops_temperature(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    client = _StubClient([_chat_response('{"ok": 1}')])
    monkeypatch.setattr(openai, "OpenAI", lambda **_: client)

    backend.complete(
        [{"role": "user", "content": "x"}],
        max_tokens=2048,
        temperature=0.0,
        thinking=True,
        reasoning_effort="high",
    )

    kwargs = client.completions.calls[0]
    assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert kwargs["reasoning_effort"] == "high"
    # 思考模式不支持 temperature
    assert "temperature" not in kwargs


def test_complete_requires_api_key(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        backend.complete(
            [{"role": "user", "content": "x"}],
            max_tokens=16,
            temperature=None,
            thinking=False,
            reasoning_effort=None,
        )


def test_complete_escalates_max_tokens_on_empty_content(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    """thinking 占满 max_tokens 时自动提升额度重试一次。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    client = _StubClient([_empty_chat_response(), _chat_response('{"ok": 1}')])
    monkeypatch.setattr(openai, "OpenAI", lambda **_: client)

    result = backend.complete(
        [{"role": "user", "content": "x"}],
        max_tokens=4096,
        temperature=None,
        thinking=True,
        reasoning_effort="high",
    )

    assert result.content == '{"ok": 1}'
    assert client.completions.calls[0]["max_tokens"] == 4096
    assert client.completions.calls[1]["max_tokens"] == 8192


def test_complete_escalates_on_truncated_output(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    """finish_reason=length（JSON 被截断）也要提升额度重试。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    client = _StubClient([_truncated_chat_response(), _chat_response('{"ok": 1}')])
    monkeypatch.setattr(openai, "OpenAI", lambda **_: client)

    result = backend.complete(
        [{"role": "user", "content": "x"}],
        max_tokens=4096,
        temperature=None,
        thinking=True,
        reasoning_effort="low",
    )

    assert result.content == '{"ok": 1}'
    assert client.completions.calls[0]["max_tokens"] == 4096
    assert client.completions.calls[1]["max_tokens"] == 8192


def test_complete_raises_when_ceiling_reached(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    """额度已到上限仍为空时，给出可诊断的报错。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    client = _StubClient([_empty_chat_response()])
    monkeypatch.setattr(openai, "OpenAI", lambda **_: client)

    with pytest.raises(RuntimeError, match="空 content"):
        backend.complete(
            [{"role": "user", "content": "x"}],
            max_tokens=32768,
            temperature=None,
            thinking=True,
            reasoning_effort="high",
        )


def test_parse_json_content_reports_preview() -> None:
    with pytest.raises(ValueError, match="不是合法 JSON"):
        cg.parse_json_content("我无法确定这部剧的来源。")


def test_call_with_retry_recovers_from_rate_limit(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setattr(cg.time, "sleep", lambda *_: None)
    error = openai.RateLimitError(
        "429", response=httpx.Response(429, request=_http_request()), body=None
    )
    client = _StubClient([error, _chat_response("ok")])

    result = backend._call_with_retry(client, {"model": "deepseek-flash"})

    assert result.choices[0].message.content == "ok"
    assert len(client.completions.calls) == 2


def test_call_with_retry_strips_thinking_on_bad_request(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setattr(cg.time, "sleep", lambda *_: None)
    error = openai.BadRequestError(
        "unknown field: thinking",
        response=httpx.Response(400, request=_http_request()),
        body=None,
    )
    client = _StubClient([error, _chat_response("ok")])
    kwargs: dict[str, Any] = {
        "model": "deepseek-flash",
        "extra_body": {"thinking": {"type": "enabled"}},
        "reasoning_effort": "high",
    }

    result = backend._call_with_retry(client, kwargs)

    assert result.choices[0].message.content == "ok"
    second = client.completions.calls[1]
    assert second["extra_body"] == {}
    assert "reasoning_effort" not in second


def test_call_with_retry_raises_after_exhaustion(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setattr(cg.time, "sleep", lambda *_: None)
    errors: list[Any] = [
        openai.APIConnectionError(request=_http_request())
        for _ in range(backend._max_retries + 1)
    ]
    client = _StubClient(errors)

    with pytest.raises(RuntimeError, match="API 调用失败"):
        backend._call_with_retry(client, {"model": "deepseek-flash"})


def test_call_with_retry_reraises_non_thinking_bad_request(
    monkeypatch: pytest.MonkeyPatch, backend: cg.DeepSeekBackend
) -> None:
    monkeypatch.setattr(cg.time, "sleep", lambda *_: None)
    error = openai.BadRequestError(
        "invalid messages",
        response=httpx.Response(400, request=_http_request()),
        body=None,
    )
    client = _StubClient([error])

    with pytest.raises(openai.BadRequestError):
        backend._call_with_retry(client, {"model": "deepseek-flash"})
    assert len(client.completions.calls) == 1


# ---------------------------------------------------------------------------
# D8：结构化置信度 / 双通道一致性 / usage
# ---------------------------------------------------------------------------


def test_select_frame_positions_alt_disjoint_and_small_family() -> None:
    primary = cg.select_frame_positions(35, 4)
    alt = cg.select_frame_positions_alt(35, 4)
    assert alt == [4, 13, 21, 30]
    assert not set(primary) & set(alt)
    # 家族过小时无法给出独立第二组
    assert cg.select_frame_positions_alt(4, 4) == []
    assert cg.select_frame_positions_alt(1, 4) == []


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("电影《活着》(1994)", "电影活着1994", True),
        ("电影《活着》", "电视剧《福贵》", False),
        ("unknown", "电影《活着》", False),
        ("", "电影《活着》", False),
        # 同一作品的不同写法（用户实测的甄嬛传 / 动物世界场景）
        (
            "电视剧《甄嬛传》2011（高清版）",
            "电视剧《甄嬛传》（2011，东方卫视高清版播出）",
            True,
        ),
        ("电影《动物世界》（2018）", "动物世界 (2018)", True),
        # 同源但不同作品：不得合并
        ("电视剧《致青春》（2016）", "电影《致我们终将逝去的青春》（2013）", False),
        ("电影《活着》（1994）", "电视剧《福贵》（2005）", False),
    ],
)
def test_sources_agree(left: str, right: str, expected: bool) -> None:
    assert cg.sources_agree(left, right) is expected


def test_work_key_groups_spellings_but_keeps_works_apart() -> None:
    assert cg._work_key("电视剧《甄嬛传》2011（高清版）") == cg._work_key(
        "电视剧《甄嬛传》（2011，东方卫视高清版播出）"
    )
    assert cg._work_key("电影《动物世界》（2018）") == cg._work_key("动物世界 (2018)")
    assert cg._work_key("电影《活着》（1994）") != cg._work_key(
        "电视剧《福贵》（2005）"
    )


def test_compute_verified_confidence_levels() -> None:
    two = [{"name": "葛优", "frame": 1}, {"name": "郭涛", "frame": 3}]
    one = [{"name": "张嘉益", "frame": 1}]
    unresolved = [{"source": "备选", "why_not": ""}]

    def level(**kwargs: Any) -> str:
        return cg.compute_verified_confidence(**kwargs)[0]

    assert (
        level(category="film_or_tv", cast_on_screen=two, candidates=[], agreement=True)
        == "high"
    )
    assert (
        level(category="film_or_tv", cast_on_screen=one, candidates=[], agreement=True)
        == "low"
    )
    assert (
        level(category="film_or_tv", cast_on_screen=two, candidates=[], agreement=False)
        == "medium"
    )
    assert (
        level(
            category="film_or_tv",
            cast_on_screen=two,
            candidates=unresolved,
            agreement=True,
        )
        == "medium"
    )
    assert (
        level(category="film_or_tv", cast_on_screen=two, candidates=[], agreement=None)
        == "medium"
    )
    assert (
        level(category="unknown", cast_on_screen=[], candidates=[], agreement=True)
        == "low"
    )


def test_apply_verification_marks_pending_on_disagreement() -> None:
    record = cg.normalize_classification(
        "cs2_video_0001",
        {
            "category": "film_or_tv",
            "source": "电影《活着》",
            "confidence": "high",
            "cast_on_screen": [
                {"name": "葛优", "frame": 1},
                {"name": "郭涛", "frame": 3},
            ],
            "candidates": [],
        },
        n_clips=49,
    )
    second = cg.normalize_classification(
        "cs2_video_0001",
        {"category": "film_or_tv", "source": "电视剧《福贵》", "confidence": "high"},
        n_clips=49,
    )

    verified = cg.apply_verification(record, second)

    assert verified["verified_confidence"] == "medium"
    assert verified["agreement"] is False
    assert verified["review_status"] == "pending"
    assert verified["deferred"] is False
    assert verified["review_candidates"] == ["电影《活着》", "电视剧《福贵》"]
    assert [item["source"] for item in verified["passes"]] == [
        "电影《活着》",
        "电视剧《福贵》",
    ]


def test_apply_verification_agreement_promotes_to_high() -> None:
    raw = {
        "category": "film_or_tv",
        "source": "电影《活着》",
        "confidence": "high",
        "cast_on_screen": [{"name": "葛优", "frame": 1}, {"name": "郭涛", "frame": 3}],
        "candidates": [],
    }
    record = cg.normalize_classification("cs2_video_0001", raw, n_clips=49)
    second = cg.normalize_classification(
        "cs2_video_0001",
        {
            "category": "film_or_tv",
            "source": "电影《活着》(1994)",
            "confidence": "high",
        },
        n_clips=49,
    )

    verified = cg.apply_verification(record, second)

    assert verified["verified_confidence"] == "high"
    assert verified["agreement"] is True
    assert verified["deferred"] is False


def test_run_layer1_dual_pass_disagreement_goes_pending(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二", "三", "四", "五"])
    out_root = tmp_path / "out"
    backend = FakeBackend(
        [
            _classification_response("电影《活着》"),
            _classification_response("电视剧《福贵》"),
        ]
    )

    records = cg.run_layer1(
        cg.scan_families(raw_root),
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    record = records["cs2_video_0001"]
    assert record["agreement"] is False
    assert record["verified_confidence"] == "medium"
    assert record["review_status"] == "pending"
    assert record["deferred"] is False
    assert len(backend.calls) == 2


def test_run_layer1_usage_report_written(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二", "三", "四", "五"])
    out_root = tmp_path / "out"

    cg.run_layer1(
        cg.scan_families(raw_root),
        default_cfg,
        backend=FakeBackend(
            [_classification_response("A"), _classification_response("A")]
        ),
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    usage = json.loads(
        (out_root / cg.USAGE_LAYER1_FILENAME).read_text(encoding="utf-8")
    )
    assert usage["totals"]["total_tokens"] == 300
    assert len(usage["calls"]) == 2
    assert usage["calls"][0]["family_id"] == "cs2_video_0001"


# ---------------------------------------------------------------------------
# CLI（子进程，端到端）
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P3：家族级复核（候选投票 + 二选一 + 人工介入）
# ---------------------------------------------------------------------------


def _pending_record(
    family_id: str, n_clips: int, *, first: str, second: str
) -> dict[str, Any]:
    """构造一个双通道不一致 → medium/pending 的家族记录。"""
    raw = {
        "category": "film_or_tv",
        "source": first,
        "confidence": "high",
        "multi_story": False,
        "cast": ["甲", "乙"],
        "cast_on_screen": [{"name": "甲", "frame": 1}, {"name": "乙", "frame": 3}],
        "candidates": [],
        "evidence": {},
    }
    first_pass = cg.normalize_classification(family_id, raw, n_clips=n_clips)
    second_pass = cg.normalize_classification(
        family_id, dict(raw, source=second), n_clips=n_clips
    )
    return cg.apply_verification(first_pass, second_pass)


def test_select_frame_positions_vote_avoids_used_groups() -> None:
    used = [
        cg.select_frame_positions(9, 4),
        cg.select_frame_positions_alt(9, 4),
    ]
    first = cg.select_frame_positions_vote(9, 4, used=used)
    assert first, "应能找到与既有两组都不同的第三组帧"
    assert first not in used

    used.append(first)
    second = cg.select_frame_positions_vote(9, 4, used=used)
    assert second and second not in used


def test_build_review_messages_lists_candidates(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二", "三", "四", "五"])
    family = cg.scan_families(raw_root)[0]
    frame = tmp_path / "f.jpg"
    frame.write_bytes(b"fake")

    messages = cg.build_review_messages(
        family,
        ["电影《活着》", "电视剧《福贵》"],
        [(family.clips[0], frame)],
        detail="original",
    )

    user_content = messages[1]["content"]
    assert any(
        "电影《活着》" in block.get("text", "")
        and "电视剧《福贵》" in block.get("text", "")
        for block in user_content
        if isinstance(block, dict)
    )
    assert any(block.get("type") == "image_url" for block in user_content)


@pytest.mark.parametrize(
    ("votes", "candidates", "pass_sources", "expected"),
    [
        (
            ["A", "A"],
            ["A", "B"],
            ["A", "B"],
            "A",
        ),
        (
            ["A", "B"],
            ["A", "B"],
            ["A", "B"],
            None,
        ),
        (
            ["none", "none"],
            ["A", "B"],
            ["A", "B"],
            None,
        ),
        # 投票选了「与两个通道都不同」的第三候选 → 转人工
        (
            ["C", "C"],
            ["A", "B", "C"],
            ["A", "B"],
            None,
        ),
        # 候选清单为空 → 转人工
        (
            ["A", "A"],
            [],
            ["A"],
            None,
        ),
        # 同一作品的两种写法 → 合并计票，构成多数（甄嬛传 / 动物世界场景）
        (
            [
                "电视剧《甄嬛传》2011（高清版）",
                "电视剧《甄嬛传》（2011，东方卫视播出）",
            ],
            ["电视剧《甄嬛传》2011（高清版）", "神话 (2010)"],
            ["电视剧《甄嬛传》2011（高清版）", "神话 (2010)"],
            # 合并计票后取信息最完整的写法
            "电视剧《甄嬛传》（2011，东方卫视播出）",
        ),
    ],
)
def test_aggregate_votes(
    votes: list[str],
    candidates: list[str],
    pass_sources: list[str],
    expected: str | None,
) -> None:
    chosen, reasons = cg.aggregate_votes(
        votes, candidates=candidates, pass_sources=pass_sources
    )
    assert chosen == expected
    assert reasons


def test_run_review_resolves_by_vote(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", [str(i) for i in range(9)])
    out_root = tmp_path / "out"
    records = {
        "cs2_video_0001": _pending_record(
            "cs2_video_0001", 9, first="电影《活着》", second="电视剧《福贵》"
        )
    }
    assert records["cs2_video_0001"]["review_status"] == "pending"
    backend = FakeBackend([{"chosen": "电影《活着》"}, {"chosen": "电影《活着》"}])

    queue = cg.run_review(
        cg.scan_families(raw_root),
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert records["cs2_video_0001"]["review_status"] == "resolved_by_vote"
    assert records["cs2_video_0001"]["source"] == "电影《活着》"
    assert "cs2_video_0001" in queue["resolved"]
    assert queue["needs_human"] == {}
    written = json.loads(
        (out_root / cg.REVIEW_QUEUE_FILENAME).read_text(encoding="utf-8")
    )
    assert written["resolved"]["cs2_video_0001"]["source"] == "电影《活着》"
    assert (out_root / cg.USAGE_REVIEW_FILENAME).is_file()


def test_run_review_escalates_to_human_on_tie(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", [str(i) for i in range(9)])
    out_root = tmp_path / "out"
    records = {
        "cs2_video_0001": _pending_record(
            "cs2_video_0001", 9, first="电影《活着》", second="电视剧《福贵》"
        )
    }
    backend = FakeBackend([{"chosen": "电影《活着》"}, {"chosen": "电视剧《福贵》"}])

    queue = cg.run_review(
        cg.scan_families(raw_root),
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert records["cs2_video_0001"]["review_status"] == "needs_human"
    assert "cs2_video_0001" in queue["needs_human"]
    # 转人工后仍未定案
    assert records["cs2_video_0001"]["source"] == "电影《活着》"


def test_run_review_skips_not_required_and_is_idempotent(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", [str(i) for i in range(9)])
    out_root = tmp_path / "out"
    records = {"cs2_video_0001": _film_record("cs2_video_0001", 9)}
    assert records["cs2_video_0001"]["review_status"] == "not_required"
    backend = FakeBackend([])

    cg.run_review(
        cg.scan_families(raw_root),
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert backend.calls == []


def test_run_review_dry_run_writes_nothing(
    tmp_path: Path, default_cfg: DictConfig
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", [str(i) for i in range(9)])
    out_root = tmp_path / "out"
    records = {
        "cs2_video_0001": _pending_record(
            "cs2_video_0001", 9, first="电影《活着》", second="电视剧《福贵》"
        )
    }

    queue = cg.run_review(
        cg.scan_families(raw_root),
        records,
        default_cfg,
        backend=None,
        out_root=out_root,
        dry_run=True,
        force=False,
    )

    assert queue == {"resolved": {}, "needs_human": {}}
    assert not out_root.exists()


def test_unknown_source_with_candidates_goes_to_review() -> None:
    """来源未辨但候选里有具体来源 → 走 P3 复核，而不是直接暂缓（0060 场景）。"""
    raw = {
        "category": "film_or_tv",
        "source": "unknown",
        "confidence": "low",
        "multi_story": False,
        "cast": [],
        "cast_on_screen": [],
        "candidates": [],
    }
    first = cg.normalize_classification("cs2_video_0060", raw, n_clips=43)
    second = cg.normalize_classification(
        "cs2_video_0060",
        dict(raw, source="电影《致我们终将逝去的青春》（2013）"),
        n_clips=43,
    )
    verified = cg.apply_verification(first, second)

    assert verified["review_candidates"]
    assert verified["deferred"] is False
    assert verified["review_status"] == "pending"
    assert verified["verified_confidence"] == "low"


def test_unknown_source_without_candidates_is_deferred() -> None:
    raw = {
        "category": "film_or_tv",
        "source": "unknown",
        "confidence": "low",
        "multi_story": False,
        "cast": [],
        "cast_on_screen": [],
        "candidates": [],
    }
    first = cg.normalize_classification("cs2_video_9999", raw, n_clips=5)
    verified = cg.apply_verification(
        first, cg.normalize_classification("cs2_video_9999", raw, n_clips=5)
    )

    assert verified["review_candidates"] == []
    assert verified["deferred"] is True
    assert verified["defer_reason"] == cg.DEFER_SOURCE_UNIDENTIFIED


def test_effective_review_status_falls_back_for_legacy_records() -> None:
    """旧记录没有 review_status 时按 verified_confidence 保守推断。"""
    assert cg.effective_review_status({"verified_confidence": "high"}) == "not_required"
    assert cg.effective_review_status({"verified_confidence": "medium"}) == "pending"
    assert cg.effective_review_status({"verified_confidence": "low"}) == "pending"
    assert cg.effective_review_status({}) == "pending"
    assert (
        cg.effective_review_status({"review_status": "resolved_by_vote"})
        == "resolved_by_vote"
    )


def test_run_review_never_overwrites_human_resolution(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    """人工已定案的家族不得被 P3 覆盖（真实事故：0027 被改回《福贵》）。"""
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0027", [str(i) for i in range(9)])
    out_root = tmp_path / "out"
    record = _pending_record(
        "cs2_video_0027", 9, first="电影《活着》", second="电视剧《福贵》"
    )
    record["source"] = "电影《活着》（1994，张艺谋）"
    record["verified_confidence"] = "high"
    record["review_status"] = "resolved_by_human"
    record["deferred"] = False
    record["defer_reason"] = None
    backend = FakeBackend([])

    queue = cg.run_review(
        cg.scan_families(raw_root),
        {"cs2_video_0027": record},
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert backend.calls == []
    assert record["review_status"] == "resolved_by_human"
    assert record["source"] == "电影《活着》（1994，张艺谋）"
    assert queue == {"resolved": {}, "needs_human": {}}


def test_run_review_ignores_legacy_high_records(
    tmp_path: Path, default_cfg: DictConfig, no_ffmpeg: None
) -> None:
    """旧记录（无 review_status）但 verified=high 的家族不应被复核。"""
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", [str(i) for i in range(9)])
    out_root = tmp_path / "out"
    record = _film_record("cs2_video_0001", 9)
    record.pop("review_status")
    backend = FakeBackend([])

    cg.run_review(
        cg.scan_families(raw_root),
        {"cs2_video_0001": record},
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert backend.calls == []


def _run_cli(args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "src.data.context_generate", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_scan_dry_run(tmp_path: Path) -> None:
    make_family(tmp_path, "cs2_video_0001", ["一", "二"])
    repo_root = Path(__file__).resolve().parents[1]

    proc = _run_cli(
        ["scan", "--raw-root", str(tmp_path), "--limit", "1"], cwd=repo_root
    )

    assert proc.returncode == 0, proc.stderr
    assert "cs2_video_0001" in proc.stdout


def test_cli_classify_dry_run_writes_nothing(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    make_family(raw_root, "cs2_video_0001", ["一", "二"])
    out_root = tmp_path / "out"
    repo_root = Path(__file__).resolve().parents[1]

    proc = _run_cli(
        [
            "classify",
            "--dry-run",
            "--raw-root",
            str(raw_root),
            "--out-root",
            str(out_root),
        ],
        cwd=repo_root,
    )

    assert proc.returncode == 0, proc.stderr
    assert not out_root.exists()


def test_cli_missing_config_exits_nonzero(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proc = _run_cli(
        ["scan", "--cfg", str(tmp_path / "nope.yaml"), "--raw-root", str(tmp_path)],
        cwd=repo_root,
    )
    assert proc.returncode == 1
    assert "配置文件不存在" in proc.stderr


# ---------------------------------------------------------------------------
# 检索验证（D9 / A′）
# ---------------------------------------------------------------------------


def test_set_source_invalidates_stale_cast() -> None:
    """来源改判时必须清空旧 cast（0031 → 芈月/义渠王 事故的不变量）。"""
    record: dict[str, Any] = {
        "source": "《芈月传》",
        "cast": ["义渠王（高云翔）", "芈月（孙俪）"],
    }

    cg.set_source(record, "《花木兰》（2009）")
    assert record["cast"] == []
    assert record["cast_stale"] is True

    cg.set_source(record, "《花木兰》（2009）", cast=["赵薇（花木兰）"])
    assert record["cast"] == ["赵薇（花木兰）"]
    assert record["cast_stale"] is False

    # 来源不变且未提供新卡司 → 不动 cast
    cg.set_source(record, "《花木兰》（2009）")
    assert record["cast"] == ["赵薇（花木兰）"]


def test_verify_backfills_cast(
    tmp_path: Path, default_cfg: DictConfig, stub_search: list[str]
) -> None:
    """verify 判定一致时应把检索到的卡司回填，覆盖陈旧的旧作品卡司。"""
    out_root = tmp_path / "out"
    seed = _verify_seed()
    seed["source"] = "《花木兰》（2009）"
    seed["cast"] = ["义渠王（高云翔）", "芈月（孙俪）"]  # 陈旧
    records = {"cs2_video_0003": seed}
    backend = FakeBackend(
        [
            {
                "verdict": "confirm",
                "source": "《花木兰》（2009）",
                "cast": ["赵薇（花木兰）", "胡军（门独）"],
                "reason": "卡司表对上",
                "evidence_used": [],
            }
        ]
    )

    cg.verify_sources_with_retrieval(
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert records["cs2_video_0003"]["cast"] == ["赵薇（花木兰）", "胡军（门独）"]
    assert records["cs2_video_0003"]["cast_stale"] is False


def test_render_cast_gives_both_names() -> None:
    """卡司顺序不统一，渲染时应同时给出括号内外两个名字。"""
    assert cg.render_cast(["葛优（徐福贵）", "黄才伦"]) == "葛优·徐福贵、黄才伦"
    assert cg.render_cast(["8号陪审员（何冰）"]) == "8号陪审员·何冰"
    assert cg.render_cast([]) == "（未知）"


def test_strip_brackets_keeps_title_core() -> None:
    assert (
        cg._strip_brackets("电影《唐山大地震》（2010，冯小刚）") == "电影《唐山大地震》"
    )
    assert cg._strip_brackets("") == ""


def test_build_search_queries_uses_candidates_and_actors() -> None:
    record = {
        "source": "电影《唐山大地震》（2010，冯小刚）",
        "review_candidates": ["电影《孔雀》（2005）", "电影《归来》（2014）"],
        "cast_on_screen": [
            {"name": "陈瑾", "frame": 3},
            {"name": "未知", "frame": 2},
        ],
    }

    queries = cg.build_search_queries(record, max_queries=4)

    assert len(queries) <= 4
    assert any("孔雀" in q for q in queries)
    assert any("陈瑾" in q for q in queries)
    assert all("未知" not in q for q in queries)


def test_build_verify_messages_includes_evidence_and_context() -> None:
    record = {
        "family_id": "cs2_video_0003",
        "source": "电影《唐山大地震》",
        "category": "film_or_tv",
        "review_candidates": ["电影《孔雀》"],
        "cast_on_screen": [{"name": "陈瑾", "frame": 3}],
    }

    messages = cg.build_verify_messages(record, ["# 检索: x\n1. 百度百科 演员表"])

    user = messages[1]["content"]
    assert "当前判定" in user
    assert "陈瑾" in user
    assert "百度百科" in user


def _verify_seed(status: str = "not_required") -> dict[str, Any]:
    return {
        "family_id": "cs2_video_0003",
        "category": "film_or_tv",
        "source": "电影《唐山大地震》",
        "confidence": "high",
        "verified_confidence": "high",
        "review_status": status,
        "deferred": False,
        "review_candidates": ["电影《孔雀》"],
        "cast_on_screen": [{"name": "陈瑾", "frame": 3}],
    }


@pytest.fixture
def stub_search(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """替换检索与密钥解析，记录检索词。"""
    seen: list[str] = []

    def fake_resolve(
        key_file: str | None = None, env_var: str = "TAVILY_API_KEY"
    ) -> str:
        return "test-key"

    def fake_search(
        query: str, *, api_key: str, max_results: int = 5, timeout: float = 30.0
    ) -> dict[str, Any]:
        seen.append(query)
        return {
            "answer": "百度百科演员表",
            "results": [{"title": "t", "url": "u", "content": "c"}],
        }

    monkeypatch.setattr(cg, "resolve_api_key", fake_resolve)
    monkeypatch.setattr(cg, "tavily_search", fake_search)
    return seen


def test_verify_confirms_matching_source(
    tmp_path: Path, default_cfg: DictConfig, stub_search: list[str]
) -> None:
    out_root = tmp_path / "out"
    records = {"cs2_video_0003": _verify_seed()}
    backend = FakeBackend(
        [
            {
                "verdict": "confirm",
                "source": "电影《唐山大地震》",
                "reason": "卡司表载陈瑾饰董桂兰",
                "evidence_used": ["百度百科"],
            }
        ]
    )

    report = cg.verify_sources_with_retrieval(
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert report["cs2_video_0003"]["verdict"] == "confirm"
    assert report["cs2_video_0003"]["agree"] is True
    assert records["cs2_video_0003"]["review_status"] == "not_required"
    assert stub_search, "应实际发起检索"
    written = json.loads(
        (out_root / cg.RETRIEVAL_REPORT_FILENAME).read_text(encoding="utf-8")
    )
    assert written["cs2_video_0003"]["verdict"] == "confirm"
    assert (out_root / cg.USAGE_VERIFY_FILENAME).is_file()


def test_verify_revise_marks_needs_human_without_overwriting(
    tmp_path: Path, default_cfg: DictConfig, stub_search: list[str]
) -> None:
    out_root = tmp_path / "out"
    records = {"cs2_video_0003": _verify_seed()}
    backend = FakeBackend(
        [
            {
                "verdict": "revise",
                "source": "电影《孔雀》",
                "reason": "检索证据更支持孔雀",
                "evidence_used": ["某影评"],
            }
        ]
    )

    report = cg.verify_sources_with_retrieval(
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert report["cs2_video_0003"]["verdict"] == "revise"
    # 冲突时只标记、不静默改判
    assert records["cs2_video_0003"]["source"] == "电影《唐山大地震》"
    assert records["cs2_video_0003"]["review_status"] == "needs_human"


def test_verify_never_clobbers_unrelated_families(
    tmp_path: Path, default_cfg: DictConfig, stub_search: list[str]
) -> None:
    """真实事故回归：verify 只处理子集时，不得把整文件覆盖成子集。"""
    out_root = tmp_path / "out"
    out_root.mkdir()
    other = _verify_seed()
    other["family_id"] = "cs2_video_0008"
    other["source"] = "电影《烈日灼心》"
    cg._write_json(
        out_root / cg.CLASSIFICATION_FILENAME,
        {"cs2_video_0003": _verify_seed(), "cs2_video_0008": other},
    )
    # 模拟旧行为：调用方只传过滤后的子集
    records = {"cs2_video_0003": _verify_seed()}
    backend = FakeBackend(
        [
            {
                "verdict": "confirm",
                "source": "电影《唐山大地震》",
                "reason": "卡司对上",
                "evidence_used": [],
            }
        ]
    )

    cg.verify_sources_with_retrieval(
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    on_disk = json.loads(
        (out_root / cg.CLASSIFICATION_FILENAME).read_text(encoding="utf-8")
    )
    assert set(on_disk) == {"cs2_video_0003", "cs2_video_0008"}
    assert on_disk["cs2_video_0008"]["source"] == "电影《烈日灼心》"
    assert on_disk["cs2_video_0003"]["retrieval_verification"]["verdict"] == "confirm"


def test_verify_inconclusive_same_source_still_counts_as_agree(
    tmp_path: Path, default_cfg: DictConfig, stub_search: list[str]
) -> None:
    """检索证据不足（inconclusive）但指向同一作品时，agree 应为 True。"""
    out_root = tmp_path / "out"
    records = {"cs2_video_0003": _verify_seed()}
    backend = FakeBackend(
        [
            {
                "verdict": "inconclusive",
                "source": "电影《唐山大地震》",
                "reason": "只能确认一名演员，证据不足",
                "evidence_used": [],
            }
        ]
    )

    report = cg.verify_sources_with_retrieval(
        records,
        default_cfg,
        backend=backend,
        out_root=out_root,
        dry_run=False,
        force=False,
    )

    assert report["cs2_video_0003"]["verdict"] == "inconclusive"
    assert report["cs2_video_0003"]["agree"] is True
    # 证据不足不改变生产决策（仍可进第 2 层）
    assert records["cs2_video_0003"]["review_status"] == "not_required"


def test_verify_skips_human_verified_and_dry_run_writes_nothing(
    tmp_path: Path, default_cfg: DictConfig, stub_search: list[str]
) -> None:
    out_root = tmp_path / "out"
    records = {
        "cs2_video_0003": _verify_seed(status="resolved_by_human"),
        "cs2_video_0008": _verify_seed(),
    }
    records["cs2_video_0008"]["source"] = "电影《烈日灼心》"

    report = cg.verify_sources_with_retrieval(
        records,
        default_cfg,
        backend=None,
        out_root=out_root,
        dry_run=True,
        force=False,
    )

    assert report == {}
    assert stub_search == []
    assert not out_root.exists()
