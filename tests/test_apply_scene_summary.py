"""scene_summary 迁移脚本测试（纯函数 + tmp_path）。

覆盖：plan/summary 汇总映射、payload 幂等补写、补写后通过 validate_context。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "apply_scene_summary_to_raw.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("apply_scene_summary_to_raw", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod() -> Any:
    return _load_module()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _payload() -> dict[str, Any]:
    return {
        "current_line": "你好",
        "dialogue_context": "甲：你好",
        "character_overview": {
            "name": "甲",
            "traits": ["爽朗"],
            "current_emotion": "平静",
        },
    }


class TestCollectSceneSummaries:
    def test_maps_clip_to_scene_summary(self, mod, tmp_path) -> None:
        root = tmp_path / "cs2_video"
        _write_json(
            root / "script_context" / "summary_cs2_video_0002.json",
            {"2": {"summary": "王多鱼向金先生推销自己。"}, "3": {"summary": ""}},
        )
        _write_json(
            root / "script_context" / "plan_cs2_video_0002.json",
            {
                "family_id": "cs2_video_0002",
                "plan": {
                    "cs2_video_0002_0001": {"scene_id": 2},
                    "cs2_video_0002_0002": {"scene_id": 3},
                    "cs2_video_0002_0003": {"scene_id": None},
                },
            },
        )

        mapping = mod.collect_scene_summaries(root)

        assert mapping == {"cs2_video_0002_0001": "王多鱼向金先生推销自己。"}

    def test_empty_root_returns_empty(self, mod, tmp_path) -> None:
        assert mod.collect_scene_summaries(tmp_path) == {}


class TestApplyToPayload:
    def test_patch_does_not_mutate_input_and_is_idempotent(self, mod) -> None:
        payload = _payload()

        patched, changed = mod.apply_to_payload(payload, "甲在打招呼。")

        assert changed is True
        assert patched["character_overview"]["scene_summary"] == "甲在打招呼。"
        assert "scene_summary" not in payload["character_overview"]
        again, changed_again = mod.apply_to_payload(patched, "甲在打招呼。")
        assert changed_again is False
        assert again is patched

    def test_missing_overview_returns_unchanged(self, mod) -> None:
        payload: dict[str, Any] = {"current_line": "你好"}
        out, changed = mod.apply_to_payload(payload, "概述")
        assert out is payload
        assert changed is False


class TestPatchedPayloadValidates:
    def test_validate_context_accepts_patched_payload(self, mod) -> None:
        from src.data.context_generate import validate_context

        patched, _ = mod.apply_to_payload(_payload(), "甲在打招呼。")

        assert validate_context(patched, expected_line="你好") == []
