"""共享契约与旧数据的兼容边界。"""

import json
from pathlib import Path

from src.data.contracts import (
    CONTRACT_VERSION,
    validate_context_payload,
    validate_raw_clip,
)


def context() -> dict:
    return {
        "current_line": "你好。",
        "dialogue_context": "",
        "character_overview": {
            "name": "甲",
            "traits": ["谨慎"],
            "current_emotion": "平静",
            "background": "警察",
            "notes": "收尾",
            "scene_summary": "见面。",
        },
    }


def test_film_context_no_neighbors_and_optional_fields() -> None:
    assert not validate_context_payload(
        context(), expected_line="你好。", require_dialogue=False
    )
    assert validate_context_payload(
        context(), expected_line="别的", require_dialogue=False
    )
    assert validate_context_payload(context())


def test_legacy_layout_and_diagnostic(tmp_path: Path) -> None:
    (tmp_path / "video.mp4").touch()
    (tmp_path / "transcript.txt").write_text("你好。")
    assert not validate_raw_clip(tmp_path, mode="legacy")
    assert validate_raw_clip(tmp_path, mode="film")
    (tmp_path / "context.json").write_text('{"character_overview":"{}"}')
    assert not validate_raw_clip(tmp_path, mode="legacy")
    (tmp_path / "context.json").write_text("{")
    assert validate_raw_clip(tmp_path, mode="legacy")[0].severity == "warning"
    (tmp_path / "context.json").write_text(json.dumps(context()))
    assert not validate_raw_clip(tmp_path, mode="film", version=CONTRACT_VERSION)
    assert validate_raw_clip(tmp_path, mode="film", version="future-v2")
