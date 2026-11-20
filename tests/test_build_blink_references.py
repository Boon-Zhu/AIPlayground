"""眨眼源片段参照 CLI 契约测试。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src.blendshape import BLENDSHAPE_NAMES
from src.data.blink_references import BLINK_REFERENCE_SCHEMA_VERSION
from src.data.missing_evidence import EvidenceStatus, write_blendshape_evidence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "build_blink_references.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("build_blink_references", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_cli_builds_reusable_source_reference(tmp_path: Path) -> None:
    """显式 TEST ONLY 判据经完整源片段生成 sidecar。"""
    module = _load_module()
    clip_id = "fixture_cli_blink"
    blend_path = tmp_path / f"{clip_id}_blendshape.npy"
    sequence = np.zeros((10, 52), dtype=np.float32)
    left = BLENDSHAPE_NAMES.index("eyeBlinkLeft")
    right = BLENDSHAPE_NAMES.index("eyeBlinkRight")
    sequence[4:6, left] = 0.9
    sequence[4:6, right] = 0.9
    np.save(blend_path, sequence)
    write_blendshape_evidence(
        blend_path,
        statuses=[EvidenceStatus.RELIABLE] * 10,
        reasons=["ok"] * 10,
        metadata={"fixture": "TEST ONLY cli-blink-v1"},
    )

    code = module.main(
        [
            str(blend_path),
            "--clip-id",
            clip_id,
            "--fps",
            "10",
            "--close-threshold",
            "0.8",
            "--pair-tolerance-frames",
            "1",
            "--plateau-atol",
            "0.000001",
            "--rule-version",
            "TEST ONLY cli-blink-v1",
        ]
    )

    assert code == 0
    payload = json.loads(
        (tmp_path / f"{clip_id}_blink_reference.json").read_text(encoding="utf-8")
    )
    assert payload["schema_version"] == BLINK_REFERENCE_SCHEMA_VERSION
    assert payload["reference"]["close_threshold"] == 0.8
    assert payload["reference"]["pair_tolerance_frames"] == 1
    assert payload["reference"]["plateau_atol"] == 0.000001
    event = payload["reference"]["events"][0]
    assert event["representative_frame"] == 4.5
    assert event["left"]["complete"]
    assert event["right"]["complete"]
