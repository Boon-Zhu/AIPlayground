"""历史缺失证据转换必须验证 GT 绑定及逐帧 replay。"""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.prepare_loss_experiment import verify_evidence
from src.data.fingerprints import file_sha256


def _fixture(tmp_path: Path, missing: int = 0) -> tuple[Path, Path]:
    root = tmp_path / "clip"
    root.mkdir()
    path = root / "clip_blendshape.npy"
    np.save(path, np.full((5, 52), 0.5, dtype=np.float32))
    status = root / "clip_video_status.json"
    status.write_text(
        json.dumps(
            {
                "clip_id": "clip",
                "status": "ok",
                "steps": {"blendshape": str(path)},
                "stats": {
                    "valid_frames": 5 - missing,
                    "no_face_frames": missing,
                    "multi_face_frames": 0,
                    "total_frames": 5,
                },
            }
        )
    )
    return path, status


def test_zero_missing_requires_bound_truth(tmp_path: Path) -> None:
    path, status = _fixture(tmp_path)
    mask, metadata = verify_evidence(path, status, None)
    assert mask.all() and metadata["kind"] == "aggregate_zero_missing"
    with pytest.raises(ValueError, match="historical_truth_mismatch"):
        verify_evidence(path, status, {"sha256": "wrong"})
    declared = tmp_path / "different.npy"
    np.save(declared, np.zeros((5, 52), dtype=np.float32))
    payload = json.loads(status.read_text())
    payload["steps"]["blendshape"] = str(declared)
    status.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="status_declared_truth_mismatch"):
        verify_evidence(path, status, None)


def test_missing_frames_require_verified_replay(tmp_path: Path) -> None:
    path, status = _fixture(tmp_path, missing=1)
    with pytest.raises(ValueError, match="pending_frame_evidence"):
        verify_evidence(path, status, None)
    mask_path = tmp_path / "mask.npy"
    raw_path = tmp_path / "raw.npy"
    np.save(mask_path, np.array([True, True, False, True, True]))
    raw = np.load(path)
    raw[2] = np.nan
    np.save(raw_path, raw)
    old = {
        "sha256": file_sha256(path),
        "edge_evidence": {
            "kind": "replay_valid_mask",
            "mask_path": str(mask_path),
            "mask_file_sha256": file_sha256(mask_path),
            "replay_filled_path": str(path),
            "raw_unfilled_path": str(raw_path),
        },
    }
    mask, _ = verify_evidence(path, status, old)
    assert mask.tolist() == [True, True, False, True, True]
    np.save(mask_path, np.ones(5, dtype=bool))
    with pytest.raises(ValueError, match="replay_mask_fingerprint_mismatch"):
        verify_evidence(path, status, old)
