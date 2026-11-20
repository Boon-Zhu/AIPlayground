"""按冻结方案转换历史证据，建立独立阶段 1 输入；不改动源数据。"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.fingerprints import file_sha256
from src.data.missing_evidence import (
    EvidenceRecord,
    classify_detection_evidence,
    find_long_gap_ranges,
    write_blendshape_evidence,
)
from src.training.loss_scale_calibration import SCOPE_SCHEMA_VERSION


def verify_evidence(
    path: Path, status_path: Path, historical: dict[str, Any] | None
) -> tuple[np.ndarray, dict[str, Any]]:
    """核验状态所指 GT 内容；仅零缺失或完整 replay 证据可转换。"""
    data = np.load(path, allow_pickle=False)
    if (
        data.ndim != 2
        or data.shape[1] != 52
        or len(data) == 0
        or not np.isfinite(data).all()
        or data.min() < 0
        or data.max() > 1
    ):
        raise ValueError("invalid_blendshape")
    sha = file_sha256(path)
    status = json.loads(status_path.read_text())
    stats = status["stats"]
    declared = Path(status["steps"]["blendshape"])
    if status["status"] != "ok" or status["clip_id"] != path.parent.name:
        raise ValueError("status_identity_or_failure")
    if file_sha256(declared) != sha:
        raise ValueError("status_declared_truth_mismatch")
    if historical is not None and historical["sha256"] != sha:
        raise ValueError("historical_truth_mismatch")
    counts = [stats[k] for k in ("valid_frames", "no_face_frames", "multi_face_frames")]
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("invalid_frame_counts")
    if sum(counts) != stats["total_frames"] or sum(counts) != len(data):
        raise ValueError("frame_counts_not_closed")
    metadata: dict[str, Any] = {
        "blendshape_sha256": sha,
        "source_path": str(path),
        "status_path": str(status_path),
        "status_sha256": file_sha256(status_path),
        "declared_truth_path": str(declared),
        "declared_truth_sha256": sha,
    }
    if counts[0] == len(data):
        metadata["kind"] = "aggregate_zero_missing"
        return np.ones(len(data), dtype=bool), metadata
    edge = (historical or {}).get("edge_evidence", {})
    if edge.get("kind") != "replay_valid_mask":
        raise ValueError("pending_frame_evidence")
    mask_path = Path(edge["mask_path"])
    filled_path = Path(edge["replay_filled_path"])
    raw_path = Path(edge["raw_unfilled_path"])
    if file_sha256(mask_path) != edge["mask_file_sha256"]:
        raise ValueError("replay_mask_fingerprint_mismatch")
    mask = np.load(mask_path, allow_pickle=False)
    filled = np.load(filled_path, allow_pickle=False)
    raw = np.load(raw_path, allow_pickle=False)
    if mask.shape != (len(data),) or mask.dtype != np.bool_:
        raise ValueError("invalid_replay_mask")
    if int(mask.sum()) != counts[0] or not np.array_equal(filled, data):
        raise ValueError("replay_truth_or_counts_mismatch")
    if raw.shape != data.shape or not np.array_equal(raw[mask], data[mask]):
        raise ValueError("replay_reliable_values_mismatch")
    # 精确复算历史线性插值及两端复制，不能仅相信旧 manifest 的布尔断言。
    indices = np.flatnonzero(mask)
    if not len(indices):
        raise ValueError("no_reliable_frames")
    restored = raw.copy()
    for channel in range(data.shape[1]):
        restored[~mask, channel] = np.interp(
            np.flatnonzero(~mask), indices, raw[mask, channel]
        )
    if not np.array_equal(restored, data):
        raise ValueError("replay_interpolation_mismatch")
    metadata.update(
        kind="replay_valid_mask",
        mask_sha256=file_sha256(mask_path),
        filled_sha256=file_sha256(filled_path),
        raw_sha256=file_sha256(raw_path),
        historical_boundary=edge.get("historical_boundary"),
    )
    return mask, metadata


def prepare(cfg: DictConfig) -> dict[str, Any]:
    """冻结 train/val 子集、内容指纹与排除台账，拒绝覆盖已有目录。"""
    options = cfg.training.preparation
    source = Path(options.source_root)
    output = Path(options.output_root)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    splits_path = Path(options.splits_file)
    original = json.loads(splits_path.read_text())
    if file_sha256(splits_path) != options.splits_sha256:
        raise ValueError("parent_splits_fingerprint_mismatch")
    all_ids = [clip for split in ("train", "val", "test") for clip in original[split]]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("duplicate_or_cross_split_clip")
    historical_path = Path(options.historical_manifest)
    historical = {
        r["clip_id"]: r for r in json.loads(historical_path.read_text())["clips"]
    }
    selected: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    rows = []
    counts: Counter[str] = Counter()
    frames = Counter()
    for split in ("train", "val"):
        for clip_id in original[split]:
            if Path(clip_id).name != clip_id:
                raise ValueError("invalid_clip_id")
            path = source / clip_id / f"{clip_id}_blendshape.npy"
            status = path.with_name(f"{clip_id}_video_status.json")
            row: dict[str, Any] = {"clip_id": clip_id, "split": split}
            try:
                mask, metadata = verify_evidence(path, status, historical.get(clip_id))
                statuses, reasons = classify_detection_evidence(
                    mask.tolist(), strategy="interpolate"
                )
                record = EvidenceRecord(statuses, reasons, metadata)
                gaps = find_long_gap_ranges(
                    record,
                    threshold_frames=int(cfg.data.missing_evidence.long_gap_frames),
                )
                if gaps:
                    row.update(
                        status="excluded",
                        reason="long_gap",
                        ranges=gaps,
                        evidence=metadata,
                    )
                else:
                    destination = output / clip_id / path.name
                    destination.parent.mkdir()
                    # 同一文件系统仅为 GT 建硬链接，不复制/修改任何旧缓存。
                    os.link(path, destination)
                    write_blendshape_evidence(
                        destination,
                        statuses=statuses,
                        reasons=reasons,
                        metadata=metadata,
                    )
                    selected[split].append(clip_id)
                    frames[split] += len(mask)
                    row.update(status="admitted", evidence=metadata, frames=len(mask))
            except (ValueError, KeyError, OSError) as exc:
                row.update(status="pending", reason=str(exc))
            rows.append(row)
            counts[f"{split}/{clip_id.split('_')[0]}/{row['status']}"] += 1
        print(split, len(selected[split]), "admitted", flush=True)
    # test 不读取，不加入阶段 1 训练根目录；原母集 ID 留在台账中。
    scope = {
        "schema_version": SCOPE_SCHEMA_VERSION,
        "split": "train",
        "admission_version": str(options.admission_version),
        "clips": {c: {"status": "admitted"} for c in selected["train"]},
    }
    report = {
        "scope": "stage1_filtered_train_val_not_full_parent_or_production_admission",
        "parent_splits_sha256": file_sha256(splits_path),
        "historical_manifest_sha256": file_sha256(historical_path),
        "original_counts": {k: len(original[k]) for k in ("train", "val", "test")},
        "selected_counts": {k: len(v) for k, v in selected.items()},
        "selected_frames": dict(frames),
        "counts": dict(counts),
        "test_not_read": original["test"],
        "clips": rows,
        "elapsed_seconds": time.monotonic() - started,
    }
    for name, payload in (
        ("splits.json", selected),
        ("scope.json", scope),
        ("preparation.json", report),
    ):
        (output / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        )
    OmegaConf.save(cfg, output / "preparation-config.yaml")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"clips", "test_not_read"}},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return report


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Hydra 入口。"""
    prepare(cfg)


if __name__ == "__main__":
    main()
