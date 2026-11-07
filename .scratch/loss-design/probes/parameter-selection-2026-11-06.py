"""只读核对候选 train/val 证据，并抽样调查参数尺度；不产生训练资产。"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.blendshape import BLENDSHAPE_NAMES
from src.data.missing_evidence import evidence_path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(clip_id: str) -> str:
    return clip_id.split("_")[0]


def main() -> None:
    cfg = OmegaConf.load(sys.argv[1])
    root = Path(cfg.data_root)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    splits = json.loads(Path(cfg.splits_file).read_text())
    old = json.loads(Path(cfg.historical_manifest).read_text())
    old_rows = {row["clip_id"]: row for row in old["clips"]}
    summary: dict = {
        "purpose": "read_only_parameter_research_not_training_calibration",
        "config": OmegaConf.to_container(cfg),
        "splits_sha256": digest(Path(cfg.splits_file)),
        "historical_manifest_sha256": digest(Path(cfg.historical_manifest)),
        "splits": {},
    }
    accepted = defaultdict(list)
    lengths = {}
    for split in ("train", "val"):
        counts = Counter()
        by_source = defaultdict(Counter)
        missing_ids = []
        for clip_id in splits[split]:
            path = root / clip_id / f"{clip_id}_blendshape.npy"
            status_path = path.with_name(f"{clip_id}_video_status.json")
            counts["total"] += 1
            if evidence_path(path).is_file():
                counts["current_evidence_sidecars"] += 1
            try:
                data = np.load(path, mmap_mode="r")
                status = json.loads(status_path.read_text())
                stats = status["stats"]
                frames = int(data.shape[0])
                lengths[clip_id] = frames
                closed = (
                    stats["valid_frames"]
                    + stats["no_face_frames"]
                    + stats["multi_face_frames"]
                    == stats["total_frames"]
                    == frames
                )
                zero_missing = (
                    status["status"] == "ok"
                    and closed
                    and stats["valid_frames"] == frames
                    and data.shape == (frames, len(BLENDSHAPE_NAMES))
                )
                key = (
                    "aggregate_zero_missing"
                    if zero_missing
                    else "requires_frame_evidence"
                )
                counts[key] += 1
                by_source[source(clip_id)][key] += 1
                if zero_missing:
                    accepted[split].append(clip_id)
                else:
                    missing_ids.append(clip_id)
                row = old_rows.get(clip_id)
                if row is None and split == "train":
                    counts["outside_historical_calibration_scope"] += 1
                    if zero_missing:
                        counts["outside_historical_scope_zero_missing"] += 1
            except (OSError, ValueError, KeyError) as exc:
                counts["read_or_schema_errors"] += 1
                missing_ids.append(clip_id)
                print(clip_id, str(exc), flush=True)
        summary["splits"][split] = {
            "counts": dict(counts),
            "by_source": dict(by_source),
            "requires_evidence_ids": missing_ids,
            "note": "aggregate stats are eligibility leads; no per-frame sidecar generated",
        }
        print(split, dict(counts), flush=True)

    selected = []
    for name in sorted({source(c) for c in accepted["train"]}):
        candidates = [c for c in accepted["train"] if source(c) == name]
        candidates.sort(
            key=lambda c: hashlib.sha256(
                f"{cfg.selection_seed}:{c}".encode()
            ).hexdigest()
        )
        selected.extend(candidates[: int(cfg.sample_per_source)])
    arrays = []
    fingerprints = {}
    for clip_id in selected:
        path = root / clip_id / f"{clip_id}_blendshape.npy"
        actual_hash = digest(path)
        row = old_rows.get(clip_id)
        if row is not None and actual_hash != row["sha256"]:
            raise ValueError(f"historical truth mismatch: {clip_id}")
        data = np.asarray(np.load(path), dtype=np.float64)
        if not np.isfinite(data).all() or data.min() < 0 or data.max() > 1:
            raise ValueError(f"invalid Blendshape values: {clip_id}")
        arrays.append(data)
        fingerprints[clip_id] = actual_hash
    summary["sample"] = {
        "selection": "equal_source_sha256_order_train_aggregate_zero_missing_only",
        "clips": len(selected),
        "frames": sum(len(a) for a in arrays),
        "fingerprints": fingerprints,
        "warning": "stratified exploratory sample; not full-train pair-weighted calibration",
    }
    values = []
    for span in cfg.spans:
        endpoint = np.concatenate(
            [np.abs(a[span:] - a[:-span]) for a in arrays if len(a) > span]
        )
        ranges = []
        for data in arrays:
            if len(data) > span:
                windows = np.lib.stride_tricks.sliding_window_view(
                    data, span + 1, axis=0
                )
                ranges.append(windows.max(axis=-1) - windows.min(axis=-1))
        extent = np.concatenate(ranges)
        eq = np.quantile(endpoint, list(cfg.quantiles), axis=0)
        aq = np.quantile(extent, list(cfg.quantiles), axis=0)
        for c, name in enumerate(BLENDSHAPE_NAMES):
            if name == "_neutral":
                continue
            values.append(
                {
                    "channel": name,
                    "span": span,
                    "pair_count": len(endpoint),
                    "endpoint_quantiles": dict(
                        zip(map(str, cfg.quantiles), eq[:, c].tolist())
                    ),
                    "range_quantiles": dict(
                        zip(map(str, cfg.quantiles), aq[:, c].tolist())
                    ),
                }
            )
        print("span", span, "pairs", len(endpoint), flush=True)
    summary["sample_statistics"] = values
    summary["window_support"] = {
        str(span): {
            "full_window_pairs": max(int(cfg.seq_len) - span, 0),
            "train_clips_longer_than_span": sum(
                lengths[c] > span for c in accepted["train"]
            ),
            "train_zero_missing_total": len(accepted["train"]),
        }
        for span in cfg.spans
    }
    (output / "research-statistics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print("saved", str(output / "research-statistics.json"), flush=True)


if __name__ == "__main__":
    main()
