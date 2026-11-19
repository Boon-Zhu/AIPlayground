"""C 首批审计：阶段 2 窗口/有效帧/有效码/掩码契约与全训练划分只读统计。

只读扫描 `data/full/splits.json` 与阶段 2 实际数据根
`data/vqvae_round1_codes/{group}`（train+val 五件套），复刻
`MultimodalDataset._add_clip_windows`/`__getitem__` 的窗口契约并逐字段核对；
用冻结 Decoder 的梯度依赖测出精确感受野；统计补零窗口、尾部余帧与
受 Decoder 边界影响的损失权重。不训练、不写任何数据文件。
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.investigate_vqvae import save
from src.data.dataset import MultimodalDataset
from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE
from src.training.vqvae_diagnostics import source_of

LENGTH_BUCKETS = (
    ("<1s", 0, 30),
    ("1-3s", 30, 90),
    ("3-6s", 90, 180),
    ("6-10s", 180, 300),
    (">=10s", 300, 10**9),
)


def build_frozen_vqvae(cfg: DictConfig, checkpoint: Path) -> BlendshapeGenerator:
    """构造主模型骨架并加载冻结 VQ-VAE（CPU 只读，显式 map_location）。"""
    generator = BlendshapeGenerator(cfg.model, VQVAE(cfg.model))
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    generator.vqvae.load_state_dict(state)
    generator.eval()
    generator.vqvae.eval()
    return generator


def receptive_field(
    generator: BlendshapeGenerator, length: int = 30
) -> dict[int, list[int]]:
    """梯度依赖测出每个「帧在码组内位置 r」依赖的相邻码偏移区间。"""
    codes = torch.arange(length)[None] % generator.vqvae.quantizer.K
    embeddings = generator.vqvae.quantizer.decode_from_codes(codes)
    embeddings.requires_grad_(True)
    output = generator.vqvae.decoder(embeddings)
    table: dict[int, list[int]] = {}
    for r in range(3):
        offsets_seen = []
        for group in (13, 15, 16):
            frame = 3 * group + r
            if embeddings.grad is not None:
                embeddings.grad.zero_()
            output[0, frame, 0].backward(retain_graph=True)
            assert embeddings.grad is not None
            dependent = (embeddings.grad[0].abs().sum(-1) > 0).nonzero().flatten()
            offsets_seen.append(
                [int(dependent.min()) - group, int(dependent.max()) - group]
            )
        if len(set(map(tuple, offsets_seen))) != 1:
            raise ValueError(f"感受野随位置变化: r={r}, {offsets_seen}")
        table[r] = offsets_seen[0]
    return table


def windows_for(
    frames: int, codes_len: int, seq_len: int, stride: int
) -> list[dict[str, int]]:
    """复刻 MultimodalDataset 的窗口构造与有效长度计算。"""
    n_codes = seq_len // 3
    starts = []
    if frames < seq_len:
        starts.append(0)
    else:
        starts.extend(range(0, frames - seq_len + 1, stride))
        tail = frames - seq_len
        aligned = tail - tail % 3
        if aligned not in starts:
            starts.append(aligned)
    windows = []
    for start in starts:
        valid_frames = min(seq_len, frames - start)
        valid_codes = min(max(codes_len - start // 3, 0), n_codes)
        windows.append(
            {
                "start": start,
                "valid_frames": valid_frames,
                "valid_codes": valid_codes,
                "partial_frames": valid_frames - 3 * valid_codes,
                "padded_frames": seq_len - valid_frames,
                "padding_codes": n_codes - valid_codes,
            }
        )
    return windows


def boundary_effect(
    window: dict[str, int],
    table: dict[int, list[int]],
    n_codes: int,
) -> dict[str, int]:
    """按精确感受野统计受未监督补零码影响的帧与 velocity 帧对。"""
    valid_frames = window["valid_frames"]
    valid_codes = window["valid_codes"]
    if valid_codes >= n_codes:
        return {
            "affected_frames": 0,
            "direct_frames": 0,
            "affected_pairs": 0,
            "total_pairs": max(valid_frames - 1, 0),
        }
    affected = set()
    for frame in range(valid_frames):
        group, r = frame // 3, frame % 3
        high = min(n_codes - 1, group + table[r][1])
        # 依赖区间 [group+lo, group+hi] 与补零码位置 [valid_codes, n_codes-1] 相交。
        if high >= valid_codes:
            affected.add(frame)
    pairs = [
        frame
        for frame in range(1, valid_frames)
        if frame in affected or (frame - 1) in affected
    ]
    direct = [frame for frame in range(valid_frames) if frame >= 3 * valid_codes]
    return {
        "affected_frames": len(affected),
        "direct_frames": len(direct),
        "affected_pairs": len(pairs),
        "total_pairs": max(valid_frames - 1, 0),
    }


def clip_shapes(root: Path, clip_id: str) -> tuple[int, int]:
    """只读 .npy 头获取 (帧数, 码数)。"""
    frames = np.load(root / clip_id / f"{clip_id}_blendshape.npy", mmap_mode="r").shape[
        0
    ]
    codes = np.load(root / clip_id / f"{clip_id}_codes.npy", mmap_mode="r").shape[0]
    return int(frames), int(codes)


def bucket_of(frames: int) -> str:
    """固定长度分桶，先定义后统计。"""
    for name, lower, upper in LENGTH_BUCKETS:
        if lower <= frames < upper:
            return name
    raise ValueError(frames)


def verify_dataset_replication(
    cfg: DictConfig,
    root: Path,
    ids: list[str],
    seq_len: int,
    stride: int,
    samples_per_source: int,
) -> dict[str, Any]:
    """用真实 MultimodalDataset 逐窗口核对复刻逻辑，防止统计与实现漂移。"""
    chosen = []
    for source in ("cncvs", "cs2_video", "etk"):
        candidates = [clip for clip in ids if source_of(clip) == source]
        step = max(len(candidates) // samples_per_source, 1)
        chosen.extend(candidates[::step][:samples_per_source])
    dataset = MultimodalDataset(
        str(root),
        chosen,
        seq_len=seq_len,
        stride=stride,
        fps=int(cfg.data.fps),
        max_words=int(cfg.data.max_words),
        audio_feature_dim=int(cfg.data.audio_feature_dim),
        audio_feature_fps=float(cfg.data.audio_feature_fps),
        max_cached_clips=int(cfg.data.max_cached_clips),
    )
    windows_by_clip: dict[str, list[int]] = {}
    for clip_idx, start in dataset.windows:
        windows_by_clip.setdefault(chosen[clip_idx], []).append(start)
    checked_windows = 0
    for position, clip_id in enumerate(chosen):
        frames, codes_len = clip_shapes(root, clip_id)
        replica = windows_for(frames, codes_len, seq_len, stride)
        observed = windows_by_clip.get(clip_id, [])
        if [window["start"] for window in replica] != observed:
            raise ValueError(
                f"{clip_id}: 窗口起点不一致 {[w['start'] for w in replica]} != {observed}"
            )
        first_index = next(
            idx
            for idx, (clip_idx, _) in enumerate(dataset.windows)
            if clip_idx == position
        )
        for window_index, window in enumerate(replica[:2]):
            offset = first_index + window_index
            sample = dataset[offset]
            if (
                int(sample["valid_frames"]) != window["valid_frames"]
                or int(sample["valid_codes"]) != window["valid_codes"]
            ):
                raise ValueError(
                    f"{clip_id}: valid 字段不一致 {sample['valid_frames']}/"
                    f"{sample['valid_codes']} != {window}"
                )
            checked_windows += 1
    return {
        "checked_clips": len(chosen),
        "checked_windows": checked_windows,
        "sources": sorted({source_of(clip) for clip in chosen}),
        "mismatches": 0,
    }


def scan_split(
    cfg: DictConfig,
    root: Path,
    ids: list[str],
    table: dict[int, list[int]],
    seq_len: int,
    stride: int,
    workers: int,
) -> dict[str, Any]:
    """全量只读扫描：窗口、补零、尾部余帧与边界影响按来源/长度分层。"""
    n_codes = seq_len // 3
    with ThreadPoolExecutor(workers) as pool:
        shapes = list(pool.map(lambda clip: clip_shapes(root, clip), ids))
    totals: dict[str, Any] = {
        "clips": len(ids),
        "windows": 0,
        "windows_with_boundary": 0,
        "padded_frame_windows": 0,
        "padding_code_windows": 0,
        "partial_tail_windows": 0,
        "velocity_pairs": 0,
        "affected_pairs": 0,
        "affected_frames": 0,
        "valid_frames_total": 0,
        "ce_rows": 0,
        "ce_rows_in_padding_windows": 0,
        "clips_with_dropped_tail": 0,
        "dropped_tail_frames": 0,
    }
    by_source: dict[str, dict[str, int]] = {}
    by_bucket: dict[str, dict[str, int]] = {}
    per_clip: list[dict[str, Any]] = []
    for clip_id, (frames, codes_len) in zip(ids, shapes, strict=True):
        if codes_len != frames // 3:
            raise ValueError(
                f"{clip_id}: 码数与帧数契约不符 {codes_len} != {frames // 3}"
            )
        source = source_of(clip_id)
        bucket = bucket_of(frames)
        windows = windows_for(frames, codes_len, seq_len, stride)
        last_covered = max(
            window["start"] + window["valid_frames"] for window in windows
        )
        dropped = frames - last_covered
        totals["clips_with_dropped_tail"] += int(dropped > 0)
        totals["dropped_tail_frames"] += dropped
        clip_flagged = False
        for window in windows:
            effect = boundary_effect(window, table, n_codes)
            totals["windows"] += 1
            totals["windows_with_boundary"] += int(effect["affected_frames"] > 0)
            totals["padded_frame_windows"] += int(window["padded_frames"] > 0)
            totals["padding_code_windows"] += int(window["padding_codes"] > 0)
            totals["partial_tail_windows"] += int(window["partial_frames"] > 0)
            totals["velocity_pairs"] += effect["total_pairs"]
            totals["affected_pairs"] += effect["affected_pairs"]
            totals["affected_frames"] += effect["affected_frames"]
            totals["valid_frames_total"] += window["valid_frames"]
            totals["ce_rows"] += window["valid_codes"]
            totals["ce_rows_in_padding_windows"] += (
                int(window["padding_codes"] > 0) * window["valid_codes"]
            )
            clip_flagged = clip_flagged or effect["affected_frames"] > 0
            for target, key in ((by_source, source), (by_bucket, bucket)):
                entry = target.setdefault(
                    key,
                    {
                        "clips": 0,
                        "windows": 0,
                        "windows_with_boundary": 0,
                        "padded_frame_windows": 0,
                        "padding_code_windows": 0,
                        "partial_tail_windows": 0,
                        "velocity_pairs": 0,
                        "affected_pairs": 0,
                        "affected_frames": 0,
                        "valid_frames_total": 0,
                        "dropped_tail_frames": 0,
                    },
                )
                entry["windows"] += 1
                entry["windows_with_boundary"] += int(effect["affected_frames"] > 0)
                entry["padded_frame_windows"] += int(window["padded_frames"] > 0)
                entry["padding_code_windows"] += int(window["padding_codes"] > 0)
                entry["partial_tail_windows"] += int(window["partial_frames"] > 0)
                entry["velocity_pairs"] += effect["total_pairs"]
                entry["affected_pairs"] += effect["affected_pairs"]
                entry["affected_frames"] += effect["affected_frames"]
                entry["valid_frames_total"] += window["valid_frames"]
        for entry in (by_source[source], by_bucket[bucket]):
            entry["clips"] += 1
            entry["dropped_tail_frames"] += dropped
        per_clip.append(
            {
                "clip_id": clip_id,
                "source": source,
                "frames": frames,
                "codes_len": codes_len,
                "bucket": bucket,
                "windows": len(windows),
                "dropped_tail": dropped,
                "any_boundary": clip_flagged,
                "window_starts": [window["start"] for window in windows],
            }
        )
    totals["clips_with_boundary"] = sum(1 for clip in per_clip if clip["any_boundary"])
    return {
        "totals": totals,
        "by_source": by_source,
        "by_length_bucket": by_bucket,
        "per_clip": per_clip,
    }


def audio_padding_sample(
    cfg: DictConfig,
    root: Path,
    ids: list[str],
    seq_len: int,
    stride: int,
    samples_per_source: int,
) -> dict[str, Any]:
    """抽样读取音频特征头，估计窗口音频按 B3-29 补零的比例。"""
    expected = int(
        round(seq_len / int(cfg.data.fps) * float(cfg.data.audio_feature_fps))
    )
    chosen: list[str] = []
    for source in ("cncvs", "cs2_video", "etk"):
        candidates = [clip for clip in ids if source_of(clip) == source]
        by_bucket: dict[str, list[str]] = {}
        for clip in candidates:
            frames, _ = clip_shapes(root, clip)
            by_bucket.setdefault(bucket_of(frames), []).append(clip)
        for bucket_clips in by_bucket.values():
            step = max(len(bucket_clips) // samples_per_source, 1)
            chosen.extend(bucket_clips[::step][:samples_per_source])
    windows_checked = 0
    padded = 0
    details = []
    for clip_id in chosen:
        frames, codes_len = clip_shapes(root, clip_id)
        features = torch.load(
            root / clip_id / f"{clip_id}_audio_features.pt", weights_only=True
        )
        audio_frames = int(features.shape[0])
        clip_windows = windows_for(frames, codes_len, seq_len, stride)
        clip_padded = 0
        for window in clip_windows:
            start_sec = window["start"] / int(cfg.data.fps)
            first = int(round(start_sec * float(cfg.data.audio_feature_fps)))
            windows_checked += 1
            if first + expected > audio_frames:
                padded += 1
                clip_padded += 1
        details.append(
            {
                "clip_id": clip_id,
                "audio_frames": audio_frames,
                "windows": len(clip_windows),
                "padded_windows": clip_padded,
            }
        )
    return {
        "expected_audio_frames": expected,
        "clips": len(chosen),
        "windows_checked": windows_checked,
        "padded_windows": padded,
        "details": details,
    }


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """只读审计；产物写入独立目录，不做任何训练或数据写入。"""
    exp = cfg.training.vqvae_predictability
    control = exp.window_audit
    root = Path(str(exp.root))
    root.mkdir(parents=True, exist_ok=True)
    save(root / "config.json", OmegaConf.to_container(cfg, resolve=True))
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    seq_len = int(cfg.data.seq_len)
    stride = int(cfg.data.stride)
    if seq_len % 3 or stride % 3:
        raise ValueError("seq_len / stride 必须为 3 的倍数")
    splits = json.loads(Path(str(control.splits_file)).read_text())
    codes_root = Path(str(control.codes_root))
    tables: dict[str, Any] = {}
    for group_value in control.groups:
        group = str(group_value)
        generator = build_frozen_vqvae(
            cfg,
            Path(str(cfg.training.vqvae_controls.weights_root))
            / group
            / "vqvae_best.pt",
        )
        tables[group] = receptive_field(generator)
        del generator
    first, *rest = tables.values()
    if any(table != first for table in rest):
        raise ValueError("不同组的感受野表不一致")
    scan_group = str(control.scan_group)
    root_group = codes_root / scan_group
    verification = verify_dataset_replication(
        cfg,
        root_group,
        splits["train"],
        seq_len,
        stride,
        int(control.verification_samples_per_source),
    )
    scans: dict[str, Any] = {}
    for split_name in control.scan_splits:
        split = str(split_name)
        scans[split] = scan_split(
            cfg,
            root_group,
            splits[split],
            tables[scan_group],
            seq_len,
            stride,
            int(control.scan_workers),
        )
    audio_sample = audio_padding_sample(
        cfg,
        root_group,
        splits["train"],
        seq_len,
        stride,
        int(control.audio_samples_per_source),
    )
    audit_clips = {}
    for clip_id in control.audit_clips:
        entry = {}
        for group in control.groups:
            group_root = codes_root / str(group)
            frames, codes_len = clip_shapes(group_root, str(clip_id))
            entry[str(group)] = {
                "frames": frames,
                "codes_len": codes_len,
                "windows": windows_for(frames, codes_len, seq_len, stride),
            }
        audit_clips[str(clip_id)] = entry
    save(
        root / "window_contract.json",
        {
            "complete": True,
            "seq_len": seq_len,
            "stride": stride,
            "receptive_field": tables,
            "verification": verification,
            "scans": scans,
            "audio_padding_sample": audio_sample,
            "audit_clips": audit_clips,
        },
    )
    lines = [
        "# C：窗口/有效长度契约审计（只读）",
        "",
        f"seq_len={seq_len} stride={stride}；tables 见 window_contract.json。",
        "",
    ]
    for split, scan in scans.items():
        totals = scan["totals"]
        lines += [
            f"## {split}（{totals['clips']} 片段 / {totals['windows']} 窗口）",
            "",
            f"- 帧补零窗口 {totals['padded_frame_windows']}；码补零窗口 "
            f"{totals['padding_code_windows']}；非完整尾窗 {totals['partial_tail_windows']}",
            f"- 尾部丢帧片段 {totals['clips_with_dropped_tail']}（共 "
            f"{totals['dropped_tail_frames']} 帧）；受影响帧/对占比见 JSON",
            "",
        ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print("C 审计完成", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    main()
