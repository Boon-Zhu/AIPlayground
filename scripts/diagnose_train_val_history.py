"""冻结 B0/R1 最佳权重，比较同历史协议下的训练与验证片段。

配对只读取原始帧数与离散码长度，不使用预测、标签动态或人工质量。
验证片段完整复现旧主模型解码产物；训练与验证两侧都只评分有效码。
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diagnose_audio_history import decode_endpoints
from scripts.diagnose_main_model_decoding import (
    free_logits,
    mouth_correlation,
    summarize,
)
from scripts.diagnose_vqvae_controls import save_json
from src.data.dataset import (
    MultimodalDataset,
    MultimodalSample,
    multimodal_collate,
)
from src.models.model import BlendshapeGenerator
from src.training.train_transformer import build_model
from src.training.vqvae_controls import controlled_logits
from src.training.vqvae_diagnostics import file_sha256, source_of
from src.training.vqvae_predictability import physical_metrics

logger = logging.getLogger("train_val_history")

BRANCHES = (
    "tf_argmax",
    "tf_soft_direct",
    "free_argmax",
    "free_soft_direct",
    "roundtrip_window",
    "truth",
    "training_phase_mean",
)
IDENTITY_SUFFIXES = (
    "_blendshape.npy",
    "_audio_features.pt",
    "_alignment.json",
    "_summary.json",
)


@dataclass(frozen=True)
class FrameMetadata:
    """配对所需的完整静态元数据；不包含预测或标签动态。"""

    clip_id: str
    split: str
    source: str
    frames: int
    code_length: int
    valid_codes: int
    admitted: bool
    blend_shape: tuple[int, int] | None = None
    code_shape: tuple[int, ...] | None = None
    blend_dtype: str | None = None
    code_dtype: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "split": self.split,
            "source": self.source,
            "frames": self.frames,
            "code_length": self.code_length,
            "valid_codes": self.valid_codes,
            "admitted": self.admitted,
            "blend_shape": (
                list(self.blend_shape) if self.blend_shape is not None else None
            ),
            "code_shape": (
                list(self.code_shape) if self.code_shape is not None else None
            ),
            "blend_dtype": self.blend_dtype,
            "code_dtype": self.code_dtype,
        }


@dataclass(frozen=True)
class PairChoice:
    """验证片段及其唯一训练片段；选择只依赖静态长度元数据。"""

    pair_id: str
    val: FrameMetadata
    train: FrameMetadata
    frame_distance: int
    tie_hash: str
    bucket_candidate_count: int
    unused_candidate_count: int
    minimum_frame_distance_tie_count: int

    def to_json(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "val_clip_id": self.val.clip_id,
            "train_clip_id": self.train.clip_id,
            "source": self.val.source,
            "val_admitted": self.val.admitted,
            "valid_codes": self.val.valid_codes,
            "val_frames": self.val.frames,
            "train_frames": self.train.frames,
            "frame_distance": self.frame_distance,
            "tie_hash": self.tie_hash,
            "bucket_candidate_count": self.bucket_candidate_count,
            "unused_candidate_count": self.unused_candidate_count,
            "minimum_frame_distance_tie_count": (self.minimum_frame_distance_tie_count),
        }


class FingerprintBook:
    """缓存输入 SHA，最终对每个不同路径重新计算并比较。"""

    def __init__(self) -> None:
        self._values: dict[str, str] = {}

    def add(self, path: Path) -> str:
        key = str(Path(path).resolve())
        if key not in self._values:
            if not Path(key).is_file():
                raise FileNotFoundError(key)
            self._values[key] = file_sha256(Path(key))
        return key

    def value(self, path: Path) -> str:
        return self._values[self.add(path)]

    def snapshot(self) -> dict[str, str]:
        return dict(sorted(self._values.items()))


def _read_npy_header(path: Path) -> tuple[tuple[int, ...], str]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少 .npy 文件: {path}")
    array = np.load(path, mmap_mode="r")
    return tuple(int(value) for value in array.shape), str(array.dtype)


def _read_npy_shape(path: Path) -> tuple[int, ...]:
    return _read_npy_header(path)[0]


def metadata_from_shapes(
    clip_id: str,
    split: str,
    frames: int,
    blend_shape: Sequence[int],
    code_shape: Sequence[int],
    admitted: bool,
    window_codes: int,
    blend_dtype: str | None = None,
    code_dtype: str | None = None,
) -> FrameMetadata:
    """先核对码长与帧数契约，再以实际码长计算 Dataset 的有效码数。"""
    if len(blend_shape) != 2 or int(blend_shape[1]) != 52:
        raise ValueError(f"{clip_id} Blendshape 形状非 (T, 52): {tuple(blend_shape)}")
    if int(blend_shape[0]) != frames:
        raise ValueError(f"{clip_id} Blendshape 头帧数与声明不一致")
    if len(code_shape) != 1:
        raise ValueError(f"{clip_id} 离散码形状非一维: {tuple(code_shape)}")
    code_length = int(code_shape[0])
    expected = frames // 3
    if code_length != expected:
        raise ValueError(
            f"{clip_id} 码长 {code_length} != floor({frames}/3)={expected}"
        )
    if frames < 1 or window_codes < 1:
        raise ValueError("帧数与窗口码数必须为正")
    return FrameMetadata(
        clip_id=clip_id,
        split=split,
        source=source_of(clip_id),
        frames=frames,
        code_length=code_length,
        valid_codes=min(window_codes, code_length),
        admitted=admitted,
        blend_shape=(int(blend_shape[0]), int(blend_shape[1])),
        code_shape=(code_length,),
        blend_dtype=blend_dtype,
        code_dtype=code_dtype,
    )


def validate_split_partition(splits: dict[str, Sequence[str]]) -> dict[str, set[str]]:
    """原始 train/val/test 必须各自无重复且两两互斥。"""
    result: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        values = list(splits[split])
        if len(values) != len(set(values)):
            raise ValueError(f"{split} 划分含重复片段")
        result[split] = set(values)
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for left, right in pairs:
        overlap = result[left] & result[right]
        if overlap:
            raise ValueError(f"{left}/{right} 划分相交: {sorted(overlap)[:3]}")
    return result


def scan_frame_metadata(
    raw_root: Path,
    code_root: Path,
    clip_ids: Sequence[str],
    split: str,
    admitted: set[str],
    window_codes: int,
) -> list[FrameMetadata]:
    """只读 Blendshape 与离散码 .npy 头，拒绝码长与帧数不一致。"""
    rows = []
    for clip_id in clip_ids:
        blend_path = raw_root / clip_id / f"{clip_id}_blendshape.npy"
        code_path = code_root / clip_id / f"{clip_id}_codes.npy"
        blend_shape, blend_dtype = _read_npy_header(blend_path)
        code_shape, code_dtype = _read_npy_header(code_path)
        rows.append(
            metadata_from_shapes(
                clip_id,
                split,
                blend_shape[0],
                blend_shape,
                code_shape,
                clip_id in admitted,
                window_codes,
                blend_dtype,
                code_dtype,
            )
        )
    return rows


def tie_hash(seed: int, clip_id: str) -> str:
    """并列时固定使用 seed 与片段 ID 的 SHA256。"""
    return hashlib.sha256(f"{seed}:{clip_id}".encode()).hexdigest()


def match_pairs(
    val_rows: Sequence[FrameMetadata],
    train_rows: Sequence[FrameMetadata],
    seed: int,
) -> list[PairChoice]:
    """按给定 val 顺序贪心匹配未使用训练片段，绝不重复选择。"""
    if len({row.clip_id for row in val_rows}) != len(val_rows):
        raise ValueError("验证候选含重复片段")
    buckets: dict[tuple[str, int], list[FrameMetadata]] = {}
    for row in train_rows:
        if row.split != "train" or not row.admitted:
            continue
        buckets.setdefault((row.source, row.valid_codes), []).append(row)
    used: set[str] = set()
    pairs = []
    for val in val_rows:
        if val.split != "val":
            raise ValueError(f"非验证片段进入配对: {val.clip_id}")
        bucket = buckets.get((val.source, val.valid_codes), [])
        candidates = [row for row in bucket if row.clip_id not in used]
        if not candidates:
            raise ValueError(f"{val.clip_id} 无同来源、同有效码数且未使用的训练候选")
        minimum_distance = min(abs(row.frames - val.frames) for row in candidates)
        train = min(
            candidates,
            key=lambda row: (
                abs(row.frames - val.frames),
                tie_hash(seed, row.clip_id),
                row.clip_id,
            ),
        )
        tie_count = sum(
            abs(row.frames - val.frames) == minimum_distance for row in candidates
        )
        used.add(train.clip_id)
        pairs.append(
            PairChoice(
                pair_id=f"{val.clip_id}::{train.clip_id}",
                val=val,
                train=train,
                frame_distance=abs(train.frames - val.frames),
                tie_hash=tie_hash(seed, train.clip_id),
                bucket_candidate_count=len(bucket),
                unused_candidate_count=len(candidates),
                minimum_frame_distance_tie_count=tie_count,
            )
        )
    return pairs


def select_pairs(pairs: Sequence[PairChoice], per_source: int) -> list[PairChoice]:
    """完整配对后按来源取前 N 个，smoke 仍保持全量配对结果不变。"""
    if per_source < 1:
        raise ValueError("per_source 必须 >= 1")
    sources = list(dict.fromkeys(pair.val.source for pair in pairs))
    selected = []
    for source in sources:
        cohort = [pair for pair in pairs if pair.val.source == source]
        if len(cohort) < per_source:
            raise ValueError(f"{source} 只有 {len(cohort)} 对，少于 per_source")
        selected.extend(cohort[:per_source])
    return selected


def first_window_indices(
    clip_ids: Sequence[str], windows: Sequence[tuple[int, int]]
) -> dict[str, int]:
    """每个片段必须恰有一个 start=0 的首窗口，尾部窗口不能替代。"""
    indices: dict[str, list[int]] = {clip_id: [] for clip_id in clip_ids}
    for index, (clip_index, start) in enumerate(windows):
        if start == 0:
            indices[clip_ids[clip_index]].append(index)
    output = {}
    for clip_id, values in indices.items():
        if len(values) != 1:
            raise ValueError(f"{clip_id} 首窗口数量为 {len(values)}，期望 1")
        output[clip_id] = values[0]
    return output


def validate_window_contract(seq_len: int, window_codes: int) -> None:
    """本轮固定 3 秒、30 码；短片段由有效码数裁剪。"""
    if seq_len % 3 != 0 or seq_len // 3 != window_codes:
        raise ValueError(
            f"窗口契约不符: seq_len={seq_len}, window_codes={window_codes}"
        )


def _prepare_root(root: Path, groups: Sequence[str]) -> None:
    artifacts = []
    if root.exists():
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if relative.parts and relative.parts[0] in {"hydra", ".hydra"}:
                continue
            artifacts.append(path)
    if artifacts:
        raise FileExistsError(f"结果目录已有实验产物，禁止覆盖: {artifacts[0]}")
    root.mkdir(parents=True, exist_ok=True)
    for group in groups:
        (root / str(group)).mkdir(parents=True, exist_ok=True)


def _code_statistics(
    logits: torch.Tensor, target: torch.Tensor, valid: int
) -> dict[str, Any]:
    """逐有效位置保存 float64 CE 与 accuracy，并给出片段均值。"""
    selected = logits[:, :valid].double()
    truth = target[:, :valid]
    ce = -selected.log_softmax(-1).gather(-1, truth[..., None]).squeeze(-1)
    accuracy = selected.argmax(-1).eq(truth).double()
    return {
        "ce": float(ce.mean()),
        "accuracy": float(accuracy.mean()),
        "position_ce": ce[0].cpu().tolist(),
        "position_accuracy": accuracy[0].cpu().tolist(),
    }


def _difference_description(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "n_clips": 0,
            "mean": None,
            "median": None,
            "positive_clips": 0,
            "zero_clips": 0,
            "negative_clips": 0,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "n_clips": len(values),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "positive_clips": int((array > 0).sum()),
        "zero_clips": int((array == 0).sum()),
        "negative_clips": int((array < 0).sum()),
    }


def _paired_metric_differences(
    rows: Sequence[dict[str, Any]], left: str, right: str
) -> dict[str, Any]:
    if not rows:
        return {}
    output = {}
    for branch in rows[0][left]["metrics"]:
        for metric in rows[0][left]["metrics"][branch]:
            values = []
            for row in rows:
                a = row[left]["metrics"][branch][metric]
                b = row[right]["metrics"][branch][metric]
                if a is not None and b is not None:
                    values.append(float(a) - float(b))
            output[f"{branch}.{metric}"] = _difference_description(values)
    return output


def _code_summary(rows: Sequence[dict[str, Any]], side: str) -> dict[str, Any]:
    if not rows:
        return {}
    return {
        branch: {
            key: float(np.mean([row[side]["codes"][branch][key] for row in rows]))
            for key in ("ce", "accuracy")
        }
        for branch in ("tf", "free")
    }


def _paired_code_differences(
    rows: Sequence[dict[str, Any]], left: str, right: str
) -> dict[str, Any]:
    if not rows:
        return {}
    return {
        f"{branch}.{key}": _difference_description(
            [
                float(row[left]["codes"][branch][key])
                - float(row[right]["codes"][branch][key])
                for row in rows
            ]
        )
        for branch in ("tf", "free")
        for key in ("ce", "accuracy")
    }


def _free_minus_tf(rows: Sequence[dict[str, Any]], side: str) -> dict[str, Any]:
    if not rows:
        return {}
    output = {
        f"codes.{key}": _difference_description(
            [
                float(row[side]["codes"]["free"][key])
                - float(row[side]["codes"]["tf"][key])
                for row in rows
            ]
        )
        for key in ("ce", "accuracy")
    }
    for free_branch, tf_branch in (
        ("free_argmax", "tf_argmax"),
        ("free_soft_direct", "tf_soft_direct"),
    ):
        for metric in rows[0][side]["metrics"][free_branch]:
            values = []
            for row in rows:
                free = row[side]["metrics"][free_branch][metric]
                teacher = row[side]["metrics"][tf_branch][metric]
                if free is not None and teacher is not None:
                    values.append(float(free) - float(teacher))
            output[f"{free_branch}.{metric}"] = _difference_description(values)
    return output


def aggregate_pairs(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """片段等权聚合；差值只描述同配对观测，不作数据因果贡献。"""
    train_rows = [row["train"] for row in rows]
    val_rows = [row["val"] for row in rows]
    train = summarize(train_rows)
    val = summarize(val_rows)
    for summary in (train, val):
        for metrics in summary["metrics"].values():
            if "centered_mse_gain_vs_phase_mean" in metrics:
                metrics["gain_vs_phase_mean"] = metrics[
                    "centered_mse_gain_vs_phase_mean"
                ]
    return {
        "n_pairs": len(rows),
        "train": {**train, "codes": _code_summary(rows, "train")},
        "val": {**val, "codes": _code_summary(rows, "val")},
        "paired_val_minus_train": {
            "metrics": _paired_metric_differences(rows, "val", "train"),
            "codes": _paired_code_differences(rows, "val", "train"),
        },
        "free_minus_tf": {
            "train": _free_minus_tf(rows, "train"),
            "val": _free_minus_tf(rows, "val"),
        },
    }


def _summaries(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    sources = list(dict.fromkeys(row["source"] for row in rows))
    return {
        "all": aggregate_pairs(rows),
        "admitted": aggregate_pairs([row for row in rows if row["val_admitted"]]),
        "excluded": aggregate_pairs([row for row in rows if not row["val_admitted"]]),
        "by_source": {
            source: aggregate_pairs([row for row in rows if row["source"] == source])
            for source in sources
        },
    }


def _sample_identity(
    data_root: Path,
    metadata: FrameMetadata,
    sample: MultimodalSample,
    fingerprints: FingerprintBook,
) -> dict[str, Any]:
    """跨组比较共享样本；离散码内容可随 VQ-VAE 组不同，形状必须相同。"""
    hashes = {
        suffix: fingerprints.value(
            data_root / metadata.clip_id / f"{metadata.clip_id}{suffix}"
        )
        for suffix in IDENTITY_SUFFIXES
    }
    return {
        "clip_id": metadata.clip_id,
        "source": metadata.source,
        "frames": metadata.frames,
        "code_length": metadata.code_length,
        "valid_codes": metadata.valid_codes,
        "blendshape_shape": list(sample["blendshape"].shape),
        "audio_shape": list(sample["audio_features"].shape),
        "timestamps_shape": list(sample["timestamps"].shape),
        "shared_file_sha256": hashes,
    }


def _validate_selected_shapes(
    pairs: Sequence[PairChoice],
    groups: Sequence[str],
    raw_root: Path,
    codes_root: Path,
) -> None:
    """B0/R1 选中片段必须可读且具有完全相同的帧形状与码长度。"""
    for pair in pairs:
        for metadata in (pair.val, pair.train):
            observed = []
            for group in groups:
                root = codes_root / str(group)
                blend_shape = _read_npy_shape(
                    root / metadata.clip_id / f"{metadata.clip_id}_blendshape.npy"
                )
                code_shape = _read_npy_shape(
                    root / metadata.clip_id / f"{metadata.clip_id}_codes.npy"
                )
                if blend_shape != (metadata.frames, 52) or code_shape != (
                    metadata.code_length,
                ):
                    raise ValueError(
                        f"{group}/{metadata.clip_id} shape={blend_shape}/{code_shape} "
                        f"与候选头不一致"
                    )
                observed.append((blend_shape, code_shape))
            if observed[0] != observed[1]:
                raise ValueError(f"{metadata.clip_id} B0/R1 形状或码长度不一致")
            raw_shape = _read_npy_shape(
                raw_root / metadata.clip_id / f"{metadata.clip_id}_blendshape.npy"
            )
            if raw_shape != (metadata.frames, 52):
                raise ValueError(f"{metadata.clip_id} 原始 Blendshape 头已改变")


def _validate_old_baseline(
    baseline_root: Path,
    controls_root: Path,
    fingerprints: FingerprintBook,
) -> None:
    """在任何模型加载前复验旧基线与对照，不静默跳过。"""
    complete_path = baseline_root / "complete.json"
    if not json.loads(complete_path.read_text(encoding="utf-8")).get("complete"):
        raise ValueError("旧主模型解码根目录未完成")
    for group in ("B0", "R1"):
        path = baseline_root / group / "results.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not payload.get("complete"):
            raise ValueError(f"{group} 旧主模型解码未完成")
        for old_path, expected in payload["fingerprints"].items():
            actual = fingerprints.value(Path(old_path))
            if actual != expected:
                raise ValueError(f"{group} 旧基线输入已改变: {old_path}")
        control_path = controls_root / group / "results.json"
        controls = json.loads(control_path.read_text(encoding="utf-8"))
        if not controls.get("complete"):
            raise ValueError(f"{group} 旧对照未完成")


def _common_input_paths(
    cfg: DictConfig,
    root: Path,
) -> list[Path]:
    exp = cfg.training.train_val_history
    paths = [
        Path(__file__).resolve(),
        Path("configs/training/train_val_history.yaml").resolve(),
        Path("tests/test_train_val_history.py").resolve(),
        root / "config.yaml",
        Path(str(exp.admission_root)) / "admitted_clips.json",
        Path(str(cfg.training.vqvae_experiment.splits_file)),
        Path("scripts/diagnose_main_model_decoding.py"),
        Path("scripts/diagnose_audio_history.py"),
        Path("scripts/diagnose_vqvae_controls.py"),
        Path("configs/training/main_model_decoding.yaml"),
        Path("configs/training/vqvae_round1.yaml"),
        Path("configs/model/default.yaml"),
        Path("configs/data/default.yaml"),
        Path("configs/training/default.yaml"),
        Path("src/data/dataset.py"),
        Path("src/models/model.py"),
        Path("src/models/fusion.py"),
        Path("src/models/vq_vae.py"),
        Path("src/models/audio_encoder.py"),
        Path("src/models/text_encoder.py"),
        Path("src/models/alignment.py"),
        Path("src/training/train_transformer.py"),
        Path("src/training/vqvae_controls.py"),
        Path("src/training/vqvae_experiment.py"),
        Path("src/training/vqvae_predictability.py"),
        Path("src/training/vqvae_diagnostics.py"),
        Path("src/training/metrics.py"),
        Path("src/training/losses.py"),
    ]
    for group in exp.groups:
        paths.extend(
            [
                Path(str(exp.controls_root)) / str(group) / "results.json",
                Path(str(exp.weights_root))
                / str(group)
                / "stage2/transformer/generator_best.pt",
                Path(str(exp.weights_root)) / str(group) / "vqvae_best.pt",
                Path(str(exp.codes_root)) / str(group) / "metadata.json",
                Path(str(exp.codes_root)) / str(group) / "complete.json",
            ]
        )
    for group in ("B0", "R1"):
        paths.extend(
            sorted(
                path
                for path in (Path(str(exp.baseline_root)) / group).rglob("*")
                if path.is_file()
            )
        )
    paths.extend(
        path
        for path in Path(str(exp.baseline_root)).rglob("*")
        if path.is_file()
        and Path(str(exp.baseline_root)) / "B0" not in path.parents
        and Path(str(exp.baseline_root)) / "R1" not in path.parents
    )
    return list(dict.fromkeys(path.resolve() for path in paths))


def _sample_paths(data_root: Path, clip_id: str) -> list[Path]:
    return [
        data_root / clip_id / f"{clip_id}{suffix}"
        for suffix in (
            "_codes.npy",
            "_blendshape.npy",
            "_audio_features.pt",
            "_alignment.json",
            "_summary.json",
        )
    ]


def _reconcile_old(
    old: dict[str, Any],
    old_metrics: dict[str, Any],
    codes: torch.Tensor,
    history: torch.Tensor,
    teacher: torch.Tensor,
    free: torch.Tensor,
    truth: torch.Tensor,
    predictions: dict[str, torch.Tensor],
    metrics: dict[str, Any],
    exp: DictConfig,
) -> dict[str, Any]:
    """验证片段逐项复现旧 logits、轨迹、真值与同名物理指标。"""
    old_logits = old["logits"]
    for name, values in (("tf", teacher), ("free", free)):
        torch.testing.assert_close(
            values.cpu(),
            old_logits[name],
            atol=float(exp.logits_atol),
            rtol=float(exp.logits_rtol),
        )
        expected_codes = old["codes"][f"{name}_argmax"]
        if not torch.equal(values.argmax(-1).cpu(), expected_codes):
            raise AssertionError(f"{name} argmax 未复现旧主模型解码")
    if not torch.equal(history.cpu(), old["codes"]["free_history"]):
        raise AssertionError("free feedback 未复现旧主模型解码")
    valid = int(old["valid_codes"])
    expected_truth_codes = old["codes"]["truth"]
    if codes.shape != expected_truth_codes.shape or not torch.equal(
        codes.detach().cpu(), expected_truth_codes
    ):
        raise AssertionError("完整 30 码真值（含 padding）未复现旧主模型解码")
    if not torch.equal(truth.cpu(), old["truth"]):
        raise AssertionError("Blendshape 真值未复现旧主模型解码")

    errors = []
    for branch in BRANCHES:
        if branch not in old_metrics:
            raise AssertionError(f"旧产物缺少同名分支: {branch}")
        for key, value in metrics[branch].items():
            previous = old_metrics[branch].get(key)
            if value is None or previous is None:
                if value is not previous:
                    raise AssertionError(f"{branch}.{key} 的空值状态未复现")
                continue
            error = abs(float(value) - float(previous))
            errors.append((error, branch, key))
            if error > float(exp.metric_atol):
                raise AssertionError(
                    f"{branch}.{key} 未复现: error={error}, new={value}, old={previous}"
                )
    prediction_errors = {
        branch: float(
            (predictions[branch][: 3 * valid] - old["predictions"][branch]).abs().max()
        )
        for branch in (
            "tf_argmax",
            "tf_soft_direct",
            "free_argmax",
            "free_soft_direct",
            "roundtrip_window",
            "training_phase_mean",
        )
    }
    if max(prediction_errors.values()) > float(exp.metric_atol):
        raise AssertionError(f"预测张量未复现旧产物: {prediction_errors}")
    teacher_cpu = teacher.detach().cpu()
    free_cpu = free.detach().cpu()
    return {
        "tf_logits_max_error": float(
            (teacher_cpu - old_logits["tf"].cpu()).abs().max()
        ),
        "free_logits_max_error": float(
            (free_cpu - old_logits["free"].cpu()).abs().max()
        ),
        "tf_argmax_exact": True,
        "free_argmax_exact": True,
        "free_feedback_exact": True,
        "truth_codes_exact": True,
        "truth_blendshape_exact": True,
        "physical_max_error": max(error[0] for error in errors),
        "prediction_max_error": max(prediction_errors.values()),
    }


def _infer_side(
    model: BlendshapeGenerator,
    sample: MultimodalSample,
    metadata: FrameMetadata,
    data_root: Path,
    phase_mean: torch.Tensor,
    fingerprints: FingerprintBook,
    device: torch.device,
    exp: DictConfig,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """执行同协议 TF/free 推理；soft_direct 仅作末端解码，不进入反馈。"""
    batch = multimodal_collate([sample])
    codes = batch["codes"].to(device)
    valid = int(sample["valid_codes"])
    if valid != metadata.valid_codes:
        raise ValueError(f"{metadata.clip_id} Dataset valid_codes 与候选头不一致")
    frames = 3 * valid
    truth = sample["blendshape"][:frames].cpu()
    if phase_mean.shape != (frames, 52):
        raise ValueError(
            f"{metadata.clip_id} 训练均值基线形状 {tuple(phase_mean.shape)} "
            f"!= {(frames, 52)}"
        )

    audio = model.audio_encoder(batch["audio_features"].to(device))
    mask = batch["memory_mask"].to(device)
    memory = torch.cat(
        [
            model.text_encoder(batch["text"]).to(audio.dtype),
            model.alignment(batch["timestamps"].to(device)).to(audio.dtype),
        ],
        dim=1,
    )
    teacher = controlled_logits(model, audio, memory, codes[:, :-1], mask)
    free, history = free_logits(model, audio, memory, mask, codes.shape[1])
    if not torch.equal(free.argmax(-1), history):
        raise AssertionError("free logits 与保存的 argmax 反馈历史不一致")
    torch.testing.assert_close(
        teacher[:, 0],
        free[:, 0],
        atol=float(exp.logits_atol),
        rtol=float(exp.logits_rtol),
    )

    logits = {"tf": teacher, "free": free}
    predictions: dict[str, torch.Tensor] = {}
    for mode, values in logits.items():
        decoded = decode_endpoints(model, values, float(exp.temperature))
        predictions.update(
            {f"{mode}_{name}": value[0].cpu() for name, value in decoded.items()}
        )
    predictions["roundtrip_window"] = model.decode_codes(codes)[0].cpu()
    predictions["truth"] = sample["blendshape"].cpu()
    predictions["training_phase_mean"] = phase_mean.cpu()
    expected_frames = len(sample["blendshape"])
    for name, values in predictions.items():
        if name == "training_phase_mean":
            continue
        if values.shape != (expected_frames, 52):
            raise ValueError(
                f"{metadata.clip_id} {name} 完整窗口形状 {tuple(values.shape)} "
                f"!= {(expected_frames, 52)}"
            )

    metrics = {}
    for branch in BRANCHES:
        prediction = predictions[branch][:frames]
        metrics[branch] = physical_metrics(
            prediction.reshape(valid, -1),
            truth.reshape(valid, -1),
            [metadata.clip_id],
            [valid],
        )["aggregate"]
        metrics[branch].update(
            mouth_correlation(prediction, truth, float(exp.correlation_std_floor))
        )
    statistics = {
        "tf": _code_statistics(teacher, codes, valid),
        "free": _code_statistics(free, codes, valid),
    }
    statistic_tensors = {
        name: {
            "position_ce": torch.tensor(values["position_ce"], dtype=torch.float64),
            "position_accuracy": torch.tensor(
                values["position_accuracy"], dtype=torch.float64
            ),
            "mean_ce": torch.tensor(values["ce"], dtype=torch.float64),
            "mean_accuracy": torch.tensor(values["accuracy"], dtype=torch.float64),
        }
        for name, values in statistics.items()
    }
    identity = _sample_identity(data_root, metadata, sample, fingerprints)
    row = {
        "clip_id": metadata.clip_id,
        "source": metadata.source,
        "valid_codes": valid,
        "scored_frames": frames,
        "code_length": metadata.code_length,
        "original_frames": metadata.frames,
        "codes": statistics,
        "metrics": metrics,
        "identity": identity,
    }
    tensors = {
        "logits": {name: value.cpu() for name, value in logits.items()},
        "histories": {
            "tf": codes[:, :-1].cpu(),
            "free": history.cpu(),
            "truth": codes.cpu(),
        },
        "target_codes": codes.cpu(),
        "truth": sample["blendshape"].cpu(),
        "predictions": predictions,
        "code_statistics": statistic_tensors,
    }
    return row, tensors, identity


def run_group(
    cfg: DictConfig,
    group: str,
    root: Path,
    selected: Sequence[PairChoice],
    pairing_sha256: str,
    fingerprints: FingerprintBook,
) -> tuple[dict[str, Any], dict[str, Any]]:
    exp = cfg.training.train_val_history
    baseline_root = Path(str(exp.baseline_root)) / group
    baseline_path = baseline_root / "results.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    old_by_id = {str(row["clip_id"]): row for row in baseline["clips"]}
    checkpoint = (
        Path(str(exp.weights_root)) / group / "stage2/transformer/generator_best.pt"
    )
    controls_path = Path(str(exp.controls_root)) / group / "results.json"
    controls = json.loads(controls_path.read_text(encoding="utf-8"))
    if fingerprints.value(checkpoint) != controls["checkpoint_sha256"]:
        raise ValueError(f"{group} 最佳权重不匹配旧对照")
    vqvae_checkpoint = Path(str(exp.weights_root)) / group / "vqvae_best.pt"

    current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(current, DictConfig)
    current.training.transformer.vqvae_checkpoint = str(vqvae_checkpoint)
    current.model.text_encoder.device = str(cfg.training.device)
    current.model.audio_encoder.device = str(cfg.training.device)
    model = build_model(current)
    model.load_generator_checkpoint(str(checkpoint))
    device = torch.device(str(cfg.training.device))
    model = model.to(device).eval().requires_grad_(False)

    data_root = Path(str(exp.codes_root)) / group
    clip_ids = [pair.val.clip_id for pair in selected] + [
        pair.train.clip_id for pair in selected
    ]
    dataset = MultimodalDataset(
        str(data_root),
        clip_ids,
        seq_len=int(cfg.data.seq_len),
        stride=int(cfg.data.stride),
        fps=int(cfg.data.fps),
        max_words=int(cfg.data.max_words),
        audio_feature_fps=float(cfg.data.audio_feature_fps),
        max_cached_clips=int(cfg.data.max_cached_clips),
    )
    windows = first_window_indices(clip_ids, dataset.windows)
    rows = []
    identities: dict[str, Any] = {}
    group_root = root / group
    group_root.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for index, pair in enumerate(selected):
            old_path = baseline_root / f"{pair.val.clip_id}.pt"
            old = torch.load(old_path, weights_only=True, map_location="cpu")
            if int(old["valid_codes"]) != pair.val.valid_codes:
                raise ValueError(f"{pair.val.clip_id} 验证候选有效码数未复现旧 row")
            old_row = old_by_id[pair.val.clip_id]
            if int(old_row["valid_codes"]) != pair.val.valid_codes:
                raise ValueError(f"{pair.val.clip_id} 旧 results 有效码数未复现")
            phase_mean = old["predictions"]["training_phase_mean"]
            pair_row: dict[str, Any] = {
                **pair.to_json(),
                "val_admitted": pair.val.admitted,
            }
            pair_tensors: dict[str, Any] = {"pair_id": pair.pair_id}
            for side, metadata in (("val", pair.val), ("train", pair.train)):
                sample = dataset[windows[metadata.clip_id]]
                row, tensors, identity = _infer_side(
                    model,
                    sample,
                    metadata,
                    data_root,
                    phase_mean,
                    fingerprints,
                    device,
                    exp,
                )
                if side == "val":
                    row["parity"] = _reconcile_old(
                        old,
                        old_row["metrics"],
                        tensors["target_codes"].to(device),
                        tensors["histories"]["free"].to(device),
                        tensors["logits"]["tf"].to(device),
                        tensors["logits"]["free"].to(device),
                        tensors["truth"][: row["scored_frames"]].to(device),
                        tensors["predictions"],
                        row["metrics"],
                        exp,
                    )
                pair_row[side] = row
                pair_tensors[side] = tensors
                identities[f"{side}:{metadata.clip_id}"] = identity
            rows.append(pair_row)
            torch.save(
                pair_tensors,
                group_root / f"{pair.val.clip_id}__{pair.train.clip_id}.pt",
            )
            save_json(
                group_root / "results.json",
                {
                    "group": group,
                    "complete": False,
                    "fingerprint_verified": False,
                    "pairing_sha256": pairing_sha256,
                    "selected_pair_ids": [item.pair_id for item in selected],
                    "clips": rows,
                },
            )
            logger.warning(
                "[train_val_history] %s %d/%d %s",
                group,
                index + 1,
                len(selected),
                pair.pair_id,
            )
    result = {
        "group": group,
        "complete": len(rows) == len(selected),
        "fingerprint_verified": False,
        "pairing_sha256": pairing_sha256,
        "selected_pair_ids": [pair.pair_id for pair in selected],
        "clips": rows,
        "sample_identities": identities,
        "summary": _summaries(rows),
        "interpretation_boundaries": {
            "paired_differences": "仅描述同一配对上的 val-train 与 free-TF 差值",
            "selection": "只控制来源与有效码数并最小化帧数差，不控制剩余分布",
            "soft_direct": "只从同一 logits 末端解码，绝不进入后续历史反馈",
        },
    }
    save_json(group_root / "results.json", result)
    return result, identities


def _pairing_payload(
    cfg: DictConfig,
    val_rows: Sequence[FrameMetadata],
    train_rows: Sequence[FrameMetadata],
    pairs: Sequence[PairChoice],
    run_pairs: Sequence[PairChoice],
    fingerprints: FingerprintBook,
    historical_train_count: int,
) -> dict[str, Any]:
    exp = cfg.training.train_val_history
    return {
        "seed": int(cfg.seed),
        "window_codes": int(exp.window_codes),
        "valid_codes_formula": "min(window_codes, len(_codes.npy))",
        "selection_strategy": {
            "val_order": "旧 vqvae_controls 的完整 45 条顺序",
            "eligible_train": "原 split=train 且 admitted_clips.json train 包含",
            "source": "source_of 必须相同",
            "valid_codes": "actual_code_length 必须相同",
            "distance": "abs(train_frames - val_frames) 最小",
            "tie_break": "sha256('{seed}:{clip_id}') 十六进制升序",
            "no_replacement": "每个训练片段至多使用一次",
            "smoke": "完整 45 对匹配后再按来源取前 per_source 对",
        },
        "per_source": int(exp.per_source),
        "candidate_pool": {
            "historical_train_count": historical_train_count,
            "eligible_train_candidates": len(train_rows),
            "metadata_train_count": len(train_rows),
            "train_source_counts": {
                source: sum(row.source == source for row in train_rows)
                for source in dict.fromkeys(row.source for row in train_rows)
            },
            "val_count": len(val_rows),
        },
        "phase_mean_source": (
            "旧 main_model_decoding .pt 的 predictions.training_phase_mean；不重新拟合"
        ),
        "candidate_metadata": {
            "train": [row.to_json() for row in train_rows],
            "val": [row.to_json() for row in val_rows],
        },
        "full_pairs": [pair.to_json() for pair in pairs],
        "run_pairs": [pair.to_json() for pair in run_pairs],
        "fingerprints": {
            str(Path(str(cfg.training.vqvae_experiment.splits_file)).resolve()): (
                fingerprints.value(Path(str(cfg.training.vqvae_experiment.splits_file)))
            ),
            str(
                (Path(str(exp.admission_root)) / "admitted_clips.json").resolve()
            ): fingerprints.value(
                Path(str(exp.admission_root)) / "admitted_clips.json"
            ),
        },
    }


def _verify_sample_identity(
    groups: Sequence[str], identities: dict[str, dict[str, Any]]
) -> None:
    first = identities[str(groups[0])]
    for group in groups[1:]:
        if identities[str(group)] != first:
            raise AssertionError(f"{group} 与 {groups[0]} 的样本身份不一致")


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """不训练、不覆盖旧产物；根 complete 仅在全部最终检查后写入。"""
    exp = cfg.training.train_val_history
    root = Path(str(exp.root))
    _prepare_root(root, exp.groups)
    OmegaConf.save(cfg, root / "config.yaml", resolve=True)
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    fingerprints = FingerprintBook()
    _validate_old_baseline(
        Path(str(exp.baseline_root)),
        Path(str(exp.controls_root)),
        fingerprints,
    )
    splits_path = Path(str(cfg.training.vqvae_experiment.splits_file))
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    split_sets = validate_split_partition(splits)
    admission_path = Path(str(exp.admission_root)) / "admitted_clips.json"
    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    admitted = {split: set(admission[split]) for split in ("train", "val", "test")}
    for split in ("train", "val", "test"):
        if not admitted[split].issubset(split_sets[split]):
            raise ValueError(f"准入 {split} 不在原始 {split} 划分内")

    controls = json.loads(
        (Path(str(exp.controls_root)) / "B0/results.json").read_text(encoding="utf-8")
    )
    controls_r1 = json.loads(
        (Path(str(exp.controls_root)) / "R1/results.json").read_text(encoding="utf-8")
    )
    val_ids = [str(row["clip_id"]) for row in controls["clips"]]
    val_ids_r1 = [str(row["clip_id"]) for row in controls_r1["clips"]]
    if val_ids != val_ids_r1:
        raise ValueError("B0/R1 旧对照的 45 个验证片段顺序不一致")
    if len(val_ids) != int(exp.expected_full_pairs):
        raise ValueError(f"完整配对应为 {exp.expected_full_pairs} 条")
    baselines = {}
    for group in exp.groups:
        payload = json.loads(
            (Path(str(exp.baseline_root)) / str(group) / "results.json").read_text(
                encoding="utf-8"
            )
        )
        if payload["selected_ids"] != val_ids:
            raise ValueError(f"{group} 旧基线验证片段顺序与对照不一致")
        if [str(row["clip_id"]) for row in payload["clips"]] != val_ids:
            raise ValueError(f"{group} 旧基线未覆盖完整 45 个验证片段")
        baselines[str(group)] = payload
    baseline_b0 = baselines["B0"]
    old_rows = {str(row["clip_id"]): row for row in baseline_b0["clips"]}
    old_rows_r1 = {str(row["clip_id"]): row for row in baselines["R1"]["clips"]}
    for clip_id in val_ids:
        if clip_id not in old_rows:
            raise ValueError(f"旧主模型缺少验证片段: {clip_id}")
        for key in ("valid_codes", "admitted"):
            if old_rows[clip_id][key] != old_rows_r1[clip_id][key]:
                raise ValueError(f"B0/R1 {clip_id} 旧 row 的 {key} 不一致")

    window_codes = int(exp.window_codes)
    validate_window_contract(int(cfg.data.seq_len), window_codes)
    raw_root = Path(str(exp.raw_root))
    code_root = Path(str(exp.codes_root)) / "B0"
    val_rows = scan_frame_metadata(
        raw_root, code_root, val_ids, "val", admitted["val"], window_codes
    )
    for row in val_rows:
        if row.valid_codes != int(old_rows[row.clip_id]["valid_codes"]):
            raise ValueError(f"{row.clip_id} 实际有效码数与旧 row 不一致")
        if row.admitted != bool(old_rows[row.clip_id]["admitted"]):
            raise ValueError(f"{row.clip_id} 准入标记与旧 row 不一致")
    train_ids = sorted(admitted["train"])
    if len(train_ids) != int(exp.expected_train_candidates):
        raise ValueError(
            f"训练候选池 {len(train_ids)} != {exp.expected_train_candidates}"
        )
    train_rows = scan_frame_metadata(
        raw_root, code_root, train_ids, "train", admitted["train"], window_codes
    )
    pairs = match_pairs(val_rows, train_rows, int(cfg.seed))
    val_admitted = sum(pair.val.admitted for pair in pairs)
    val_excluded = len(pairs) - val_admitted
    if val_admitted != int(exp.expected_val_admitted):
        raise ValueError(
            f"完整配对准入数 {val_admitted} != {exp.expected_val_admitted}"
        )
    if val_excluded != int(exp.expected_val_excluded):
        raise ValueError(
            f"完整配对排除数 {val_excluded} != {exp.expected_val_excluded}"
        )
    run_pairs = select_pairs(pairs, int(exp.per_source))
    _validate_selected_shapes(
        run_pairs, exp.groups, raw_root, Path(str(exp.codes_root))
    )

    pairing_path = root / "pairing_manifest.json"
    save_json(
        pairing_path,
        _pairing_payload(
            cfg,
            val_rows,
            train_rows,
            pairs,
            run_pairs,
            fingerprints,
            len(split_sets["train"]),
        ),
    )
    pairing_sha256 = file_sha256(pairing_path)

    paths = _common_input_paths(cfg, root)
    for pair in run_pairs:
        for metadata in (pair.val, pair.train):
            for group in exp.groups:
                paths.extend(
                    _sample_paths(
                        Path(str(exp.codes_root)) / str(group), metadata.clip_id
                    )
                )
    for path in dict.fromkeys(paths):
        fingerprints.add(path)
    before = fingerprints.snapshot()

    results = {}
    identities_by_group = {}
    for group in exp.groups:
        result, identities = run_group(
            cfg,
            str(group),
            root,
            run_pairs,
            pairing_sha256,
            fingerprints,
        )
        results[str(group)] = result["summary"]
        identities_by_group[str(group)] = identities
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _verify_sample_identity(exp.groups, identities_by_group)
    after = {path: file_sha256(Path(path)) for path in before}
    if after != before:
        changed = [path for path in before if before[path] != after[path]]
        raise AssertionError(f"运行期间输入发生改变: {changed[:3]}")
    if file_sha256(pairing_path) != pairing_sha256:
        raise AssertionError("配对 manifest 在运行期间发生改变")
    pairing = json.loads(pairing_path.read_text(encoding="utf-8"))
    final_val_rows = scan_frame_metadata(
        raw_root, code_root, val_ids, "val", admitted["val"], window_codes
    )
    final_train_rows = scan_frame_metadata(
        raw_root, code_root, train_ids, "train", admitted["train"], window_codes
    )
    if [row.to_json() for row in final_val_rows] != pairing["candidate_metadata"][
        "val"
    ]:
        raise AssertionError("验证候选 frame/code 头在运行期间发生改变")
    if [row.to_json() for row in final_train_rows] != pairing["candidate_metadata"][
        "train"
    ]:
        raise AssertionError("训练候选 frame/code 头在运行期间发生改变")
    for group in exp.groups:
        group_path = root / str(group) / "results.json"
        payload = json.loads(group_path.read_text(encoding="utf-8"))
        payload["fingerprint_verified"] = True
        save_json(group_path, payload)
    save_json(
        root / "fingerprints.json",
        {
            "verified": True,
            "before": before,
            "after": after,
        },
    )
    save_json(
        root / "summary.json",
        {
            "pairing_sha256": pairing_sha256,
            "per_source": int(exp.per_source),
            "primary_comparison": "train/val 绝对指标；gain_vs_phase_mean 为辅助",
            "full_pairs": len(pairs),
            "run_pairs": len(run_pairs),
            "val_admitted": int(sum(pair.val.admitted for pair in run_pairs)),
            "val_excluded": int(sum(not pair.val.admitted for pair in run_pairs)),
            "by_group": results,
            "interpretation": (
                "训练与验证差值只描述本固定权重对照；不能据此估计扩容收益"
            ),
        },
    )
    save_json(
        root / "complete.json",
        {
            "complete": True,
            "fingerprints_verified": True,
            "groups": [str(group) for group in exp.groups],
            "pairing_sha256": pairing_sha256,
            "full_pairs": len(pairs),
            "run_pairs": len(run_pairs),
            "per_source": int(exp.per_source),
        },
    )


if __name__ == "__main__":
    main()
