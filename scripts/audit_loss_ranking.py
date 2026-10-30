"""离线比较 CE + STE velocity 的候选排序与口部动态质量。

本脚本只读取已保存的验证 logits/truth、准入清单与冻结 VQ-VAE checkpoint，
不加载 BERT/Fusion，不重新生成 logits，不训练，也不更新任何旧产物。
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.blendshape import ACTION_CHANNEL_INDICES
from src.models.vq_vae import VQVAE
from src.training.losses import cross_entropy_loss, velocity_consistency_loss
from src.training.vqvae_experiment import MOUTH_CHANNELS

CANDIDATE_NAMES = (
    "original",
    "cyclic_shift_1",
    "cyclic_shift_3",
    "mean_broadcast",
)
PARENT_BRANCHES = ("tf", "free")
COHORTS = ("common_30", "all_valid")
LOWER_IS_BETTER = (
    "ce",
    "velocity",
    "total",
    "weighted_ce",
    "weighted_velocity",
    "ce_share",
    "full_centered_mse_10hz",
    "mouth_centered_mse_10hz",
    "full_centered_mse_30fps",
    "mouth_centered_mse_30fps",
    "full_mae",
    "mouth_mae",
    "physical_velocity_mae_action",
    "physical_velocity_mae_mouth",
)


def file_sha256(path: Path) -> str:
    """返回文件内容 SHA256。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    """返回连续 CPU tensor 的字节哈希。"""
    return hashlib.sha256(
        value.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def build_candidate_logits(
    logits: torch.Tensor,
    valid_codes: int,
) -> dict[str, torch.Tensor]:
    """按固定预设变换 logits，并保持无效尾原状。"""
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError("logits 必须是单样本 (1, T, K)")
    if valid_codes < 0 or valid_codes > logits.shape[1]:
        raise ValueError("valid_codes 必须位于 [0, T]")

    result: dict[str, torch.Tensor] = {"original": logits.clone()}
    for shift in (1, 3):
        shifted = logits.clone()
        shifted[:, :valid_codes] = torch.roll(
            logits[:, :valid_codes],
            shifts=shift,
            dims=1,
        )
        result[f"cyclic_shift_{shift}"] = shifted

    mean_broadcast = logits.clone()
    if valid_codes:
        valid = logits[:, :valid_codes]
        mean_broadcast[:, :valid_codes] = valid.mean(dim=1, keepdim=True).expand_as(
            valid
        )
    result["mean_broadcast"] = mean_broadcast

    if tuple(result) != CANDIDATE_NAMES:
        raise AssertionError("候选顺序或名称与预设不一致")
    return result


def _manual_losses(
    logits: torch.Tensor,
    target_codes: torch.Tensor,
    truth: torch.Tensor,
    valid_codes: torch.Tensor,
    valid_frames: torch.Tensor,
    vqvae: VQVAE,
) -> dict[str, float]:
    """只用硬码解码与逐项算术复算生产损失前向值。"""
    valid_count = int(valid_codes.item())
    nll = F.cross_entropy(
        logits.permute(0, 2, 1),
        target_codes,
        reduction="none",
    )
    ce = nll[0, :valid_count].mean()

    hard_codes = logits.argmax(dim=-1)
    prediction = vqvae.decode_from_codes(hard_codes)
    frame_count = int(valid_frames.item())
    pred_action = prediction[..., ACTION_CHANNEL_INDICES]
    truth_action = truth[..., ACTION_CHANNEL_INDICES]
    pred_diff = pred_action[:, 1:frame_count] - pred_action[:, : frame_count - 1]
    truth_diff = truth_action[:, 1:frame_count] - truth_action[:, : frame_count - 1]
    velocity = (pred_diff - truth_diff).abs().mean()
    return {"ce": float(ce), "velocity": float(velocity)}


def production_and_manual_losses(
    logits: torch.Tensor,
    target_codes: torch.Tensor,
    truth: torch.Tensor,
    valid_codes: torch.Tensor,
    valid_frames: torch.Tensor,
    vqvae: VQVAE,
    ce_weight: float,
    velocity_weight: float,
    temperature: float,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """调用生产损失并与独立手算比较。"""
    with torch.no_grad():
        ce_actual = cross_entropy_loss(logits, target_codes, valid_codes)["ce"]
        velocity_actual = velocity_consistency_loss(
            logits,
            truth,
            valid_frames,
            vqvae,
            temperature=temperature,
        )["velocity_consistency"]
        manual_raw = _manual_losses(
            logits,
            target_codes,
            truth,
            valid_codes,
            valid_frames,
            vqvae,
        )

    actual = {
        "ce": float(ce_actual),
        "weighted_ce": float(ce_weight * ce_actual),
        "velocity": float(velocity_actual),
        "weighted_velocity": float(velocity_weight * velocity_actual),
    }
    actual["total"] = actual["weighted_ce"] + actual["weighted_velocity"]
    manual = {
        "ce": manual_raw["ce"],
        "weighted_ce": manual_raw["ce"] * ce_weight,
        "velocity": manual_raw["velocity"],
        "weighted_velocity": manual_raw["velocity"] * velocity_weight,
    }
    manual["total"] = manual["weighted_ce"] + manual["weighted_velocity"]
    errors = {
        f"{name}_abs": abs(actual[name] - manual[name])
        for name in ("ce", "weighted_ce", "velocity", "weighted_velocity", "total")
    }
    return actual, manual, errors


def _channel_pearson(
    prediction: torch.Tensor,
    truth: torch.Tensor,
    std_floor: float,
) -> tuple[float | None, int]:
    """逐通道 Pearson 后对有效通道等权。"""
    pred_centered = prediction - prediction.mean(0)
    truth_centered = truth - truth.mean(0)
    pred_std = pred_centered.square().mean(0).sqrt()
    truth_std = truth_centered.square().mean(0).sqrt()
    valid = (pred_std > std_floor) & (truth_std > std_floor)
    if not bool(valid.any()):
        return None, 0
    values = (pred_centered[:, valid] * truth_centered[:, valid]).mean(0) / (
        pred_std[valid] * truth_std[valid]
    )
    return float(values.mean()), int(valid.sum())


def _optional_float(value: Any) -> float | None:
    """把数值字段规范为 float；None 保持 None。"""
    return None if value is None else float(value)


def compute_physical_metrics(
    prediction: torch.Tensor,
    truth: torch.Tensor,
    valid_codes: int,
    pearson_std_floor: float,
) -> dict[str, float | int | None]:
    """在同一完整 30 码解码结果上裁有效帧，分别保留 52 维与口部子集。"""
    frame_count = 3 * valid_codes
    if prediction.shape != truth.shape or prediction.ndim != 3:
        raise ValueError("prediction/truth 必须具有相同形状")
    if prediction.shape[1] < frame_count or prediction.shape[2] != 52:
        raise ValueError("解码长度或 Blendshape 维度不符合契约")
    pred = prediction[0, :frame_count].double()
    target = truth[0, :frame_count].double()

    error = pred - target
    action_error = error[..., ACTION_CHANNEL_INDICES]
    pred_centered = pred - pred.mean(0)
    truth_centered = target - target.mean(0)
    centered = pred_centered - truth_centered

    pred_10hz = pred.reshape(valid_codes, 3, 52).mean(1)
    truth_10hz = target.reshape(valid_codes, 3, 52).mean(1)
    pred_10hz_centered = pred_10hz - pred_10hz.mean(0)
    truth_10hz_centered = truth_10hz - truth_10hz.mean(0)
    centered_10hz = pred_10hz_centered - truth_10hz_centered

    action_pred = pred[..., ACTION_CHANNEL_INDICES]
    action_target = target[..., ACTION_CHANNEL_INDICES]
    full_pearson, full_valid = _channel_pearson(
        action_pred,
        action_target,
        pearson_std_floor,
    )
    mouth_pearson, mouth_valid = _channel_pearson(
        pred[:, MOUTH_CHANNELS],
        target[:, MOUTH_CHANNELS],
        pearson_std_floor,
    )
    velocity = pred[1:] - pred[:-1]
    truth_velocity = target[1:] - target[:-1]
    velocity_error = velocity - truth_velocity

    return {
        "full_centered_mse_10hz": float(
            centered_10hz[..., ACTION_CHANNEL_INDICES].square().mean()
        ),
        "mouth_centered_mse_10hz": float(
            centered_10hz[:, MOUTH_CHANNELS].square().mean()
        ),
        "full_centered_mse_30fps": float(
            centered[..., ACTION_CHANNEL_INDICES].square().mean()
        ),
        "mouth_centered_mse_30fps": float(centered[:, MOUTH_CHANNELS].square().mean()),
        "full_mae": float(action_error.abs().mean()),
        "mouth_mae": float(error[:, MOUTH_CHANNELS].abs().mean()),
        "physical_velocity_mae_action": float(
            velocity_error[..., ACTION_CHANNEL_INDICES].abs().mean()
        ),
        "physical_velocity_mae_mouth": float(
            velocity_error[:, MOUTH_CHANNELS].abs().mean()
        ),
        "full_pearson": full_pearson,
        "full_pearson_valid_channels": full_valid,
        "full_pearson_total_channels": len(ACTION_CHANNEL_INDICES),
        "mouth_pearson": mouth_pearson,
        "mouth_pearson_valid_channels": mouth_valid,
        "mouth_pearson_total_channels": len(MOUTH_CHANNELS),
        "full_amplitude": float(torch.std(action_pred, dim=0, unbiased=False).mean()),
        "mouth_amplitude": float(
            torch.std(pred[:, MOUTH_CHANNELS], dim=0, unbiased=False).mean()
        ),
        "truth_full_amplitude": float(
            torch.std(action_target, dim=0, unbiased=False).mean()
        ),
        "truth_mouth_amplitude": float(
            torch.std(target[:, MOUTH_CHANNELS], dim=0, unbiased=False).mean()
        ),
    }


def _mean(values: Iterable[float]) -> float | None:
    selected = list(values)
    return float(statistics.fmean(selected)) if selected else None


def paired_bootstrap_mean(
    deltas: Sequence[float],
    replicates: int,
    seed: int,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    """按 clip 重采样的配对均值区间，仅作描述性不确定性。"""
    values = np.asarray(
        [value for value in deltas if math.isfinite(value)], dtype=float
    )
    if not len(values):
        raise ValueError("配对差不能为空")
    if replicates < 1:
        raise ValueError("bootstrap replicates 必须为正")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    means = values[indices].mean(axis=1)
    tail = (1.0 - confidence_level) / 2.0
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "low": float(np.quantile(means, tail)),
        "high": float(np.quantile(means, 1.0 - tail)),
        "n_clips": float(len(values)),
    }


def _stable_seed(base: int, *parts: str) -> int:
    payload = ":".join(parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (base + int.from_bytes(digest[:8], "big")) % (2**32)


def summarize_paired_deltas(
    rows: Sequence[dict[str, Any]],
    bootstrap_replicates: int,
    seed: int = 20261021,
    confidence_level: float = 0.95,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """按 group/cohort/parent 分组，仅在 clip 内做候选减 original 配对。"""
    by_branch: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["group"]),
            str(row["cohort"]),
            str(row["parent_branch"]),
        )
        by_branch[key].append(row)

    aggregate: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    strict_counterexamples: list[dict[str, Any]] = []
    delta_names = (
        "ce",
        "velocity",
        "total",
        "weighted_ce",
        "weighted_velocity",
        "ce_share",
        "full_centered_mse_10hz",
        "mouth_centered_mse_10hz",
        "full_centered_mse_30fps",
        "mouth_centered_mse_30fps",
        "full_mae",
        "mouth_mae",
        "physical_velocity_mae_action",
        "physical_velocity_mae_mouth",
        "full_pearson",
        "mouth_pearson",
        "full_amplitude",
        "mouth_amplitude",
    )

    for key in sorted(by_branch):
        branch_rows = by_branch[key]
        original = {
            str(row["clip_id"]): row
            for row in branch_rows
            if row["candidate"] == "original"
        }
        for candidate in CANDIDATE_NAMES[1:]:
            candidate_rows = [
                row for row in branch_rows if row["candidate"] == candidate
            ]
            local_pairs: list[dict[str, Any]] = []
            for row in candidate_rows:
                base = original[str(row["clip_id"])]
                deltas: dict[str, float | None] = {}
                for name in delta_names:
                    right = row.get(name)
                    left = base.get(name)
                    deltas[name] = (
                        None
                        if right is None or left is None
                        else float(right) - float(left)
                    )
                amplitude_gap = abs(
                    float(row["mouth_amplitude"]) - float(row["truth_mouth_amplitude"])
                )
                original_amplitude_gap = abs(
                    float(base["mouth_amplitude"])
                    - float(base["truth_mouth_amplitude"])
                )
                deltas["mouth_amplitude_truth_gap"] = (
                    amplitude_gap - original_amplitude_gap
                )
                paired = {
                    "group": key[0],
                    "cohort": key[1],
                    "parent_branch": key[2],
                    "candidate": candidate,
                    "clip_id": row["clip_id"],
                    "source": row["source"],
                    "valid_codes": row["valid_codes"],
                    "deltas": deltas,
                }
                local_pairs.append(paired)
                paired_rows.append(paired)

                velocity_better = (
                    deltas["velocity"] is not None and deltas["velocity"] < 0
                )
                mouth_mse_worse = (
                    deltas["mouth_centered_mse_10hz"] is not None
                    and deltas["mouth_centered_mse_10hz"] > 0
                )
                pearson_worse = (
                    deltas["mouth_pearson"] is not None and deltas["mouth_pearson"] < 0
                )
                amplitude_not_higher = float(row["mouth_amplitude"]) <= float(
                    base["mouth_amplitude"]
                )
                if (
                    velocity_better
                    and mouth_mse_worse
                    and pearson_worse
                    and amplitude_not_higher
                ):
                    strict_counterexamples.append(
                        {
                            **paired,
                            "criterion": (
                                "velocity lower; mouth amplitude not higher; "
                                "mouth centered MSE worse; mouth Pearson lower"
                            ),
                        }
                    )

            summary: dict[str, Any] = {
                "group": key[0],
                "cohort": key[1],
                "parent_branch": key[2],
                "candidate": candidate,
                "n_clips": len(local_pairs),
                "intervals": {},
                "mean_delta": {},
                "median_delta": {},
                "counts": {},
            }
            for name in (*delta_names, "mouth_amplitude_truth_gap"):
                values = [
                    float(pair["deltas"][name])
                    for pair in local_pairs
                    if pair["deltas"][name] is not None
                ]
                if not values:
                    summary["mean_delta"][name] = None
                    summary["median_delta"][name] = None
                    continue
                interval = paired_bootstrap_mean(
                    values,
                    replicates=bootstrap_replicates,
                    seed=_stable_seed(seed, *key, candidate, name),
                    confidence_level=confidence_level,
                )
                summary["intervals"][name] = interval
                summary["mean_delta"][name] = interval["mean"]
                summary["median_delta"][name] = interval["median"]

            summary["counts"] = {
                "velocity_better": sum(
                    pair["deltas"]["velocity"] is not None
                    and float(pair["deltas"]["velocity"]) < 0
                    for pair in local_pairs
                ),
                "total_better": sum(
                    pair["deltas"]["total"] is not None
                    and float(pair["deltas"]["total"]) < 0
                    for pair in local_pairs
                ),
                "ce_better": sum(
                    pair["deltas"]["ce"] is not None and float(pair["deltas"]["ce"]) < 0
                    for pair in local_pairs
                ),
                "mouth_centered_mse_better": sum(
                    pair["deltas"]["mouth_centered_mse_10hz"] is not None
                    and float(pair["deltas"]["mouth_centered_mse_10hz"]) < 0
                    for pair in local_pairs
                ),
                "mouth_pearson_better": sum(
                    pair["deltas"]["mouth_pearson"] is not None
                    and float(pair["deltas"]["mouth_pearson"]) > 0
                    for pair in local_pairs
                ),
                "velocity_better_mouth_mse_worse": sum(
                    pair["deltas"]["velocity"] is not None
                    and float(pair["deltas"]["velocity"]) < 0
                    and pair["deltas"]["mouth_centered_mse_10hz"] is not None
                    and float(pair["deltas"]["mouth_centered_mse_10hz"]) > 0
                    for pair in local_pairs
                ),
                "strict_weak_dynamics_counterexample": sum(
                    counter["group"] == key[0]
                    and counter["cohort"] == key[1]
                    and counter["parent_branch"] == key[2]
                    and counter["candidate"] == candidate
                    for counter in strict_counterexamples
                ),
                "mean_valid_hard_codes": _mean(
                    float(pair["valid_codes"]) for pair in local_pairs
                ),
            }
            aggregate.append(summary)
    return aggregate, paired_rows, strict_counterexamples


def _pairwise_agreement(
    candidate_rows: Sequence[dict[str, Any]],
    primary: str,
    secondary: str,
    primary_lower: bool,
    secondary_lower: bool,
) -> dict[str, Any]:
    """统计四种候选的六对排序是否同向；忽略完全相等的 pair。"""
    informative = 0
    agree = 0
    for left, right in itertools.combinations(candidate_rows, 2):
        left_primary_value = _optional_float(left.get(primary))
        right_primary_value = _optional_float(right.get(primary))
        left_secondary_value = _optional_float(left.get(secondary))
        right_secondary_value = _optional_float(right.get(secondary))
        if (
            left_primary_value is None
            or right_primary_value is None
            or left_secondary_value is None
            or right_secondary_value is None
        ):
            continue
        primary_delta = right_primary_value - left_primary_value
        secondary_delta = right_secondary_value - left_secondary_value
        if primary_delta == 0 or secondary_delta == 0:
            continue
        primary_prefers_right = (
            primary_delta < 0 if primary_lower else primary_delta > 0
        )
        secondary_prefers_right = (
            secondary_delta < 0 if secondary_lower else secondary_delta > 0
        )
        informative += 1
        agree += primary_prefers_right == secondary_prefers_right

    total = sum(float(row["total"]) for row in candidate_rows)
    ce = sum(float(row["ce"]) for row in candidate_rows)
    velocity = sum(float(row["velocity"]) for row in candidate_rows)
    total_winner = min(candidate_rows, key=lambda row: float(row["total"]))["candidate"]
    mouth_winner = min(
        candidate_rows,
        key=lambda row: float(row["mouth_centered_mse_10hz"]),
    )["candidate"]
    return {
        "primary": primary,
        "secondary": secondary,
        "informative_pairs": informative,
        "agreeing_pairs": agree,
        "agreement": agree / informative if informative else None,
        "total_winner": total_winner,
        "mouth_centered_mse_winner": mouth_winner,
        "winner_agreement": total_winner == mouth_winner,
        "candidate_total_sum": total,
        "candidate_ce_sum": ce,
        "candidate_velocity_sum": velocity,
    }


def compute_ranking_agreement(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """按 group/cohort/parent/clip 比较候选排序，再按 clip 汇总。"""
    by_clip: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["group"]),
            str(row["cohort"]),
            str(row["parent_branch"]),
            str(row["clip_id"]),
        )
        by_clip[key].append(row)

    comparisons = (
        ("total", "mouth_centered_mse_10hz", True, True),
        ("total", "mouth_pearson", True, False),
        ("ce", "mouth_centered_mse_10hz", True, True),
        ("velocity", "mouth_centered_mse_10hz", True, True),
        ("total", "physical_velocity_mae_action", True, True),
    )
    per_clip: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for key, clip_rows in sorted(by_clip.items()):
        if len(clip_rows) != len(CANDIDATE_NAMES):
            raise ValueError(f"{key} 候选数不是 {len(CANDIDATE_NAMES)}")
        for primary, secondary, primary_lower, secondary_lower in comparisons:
            result = _pairwise_agreement(
                clip_rows,
                primary,
                secondary,
                primary_lower,
                secondary_lower,
            )
            group_key: tuple[str, str, str, str] = (
                key[0],
                key[1],
                key[2],
                f"{primary}__{secondary}",
            )
            per_clip[group_key].append(
                {
                    "clip_id": key[3],
                    **result,
                }
            )

    output: list[dict[str, Any]] = []
    for key in sorted(per_clip):
        values = [
            float(row["agreement"])
            for row in per_clip[key]
            if row["agreement"] is not None
        ]
        output.append(
            {
                "group": key[0],
                "cohort": key[1],
                "parent_branch": key[2],
                "comparison": key[3],
                "n_clips": len(per_clip[key]),
                "n_informative_clips": len(values),
                "mean_pairwise_agreement": _mean(values),
                "median_pairwise_agreement": (
                    float(statistics.median(values)) if values else None
                ),
                "winner_agreement": sum(
                    bool(row["winner_agreement"]) for row in per_clip[key]
                ),
                "clips": per_clip[key],
            }
        )
    return output


def _loss_share_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """报告加权总损失中 CE 的数值占比，并比较排序与单独 CE。"""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["group"]),
                str(row["cohort"]),
                str(row["parent_branch"]),
            )
        ].append(row)
    output = []
    for key in sorted(grouped):
        selected = grouped[key]
        shares = [float(row["ce_share"]) for row in selected]
        total_equals = sum(
            math.isclose(
                float(row["total"]),
                float(row["weighted_ce"]),
                rel_tol=0.0,
                abs_tol=float(row["weighted_velocity"])
                + float(row["manual_total_abs_error"]),
            )
            for row in selected
        )
        output.append(
            {
                "group": key[0],
                "cohort": key[1],
                "parent_branch": key[2],
                "n_candidate_rows": len(selected),
                "mean_ce_share": _mean(shares),
                "median_ce_share": float(statistics.median(shares)),
                "ce_share_gt_half": sum(share > 0.5 for share in shares),
                "candidates_with_total_equal_ce_within_velocity": total_equals,
            }
        )
    return output


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 顶层必须是对象")
    return value


def _source_manifest_check(
    group: str,
    checkpoint: Path,
    vqvae_root: Path,
) -> dict[str, Any]:
    """从 VQ-VAE 源 manifest 确认本组 vqvae_best.pt 的来源与哈希。"""
    manifest_path = vqvae_root / group / "diagnostics.json"
    manifest = _load_json(manifest_path)
    expected_path = str(checkpoint.resolve())
    recorded_path = str(Path(str(manifest["checkpoint"])).resolve())
    actual_sha = file_sha256(checkpoint)
    if recorded_path != expected_path:
        raise ValueError(
            f"{group} checkpoint 来源不一致: manifest={recorded_path}, "
            f"selected={expected_path}"
        )
    if str(manifest["checkpoint_sha256"]) != actual_sha:
        raise ValueError(f"{group} checkpoint SHA256 与源 manifest 不一致")
    return {
        "manifest": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": actual_sha,
    }


def _load_vqvae(checkpoint: Path, cfg: DictConfig) -> VQVAE:
    vqvae = VQVAE(cfg.model)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    vqvae.load_state_dict(state)
    vqvae.eval().requires_grad_(False)
    return vqvae


def _admitted_rows(
    group: str,
    source_root: Path,
    expected_admitted: int,
    expected_common_30: int,
    common_valid_codes: int,
) -> list[dict[str, Any]]:
    payload = _load_json(source_root / group / "results.json")
    rows = [row for row in payload["clips"] if bool(row["val_admitted"])]
    if len(rows) != expected_admitted:
        raise ValueError(
            f"{group} 准入验证片段应为 {expected_admitted}，实际 {len(rows)}"
        )
    common = sum(int(row["valid_codes"]) == common_valid_codes for row in rows)
    if common != expected_common_30:
        raise ValueError(
            f"{group} 完整 30 码片段应为 {expected_common_30}，实际 {common}"
        )
    return rows


def _sample_path(source_root: Path, group: str, row: dict[str, Any]) -> Path:
    filename = f"{row['val_clip_id']}__{row['train_clip_id']}.pt"
    return source_root / group / filename


def _load_sample(
    source_root: Path,
    group: str,
    row: dict[str, Any],
    window_codes: int,
) -> dict[str, Any]:
    path = _sample_path(source_root, group, row)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if str(payload["pair_id"]) != f"{row['val_clip_id']}::{row['train_clip_id']}":
        raise ValueError(f"{path} pair_id 不一致")
    value = payload["val"]
    if tuple(value["target_codes"].shape) != (1, window_codes):
        raise ValueError(f"{path} target_codes 形状不符合契约")
    if tuple(value["truth"].shape) != (3 * window_codes, 52):
        raise ValueError(f"{path} truth 形状不符合契约")
    for parent in PARENT_BRANCHES:
        if tuple(value["logits"][parent].shape) != (1, window_codes, 512):
            raise ValueError(f"{path} {parent} logits 形状不符合契约")
    return {
        "group": group,
        "row": row,
        "path": path,
        "valid_codes": int(row["valid_codes"]),
        "valid_frames": 3 * int(row["valid_codes"]),
        "logits": {
            parent: value["logits"][parent].float() for parent in PARENT_BRANCHES
        },
        "target_codes": value["target_codes"].long(),
        "truth": value["truth"].float(),
        "old_predictions": value["predictions"],
    }


def _score_candidate(
    sample: dict[str, Any],
    parent: str,
    candidate: str,
    logits: torch.Tensor,
    vqvae: VQVAE,
    cfg: DictConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    valid_codes = torch.tensor([int(sample["valid_codes"])], dtype=torch.long)
    valid_frames = torch.tensor([int(sample["valid_frames"])], dtype=torch.long)
    ce_weight = float(cfg.training.transformer.loss_weights.ce)
    velocity_weight = float(cfg.training.transformer.loss_weights.velocity_consistency)
    temperature = float(cfg.training.loss_ranking.temperature)
    actual, manual, manual_errors = production_and_manual_losses(
        logits,
        sample["target_codes"],
        sample["truth"].unsqueeze(0),
        valid_codes,
        valid_frames,
        vqvae,
        ce_weight=ce_weight,
        velocity_weight=velocity_weight,
        temperature=temperature,
    )
    hard_codes = logits.argmax(dim=-1)
    with torch.no_grad():
        prediction = vqvae.decode_from_codes(hard_codes)
    physical = compute_physical_metrics(
        prediction,
        sample["truth"].unsqueeze(0),
        valid_codes=int(sample["valid_codes"]),
        pearson_std_floor=float(cfg.training.loss_ranking.pearson_std_floor),
    )
    old_prediction = sample["old_predictions"][f"{parent}_argmax"]
    parity_error = (
        float((prediction[0] - old_prediction).abs().max())
        if candidate == "original"
        else None
    )
    unique_codes = int(hard_codes[0, : int(sample["valid_codes"])].unique().numel())
    row: dict[str, Any] = {
        "group": sample["group"],
        "clip_id": str(sample["row"]["val_clip_id"]),
        "train_clip_id": str(sample["row"]["train_clip_id"]),
        "source": str(sample["row"]["source"]),
        "valid_codes": int(sample["valid_codes"]),
        "valid_frames": int(sample["valid_frames"]),
        "parent_branch": parent,
        "candidate": candidate,
        **actual,
        **physical,
        "ce_share": actual["weighted_ce"]
        / max(actual["weighted_ce"] + actual["weighted_velocity"], 1e-30),
        "manual_ce_abs_error": manual_errors["ce_abs"],
        "manual_weighted_ce_abs_error": manual_errors["weighted_ce_abs"],
        "manual_velocity_abs_error": manual_errors["velocity_abs"],
        "manual_weighted_velocity_abs_error": manual_errors["weighted_velocity_abs"],
        "manual_total_abs_error": manual_errors["total_abs"],
        "manual": manual,
        "logits_sha256": tensor_sha256(logits),
        "prediction_sha256": tensor_sha256(prediction),
        "hard_codes_sha256": tensor_sha256(hard_codes),
        "unique_hard_codes_valid": unique_codes,
        "original_prediction_max_abs_error": parity_error,
    }
    tensor_payload = {
        "group": sample["group"],
        "clip_id": str(sample["row"]["val_clip_id"]),
        "pair_id": f"{sample['row']['val_clip_id']}::{sample['row']['train_clip_id']}",
        "parent_branch": parent,
        "candidate": candidate,
        "valid_codes": int(sample["valid_codes"]),
        "valid_frames": int(sample["valid_frames"]),
        "logits": logits.cpu(),
        "hard_codes": hard_codes.cpu(),
        "prediction": prediction.cpu(),
    }
    return row, tensor_payload


def _save_candidate_tensor(
    mode_root: Path,
    sample: dict[str, Any],
    parent: str,
    candidate: str,
    payload: dict[str, Any],
) -> None:
    path = (
        mode_root
        / "tensors"
        / str(sample["group"])
        / str(sample["row"]["val_clip_id"])
        / f"{parent}__{candidate}.pt"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _score_truth_reference(
    sample: dict[str, Any],
    vqvae: VQVAE,
    cfg: DictConfig,
    mode_root: Path,
) -> dict[str, Any]:
    with torch.no_grad():
        prediction = vqvae.decode_from_codes(sample["target_codes"])
    physical = compute_physical_metrics(
        prediction,
        sample["truth"].unsqueeze(0),
        valid_codes=int(sample["valid_codes"]),
        pearson_std_floor=float(cfg.training.loss_ranking.pearson_std_floor),
    )
    path = (
        mode_root
        / "references"
        / str(sample["group"])
        / f"{sample['row']['val_clip_id']}.pt"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "group": sample["group"],
            "clip_id": sample["row"]["val_clip_id"],
            "valid_codes": int(sample["valid_codes"]),
            "truth_codes": sample["target_codes"].cpu(),
            "prediction": prediction.cpu(),
        },
        path,
    )
    return {
        "group": sample["group"],
        "clip_id": str(sample["row"]["val_clip_id"]),
        "source": str(sample["row"]["source"]),
        "valid_codes": int(sample["valid_codes"]),
        "truth_code_prediction_sha256": tensor_sha256(prediction),
        "interpretation": "same-window truth-code reconstruction reference; not an oracle upper bound",
        **physical,
    }


def _selected_rows(
    rows: Sequence[dict[str, Any]],
    group: str,
    mode: str,
    smoke_sample_ids: dict[str, Any],
    common_valid_codes: int,
) -> list[dict[str, Any]]:
    if mode == "smoke":
        selected_id = str(smoke_sample_ids[group])
        selected = [row for row in rows if str(row["val_clip_id"]) == selected_id]
        if len(selected) != 1:
            raise ValueError(f"{group} smoke 未唯一定位到 {selected_id}")
        if int(selected[0]["valid_codes"]) != common_valid_codes:
            raise ValueError(f"{group} smoke 样本不是完整 {common_valid_codes} 码")
        return selected
    if mode != "full":
        raise ValueError("mode 只能是 smoke 或 full")
    return list(rows)


def _cohort_rows(
    rows: Sequence[dict[str, Any]],
    valid_codes: int,
) -> list[dict[str, Any]]:
    return [
        dict(row, cohort="common_30")
        for row in rows
        if row["valid_codes"] == valid_codes
    ]


def _all_valid_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(row, cohort="all_valid") for row in rows]


def _branch_rank_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["group"]),
                str(row["cohort"]),
                str(row["parent_branch"]),
                str(row["candidate"]),
            )
        ].append(row)
    output: list[dict[str, Any]] = []
    for (group, cohort, parent, candidate), selected in sorted(grouped.items()):
        metric_keys = [
            key
            for key in selected[0]
            if key
            not in {
                "group",
                "cohort",
                "clip_id",
                "train_clip_id",
                "source",
                "parent_branch",
                "candidate",
                "manual",
                "logits_sha256",
                "prediction_sha256",
                "hard_codes_sha256",
            }
            and isinstance(selected[0][key], (int, float))
        ]
        output.append(
            {
                "group": group,
                "cohort": cohort,
                "parent_branch": parent,
                "candidate": candidate,
                "n_clips": len(selected),
                "metrics": {
                    key: {
                        "mean": _mean(float(row[key]) for row in selected),
                        "median": float(
                            statistics.median(float(row[key]) for row in selected)
                        ),
                    }
                    for key in metric_keys
                },
            }
        )
    return output


def _fingerprints(
    source_root: Path,
    selected_paths: Sequence[Path],
    group_checkpoints: dict[str, Path],
    vqvae_root: Path,
    input_files: Sequence[str],
) -> dict[str, str]:
    paths = {
        source_root / "B0/results.json",
        source_root / "R1/results.json",
        *selected_paths,
        *group_checkpoints.values(),
    }
    for group in group_checkpoints:
        paths.add(vqvae_root / group / "diagnostics.json")
    paths.update(Path(path) for path in input_files)
    result: dict[str, str] = {}
    for path in sorted(paths, key=lambda item: str(item)):
        if not path.is_file():
            raise FileNotFoundError(f"直接消费文件不存在: {path}")
        result[str(path)] = file_sha256(path)
    return result


def _extract_transform_controls(
    samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """检查变换确实改变有效段，同时无效尾保持不变。"""
    rows = []
    for sample in samples:
        for parent in PARENT_BRANCHES:
            base = sample["logits"][parent]
            transformed = build_candidate_logits(base, int(sample["valid_codes"]))
            invalid_start = int(sample["valid_codes"])
            invalid_tail_equal = {
                candidate: torch.equal(
                    transformed[candidate][:, invalid_start:],
                    base[:, invalid_start:],
                )
                for candidate in CANDIDATE_NAMES
            }
            hashes = {
                candidate: tensor_sha256(value)
                for candidate, value in transformed.items()
            }
            rows.append(
                {
                    "group": sample["group"],
                    "clip_id": sample["row"]["val_clip_id"],
                    "parent_branch": parent,
                    "valid_codes": int(sample["valid_codes"]),
                    "candidate_logits_sha256": hashes,
                    "original_unique": len(set(hashes.values()))
                    == len(CANDIDATE_NAMES),
                    "invalid_tail_unchanged": invalid_tail_equal,
                    "mean_broadcast_valid_rows_identical": bool(
                        torch.allclose(
                            transformed["mean_broadcast"][
                                :, : int(sample["valid_codes"])
                            ],
                            transformed["mean_broadcast"][:, :1].expand(
                                -1,
                                int(sample["valid_codes"]),
                                -1,
                            ),
                        )
                    ),
                }
            )
    return {
        "n_branch_samples": len(rows),
        "all_candidate_hashes_unique": all(row["original_unique"] for row in rows),
        "all_invalid_tails_unchanged": all(
            all(row["invalid_tail_unchanged"].values()) for row in rows
        ),
        "all_mean_broadcast_rows_identical": all(
            row["mean_broadcast_valid_rows_identical"] for row in rows
        ),
        "rows": rows,
    }


def _transform_flow_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐父分支记录变换从 logits 到硬码、物理输出和损失的实际传播。"""
    original = {
        (
            str(row["group"]),
            str(row["parent_branch"]),
            str(row["clip_id"]),
        ): row
        for row in rows
        if row["candidate"] == "original"
    }
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["candidate"] == "original":
            continue
        key = (
            str(row["group"]),
            str(row["parent_branch"]),
            str(row["candidate"]),
        )
        grouped[key].append(row)

    output = []
    for key in sorted(grouped):
        selected = grouped[key]
        comparisons = []
        for row in selected:
            base = original[
                (
                    str(row["group"]),
                    str(row["parent_branch"]),
                    str(row["clip_id"]),
                )
            ]
            comparisons.append(
                {
                    "logits_changed": row["logits_sha256"] != base["logits_sha256"],
                    "hard_codes_changed": row["hard_codes_sha256"]
                    != base["hard_codes_sha256"],
                    "prediction_changed": row["prediction_sha256"]
                    != base["prediction_sha256"],
                    "ce_changed": not math.isclose(
                        float(row["ce"]),
                        float(base["ce"]),
                        rel_tol=0.0,
                        abs_tol=0.0,
                    ),
                    "velocity_changed": not math.isclose(
                        float(row["velocity"]),
                        float(base["velocity"]),
                        rel_tol=0.0,
                        abs_tol=0.0,
                    ),
                    "total_changed": not math.isclose(
                        float(row["total"]),
                        float(base["total"]),
                        rel_tol=0.0,
                        abs_tol=0.0,
                    ),
                    "mouth_centered_mse_changed": not math.isclose(
                        float(row["mouth_centered_mse_10hz"]),
                        float(base["mouth_centered_mse_10hz"]),
                        rel_tol=0.0,
                        abs_tol=0.0,
                    ),
                }
            )
        output.append(
            {
                "group": key[0],
                "parent_branch": key[1],
                "candidate": key[2],
                "n_clips": len(selected),
                **{
                    name: sum(bool(row[name]) for row in comparisons)
                    for name in (
                        "logits_changed",
                        "hard_codes_changed",
                        "prediction_changed",
                        "ce_changed",
                        "velocity_changed",
                        "total_changed",
                        "mouth_centered_mse_changed",
                    )
                },
            }
        )
    return output


def _original_parity_summary(
    rows: Sequence[dict[str, Any]],
    tolerance: float,
) -> dict[str, Any]:
    values = [
        float(row["original_prediction_max_abs_error"])
        for row in rows
        if row["candidate"] == "original"
        and row["original_prediction_max_abs_error"] is not None
    ]
    expected_original_rows = len(
        {
            (row["group"], row["clip_id"], row["parent_branch"])
            for row in rows
            if row["candidate"] == "original"
        }
    )
    if len(values) != expected_original_rows:
        raise ValueError("original argmax 解码对账记录不完整")
    maximum = max(values, default=0.0)
    if maximum > tolerance:
        raise ValueError(
            f"original argmax 解码与旧产物不一致: max={maximum} > {tolerance}"
        )
    return {
        "n_samples": len(values),
        "max_abs_error": maximum,
        "atol": tolerance,
        "passed": True,
    }


def _manual_error_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "manual_ce_abs_error",
        "manual_weighted_ce_abs_error",
        "manual_velocity_abs_error",
        "manual_weighted_velocity_abs_error",
        "manual_total_abs_error",
    )
    maximum = {key: max(float(row[key]) for row in rows) for key in keys}
    return {"n_candidates": len(rows), "max_abs_error": maximum}


def _velocity_physical_parity(
    rows: Sequence[dict[str, Any]],
    tolerance: float,
) -> dict[str, Any]:
    errors = [
        abs(float(row["velocity"]) - float(row["physical_velocity_mae_action"]))
        for row in rows
    ]
    maximum = max(errors, default=0.0)
    if maximum > tolerance:
        raise ValueError(
            f"训练 velocity 与独立物理 velocity_mae_action 不一致: "
            f"max={maximum} > {tolerance}"
        )
    return {
        "n_candidates": len(rows),
        "max_abs_error": maximum,
        "atol": tolerance,
        "passed": True,
    }


def _write_group_artifacts(
    mode_root: Path,
    group: str,
    candidate_rows: Sequence[dict[str, Any]],
    reference_rows: Sequence[dict[str, Any]],
    cfg: DictConfig,
) -> dict[str, Any]:
    group_dir = mode_root / group
    group_dir.mkdir(parents=True, exist_ok=True)
    by_cohort = []
    by_cohort.extend(_cohort_rows(candidate_rows, valid_codes=30))
    by_cohort.extend(_all_valid_rows(candidate_rows))
    if not any(row["cohort"] == "common_30" for row in by_cohort):
        raise ValueError(f"{group} 没有 common_30 行")
    comparisons, paired_rows, counterexamples = summarize_paired_deltas(
        by_cohort,
        bootstrap_replicates=int(cfg.training.loss_ranking.bootstrap_replicates),
        seed=int(cfg.training.loss_ranking.bootstrap_seed),
        confidence_level=float(cfg.training.loss_ranking.confidence_level),
    )
    ranking = compute_ranking_agreement(by_cohort)
    share = _loss_share_summary(by_cohort)
    aggregate = _branch_rank_rows(by_cohort)
    payload = {
        "group": group,
        "candidate_rows": list(candidate_rows),
        "candidate_count": len(candidate_rows),
        "cohort_counts": {
            "common_30": sum(row["valid_codes"] == 30 for row in candidate_rows)
            // (len(PARENT_BRANCHES) * len(CANDIDATE_NAMES)),
            "all_valid": len(candidate_rows)
            // (len(PARENT_BRANCHES) * len(CANDIDATE_NAMES)),
        },
        "aggregate": aggregate,
        "paired_comparisons": comparisons,
        "paired_clip_rows": paired_rows,
        "strict_weak_dynamics_counterexamples": counterexamples,
        "ranking_agreement": ranking,
        "loss_share": share,
        "truth_code_reference": list(reference_rows),
    }
    _write_json(group_dir / "results.json", payload)
    return payload


def _run_group(
    group: str,
    cfg: DictConfig,
    mode: str,
    mode_root: Path,
) -> dict[str, Any]:
    lr_cfg = cfg.training.loss_ranking
    source_root = Path(str(lr_cfg.source_root))
    vqvae_root = Path(str(lr_cfg.vqvae_root))
    checkpoint = Path(str(lr_cfg.weights_root)) / group / "vqvae_best.pt"
    source_record = _source_manifest_check(group, checkpoint, vqvae_root)
    rows = _admitted_rows(
        group,
        source_root,
        expected_admitted=int(lr_cfg.expected_admitted),
        expected_common_30=int(lr_cfg.expected_common_30),
        common_valid_codes=int(lr_cfg.common_valid_codes),
    )
    selected_rows = _selected_rows(
        rows,
        group,
        mode,
        dict(lr_cfg.smoke_sample_ids),
        int(lr_cfg.common_valid_codes),
    )
    samples = [
        _load_sample(
            source_root,
            group,
            row,
            window_codes=int(lr_cfg.window_codes),
        )
        for row in selected_rows
    ]
    vqvae = _load_vqvae(checkpoint, cfg)
    candidate_rows: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, start=1):
        print(
            f"[{group} {mode}] sample {index}/{len(samples)} "
            f"{sample['row']['val_clip_id']} valid={sample['valid_codes']}",
            flush=True,
        )
        for parent in PARENT_BRANCHES:
            candidates = build_candidate_logits(
                sample["logits"][parent],
                int(sample["valid_codes"]),
            )
            for candidate, logits in candidates.items():
                row, tensor_payload = _score_candidate(
                    sample,
                    parent,
                    candidate,
                    logits,
                    vqvae,
                    cfg,
                )
                candidate_rows.append(row)
                _save_candidate_tensor(
                    mode_root,
                    sample,
                    parent,
                    candidate,
                    tensor_payload,
                )

    references = [
        _score_truth_reference(sample, vqvae, cfg, mode_root) for sample in samples
    ]
    transform_controls = _extract_transform_controls(samples)
    transform_flow = _transform_flow_summary(candidate_rows)
    manual = _manual_error_summary(candidate_rows)
    parity = _original_parity_summary(
        candidate_rows,
        tolerance=float(lr_cfg.original_prediction_atol),
    )
    velocity_parity = _velocity_physical_parity(
        candidate_rows,
        tolerance=float(lr_cfg.velocity_physical_atol),
    )
    manual_atol = float(lr_cfg.loss_manual_atol)
    if any(value > manual_atol for value in manual["max_abs_error"].values()):
        raise ValueError(f"{group} 手算损失对账失败: {manual}")
    if not transform_controls["all_candidate_hashes_unique"]:
        raise ValueError(f"{group} 存在候选 logits 哈希重复")
    if not transform_controls["all_invalid_tails_unchanged"]:
        raise ValueError(f"{group} 存在无效尾被候选变换改动")
    if not transform_controls["all_mean_broadcast_rows_identical"]:
        raise ValueError(f"{group} 均值广播候选没有形成固定 logits")

    result = _write_group_artifacts(
        mode_root,
        group,
        candidate_rows,
        references,
        cfg,
    )
    result["checks"] = {
        "source_manifest": source_record,
        "manual_loss_recalculation": manual,
        "original_argmax_parity": parity,
        "velocity_physical_parity": velocity_parity,
        "transform_controls": transform_controls,
        "transform_flow": transform_flow,
    }
    _write_json(mode_root / group / "results.json", result)
    return result


@hydra.main(
    config_path="../configs",
    config_name="config",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """运行 smoke 或 full 离线 loss 排序审计。"""
    lr_cfg = cfg.training.loss_ranking
    mode = str(lr_cfg.mode)
    if mode not in {"smoke", "full"}:
        raise ValueError("training.loss_ranking.mode 必须是 smoke 或 full")
    if str(lr_cfg.device) != "cpu":
        raise ValueError("本轮只允许 CPU 离线诊断")
    ce_weight = float(cfg.training.transformer.loss_weights.ce)
    velocity_weight = float(cfg.training.transformer.loss_weights.velocity_consistency)
    temperature = float(lr_cfg.temperature)
    if (ce_weight, velocity_weight, temperature) != (1.0, 1.0, 1.0):
        raise ValueError("生产 CE/velocity 权重或 temperature 不是已确认的 1/1/1")

    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    torch.set_num_threads(int(lr_cfg.cpu_threads))
    torch.use_deterministic_algorithms(True)

    overall_root = Path(str(lr_cfg.root))
    overall_root.mkdir(parents=True, exist_ok=True)
    mode_root = overall_root / mode
    mode_root.mkdir(parents=False, exist_ok=False)

    source_root = Path(str(lr_cfg.source_root))
    vqvae_root = Path(str(lr_cfg.vqvae_root))
    checkpoints = {
        group: Path(str(lr_cfg.weights_root)) / group / "vqvae_best.pt"
        for group in lr_cfg.groups
    }
    selected_paths: list[Path] = []
    group_counts: dict[str, Any] = {}
    for group in lr_cfg.groups:
        rows = _admitted_rows(
            str(group),
            source_root,
            expected_admitted=int(lr_cfg.expected_admitted),
            expected_common_30=int(lr_cfg.expected_common_30),
            common_valid_codes=int(lr_cfg.common_valid_codes),
        )
        selected = _selected_rows(
            rows,
            str(group),
            mode,
            dict(lr_cfg.smoke_sample_ids),
            int(lr_cfg.common_valid_codes),
        )
        selected_paths.extend(
            _sample_path(source_root, str(group), row) for row in selected
        )
        group_counts[str(group)] = {
            "n_clips": len(selected),
            "n_parent_branches": len(PARENT_BRANCHES),
            "n_candidates": len(CANDIDATE_NAMES),
            "n_candidate_trajectories": len(selected)
            * len(PARENT_BRANCHES)
            * len(CANDIDATE_NAMES),
            "n_truth_reference": len(selected),
        }

    fingerprints_before = _fingerprints(
        source_root,
        selected_paths,
        checkpoints,
        vqvae_root,
        [str(path) for path in lr_cfg.input_files],
    )
    protocol = {
        "mode": mode,
        "groups": list(lr_cfg.groups),
        "group_counts": group_counts,
        "candidate_names": list(CANDIDATE_NAMES),
        "cohorts": {
            "common_30": ("only valid_codes == 30; score first 90 decoded frames"),
            "all_valid": (
                "all 41 admitted validation clips; score first 3*valid_codes frames"
            ),
        },
        "cyclic_shift_definition": (
            "torch.roll on the valid logits segment; it combines temporal "
            "misalignment with a wrap-around seam and is not a pure phase intervention"
        ),
        "mean_broadcast_definition": (
            "broadcast the mean valid logits to every valid position; hard code "
            "selection is fixed, while convolutional decoder boundaries may remain non-static"
        ),
        "loss_contract": {
            "functions": [
                "src.training.losses.cross_entropy_loss",
                "src.training.losses.velocity_consistency_loss",
            ],
            "ce_weight": ce_weight,
            "velocity_weight": velocity_weight,
            "temperature": temperature,
            "velocity_channels": len(ACTION_CHANNEL_INDICES),
            "velocity_rate": "30 FPS adjacent-frame difference",
            "ce_masked_by": "valid_codes",
            "velocity_masked_by": "valid_frames",
        },
        "physical_contract": {
            "decode_full_codes": int(lr_cfg.window_codes),
            "score_prefix_frames": "3*valid_codes",
            "mouth_channels": list(MOUTH_CHANNELS),
            "mouth_centered_mse_primary": "10 Hz",
            "full_52_metrics_retained": True,
            "pearson": "per-channel with std floor, equally averaged over valid channels",
        },
        "statistics": {
            "pairing_unit": "clip within group x cohort x parent_branch",
            "bootstrap": "clip resampling of paired mean deltas",
            "bootstrap_replicates": int(lr_cfg.bootstrap_replicates),
            "bootstrap_seed": int(lr_cfg.bootstrap_seed),
            "independence_warning": (
                "TF/free, candidate comparisons, and B0/R1 are separate correlated "
                "families and are not pooled as independent observations"
            ),
        },
        "counterexample_definition": (
            "candidate has lower production velocity; mouth amplitude is not higher; "
            "mouth centered MSE is worse; mouth Pearson is lower"
        ),
        "truth_code_reference": (
            "same-window truth-code reconstruction only; not an oracle upper bound"
        ),
        "forbidden_components_not_loaded_or_run": [
            "BERT",
            "Fusion Transformer",
            "TF/free logits regeneration",
        ],
        "training_performed": False,
        "fingerprints": fingerprints_before,
    }
    _write_json(mode_root / "protocol.json", protocol)
    OmegaConf.save(cfg, mode_root / "resolved_config.yaml", resolve=True)

    group_results = {}
    for group in lr_cfg.groups:
        group_results[str(group)] = _run_group(
            str(group),
            cfg,
            mode,
            mode_root,
        )

    fingerprints_after = _fingerprints(
        source_root,
        selected_paths,
        checkpoints,
        vqvae_root,
        [str(path) for path in lr_cfg.input_files],
    )
    if fingerprints_before != fingerprints_after:
        changed = sorted(
            path
            for path in set(fingerprints_before) | set(fingerprints_after)
            if fingerprints_before.get(path) != fingerprints_after.get(path)
        )
        raise ValueError(f"直接消费输入在运行中发生变化: {changed}")

    manifest = {
        "complete": True,
        "mode": mode,
        "ack_id": "ACK-LOSS-402",
        "review_id": "01a15e7e-d40b-7ae2-88ad-574da1ba7f4f",
        "git_branch": _git_output("git", "branch", "--show-current"),
        "git_commit": _git_output("git", "rev-parse", "HEAD"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cpu_threads": int(lr_cfg.cpu_threads),
        "groups": group_counts,
        "input_fingerprints_before": fingerprints_before,
        "input_fingerprints_after": fingerprints_after,
        "input_fingerprints_unchanged": True,
        "outputs": {
            "protocol": str(mode_root / "protocol.json"),
            "resolved_config": str(mode_root / "resolved_config.yaml"),
            "candidate_tensors": str(mode_root / "tensors"),
            "truth_references": str(mode_root / "references"),
            "group_results": {
                group: str(mode_root / group / "results.json")
                for group in lr_cfg.groups
            },
        },
    }
    _write_json(mode_root / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "complete": True,
                "mode": mode,
                "root": str(mode_root),
                "groups": group_counts,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def _git_output(*command: str) -> str | None:
    """读取只读 Git 元数据，失败时返回 None。"""
    try:
        return subprocess.check_output(
            command,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


if __name__ == "__main__":
    main()
