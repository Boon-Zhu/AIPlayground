"""A/B 审计：冻结 float64 CE 预测器的解码分支与分类错误的物理代价。

只读复用已有产物，不重新训练、不读取测试划分、不修改生产实现、权重或缓存：
  - `outputs/vqvae_code_regularization_ce_float64/`：收敛复核后的交叉熵权重
    （float64，梯度阈值 1e-6）与逐组合的验证/优化记录。
  - `outputs/vqvae_audio_context_round1/`：900/45 配对特征缓存与仅训练集
    拟合的输入 PCA。
  - `outputs/vqvae_code_regularization_round1/`：训练类别先验与目标基、
    汇总表（用于训练准确率核对）。
  - `outputs/vqvae_latent_prediction_round1/`：码本向量回归预测与最近码结果。
  - `checkpoints/vqvae_round1/`：冻结 VQ-VAE（码本 + Decoder）。

A 部分：同一批 logits 下比较 argmax 查表、软向量直接解码、软向量最近码，
附训练类别先验分支与同来源音频错配对照，固定温度 1。
B 部分：误分类的码本欧氏距离、真值类别概率/排名、类别使用频次分层，以及
保留真值码序列、单点替换后的上下文解码物理代价（含诊断 oracle、向量回归
最近码对照与单码孤立解码补充）。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_vqvae_predictability import decode_blocks
from scripts.investigate_vqvae import save
from scripts.summarize_vqvae_predictability import paired_interval
from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE
from src.training.vqvae_diagnostics import source_of
from src.training.vqvae_experiment import MOUTH_CHANNELS
from src.training.vqvae_predictability import (
    mismatched_rows,
    nearest_codes,
    physical_metrics,
    temporal_context,
    training_normalization,
)

SLIM_KEYS = (
    "clip_id",
    "source",
    "mouth_mae",
    "mouth_centered_mse_10hz",
    "mouth_velocity_mae",
    "mouth_amplitude",
    "truth_mouth_amplitude",
)


def build_frozen_generator(
    cfg: DictConfig, checkpoint: Path, device: torch.device
) -> BlendshapeGenerator:
    """构造主模型骨架并只加载冻结 VQ-VAE；CUDA 权重显式映射到 CPU 再迁移。"""
    generator = BlendshapeGenerator(cfg.model, VQVAE(cfg.model))
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    generator.vqvae.load_state_dict(state)
    generator.eval()
    for parameter in generator.vqvae.parameters():
        parameter.requires_grad_(False)
    generator.vqvae.eval()
    return generator.to(device)


def decode_vectors(
    model: BlendshapeGenerator, vectors: torch.Tensor, lengths: list[int]
) -> torch.Tensor:
    """与 decode_blocks 相同的分组契约，但把软向量直接输入冻结 Decoder。"""
    offsets = np.cumsum([0, *lengths]).tolist()
    output = torch.empty(len(vectors), 3 * 52, device=vectors.device)
    for n in sorted(set(lengths)):
        indices = [i for i, length in enumerate(lengths) if length == n]
        batch = torch.stack([vectors[offsets[i] : offsets[i + 1]] for i in indices])
        decoded = model.vqvae.decoder(batch).reshape(len(indices), n, -1)
        for j, i in enumerate(indices):
            output[offsets[i] : offsets[i + 1]] = decoded[j]
    return output


def context_values(
    split: dict[str, Any],
    feature: str,
    radius: int,
    pca: dict[str, torch.Tensor],
) -> torch.Tensor:
    """复用前轮仅训练集拟合的 PCA 与上下文拼接，不重新拟合统计量。"""
    values = ((split[feature] - pca["mean"]) / pca["std"]) @ pca["basis"]
    return temporal_context(values, split["lengths"], radius)


def slim_clips(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """保留配对区间与来源分层所需字段。"""
    return [{key: row[key] for key in SLIM_KEYS} for row in metrics["clips"]]


def softmax_summary(logits: torch.Tensor) -> dict[str, float]:
    """概率分支的静态统计：熵、最大概率、软向量幅度与最近码向量关系。"""
    probabilities = F.softmax(logits, dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1)
    return {
        "mean_entropy": float(entropy.mean()),
        "mean_max_probability": float(probabilities.max(dim=-1).values.mean()),
    }


def classification_summary(
    selected: torch.Tensor, data: dict[str, Any], prior: torch.Tensor
) -> dict[str, Any]:
    """离散码分支的准确率、唯一码数、切换率与训练先验查表准确率。"""
    offsets = np.cumsum([0, *data["lengths"]]).tolist()
    switches = [
        float((selected[a + 1 : b] != selected[a : b - 1]).float().mean())
        if b - a > 1
        else 0.0
        for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    return {
        "accuracy": float((selected == data["codes"]).float().mean()),
        "unique_codes": int(selected.unique().numel()),
        "switch_rate": float(np.mean(switches)),
        "prior_accuracy": float((data["codes"] == int(prior.argmax())).float().mean()),
    }


def shape_diagnostics(prediction: torch.Tensor, data: dict[str, Any]) -> dict[str, Any]:
    """中心化 10 Hz 口部信号的形状指标：幅度比、最优缩放残差与相关。

    最优缩放残差对整体幅度收缩不敏感，用于区分“条件形状改善”与“只缩小幅度”。
    """
    offsets = np.cumsum([0, *data["lengths"]]).tolist()
    rows = []
    for index, n in enumerate(data["lengths"]):
        start, end = offsets[index], offsets[index + 1]
        p = prediction[start:end].double().reshape(n, 3, 52).mean(1)[:, MOUTH_CHANNELS]
        y = (
            data["blendshape"][start:end]
            .double()
            .reshape(n, 3, 52)
            .mean(1)[:, MOUTH_CHANNELS]
        )
        pc = p - p.mean(0)
        yc = y - y.mean(0)
        scale = float((pc * yc).sum() / (pc * pc).sum().clamp_min(1e-12))
        residual = float(((scale * pc - yc) ** 2).mean())
        y_std = yc.std(0)
        p_std = pc.std(0)
        valid = y_std > 1e-8
        correlation = float(
            (
                (pc[:, valid] * yc[:, valid]).mean(0)
                / (p_std[valid] * y_std[valid]).clamp_min(1e-12)
            ).mean()
        )
        rows.append(
            {
                "clip_id": data["clip_ids"][index],
                "source": source_of(data["clip_ids"][index]),
                "amplitude_ratio": float(p_std.mean() / y_std.mean().clamp_min(1e-12)),
                "optimal_scale": scale,
                "residual_scaled": residual,
                "correlation": correlation,
            }
        )
    keys = ("amplitude_ratio", "optimal_scale", "residual_scaled", "correlation")
    return {
        "aggregate": {key: float(np.mean([row[key] for row in rows])) for key in keys},
        "clips": rows,
    }


def paired(
    cfg: DictConfig,
    differences: np.ndarray,
    clips: list[dict[str, Any]],
) -> dict[str, Any]:
    """沿用前轮按来源分层 bootstrap 的片段级配对区间。"""
    exp = cfg.training.vqvae_predictability
    return paired_interval(
        differences,
        clips,
        int(exp.bootstrap_repetitions),
        float(exp.bootstrap_confidence),
        int(cfg.seed),
    )


def decode_branches(
    model: BlendshapeGenerator,
    logits: torch.Tensor,
    data: dict[str, Any],
    prior: torch.Tensor,
    temperature: float,
) -> dict[str, dict[str, Any]]:
    """固定温度展开三分支；软向量保持 float64 选码、float32 解码。"""
    codebook = model.vqvae.quantizer.codebook
    probabilities = F.softmax(logits / temperature, dim=-1)
    argmax_codes = logits.argmax(dim=-1)
    soft_vectors = probabilities @ codebook.double()
    nearest = nearest_codes(soft_vectors, codebook.double())
    with torch.no_grad():
        predictions = {
            "argmax": decode_blocks(model, argmax_codes, data["lengths"]).cpu(),
            "soft_direct": decode_vectors(
                model, soft_vectors.float(), data["lengths"]
            ).cpu(),
            "soft_nearest": decode_blocks(model, nearest, data["lengths"]).cpu(),
        }
    branches: dict[str, dict[str, Any]] = {}
    for name, prediction in predictions.items():
        metrics = physical_metrics(
            prediction, data["blendshape"], data["clip_ids"], data["lengths"]
        )
        branches[name] = {
            "aggregate": metrics["aggregate"],
            "by_source": metrics["by_source"],
            "clips": slim_clips(metrics),
            "shape": shape_diagnostics(prediction, data),
        }
        if name == "argmax":
            branches[name]["classification"] = classification_summary(
                argmax_codes, data, prior
            )
        if name == "soft_nearest":
            nearest_vectors = codebook.double()[nearest]
            cosine = (soft_vectors * nearest_vectors).sum(-1) / (
                soft_vectors.norm(dim=-1).clamp_min(1e-12)
                * nearest_vectors.norm(dim=-1).clamp_min(1e-12)
            )
            branches[name]["classification"] = classification_summary(
                nearest, data, prior
            )
            branches[name]["soft_vector_norm_mean"] = float(
                soft_vectors.norm(dim=-1).mean()
            )
            branches[name]["nearest_codebook_norm_mean"] = float(
                nearest_vectors.norm(dim=-1).mean()
            )
            branches[name]["cosine_to_nearest_codebook_mean"] = float(cosine.mean())
            branches[name]["nearest_matches_argmax_fraction"] = float(
                (nearest == argmax_codes).float().mean()
            )
    return branches


def load_ce_saved(
    cfg: DictConfig, group: str, input_name: str, strength: float
) -> dict[str, Any]:
    """加载正式（float64 收敛复核）交叉熵权重，拒绝其他精度。"""
    control = cfg.training.vqvae_predictability.ce_audit
    path = Path(str(control.ce_root)) / group / f"{input_name}_{strength}_codes_ce.pt"
    saved = torch.load(path, weights_only=True)
    if saved["weights"].dtype != torch.float64:
        raise ValueError(f"正式 CE 权重应为 float64: {path}")
    return {**saved, "path": str(path)}


def reconstruct_logits(
    values: torch.Tensor,
    saved: dict[str, Any],
    prior: torch.Tensor,
    prior_floor: float,
    device: torch.device,
) -> torch.Tensor:
    """正式路径：训练统计归一化 → W x + log 截断训练先验。

    先验的 clamp/log 保持 float32 再升精度，与正式评分路径逐位一致。
    """
    dtype = saved["weights"].dtype
    normalized = (
        (values.to(device) - saved["input_mean"].to(device))
        / saved["input_std"].to(device)
    ).to(dtype)
    bias = prior.to(device).clamp_min(prior_floor).log().to(dtype)
    return normalized @ saved["weights"].to(device) + bias


def run_decoding(cfg: DictConfig, group: str, device: torch.device) -> dict[str, Any]:
    """A：同一批 logits 的三分支解码 + 先验分支 + 同来源错配对照。"""
    exp = cfg.training.vqvae_predictability
    control = exp.ce_audit
    reference = Path(str(control.feature_root))
    basis_root = Path(str(control.basis_root))
    cache = torch.load(reference / group / "features.pt", weights_only=True)
    train, val = cache["train"], cache["val"]
    target_basis = torch.load(
        basis_root / group / "code_target_basis.pt", weights_only=True
    )
    prior = target_basis["prior"]
    if target_basis["fingerprint"] != cache["fingerprint"]:
        raise ValueError("目标基线与特征缓存指纹不一致")
    model = build_frozen_generator(
        cfg,
        Path(str(control.weights_root)) / group / "vqvae_best.pt",
        device,
    )
    baseline_mean = train["blendshape"].mean(0)
    baseline_mean_prediction = baseline_mean.expand_as(val["blendshape"])
    with torch.no_grad():
        prior_code = int(prior.argmax())
        prior_argmax = decode_blocks(
            model, torch.full_like(val["codes"], prior_code), val["lengths"]
        ).cpu()
        prior_vector = prior.double() @ model.vqvae.quantizer.codebook.double()
        prior_soft = decode_vectors(
            model,
            prior_vector.float()[None].expand(len(val["codes"]), -1),
            val["lengths"],
        ).cpu()

    def metrics(prediction: torch.Tensor) -> dict[str, Any]:
        return physical_metrics(
            prediction, val["blendshape"], val["clip_ids"], val["lengths"]
        )

    baselines = {
        "training_mean": metrics(baseline_mean_prediction),
        "prior_argmax": metrics(prior_argmax),
        "prior_soft": metrics(prior_soft),
        "oracle_codes": physical_metrics(
            val["reconstructed"], val["blendshape"], val["clip_ids"], val["lengths"]
        ),
        "prior_accuracy": float((val["codes"] == prior_code).float().mean()),
        "fingerprint": cache["fingerprint"],
        "group": group,
    }
    wrong = mismatched_rows(val["clip_ids"], val["lengths"])
    stored = json.loads((Path(str(control.ce_root)) / "results.json").read_text())[
        "runs"
    ]
    summary_path = Path(str(control.summary_root)) / "code_regularization_summary.json"
    summary_rows = json.loads(summary_path.read_text())["rows"]
    records: list[dict[str, Any]] = []
    for input_name in map(str, control.inputs):
        spec = exp.input_specs[input_name]
        pca = torch.load(
            reference / group / f"ridge_pca_{spec.feature}.pt", weights_only=True
        )
        train_values = context_values(train, str(spec.feature), int(spec.radius), pca)
        val_values = context_values(val, str(spec.feature), int(spec.radius), pca)
        for strength_value in control.strengths:
            strength = float(strength_value)
            saved = load_ce_saved(cfg, group, input_name, strength)
            if saved["fingerprint"] != cache["fingerprint"]:
                raise ValueError("CE 权重指纹与特征缓存不一致")
            mean, std = training_normalization(train_values, float(exp.epsilon))
            if not torch.allclose(
                mean, saved["input_mean"], atol=1e-5, rtol=1e-5
            ) or not torch.allclose(std, saved["input_std"], atol=1e-5, rtol=1e-5):
                raise ValueError("保存的输入统计与训练输入不一致")
            floor = float(exp.code_control.prior_floor)
            logits = reconstruct_logits(val_values, saved, prior, floor, device)
            train_logits = reconstruct_logits(train_values, saved, prior, floor, device)
            mismatch_logits = reconstruct_logits(
                val_values[wrong], saved, prior, floor, device
            )
            stored_run = next(
                r
                for r in stored
                if r["group"] == group
                and r["input"] == input_name
                and abs(r["strength"] - strength) < 1e-12
            )
            summary_run = next(
                r
                for r in summary_rows
                if r["group"] == group
                and r["input"] == input_name
                and r["target"] == "codes_ce"
                and abs(r["strength"] - strength) < 1e-12
            )
            accuracy = float((logits.argmax(-1).cpu() == val["codes"]).float().mean())
            ce = float(F.cross_entropy(logits, val["codes"].to(device)))
            train_accuracy = float(
                (train_logits.argmax(-1).cpu() == train["codes"]).float().mean()
            )
            verification = {
                "val_accuracy_delta": abs(
                    accuracy - float(stored_run["val"]["classification"]["accuracy"])
                ),
                "val_ce_delta": abs(
                    ce - float(stored_run["val"]["classification"]["ce"])
                ),
                "train_accuracy_delta": abs(
                    train_accuracy - float(summary_run["train_accuracy"])
                ),
                "gradient_converged": bool(
                    stored_run["optimization"]["gradient_converged"]
                ),
                "gradient_max": float(stored_run["optimization"]["gradient_max"]),
                "iterations": int(stored_run["optimization"]["iterations"]),
            }
            if (
                max(
                    verification[key]
                    for key in (
                        "val_accuracy_delta",
                        "val_ce_delta",
                        "train_accuracy_delta",
                    )
                )
                > 1e-6
            ):
                raise ValueError(f"logits 重建未复现正式记录: {verification}")
            soft = softmax_summary(logits)
            branches = decode_branches(
                model, logits, val, prior, float(control.temperature)
            )
            mismatched_branches = decode_branches(
                model, mismatch_logits, val, prior, float(control.temperature)
            )
            baseline_clips = baselines["training_mean"]["clips"]
            for name, branch in branches.items():
                versus_mean = np.asarray(
                    [
                        a["mouth_centered_mse_10hz"] - b["mouth_centered_mse_10hz"]
                        for a, b in zip(branch["clips"], baseline_clips, strict=True)
                    ]
                )
                branch["paired_training_mean"] = paired(
                    cfg, versus_mean, branch["clips"]
                )
                versus_mean_shape = np.asarray(
                    [
                        a["residual_scaled"] - b["mouth_centered_mse_10hz"]
                        for a, b in zip(
                            branch["shape"]["clips"], baseline_clips, strict=True
                        )
                    ]
                )
                branch["shape"]["paired_training_mean"] = paired(
                    cfg, versus_mean_shape, branch["shape"]["clips"]
                )
                if name != "argmax":
                    argmax_clips = branches["argmax"]["clips"]
                    versus_argmax = np.asarray(
                        [
                            a["mouth_centered_mse_10hz"] - b["mouth_centered_mse_10hz"]
                            for a, b in zip(branch["clips"], argmax_clips, strict=True)
                        ]
                    )
                    branch["paired_argmax"] = paired(
                        cfg, versus_argmax, branch["clips"]
                    )
                    versus_argmax_shape = np.asarray(
                        [
                            a["residual_scaled"] - b["residual_scaled"]
                            for a, b in zip(
                                branch["shape"]["clips"],
                                branches["argmax"]["shape"]["clips"],
                                strict=True,
                            )
                        ]
                    )
                    branch["shape"]["paired_argmax"] = paired(
                        cfg, versus_argmax_shape, branch["shape"]["clips"]
                    )
            mismatch_delta = {
                name: {
                    "mouth_centered_mse_10hz": float(
                        mismatched_branches[name]["aggregate"][
                            "mouth_centered_mse_10hz"
                        ]
                        - branches[name]["aggregate"]["mouth_centered_mse_10hz"]
                    ),
                    "mouth_mae": float(
                        mismatched_branches[name]["aggregate"]["mouth_mae"]
                        - branches[name]["aggregate"]["mouth_mae"]
                    ),
                }
                for name in branches
            }
            records.append(
                {
                    "group": group,
                    "input": input_name,
                    "strength": strength,
                    "temperature": float(control.temperature),
                    "input_dim": int(val_values.shape[1]),
                    "coefficients": int(saved["weights"].numel()),
                    "softmax": soft,
                    "branches": branches,
                    "mismatched": {
                        "branches": {
                            name: {
                                "aggregate": mismatched_branches[name]["aggregate"],
                                "by_source": mismatched_branches[name]["by_source"],
                            }
                            for name in branches
                        },
                        "delta": mismatch_delta,
                    },
                    "verification": verification,
                    "train_accuracy": train_accuracy,
                }
            )
            del logits, train_logits, mismatch_logits
    del model
    return {"baselines": baselines, "runs": records}


def quantiles(values: list[float]) -> list[float]:
    """固定分位点，便于从结果表复算。"""
    array = np.asarray(values, dtype=np.float64)
    return [float(x) for x in np.quantile(array, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])]


def physical_cost(
    model: BlendshapeGenerator,
    group: str,
    path: str,
    strength: float,
    top1: torch.Tensor,
    candidates: torch.Tensor,
    data: dict[str, Any],
    prior_frequency: torch.Tensor,
    tolerance: float,
) -> dict[str, Any]:
    """保留真值码序列，只替换一个有效位置的码；按片段独立解码并记录影响范围。"""
    codebook = model.vqvae.quantizer.codebook
    true_codes = data["codes"]
    distances = (codebook.double()[top1] - codebook.double()[true_codes]).norm(dim=-1)
    offsets = np.cumsum([0, *data["lengths"]]).tolist()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for index, clip_id in enumerate(data["clip_ids"]):
            start, end = offsets[index], offsets[index + 1]
            code_sequence = true_codes[start:end]
            predicted = top1[start:end]
            positions = (predicted != code_sequence).nonzero().flatten().tolist()
            if not positions:
                continue
            original = model.decode_codes(code_sequence[None])[0]
            for position in positions:
                candidate_codes = candidates[start + position]
                batch = code_sequence[None].repeat(len(candidate_codes), 1).clone()
                batch[torch.arange(len(candidate_codes)), position] = candidate_codes
                decoded = model.decode_codes(batch)
                difference = (decoded - original).abs()[:, :, MOUTH_CHANNELS]
                own = difference[:, 3 * position : 3 * position + 3, :].mean(dim=(1, 2))
                frame_max = difference.max(dim=2).values
                affected = (frame_max[0] > tolerance).nonzero().flatten()
                rows.append(
                    {
                        "group": group,
                        "path": path,
                        "strength": strength,
                        "clip_id": clip_id,
                        "source": source_of(clip_id),
                        "position": position,
                        "distance": float(distances[start + position]),
                        "top1_delta": float(own[0]),
                        "oracle_delta": float(own.min()),
                        "oracle_is_top1": bool(int(own.argmin()) == 0),
                        "affected_frames": int(affected.numel()),
                        "first_offset": int(affected.min()) - 3 * position
                        if affected.numel()
                        else 0,
                        "last_offset": int(affected.max()) - 3 * position
                        if affected.numel()
                        else 0,
                        "max_abs_delta": float(frame_max[0].max()),
                        "top1_train_frequency": float(
                            prior_frequency[int(predicted[position])]
                        ),
                    }
                )
    distances_all = [r["distance"] for r in rows]
    top1_deltas = [r["top1_delta"] for r in rows]
    oracle_deltas = [r["oracle_delta"] for r in rows]
    correlation = (
        float(np.corrcoef(distances_all, top1_deltas)[0, 1])
        if len(rows) > 2 and np.std(distances_all) > 0 and np.std(top1_deltas) > 0
        else None
    )
    return {
        "path": path,
        "strength": strength,
        "positions": len(rows),
        "distance_quantiles": quantiles(distances_all),
        "top1_delta_quantiles": quantiles(top1_deltas),
        "oracle_delta_quantiles": quantiles(oracle_deltas),
        "distance_delta_correlation": correlation,
        "affected_frames_mean": float(np.mean([r["affected_frames"] for r in rows])),
        "first_offset_quantiles": quantiles([r["first_offset"] for r in rows]),
        "last_offset_quantiles": quantiles([r["last_offset"] for r in rows]),
        "beyond_group_fraction": float(
            np.mean([r["first_offset"] < 0 or r["last_offset"] > 2 for r in rows])
        ),
        "oracle_improves_fraction": float(
            np.mean([not r["oracle_is_top1"] for r in rows])
        ),
        "max_abs_delta_quantiles": quantiles([r["max_abs_delta"] for r in rows]),
        "by_source": {
            source: {
                "positions": len(selected),
                "top1_delta_mean": float(np.mean([r["top1_delta"] for r in selected])),
                "distance_mean": float(np.mean([r["distance"] for r in selected])),
                "affected_frames_mean": float(
                    np.mean([r["affected_frames"] for r in selected])
                ),
            }
            for source in dict.fromkeys(r["source"] for r in rows)
            if (selected := [r for r in rows if r["source"] == source])
        },
        "rows": rows,
    }


def stratified_by_distance(
    rows: list[dict[str, Any]], codebook: torch.Tensor
) -> dict[str, Any]:
    """按码本两两距离的几何分位阈值分层，避免用结果挑阈值。"""
    pairwise = torch.cdist(codebook.double(), codebook.double())
    offdiag = pairwise[~torch.eye(len(codebook), dtype=torch.bool)]
    thresholds = torch.quantile(
        offdiag, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
    )
    edges = [0.0, *[float(t) for t in thresholds], float("inf")]
    result: dict[str, Any] = {"geometric_thresholds": [float(t) for t in thresholds]}
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        selected = [r for r in rows if lower <= r["distance"] < upper]
        result[f"[{lower:.3f},{upper:.3f})"] = {
            "positions": len(selected),
            "top1_delta_mean": float(np.mean([r["top1_delta"] for r in selected]))
            if selected
            else None,
            "oracle_delta_mean": float(np.mean([r["oracle_delta"] for r in selected]))
            if selected
            else None,
            "affected_frames_mean": float(
                np.mean([r["affected_frames"] for r in selected])
            )
            if selected
            else None,
        }
    return result


def stratified_by_frequency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """按预测码的训练使用频次分层：未使用 / 稀有 / 中等 / 常见。"""
    bins = [
        ("unused", 0.0, 0.0),
        ("rare", 0.0, 1e-3),
        ("medium", 1e-3, 1e-2),
        ("common", 1e-2, 1.0),
    ]
    result: dict[str, Any] = {}
    for name, lower, upper in bins:
        if name == "unused":
            selected = [r for r in rows if r["top1_train_frequency"] == 0.0]
        else:
            selected = [r for r in rows if lower < r["top1_train_frequency"] <= upper]
        result[name] = {
            "positions": len(selected),
            "top1_delta_mean": float(np.mean([r["top1_delta"] for r in selected]))
            if selected
            else None,
            "distance_mean": float(np.mean([r["distance"] for r in selected]))
            if selected
            else None,
        }
    return result


def accuracy_by_source(selected: torch.Tensor, data: dict[str, Any]) -> dict[str, Any]:
    """按来源统计离散码准确率，用于和物理代价的来源分层对照。"""
    totals: dict[str, list[int]] = {}
    offset = 0
    for clip_id, n in zip(data["clip_ids"], data["lengths"], strict=True):
        source = source_of(clip_id)
        correct = int(
            (selected[offset : offset + n].cpu() == data["codes"][offset : offset + n])
            .float()
            .sum()
        )
        aggregate = totals.setdefault(source, [0, 0])
        aggregate[0] += correct
        aggregate[1] += n
        offset += n
    return {
        source: {"accuracy": correct / total, "positions": total}
        for source, (correct, total) in totals.items()
    }


def run_physical(cfg: DictConfig, group: str, device: torch.device) -> dict[str, Any]:
    """B：CE 与码本向量回归两条预测路径的分类错误物理代价。"""
    exp = cfg.training.vqvae_predictability
    control = exp.ce_audit
    reference = Path(str(control.feature_root))
    cache = torch.load(reference / group / "features.pt", weights_only=True)
    val = cache["val"]
    target_basis = torch.load(
        Path(str(control.basis_root)) / group / "code_target_basis.pt",
        weights_only=True,
    )
    prior = target_basis["prior"]
    model = build_frozen_generator(
        cfg,
        Path(str(control.weights_root)) / group / "vqvae_best.pt",
        device,
    )
    codebook = model.vqvae.quantizer.codebook
    input_name = str(control.physical_input)
    spec = exp.input_specs[input_name]
    pca = torch.load(
        reference / group / f"ridge_pca_{spec.feature}.pt", weights_only=True
    )
    val_values = context_values(val, str(spec.feature), int(spec.radius), pca)
    latent_root = Path(str(control.latent_root))
    latent_summary = json.loads((latent_root / "summary.json").read_text())["rows"]
    paths: list[dict[str, Any]] = []
    for strength_value in control.strengths:
        strength = float(strength_value)
        saved = load_ce_saved(cfg, group, input_name, strength)
        logits = reconstruct_logits(
            val_values, saved, prior, float(exp.code_control.prior_floor), device
        )
        probabilities = F.softmax(logits, dim=-1)
        top1 = logits.argmax(dim=-1)
        rank = (logits >= logits.gather(1, val["codes"].to(device)[:, None])).sum(-1)
        candidate_codes = torch.topk(
            logits, int(control.oracle_candidates), dim=-1
        ).indices
        ce_cost = physical_cost(
            model,
            group,
            "codes_ce",
            strength,
            top1,
            candidate_codes,
            val,
            prior,
            float(control.boundary_tolerance),
        )
        ce_cost["accuracy"] = float((top1.cpu() == val["codes"]).float().mean())
        ce_cost["true_probability_mean"] = float(
            probabilities.gather(1, val["codes"].to(device)[:, None]).mean()
        )
        ce_cost["true_rank_quantiles"] = quantiles(rank.float().cpu().tolist())
        ce_cost["true_in_candidates_fraction"] = float(
            (candidate_codes.cpu() == val["codes"][:, None]).any(dim=-1).float().mean()
        )
        ce_cost["distance_stratified"] = stratified_by_distance(
            ce_cost["rows"], codebook
        )
        ce_cost["frequency_stratified"] = stratified_by_frequency(ce_cost["rows"])
        ce_cost["accuracy_by_source"] = accuracy_by_source(top1, val)
        paths.append(ce_cost)
        latent_path = (
            latent_root
            / group
            / f"{input_name}_{control.physical_target}_{control.physical_rank}_{strength}.pt"
        )
        latent_saved = torch.load(latent_path, weights_only=True)
        vectors = latent_saved["predicted_vectors"].to(device)
        nearest = nearest_codes(vectors, codebook.float())
        stored_nearest = next(
            r
            for r in latent_summary
            if r["group"] == group
            and r["input"] == input_name
            and r["target"] == str(control.physical_target)
            and r["rank"] == int(control.physical_rank)
            and abs(r["strength"] - strength) < 1e-12
            and r["branch"] == "nearest"
        )
        nearest_accuracy = float((nearest.cpu() == val["codes"]).float().mean())
        if abs(nearest_accuracy - float(stored_nearest["code_accuracy"])) > 1e-9:
            raise ValueError("向量回归最近码未复现前轮记录")
        distances = torch.cdist(vectors, codebook.float())
        candidates = distances.argsort(dim=-1)[:, : int(control.oracle_candidates)]
        vector_cost = physical_cost(
            model,
            group,
            str(control.physical_target),
            strength,
            nearest,
            candidates,
            val,
            prior,
            float(control.boundary_tolerance),
        )
        vector_cost["accuracy"] = nearest_accuracy
        vector_cost["true_probability_mean"] = None
        vector_cost["true_rank_quantiles"] = None
        vector_cost["true_in_candidates_fraction"] = None
        vector_cost["distance_stratified"] = stratified_by_distance(
            vector_cost["rows"], codebook
        )
        vector_cost["frequency_stratified"] = stratified_by_frequency(
            vector_cost["rows"]
        )
        vector_cost["accuracy_by_source"] = accuracy_by_source(nearest, val)
        paths.append(vector_cost)
    isolated = isolated_decode(model, val, input_name, cfg, group, device)
    del model
    return {
        "group": group,
        "input": input_name,
        "paths": paths,
        "isolated_decode": isolated,
    }


def isolated_decode(
    model: BlendshapeGenerator,
    val: dict[str, Any],
    input_name: str,
    cfg: DictConfig,
    group: str,
    device: torch.device,
) -> dict[str, Any]:
    """补充：单码孤立解码（无上下文），不能代表完整序列中的代价。"""
    control = cfg.training.vqvae_predictability.ce_audit
    saved = load_ce_saved(cfg, group, input_name, float(control.strengths[-1]))
    pca = torch.load(
        Path(str(control.feature_root))
        / group
        / f"ridge_pca_{cfg.training.vqvae_predictability.input_specs[input_name].feature}.pt",
        weights_only=True,
    )
    spec = cfg.training.vqvae_predictability.input_specs[input_name]
    values = context_values(val, str(spec.feature), int(spec.radius), pca)
    logits = reconstruct_logits(
        values,
        saved,
        torch.load(
            Path(str(control.basis_root)) / group / "code_target_basis.pt",
            weights_only=True,
        )["prior"],
        float(cfg.training.vqvae_predictability.code_control.prior_floor),
        device,
    )
    top1 = logits.argmax(dim=-1)
    with torch.no_grad():
        truth_alone = model.decode_codes(val["codes"].to(device)[:, None])
        top1_alone = model.decode_codes(top1[:, None])
    offsets = np.cumsum([0, *val["lengths"]]).tolist()
    truth_chunks = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        truth_chunks.append(val["blendshape"][start:end].reshape(-1, 3, 52))
    truth = torch.cat(truth_chunks).to(device)
    mouth = MOUTH_CHANNELS
    truth_error = (truth_alone - truth).abs()[:, :, mouth].mean()
    top1_error = (top1_alone - truth).abs()[:, :, mouth].mean()
    return {
        "note": "单码孤立解码无上下文，仅作补充对照",
        "truth_code_alone_mouth_mae": float(truth_error),
        "top1_code_alone_mouth_mae": float(top1_error),
        "matched_fraction": float((top1.cpu() == val["codes"]).float().mean()),
    }


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """只读重放；产物写入独立目录，供复核复算。"""
    exp = cfg.training.vqvae_predictability
    root = Path(str(exp.root))
    root.mkdir(parents=True, exist_ok=True)
    save(root / "config.json", OmegaConf.to_container(cfg, resolve=True))
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(str(cfg.training.device))
    if device.type != "cpu":
        raise ValueError("本审计脚本设计为 CPU 只读复盘，请保持 training.device=cpu")
    decoding: dict[str, Any] = {}
    for group_value in exp.groups:
        group = str(group_value)
        decoding[group] = run_decoding(cfg, group, device)
        save(
            root / "decoding_results.json",
            {"complete": False, "groups": decoding},
        )
    save(root / "decoding_results.json", {"complete": True, "groups": decoding})
    report_lines = [
        "# A：CE 解码分支对照（固定温度 1，正式 float64 权重）",
        "",
        "10 Hz 动态改善 = 1 - 分支口部 10 Hz 中心化 MSE / 训练均值基线。",
        "",
    ]
    for group, block in decoding.items():
        baseline = block["baselines"]["training_mean"]["aggregate"]
        report_lines += [f"## {group}", ""]
        report_lines.append(
            "| 输入 | 正则 | 分支 | 口部 MAE | 口部 10 Hz MSE | 动态改善 | "
            "幅度比 | 最优缩放残差 | 相关 | 唯一码数 |"
        )
        report_lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for record in block["runs"]:
            for name, branch in record["branches"].items():
                aggregate = branch["aggregate"]
                shape = branch["shape"]["aggregate"]
                gain = 1 - (
                    aggregate["mouth_centered_mse_10hz"]
                    / baseline["mouth_centered_mse_10hz"]
                )
                unique = branch.get("classification", {}).get("unique_codes", "—")
                report_lines.append(
                    f"| {record['input']} | {record['strength']} | {name} | "
                    f"{aggregate['mouth_mae']:.6f} | "
                    f"{aggregate['mouth_centered_mse_10hz']:.6f} | {gain:.2%} | "
                    f"{shape['amplitude_ratio']:.3f} | "
                    f"{shape['residual_scaled']:.6f} | "
                    f"{shape['correlation']:.3f} | {unique} |"
                )
        for name in ("training_mean", "prior_argmax", "prior_soft", "oracle_codes"):
            aggregate = block["baselines"][name]["aggregate"]
            gain = 1 - (
                aggregate["mouth_centered_mse_10hz"]
                / baseline["mouth_centered_mse_10hz"]
            )
            report_lines.append(
                f"| 基线 | — | {name} | {aggregate['mouth_mae']:.6f} | "
                f"{aggregate['mouth_centered_mse_10hz']:.6f} | {gain:.2%} | — | — | — | — |"
            )
        report_lines.append("")
    (root / "report.md").write_text("\n".join(report_lines) + "\n")
    physical: dict[str, Any] = {}
    for group_value in exp.groups:
        group = str(group_value)
        physical[group] = run_physical(cfg, group, device)
        save(
            root / "physical_results.json",
            {"complete": False, "groups": physical},
        )
    save(root / "physical_results.json", {"complete": True, "groups": physical})
    report_lines += [
        "# B：分类错误的物理代价（上下文单点替换）",
        "",
        "top1_delta 为替换码组 3 帧的口部平均绝对变化；oracle 为预测候选集合"
        "（CE=概率前 8，向量路径=预测向量最近 8 码）内最小代价，属诊断 oracle。",
        "",
    ]
    for group, block in physical.items():
        report_lines += [f"## {group}（输入 {block['input']}）", ""]
        report_lines.append(
            "| 路径 | 正则 | 准确率 | 距离中位 | top1 代价中位 | oracle 代价中位 | "
            "平均影响帧 | 超码组比例 | 距离-代价相关 |"
        )
        report_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for path in block["paths"]:
            correlation = path["distance_delta_correlation"]
            report_lines.append(
                f"| {path['path']} | {path['strength']} | {path['accuracy']:.4%} | "
                f"{path['distance_quantiles'][2]:.3f} | "
                f"{path['top1_delta_quantiles'][2]:.6f} | "
                f"{path['oracle_delta_quantiles'][2]:.6f} | "
                f"{path['affected_frames_mean']:.1f} | "
                f"{path['beyond_group_fraction']:.1%} | "
                f"{'—' if correlation is None else f'{correlation:.3f}'} |"
            )
        isolated = block["isolated_decode"]
        report_lines.append("")
        report_lines.append(
            f"单码孤立解码（补充）：真值码 {isolated['truth_code_alone_mouth_mae']:.6f} / "
            f"CE top1 码 {isolated['top1_code_alone_mouth_mae']:.6f} 口部 MAE。"
        )
        report_lines.append("")
    (root / "report.md").write_text("\n".join(report_lines) + "\n")
    print("A/B 审计完成", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    main()
