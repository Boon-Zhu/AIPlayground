"""其他通道的固定 GT 曲线优化；密集推广与已知支持的 oracle 单独报告。"""

from __future__ import annotations

import hashlib
import json
import math
import resource
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from src.blendshape import ACTION_CHANNEL_NAMES, BLENDSHAPE_NAMES
from src.data.activity_references import (
    activity_reference_from_calibration,
    build_activity_states,
)
from src.data.key_state_anchors import AnchorSettings, select_key_state_anchors
from src.training.activity_supervision import reduce_activity_change
from src.training.loss_scale_calibration import load_loss_scale_calibration
from src.training.losses import vqvae_loss


def sha256(path: str | Path) -> str:
    """绑定实际消费的文件。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_sources(cfg: DictConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """固定清单中按来源、clip_id 选零补帧且已准入的真实源。"""
    statuses = {
        item["clip_id"]: item["status"]
        for item in json.loads(Path(cfg.video_status).read_text())
    }
    sources, excluded = [], []
    counts: dict[str, int] = {}
    for item in sorted(
        json.loads(Path(cfg.source_chain).read_text()), key=lambda x: x["clip_id"]
    ):
        clip_id = item["clip_id"]
        source = (
            "cs2_video" if clip_id.startswith("cs2_video") else clip_id.split("_")[0]
        )
        status = statuses[clip_id]
        if (
            item["excluded"] is not None
            or item["admitted_split"] not in {"train", "val", "test"}
            or status["status"] != "ok"
            or status["stats"]["no_face_frames"] != 0
        ):
            excluded.append(
                {"clip_id": clip_id, "reason": "not_admitted_or_missing_evidence"}
            )
            continue
        if counts.get(source, 0) >= cfg.real_clips_per_source:
            continue
        truth = np.load(item["truth"])
        assert truth.shape == tuple(item["shape"])
        assert len(truth) == status["stats"]["total_frames"]
        assert np.isfinite(truth).all() and (truth >= 0).all() and (truth <= 1).all()
        sources.append(
            {
                "id": clip_id,
                "kind": "real",
                "source": source,
                "truth": truth,
                "path": item["truth"],
                "sha256": sha256(item["truth"]),
                "supports": [],
            }
        )
        counts[source] = counts.get(source, 0) + 1
    assert len(counts) == 3 and set(counts.values()) == {cfg.real_clips_per_source}
    for name, case in cfg.synthetic.cases.items():
        knots = np.asarray(case.knots)
        curve = cfg.synthetic.baseline + cfg.synthetic.amplitude * np.interp(
            np.arange(cfg.synthetic.frames), knots[:, 0], knots[:, 1]
        )
        truth = np.repeat(curve[:, None], len(BLENDSHAPE_NAMES), axis=1)
        sources.append(
            {
                "id": name,
                "kind": "synthetic",
                "source": "synthetic",
                "truth": truth,
                "supports": [list(x) for x in case.supports],
            }
        )
    return sources, excluded


def prepare(
    cfg: DictConfig, sources: list[dict[str, Any]]
) -> tuple[torch.Tensor, dict[str, Any], list[dict[str, float]]]:
    """缓存固定 GT 权重，并逐源与生产 loss 的数值和梯度核对。"""
    names = tuple(n for n in BLENDSHAPE_NAMES if n not in cfg.excluded_channels)
    indices = [BLENDSHAPE_NAMES.index(n) for n in names]
    action_indices = [ACTION_CHANNEL_NAMES.index(n) for n in names]
    ordinary = OmegaConf.load(cfg.ordinary_config)
    v3 = OmegaConf.load(cfg.v3_config).blink_candidate_v3.candidate
    calibration = load_loss_scale_calibration(cfg.calibration)
    spans = tuple(int(x) for x in ordinary.change_supervision.span_weights)
    reference = activity_reference_from_calibration(
        calibration,
        spans=spans,
        quantile=str(ordinary.activity_supervision.quantile),
        alpha=ordinary.activity_supervision.alpha,
        beta=ordinary.activity_supervision.beta,
    )
    shape = (len(sources), max(len(s["truth"]) for s in sources), len(names))
    truth = torch.zeros(shape, dtype=torch.float64)
    valid = torch.zeros(shape[:2], dtype=torch.bool)
    anchor = torch.zeros_like(truth)
    dense = torch.zeros_like(truth)
    adjacent = torch.zeros((shape[0], shape[1] - 1, shape[2]), dtype=truth.dtype)
    event = torch.zeros_like(truth)
    event_pairs = torch.zeros_like(adjacent)
    multi = {
        span: torch.zeros((shape[0], shape[1] - span, shape[2]), dtype=truth.dtype)
        for span in spans
    }
    audits = []
    for i, source in enumerate(sources):
        full = torch.tensor(source["truth"], dtype=truth.dtype)
        target = full[:, indices]
        length = len(target)
        truth[i, :length] = target
        valid[i, :length] = True
        mask = select_key_state_anchors(
            full,
            torch.ones(length, dtype=torch.bool),
            BLENDSHAPE_NAMES,
            AnchorSettings(
                **{
                    k: ordinary.position_supervision[k]
                    for k in (
                        "grid_spacing",
                        "max_per_channel",
                        "prominence",
                        "min_separation",
                    )
                }
            ),
            stage=1,
        )[:, indices]
        anchor[i, :length] = mask.to(truth.dtype) / mask.sum(0) / len(names)
        dense[i, :length] = 1 / (length * len(names))
        adjacent[i, : length - 1] = 1 / ((length - 1) * len(names))
        supports = source["supports"]
        for start, end in supports:
            event[i, start:end] += 1 / ((end - start) * len(names) * len(supports))
            event_pairs[i, start : end - 1] += 1 / (
                (end - start - 1) * len(names) * len(supports)
            )
        states = {
            span: state[:, action_indices].unsqueeze(0)
            for span, state in build_activity_states(full[:, 1:], reference).items()
        }
        for span in spans:
            size = max(length - span, 0)
            if size == 0:
                continue
            errors = torch.ones(
                (1, size, len(names)), dtype=truth.dtype, requires_grad=True
            )
            reduced = reduce_activity_change(
                errors,
                torch.ones((1, size), dtype=truth.dtype),
                states[span],
                names,
                stage=1,
                state_weights={
                    0: ordinary.activity_supervision.state_weights.static,
                    1: ordinary.activity_supervision.state_weights.active,
                },
                group_weights=dict(ordinary.activity_supervision.group_weights),
            )
            reduction = torch.autograd.grad(reduced, errors)[0][0]
            scales = torch.tensor(
                [calibration.endpoint_scale(n, span, "0.95") for n in names],
                dtype=truth.dtype,
            )
            multi[span][i, :size] = (
                reduction
                / scales.to(truth.dtype)
                * ordinary.change_supervision.span_weights[span]
            )
        # 直接调用真实消费者，核对缓存版本的全部归约和 scale。
        pred = (target * 0.8 + 0.07).clone().requires_grad_()
        official = vqvae_loss(
            {"reconstructed": pred.unsqueeze(0), "commitment_loss": pred.sum() * 0},
            target.unsqueeze(0),
            ordinary.loss_weights,
            channel_names=names,
            valid_frames=torch.tensor([length]),
            scale_calibration=calibration,
            change_objective="multi_span_directional_change",
            change_spans=spans,
            change_span_weights=dict(ordinary.change_supervision.span_weights),
            activity_states=states,
            activity_state_weights={
                0: ordinary.activity_supervision.state_weights.static,
                1: ordinary.activity_supervision.state_weights.active,
            },
            activity_group_weights=dict(ordinary.activity_supervision.group_weights),
            position_objective="finite_anchors",
            anchor_mask=mask.unsqueeze(0),
            anchor_channel_weights={
                n: ordinary.position_supervision.channel_weights[n] for n in names
            },
        )["total"]
        residual = pred - target
        cached = (
            ordinary.loss_weights.anchors * (residual.abs() * anchor[i, :length]).sum()
        )
        for span in spans:
            cached = (
                cached
                + ordinary.loss_weights.multi_span_change
                * (
                    (residual[span:] - residual[:-span]).abs()
                    * multi[span][i, : max(length - span, 0)]
                ).sum()
            )
        grad1 = torch.autograd.grad(official, pred, retain_graph=True)[0]
        grad2 = torch.autograd.grad(cached, pred)[0]
        audits.append(
            {
                "value_error": abs(float((official - cached).detach())),
                "gradient_error": float((grad1 - grad2).abs().max()),
            }
        )
    return (
        truth,
        {
            "names": names,
            "valid": valid,
            "anchor": anchor,
            "dense": dense,
            "adjacent": adjacent,
            "event": event,
            "event_pairs": event_pairs,
            "multi": multi,
            "v3": v3,
            "ordinary": ordinary,
        },
        audits,
    )


def objective(
    pred: torch.Tensor, truth: torch.Tensor, weights: dict[str, Any], method: str
) -> torch.Tensor:
    """逐源 loss 求和，使批处理不改变每条自由曲线的梯度尺度。"""
    error = pred - truth
    if method.startswith("v3"):
        settings = weights["v3"]

        def penalty(x: torch.Tensor) -> torch.Tensor:
            return (
                (x.abs() - settings.residual_epsilon).relu() / settings.amplitude_scale
            ).square()

        position = weights["dense"] if method == "v3_dense" else weights["anchor"]
        pairs = weights["adjacent"]
        if method == "v3_event_oracle":
            position = position + weights["event"]
            pairs = pairs + weights["event_pairs"]
        return (
            settings.value_weight * (penalty(error) * position).sum()
            + settings.velocity_weight
            * (penalty(error[:, 1:] - error[:, :-1]) * pairs).sum()
        )
    config = weights["ordinary"]
    position = weights["dense"] if method == "ordinary_dense" else weights["anchor"]
    result = config.loss_weights.anchors * (error.abs() * position).sum()
    for span, weight in weights["multi"].items():
        result = (
            result
            + config.loss_weights.multi_span_change
            * ((error[:, span:] - error[:, :-span]).abs() * weight).sum()
        )
    return result


def initial_curves(
    truth: torch.Tensor, sources: list[dict[str, Any]], variant: str, cfg: DictConfig
) -> torch.Tensor:
    """仅改变初始预测；GT、选点、权重均不变，且不跨源平移。"""
    result = truth.clone()
    generator = torch.Generator().manual_seed(cfg.seed)
    for i, source in enumerate(sources):
        length = len(source["truth"])
        curve = truth[i, :length]
        baseline = curve.amin(0)
        if variant == "missing":
            result[i, :length] = baseline
        elif variant == "low_amplitude":
            result[i, :length] = baseline + cfg.low_amplitude_factor * (
                curve - baseline
            )
        elif variant == "shifted":
            at = (torch.arange(length) - cfg.shift_frames).clamp(min=0)
            result[i, :length] = curve[at]
        elif variant == "incomplete":
            start = int(length * cfg.incomplete_start_fraction)
            result[i, start:length] = baseline
        elif variant == "extra":
            t = torch.arange(length, dtype=truth.dtype) / length
            bump = (
                1 - (t - cfg.extra_center_fraction).abs() / cfg.extra_width_fraction
            ).clamp(min=0)
            result[i, :length] = curve + cfg.extra_amplitude * bump[:, None]
        elif variant == "noisy":
            result[i, :length] = curve + cfg.noise_amplitude * torch.randn(
                curve.shape, generator=generator, dtype=truth.dtype
            )
        elif variant != "exact":
            raise ValueError(variant)
    return result.clamp(0, 1)


def metrics(
    pred: torch.Tensor,
    truth: torch.Tensor,
    sources: list[dict[str, Any]],
    cfg: DictConfig,
) -> list[dict[str, Any]]:
    """逐源逐通道原单位指标；不使用训练 loss 给不同公式排名。"""
    rows = []
    for i, source in enumerate(sources):
        p, g = pred[i, : len(source["truth"])], truth[i, : len(source["truth"])]
        error = p - g
        values = {
            "mse": error.square().mean(0),
            "mae": error.abs().mean(0),
            "max_error": error.abs().amax(0),
            "bias": error.mean(0).abs(),
            "amplitude_error": (
                (p.amax(0) - p.amin(0)) - (g.amax(0) - g.amin(0))
            ).abs(),
            "gt_extent": g.amax(0) - g.amin(0),
        }
        for span in cfg.metric_spans:
            values[f"change_mae_{span}"] = (error[span:] - error[:-span]).abs().mean(0)
        values["normalized_rmse"] = values["mse"].sqrt() / values[
            "gt_extent"
        ].clamp_min(cfg.metric_amplitude_floor)
        for channel in range(g.shape[1]):
            rows.append(
                {
                    "id": source["id"],
                    "kind": source["kind"],
                    "source": source["source"],
                    "channel_index": channel,
                    **{key: float(value[channel]) for key, value in values.items()},
                }
            )
    return rows


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(config: DictConfig) -> None:
    """执行预先给定的学习率矩阵和固定尾段退火，并保存可复核曲线。"""
    cfg = config.training.supervision_transfer
    torch.set_num_threads(cfg.threads)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output / "config.yaml")
    paths = [
        Path(__file__),
        Path(cfg.ordinary_config),
        Path(cfg.v3_config),
        Path(cfg.calibration),
        Path(cfg.source_chain),
        Path(cfg.video_status),
        Path("configs/training/supervision_transfer.yaml"),
        Path("tests/test_supervision_transfer.py"),
        Path("docs/plans/supervision-transfer-experiment.md"),
        Path("src/training/losses.py"),
        Path("src/training/activity_supervision.py"),
        Path("src/data/activity_references.py"),
        Path("src/data/key_state_anchors.py"),
        Path("src/training/loss_scale_calibration.py"),
        Path("src/blendshape.py"),
        Path("scripts/experiments/blink_candidate_v3/candidate.py"),
    ]
    hashes = {str(p): sha256(p) for p in paths}
    sources, excluded = load_sources(cfg)
    truth, weights, audits = prepare(cfg, sources)
    assert max(max(a.values()) for a in audits) < cfg.oracle_tolerance, audits
    # 每种公式的精确 GT 均应保持零梯度；padding 也没有梯度。
    for method in cfg.methods:
        exact = truth.clone().requires_grad_()
        value = objective(exact, truth, weights, method)
        grad = torch.autograd.grad(value, exact)[0]
        assert float(value.detach()) == 0 and not bool(grad.any())
    manifest = {
        "sources": [{k: v for k, v in s.items() if k != "truth"} for s in sources],
        "excluded": excluded,
        "channels": weights["names"],
        "hashes": hashes,
        "production_oracle": audits,
        "scope": "free curves; real dense extension has no event labels; synthetic event oracle is not literal blink v3",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    np.savez_compressed(
        output / "truth.npz", truth=truth.numpy(), valid=weights["valid"].numpy()
    )
    started = time.monotonic()
    first, last = cfg.checkpoints
    with (output / "metrics.jsonl").open("w") as stream:
        for variant in cfg.perturbations:
            initial = initial_curves(truth, sources, variant, cfg)
            np.save(output / f"initial_{variant}.npy", initial.numpy())
            for row in metrics(initial, truth, sources, cfg):
                stream.write(
                    json.dumps(
                        {
                            "method": "initial",
                            "variant": variant,
                            "lr": 0,
                            "step": 0,
                            **row,
                        }
                    )
                    + "\n"
                )
            for method in cfg.methods:
                for lr in cfg.learning_rates:
                    if variant == "exact" and lr != cfg.primary_learning_rate:
                        continue
                    prediction = initial.clone().requires_grad_()
                    optimizer = torch.optim.Adam([prediction], lr=lr)
                    stop = last if lr == cfg.primary_learning_rate else first
                    for step in range(1, stop + 1):
                        if step > first:
                            fraction = (step - first) / (last - first)
                            optimizer.param_groups[0]["lr"] = lr * (
                                cfg.tail_learning_rate_factor
                                + (1 - cfg.tail_learning_rate_factor)
                                * (1 + math.cos(math.pi * fraction))
                                / 2
                            )
                        optimizer.zero_grad()
                        loss = objective(prediction, truth, weights, method)
                        assert bool(torch.isfinite(loss))
                        loss.backward()
                        assert prediction.grad is not None
                        assert not bool(prediction.grad[~weights["valid"]].any())
                        optimizer.step()
                        with torch.no_grad():
                            prediction.clamp_(0, 1)
                        if step in cfg.checkpoints:
                            current = prediction.detach()
                            for row in metrics(current, truth, sources, cfg):
                                if (
                                    method == "v3_event_oracle"
                                    and row["kind"] == "real"
                                ):
                                    continue
                                stream.write(
                                    json.dumps(
                                        {
                                            "method": method,
                                            "variant": variant,
                                            "lr": lr,
                                            "step": step,
                                            **row,
                                        }
                                    )
                                    + "\n"
                                )
                            np.save(
                                output / f"{method}_{variant}_lr{lr}_step{step}.npy",
                                current.numpy(),
                            )
                    stream.flush()
                    print(
                        f"{variant} {method} lr={lr} steps={stop} elapsed={time.monotonic() - started:.1f}s",
                        flush=True,
                    )
    assert all(sha256(p) == h for p, h in hashes.items())
    assert all(sha256(s["path"]) == s["sha256"] for s in sources if s["kind"] == "real")
    (output / "complete.json").write_text(
        json.dumps(
            {
                "elapsed_seconds": time.monotonic() - started,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "hashes_unchanged": True,
                "sources": len(sources),
                "channels": len(weights["names"]),
            }
        )
    )


if __name__ == "__main__":
    main()
