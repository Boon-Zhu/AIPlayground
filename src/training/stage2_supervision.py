"""阶段 2 原始 GT 动作目标、冻结解码和源片段监督参照。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from omegaconf import OmegaConf

from src.blendshape import (
    ACTION_CHANNEL_INDICES,
    ACTION_CHANNEL_NAMES,
    BLENDSHAPE_NAMES,
)
from src.data.activity_references import (
    ActivityReference,
    activity_reference_from_calibration,
    build_activity_states,
)
from src.data.fingerprints import file_sha256
from src.data.key_state_anchors import AnchorSettings, select_key_state_anchors
from src.models.vq_vae import VQVAE
from src.training.activity_supervision import (
    activity_statistics,
    reduce_activity_statistics,
    validate_activity_weights,
)
from src.training.blink.candidate import BlinkDenseOriginalTimeCandidate
from src.training.blink.window_types import BlinkWindowPlan
from src.training.blink.windows import plan_blink_windows
from src.training.loss_scale_calibration import (
    LossScaleCalibration,
    validate_change_span_weights,
)


def load_blink_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """只接受与独立采用记录及冻结参数相符的 v4 配方。"""
    for key in ("candidate_config", "acceptance", "frozen"):
        if not settings.get(key) or not settings.get(f"{key}_sha256"):
            raise ValueError(f"眨眼候选缺少 {key} 冻结资产")
        if file_sha256(Path(settings[key])) != settings[f"{key}_sha256"]:
            raise ValueError(f"眨眼候选 {key} 指纹不一致")
    acceptance = json.loads(Path(settings["acceptance"]).read_text())
    frozen = json.loads(Path(settings["frozen"]).read_text())
    raw = OmegaConf.to_container(
        OmegaConf.load(settings["candidate_config"]), resolve=True
    )
    assert isinstance(raw, dict)
    config = raw["blink_candidate_v4"]
    if (
        acceptance.get("decision") != "adoptable_candidate"
        or acceptance.get("frozen_sha256") != settings["frozen_sha256"]
        or config != frozen["candidate_config"]
    ):
        raise ValueError("眨眼候选未被采用或配方与冻结验证不同")
    return dict(config["candidate"])


@dataclass
class Stage2Source:
    """预测不可改写的源 GT、迟滞、锚点和眨眼窗口身份。"""

    truth: torch.Tensor
    reliable: torch.Tensor
    endpoints: torch.Tensor
    blink: BlinkDenseOriginalTimeCandidate
    plan: BlinkWindowPlan
    states: dict[int, torch.Tensor]
    anchors: torch.Tensor


def build_stage2_source(
    truth: np.ndarray,
    statuses: list[str],
    candidate: Mapping[str, Any],
    activity: ActivityReference,
    anchors: AnchorSettings,
    *,
    window_length: int,
    stride: int,
) -> Stage2Source:
    """仅从完整源 GT 建参照；不在窗口重置活动状态或识别事件。"""
    blink = BlinkDenseOriginalTimeCandidate(truth, statuses, candidate)
    plan = plan_blink_windows(
        len(truth), blink.event_supports(), window_length, stride, 3
    )
    if not plan.coverage_complete:
        raise ValueError("眨眼完整事件未获窗口覆盖")
    value = torch.tensor(truth.copy(), dtype=torch.float32)
    reliable = torch.tensor([status == "reliable" for status in statuses])
    selected = (
        select_key_state_anchors(value, reliable, BLENDSHAPE_NAMES, anchors, stage=2)
        if reliable.any()
        else torch.zeros_like(value, dtype=torch.bool)
    )
    return Stage2Source(
        value,
        reliable,
        reliable.float(),
        blink,
        plan,
        build_activity_states(
            value[:, ACTION_CHANNEL_INDICES], activity, reliable_frames=reliable
        ),
        selected,
    )


class Stage2Objective:
    """主训练调用边界；分项充分统计用于 batch 无关的验证聚合。"""

    def __init__(
        self,
        settings: Mapping[str, Any],
        calibration: LossScaleCalibration,
        quantile: str,
        sources: Mapping[str, Stage2Source],
    ) -> None:
        self.settings = dict(settings)
        self.sources = sources
        self.spans = tuple(calibration.payload["spans"])
        self.span_weights = validate_change_span_weights(
            settings["span_weights"], self.spans
        )
        self.state_weights = {
            int(k): float(v) for k, v in settings["state_weights"].items()
        }
        self.group_weights = dict(settings["group_weights"])
        validate_activity_weights(self.state_weights, self.group_weights)
        self.weights = dict(settings["weights"])
        if set(self.weights) != {"change", "anchors", "blink", "ce"} or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v < 0
            for v in self.weights.values()
        ):
            raise ValueError("阶段 2 必须显式提供有限非负的全部分项权重")
        names = [
            name
            for name in ACTION_CHANNEL_NAMES
            if name not in {"eyeBlinkLeft", "eyeBlinkRight"}
        ]
        aw = settings["anchor_channel_weights"]
        if set(aw) != set(names) or any(
            not math.isfinite(v) or v <= 0 for v in aw.values()
        ):
            raise ValueError("阶段 2 非眨眼锚点通道权重必须完整且为正")
        self.anchor_weights = torch.tensor(
            [aw.get(name, 0.0) for name in BLENDSHAPE_NAMES]
        )
        self.scales = {
            span: torch.tensor(
                [
                    calibration.endpoint_scale(name, span, quantile)
                    for name in ACTION_CHANNEL_NAMES
                ]
            )
            for span in self.spans
        }
        self.window_count = sum(len(source.plan.windows) for source in sources.values())
        self.source_count = sum(
            bool(source.plan.windows) for source in sources.values()
        )
        if not self.window_count:
            raise ValueError("阶段 2 无可训练窗口")

    def __call__(
        self,
        logits: torch.Tensor,
        batch: Mapping[str, Any],
        vqvae: VQVAE,
        temperature: float,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """STE 回传到 logits；VQ 参数冻结、原始 GT 不被码重建替换。"""
        if any(p.requires_grad for p in vqvae.parameters()) or vqvae.training:
            raise ValueError("阶段 2 VQ-VAE 必须冻结并处于 eval 模式")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("softmax temperature 必须有限且为正")
        valid = batch["valid_codes"].to(logits.device)
        frames = batch["valid_frames"].to(logits.device)
        if (
            valid.shape != (len(logits),)
            or frames.shape != valid.shape
            or (
                (valid < 0)
                | (valid > logits.shape[1])
                | (frames < 0)
                | (frames > logits.shape[1] * 3)
                | (valid != frames // 3)
            ).any()
        ):
            raise ValueError("valid_frames / valid_codes 不符合三帧一码契约")
        code_mask = (
            torch.arange(logits.shape[1], device=logits.device)[None] < valid[:, None]
        )
        # 在任何跨码卷积前隔离无效码，避免有效输出反传到 padding logits。
        safe_logits = torch.where(
            code_mask[..., None], logits, torch.zeros_like(logits)
        )
        book = vqvae.quantizer.codebook.detach()
        soft = (
            safe_logits.softmax(-1)
            if temperature == 1
            else (safe_logits / temperature).softmax(-1)
        )
        hard = book[safe_logits.argmax(-1)]
        z_soft = soft @ book
        z = z_soft + (hard - z_soft).detach()
        z = z * code_mask[..., None]
        prediction = vqvae.decoder(z)
        targets = batch["codes"].to(logits.device)
        safe_targets = torch.where(code_mask, targets, torch.zeros_like(targets))
        ce = torch.nn.functional.cross_entropy(
            safe_logits.transpose(1, 2), safe_targets, reduction="none"
        )
        stats: dict[str, torch.Tensor] = {
            "ce": torch.stack(((ce * code_mask).sum(), code_mask.sum())),
            "anchors": prediction.new_zeros((52, 2)),
            "blink": prediction.new_zeros(7),
            "windows": prediction.new_tensor(len(logits)),
        }
        for span in self.spans:
            stats[f"change_{span}"] = prediction.new_zeros(
                (3, len(ACTION_CHANNEL_NAMES), 2)
            )
        for i, clip_id in enumerate(batch["clip_id"]):
            start = int(batch["start_frame"][i])
            source = self.sources[clip_id]
            count = int(frames[i])
            window = next(
                (
                    w
                    for w in source.plan.windows
                    if w.start_frame == start and w.end_frame == start + count
                ),
                None,
            )
            if window is None:
                raise ValueError("窗口身份或 valid_frames 与源计划不匹配")
            gt = batch["blendshape"][i, :count].to(prediction)
            if not torch.equal(
                gt.cpu(), source.truth[start : start + count].to(gt.dtype)
            ):
                raise ValueError("原始 GT 与源片段参照不一致")
            reliable = source.reliable[start : start + count].to(prediction.device)
            if not torch.equal(
                batch["direct_frame_mask"][i, :count].to(reliable.device), reliable
            ):
                raise ValueError("GT 证据掩码与源参照不同；预测不能自报未知")
            # 尾部不足一个离散码的帧不进入动作项。
            usable = min(count, int(valid[i]) * 3)
            pred = prediction[i, :count]
            mask = torch.arange(count, device=pred.device) < usable
            endpoints = batch["change_endpoint_weights"][i, :count].to(pred)
            if not torch.isfinite(endpoints).all() or (endpoints < 0).any():
                raise ValueError("变化证据权重必须有限非负")
            if not torch.equal(
                endpoints.cpu(),
                source.endpoints[start : start + count].to(endpoints.dtype),
            ):
                raise ValueError("变化证据权重与源参照不一致")
            endpoints = endpoints * mask
            for span in self.spans:
                length = max(0, count - span)
                errors = (
                    (pred[span:] - pred[:length]) - (gt[span:] - gt[:length])
                ).abs()[:, ACTION_CHANNEL_INDICES]
                errors = errors / self.scales[span].to(pred)
                pairs = torch.minimum(endpoints[span:], endpoints[:length])
                states = source.states[span][start : start + length].to(pred.device)
                stats[f"change_{span}"] = stats[f"change_{span}"] + activity_statistics(
                    errors[None], pairs[None], states[None]
                )
            amask = (
                source.anchors[start : start + count].to(pred.device)
                & (reliable & mask)[:, None]
            )
            stats["anchors"] = stats["anchors"] + torch.stack(
                (((pred - gt).abs() * amask).sum(0), amask.sum(0)), -1
            )
            if self.settings["blink"]["enabled"]:
                if usable != count:
                    raise ValueError("眨眼计划不得消费未编码源尾；须在建窗时隔离")
                values = source.blink.evaluate_window(
                    pred.float()
                    if pred.dtype not in (torch.float32, torch.float64)
                    else pred,
                    start,
                    event_weights=dict(window.event_weights),
                    frame_weights=window.frame_weights,
                    pair_weights=window.pair_weights,
                )
                stats["blink"] = stats["blink"] + torch.stack(
                    [
                        values[k]
                        for k in (
                            "total",
                            "event",
                            "ordinary",
                            "event_value",
                            "event_velocity",
                            "ordinary_value",
                            "ordinary_velocity",
                        )
                    ]
                )
        return self.reduce(stats), stats

    def reduce(self, stats: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """先合并充分统计，再状态/通道/功能组/跨度归约。"""
        zero = stats["ce"].sum() * 0
        change = zero
        for span in self.spans:
            change = change + self.span_weights[span] * reduce_activity_statistics(
                stats[f"change_{span}"],
                ACTION_CHANNEL_NAMES,
                stage=2,
                state_weights=self.state_weights,
                group_weights=self.group_weights,
            )
        a = stats["anchors"]
        aw = self.anchor_weights.to(a) * (a[:, 1] > 0)
        anchors = ((a[:, 0] / a[:, 1].clamp_min(1)) * aw).sum() / aw.sum().clamp_min(1)
        blink = (
            stats["blink"]
            / stats["windows"].clamp_min(1)
            * self.window_count
            / self.source_count
        )
        result = {
            "change": change,
            "anchors": anchors,
            "blink": blink[0],
            "ce": stats["ce"][0] / stats["ce"][1].clamp_min(1),
        }
        result["total"] = sum(
            (self.weights[k] * value for k, value in result.items()), zero
        )
        for i, key in enumerate(
            (
                "event",
                "ordinary",
                "event_value",
                "event_velocity",
                "ordinary_value",
                "ordinary_velocity",
            ),
            1,
        ):
            result[f"blink_{key}"] = blink[i]
        return result


def stage2_activity_reference(
    calibration: LossScaleCalibration, settings: Mapping[str, Any]
) -> ActivityReference:
    """沿用已标定的独立活动参照。"""
    return activity_reference_from_calibration(
        calibration,
        spans=tuple(calibration.payload["spans"]),
        quantile=str(settings["activity_quantile"]),
        alpha=float(settings["activity_alpha"]),
        beta=float(settings["activity_beta"]),
    )
