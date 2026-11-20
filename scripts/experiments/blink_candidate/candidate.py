"""12 隔离原型：固定 GT 模板上的可微 soft 匹配；不属于正式训练 API。"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.blendshape import BLENDSHAPE_NAMES
from src.data.blink_references import BlinkSourceReference
from src.data.missing_evidence import EvidenceStatus


@dataclass(frozen=True)
class EventTemplates:
    """一次 GT 事件的独立枚举模板及真实阶段时长代价。"""

    values: torch.Tensor
    frame_indices: torch.Tensor
    duration_cost: torch.Tensor
    required_eyes: tuple[int, ...]


class BlinkTemplateCandidate:
    """只接受 GT 证据；预测不能指定 unknown 或事件属性。"""

    def __init__(
        self,
        ground_truth: np.ndarray,
        source: BlinkSourceReference,
        statuses: list[str],
        settings: dict[str, Any],
    ) -> None:
        self.settings = settings
        self.source = source
        self.indices = [
            BLENDSHAPE_NAMES.index(n) for n in ("eyeBlinkLeft", "eyeBlinkRight")
        ]
        self.truth = torch.tensor(ground_truth[:, self.indices], dtype=torch.float32)
        self.reliable = torch.tensor([s == EvidenceStatus.RELIABLE for s in statuses])
        self.eligible = self.reliable.clone()
        self.partial = torch.zeros_like(self.reliable)
        self.templates: list[EventTemplates] = []
        frame_axis = np.arange(len(ground_truth), dtype=float)
        for event in source.events:
            begin, end = (
                int(np.ceil(event.match_start_frame)),
                int(np.ceil(event.match_end_frame)),
            )
            if not event.complete:
                self.eligible[begin:end] = False
                self.partial[begin:end] = self.reliable[begin:end]
                continue
            frames = np.flatnonzero(self.reliable.numpy()[begin:end]) + begin
            templates, durations = [], []
            required = tuple(
                i
                for i, side in enumerate(("left", "right"))
                if getattr(event, side) is not None
            )
            for (
                shift,
                closing_scale,
                holding_scale,
                recovery_scale,
            ) in itertools.product(
                range(
                    int(np.ceil(begin - event.representative_frame)),
                    int(np.ceil(end - event.representative_frame)),
                    int(settings["shift_step_frames"]),
                ),
                settings["phase_scales"],
                settings["phase_scales"],
                settings["phase_scales"],
            ):
                center = event.representative_frame + shift
                template = np.zeros((len(frames), 2), dtype=np.float32)
                duration_cost = 0.0
                valid = True
                for i, side in enumerate(("left", "right")):
                    eye = getattr(event, side)
                    if eye is None:
                        template[:, i] = ground_truth[frames, self.indices[i]]
                        continue
                    assert (
                        eye.pre_state_frame is not None
                        and eye.post_state_frame is not None
                    )
                    closing = eye.platform_start_frame - eye.pre_state_frame
                    holding = eye.platform_end_frame - eye.platform_start_frame
                    recovery = eye.post_state_frame - eye.platform_end_frame
                    offset = eye.representative_frame - event.representative_frame
                    peak_start = center + offset - holding * holding_scale / 2
                    peak_end = center + offset + holding * holding_scale / 2
                    knots = [
                        peak_start - closing * closing_scale,
                        peak_start,
                        peak_end,
                        peak_end + recovery * recovery_scale,
                    ]
                    if knots[0] < 0 or knots[-1] > len(ground_truth) - 1:
                        valid = False
                        break
                    gt_knots = [
                        eye.pre_state_frame,
                        eye.platform_start_frame,
                        eye.platform_end_frame,
                        eye.post_state_frame,
                    ]
                    positions = np.interp(frames, knots, gt_knots)
                    positions = np.where(
                        frames < knots[0], gt_knots[0] + frames - knots[0], positions
                    )
                    positions = np.where(
                        frames > knots[-1], gt_knots[-1] + frames - knots[-1], positions
                    )
                    template[:, i] = np.interp(
                        positions, frame_axis, ground_truth[:, self.indices[i]]
                    )
                    tolerance = settings["duration_tolerance_frames"]
                    duration_cost += (
                        max(0.0, abs(closing * (closing_scale - 1)) - tolerance) ** 2
                    )
                    duration_cost += (
                        max(0.0, abs(recovery * (recovery_scale - 1)) - tolerance) ** 2
                    )
                    duration_cost += (
                        max(0.0, abs(holding * (holding_scale - 1)) - tolerance) ** 2
                    )
                if valid:
                    templates.append(template)
                    durations.append(duration_cost)
            if not templates:
                raise ValueError("GT event has no feasible template")
            self.templates.append(
                EventTemplates(
                    torch.tensor(np.stack(templates)),
                    torch.tensor(frames),
                    torch.tensor(durations),
                    required,
                )
            )

    def __call__(self, prediction: torch.Tensor) -> dict[str, torch.Tensor]:
        """返回分项；全未知输入仅返回连通的零梯度。"""
        if prediction.shape != (self.source.frame_count, len(BLENDSHAPE_NAMES)):
            raise ValueError("full source prediction required")
        if prediction.device.type != "cpu":
            raise ValueError("isolated prototype supports CPU only")
        pred = prediction[:, self.indices]
        zero = pred.sum() * 0
        curve, missing = zero, zero
        activation = torch.sigmoid(
            (pred - self.source.close_threshold)
            / self.settings["threshold_temperature"]
        )
        union = activation.amax(dim=1)
        transitions = (union[1:] - union[:-1]).relu()
        pairs = self.eligible[1:] & self.eligible[:-1]
        soft_count = transitions[pairs].sum() + union[0] * self.eligible[0]
        count = (
            self.settings["count_base"] ** (soft_count - len(self.templates)).abs() - 1
        )
        for event in self.templates:
            costs = (
                (pred[event.frame_indices].unsqueeze(0) - event.values)
                .square()
                .mean(dim=(1, 2))
            )
            costs = (
                self.settings["curve_weight"] * costs
                + self.settings["duration_weight"] * event.duration_cost
            )
            temperature = self.settings["temperature"]
            # 归一化softmin，模板数不改变常数基准；梯度为softmax权重。
            curve = curve - temperature * (
                torch.logsumexp(-costs / temperature, dim=0) - np.log(len(costs))
            )
            for eye in event.required_eyes:
                missing = missing + (
                    1 - activation[event.frame_indices, eye].amax()
                ) / len(event.required_eyes)
        if self.templates:
            curve = curve / len(self.templates)
        else:
            if self.eligible.any():
                curve = (
                    (pred[self.eligible] - self.truth[self.eligible]).square().mean()
                )
        if self.partial.any():
            curve = (
                curve + (pred[self.partial] - self.truth[self.partial]).square().mean()
            )
        count = count * self.settings["count_weight"] if self.eligible.any() else zero
        missing = missing * self.settings["miss_weight"]
        return {
            "total": curve + count + missing,
            "curve": curve,
            "count": count,
            "missing": missing,
        }
