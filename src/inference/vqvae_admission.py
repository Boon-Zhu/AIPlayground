"""VQ-VAE 阶段 1 重建和阶段 2 准入；所有阈值由冻结清单提供。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from src.blendshape import (
    ACTION_CHANNEL_INDICES,
    ACTION_CHANNEL_NAMES,
    BLENDSHAPE_NAMES,
)
from src.data.activity_references import ActivityReference, build_activity_states
from src.data.blink_references import (
    BlinkDetectionSettings,
    build_blink_source_reference,
    closure_platform,
    load_blink_source_reference,
)
from src.data.fingerprints import file_sha256
from src.data.key_state_anchors import AnchorSettings, select_key_state_anchors
from src.data.missing_evidence import (
    EvidenceStatus,
    MissingEvidenceSettings,
    load_blendshape_evidence,
)
from src.inference.quality_evaluation import QualityProtocol, evaluate_quality_source
from src.models.vq_vae import VQVAE
from src.training.activity_supervision import functional_groups


def _asset(asset: Any, name: str) -> Path:
    if not isinstance(asset, dict) or set(asset) != {"path", "sha256"}:
        raise ValueError(f"{name} 资产路径和 SHA256 必须完整冻结")
    path = Path(asset["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{name} 资产缺失: {path}")
    if not isinstance(asset["sha256"], str) or file_sha256(path) != asset["sha256"]:
        raise ValueError(f"{name} SHA256 不匹配")
    return path


def _anchor_weights(protocol: dict[str, Any]) -> dict[str, float]:
    weights = protocol.get("anchor_channel_weights")
    if not isinstance(weights, dict) or set(weights) != set(ACTION_CHANNEL_NAMES):
        raise ValueError("锚点通道权重必须完整冻结")
    if any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or v < 0
        for v in weights.values()
    ):
        raise ValueError("锚点通道权重必须有限非负")
    result = {name: float(weights[name]) for name in ACTION_CHANNEL_NAMES}
    if sum(result.values()) <= 0:
        raise ValueError("锚点通道权重总和必须为正")
    return result


def _motion_references(
    protocol: dict[str, Any],
) -> tuple[ActivityReference, AnchorSettings]:
    try:
        activity = protocol["activity"]
        spans = tuple(activity["spans"])
        reference = ActivityReference(
            tuple(ACTION_CHANNEL_NAMES),
            spans,
            {
                (span, name): float(activity["reference"][str(span)][name])
                for span in spans
                for name in ACTION_CHANNEL_NAMES
            },
            float(activity["floor"]),
            float(activity["alpha"]),
            float(activity["beta"]),
        )
        return reference, AnchorSettings(**protocol["anchors"])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("活动或锚点协议未完整冻结") from exc


def _stage1_blink(
    gt: np.ndarray,
    pred: np.ndarray,
    source: Any,
    reliable: np.ndarray,
    limits: dict[str, Any],
) -> dict[str, Any]:
    """只使用 GT 事件的原时间坐标，绝不使用阶段 2 匹配窗口。"""
    rows = []
    uncertain = not bool(reliable.all())
    for event in source.events:
        if not event.complete:
            uncertain = True
            continue
        for eye in (event.left, event.right):
            if eye is None:
                continue
            if (
                not eye.complete
                or eye.pre_state_frame is None
                or eye.post_state_frame is None
            ):
                uncertain = True
                continue
            start, end = int(eye.pre_state_frame), int(eye.post_state_frame)
            if not reliable[start : end + 1].all():
                uncertain = True
                continue
            channel = BLENDSHAPE_NAMES.index(eye.eye)
            values = pred[start : end + 1, channel]
            platform_start, platform_end = closure_platform(
                values, np.arange(start, end + 1), source.plateau_atol
            )
            peak = (platform_start + platform_end) / 2.0
            truth_peak = eye.representative_frame
            peak_error = abs(peak - truth_peak)
            amplitude_error = abs(float(values.max()) - eye.closure_max)
            closing_error = float(
                np.abs(
                    pred[start : int(truth_peak) + 1, channel]
                    - gt[start : int(truth_peak) + 1, channel]
                ).mean()
            )
            recovery_error = float(
                np.abs(
                    pred[int(truth_peak) : end + 1, channel]
                    - gt[int(truth_peak) : end + 1, channel]
                ).mean()
            )
            complete = bool(
                values.max() >= source.close_threshold
                and pred[start, channel] < source.close_threshold
                and pred[end, channel] < source.close_threshold
            )
            passed = (
                complete
                and peak_error <= limits["max_peak_error_frames"]
                and amplitude_error <= limits["max_amplitude_error"]
                and closing_error <= limits["max_closing_mae"]
                and recovery_error <= limits["max_recovery_mae"]
            )
            rows.append(
                {
                    "event_id": event.event_id,
                    "eye": eye.eye,
                    "peak_error_frames": peak_error,
                    "amplitude_error": amplitude_error,
                    "closing_mae": closing_error,
                    "recovery_mae": recovery_error,
                    "complete": complete,
                    "status": "pass" if passed else "fail",
                }
            )
    frame_mae = float(
        np.abs(
            gt[reliable][
                :,
                [
                    BLENDSHAPE_NAMES.index("eyeBlinkLeft"),
                    BLENDSHAPE_NAMES.index("eyeBlinkRight"),
                ],
            ]
            - pred[reliable][
                :,
                [
                    BLENDSHAPE_NAMES.index("eyeBlinkLeft"),
                    BLENDSHAPE_NAMES.index("eyeBlinkRight"),
                ],
            ]
        ).mean()
    )
    eye_indices = [
        BLENDSHAPE_NAMES.index("eyeBlinkLeft"),
        BLENDSHAPE_NAMES.index("eyeBlinkRight"),
    ]
    false_closure_frames = int(
        (
            (pred[reliable][:, eye_indices] >= source.close_threshold)
            & (gt[reliable][:, eye_indices] < source.close_threshold)
        ).sum()
    )
    status = (
        "fail"
        if frame_mae > limits["max_frame_mae"]
        or false_closure_frames > limits["max_false_closure_frames"]
        or any(row["status"] == "fail" for row in rows)
        else (
            "insufficient_evidence"
            if uncertain
            else ("pass" if rows else "not_applicable")
        )
    )
    return {
        "status": status,
        "units": len({row["event_id"] for row in rows}),
        "events": rows,
        "frame_mae": frame_mae,
        "false_closure_frames": false_closure_frames,
        "semantics": "stage1_original_time",
    }


def diagnose_reconstruction(
    model: VQVAE, gt: np.ndarray, reliable: np.ndarray, protocol: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    """使用调用者模型完整前向，恢复所有模块原训练状态。"""
    states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            x = torch.as_tensor(
                gt, dtype=torch.float32, device=next(model.parameters()).device
            )
            out = model(x.unsqueeze(0))
            pred = out["reconstructed"][0].cpu().numpy()
            z = out["latent"][0]
            indices = out["code_indices"][0]
            book = model.quantizer.codebook
            distances = torch.cdist(z, book)
            chosen = book[indices]
            reconstructed_codes = model.decode_from_codes(indices.unsqueeze(0))[0]
            action_gt = x[:, list(ACTION_CHANNEL_INDICES)]
            ref, anchor_settings = _motion_references(protocol)
            activity = build_activity_states(
                action_gt,
                ref,
                reliable_frames=torch.as_tensor(reliable, device=x.device),
            )
            anchors = select_key_state_anchors(
                x,
                torch.as_tensor(reliable, device=x.device),
                BLENDSHAPE_NAMES,
                anchor_settings,
                stage=1,
            )
            error = torch.abs(out["reconstructed"][0] - x)
            anchor_weights = _anchor_weights(protocol)
            channel_counts = {
                name: int(anchors[:, index].sum())
                for name, index in zip(
                    ACTION_CHANNEL_NAMES, ACTION_CHANNEL_INDICES, strict=True
                )
            }
            channel_errors = {
                name: float(error[:, index][anchors[:, index]].mean())
                for name, index in zip(
                    ACTION_CHANNEL_NAMES, ACTION_CHANNEL_INDICES, strict=True
                )
                if channel_counts[name]
            }
            weight_total = sum(anchor_weights[name] for name in channel_errors)
            if weight_total <= 0:
                raise ValueError("有锚点的通道权重总和必须为正")
            anchor_mae = (
                sum(
                    channel_errors[name] * anchor_weights[name]
                    for name in channel_errors
                )
                / weight_total
            )
            groups = functional_groups(BLENDSHAPE_NAMES, stage=1)
            action_pred = out["reconstructed"][0][:, list(ACTION_CHANNEL_INDICES)]
            changes = {}
            for span, state in activity.items():
                delta_error = (
                    (action_pred[span:] - action_pred[:-span])
                    - (action_gt[span:] - action_gt[:-span])
                ).abs()
                valid_pairs = torch.as_tensor(
                    [
                        bool(reliable[t : t + span + 1].all())
                        for t in range(max(len(gt) - span, 0))
                    ],
                    device=x.device,
                    dtype=torch.bool,
                )[:, None]
                changes[str(span)] = {
                    str(value): {
                        "count": int(((state == value) & valid_pairs).sum()),
                        "mae": float(delta_error[(state == value) & valid_pairs].mean())
                        if bool(((state == value) & valid_pairs).any())
                        else None,
                    }
                    for value in (-1, 0, 1)
                }
            panel = {
                "encoder": {"latent_rms": float(z.square().mean().sqrt())},
                "selection": {
                    "indices": indices.cpu().tolist(),
                    "mean_nearest_distance": float(
                        distances.gather(1, indices[:, None]).mean()
                    ),
                },
                "codebook": {
                    "size": int(book.shape[0]),
                    "used_codes": int(indices.unique().numel()),
                    "selected_vector_rms": float(chosen.square().mean().sqrt()),
                },
                "decoder": {
                    "decode_from_codes_max_difference": float(
                        (reconstructed_codes - out["reconstructed"][0]).abs().max()
                    )
                },
                "internal_metrics": {
                    "commitment": float(out["commitment_loss"]),
                    "ce": None,
                },
                "action": {
                    "channel_mae": {
                        name: float(
                            error[
                                torch.as_tensor(reliable, device=x.device), index
                            ].mean()
                        )
                        for name, index in zip(
                            ACTION_CHANNEL_NAMES, ACTION_CHANNEL_INDICES, strict=True
                        )
                    },
                    "groups_mae": {
                        name: float(
                            error[torch.as_tensor(reliable, device=x.device)][
                                :, list(members)
                            ].mean()
                        )
                        for name, members in groups.items()
                    },
                    "anchor_mae": anchor_mae,
                    "anchor_count": int(anchors.sum()),
                    "anchor_channel_count": channel_counts,
                    "anchor_channel_mae": channel_errors,
                    "change_by_activity": changes,
                    "activity_state_counts": {
                        str(span): {str(v): int((state == v).sum()) for v in (-1, 0, 1)}
                        for span, state in activity.items()
                    },
                },
                "boundary": "单次重建或码使用率不能单独证明码本容量不足",
            }
            return pred, panel
    finally:
        for module, training in states:
            module.training = training


def run_admission(manifest_path: Path, out_dir: Path) -> int:
    """读取冻结资产，运行真实 VQ-VAE，写可追溯三态结果。"""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {"version", "protocol", "model", "checkpoint", "cache_manifest", "clips"}
    if (
        not isinstance(manifest, dict)
        or not required.issubset(manifest)
        or not isinstance(manifest.get("protocol"), dict)
    ):
        raise ValueError("阶段 1 准入协议未完整冻结")
    protocol = manifest["protocol"]
    if (
        not isinstance(manifest["version"], str)
        or not manifest["version"].strip()
        or not isinstance(protocol.get("version"), str)
        or not protocol["version"].strip()
    ):
        raise ValueError("清单和协议版本必须冻结")
    if set(protocol) != {
        "version",
        "quality",
        "blink",
        "activity",
        "anchors",
        "anchor_channel_weights",
    }:
        raise ValueError("阶段 1 准入协议未完整冻结，须提供锚点通道权重")
    _anchor_weights(protocol)
    limits = protocol["blink"]
    if (
        not isinstance(limits, dict)
        or set(limits)
        != {
            "max_peak_error_frames",
            "max_amplitude_error",
            "max_closing_mae",
            "max_recovery_mae",
            "max_frame_mae",
            "max_false_closure_frames",
        }
        or any(
            isinstance(v, bool)
            or not isinstance(v, (float, int))
            or not math.isfinite(v)
            or v < 0
            for v in limits.values()
        )
    ):
        raise ValueError("阶段 1 眨眼协议未完整冻结")
    try:
        quality = QualityProtocol(**protocol["quality"])
    except (KeyError, TypeError) as exc:
        raise ValueError("质量协议未完整冻结") from exc
    _motion_references(protocol)
    sample_path = _asset(
        {"path": quality.sample_manifest, "sha256": quality.sample_sha256},
        "适用区间参照清单",
    )
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    if (
        not isinstance(sample, dict)
        or not isinstance(sample.get("sample_version"), str)
        or not sample["sample_version"].strip()
        or not isinstance(sample.get("clips"), list)
    ):
        raise ValueError("适用区间参照清单版本缺失")
    checkpoint = _asset(manifest["checkpoint"], "权重")
    cache_path = _asset(manifest["cache_manifest"], "缓存版本")
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    if (
        not isinstance(cache, dict)
        or cache.get("schema_version") != "vqvae-code-cache-v1"
        or not isinstance(cache.get("version"), str)
        or not cache["version"].strip()
        or not isinstance(cache.get("extraction_version"), str)
        or not cache["extraction_version"].strip()
        or cache.get("checkpoint_sha256") != file_sha256(checkpoint)
        or not isinstance(cache.get("clips"), dict)
    ):
        raise ValueError("缓存版本缺失或与 checkpoint 不匹配")
    model_config = OmegaConf.create(manifest["model"])
    if not isinstance(model_config, DictConfig):
        raise ValueError("模型配置必须是对象")
    model = VQVAE(model_config)
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    clips = manifest["clips"]
    if (
        not isinstance(clips, list)
        or not clips
        or any(
            not isinstance(c, dict)
            or not isinstance(c.get("clip_id"), str)
            or not c["clip_id"]
            for c in clips
        )
        or len({c["clip_id"] for c in clips}) != len(clips)
    ):
        raise ValueError("源片段清单为空或重复")
    sample_clips = sample["clips"]
    if (
        len(sample_clips) != len(clips)
        or any(not isinstance(c, dict) or "clip_id" not in c for c in sample_clips)
        or len({c["clip_id"] for c in sample_clips}) != len(clips)
    ):
        raise ValueError("适用区间清单不完整或重复")
    sample_by_id = {c["clip_id"]: c for c in sample_clips}
    if set(sample_by_id) != {c["clip_id"] for c in clips}:
        raise ValueError("适用区间与冻结清单不匹配")
    rows = []
    for clip in clips:
        clip_id = clip["clip_id"]
        gt_path = _asset(clip.get("ground_truth"), f"{clip_id} GT")
        blink_path = _asset(clip.get("blink_reference"), f"{clip_id} 眨眼参照")
        evidence_path = _asset(clip.get("evidence"), f"{clip_id} 缺失证据")
        codes_path = _asset(clip.get("codes"), f"{clip_id} 离散码缓存")
        sample_entry = sample_by_id[clip_id]
        sample_fingerprints = sample_entry.get("input_fingerprints")
        if (
            not isinstance(sample_fingerprints, dict)
            or sample_fingerprints.get("_blendshape.npy") != file_sha256(gt_path)
            or sample_fingerprints.get("evidence") != file_sha256(evidence_path)
        ):
            raise ValueError(f"{clip_id} 质量样本 GT 或证据指纹缺失或不一致")
        binding = cache["clips"].get(clip_id)
        if (
            not isinstance(binding, dict)
            or binding.get("ground_truth_sha256") != file_sha256(gt_path)
            or binding.get("codes_sha256") != file_sha256(codes_path)
        ):
            raise ValueError(f"{clip_id} 缓存版本缺失或来源不匹配")
        gt = np.load(gt_path, allow_pickle=False).astype(np.float32)
        if (
            gt.ndim != 2
            or gt.shape[1] != 52
            or not np.isfinite(gt).all()
            or len(gt) < 3
            or np.any((gt < 0) | (gt > 1))
        ):
            raise ValueError(f"{clip_id} GT 无效")
        from src.data.missing_evidence import evidence_path as expected_evidence_path

        if evidence_path != expected_evidence_path(gt_path):
            raise ValueError(f"{clip_id} 缺失证据 sidecar 路径不匹配")
        evidence = load_blendshape_evidence(
            gt_path,
            frame_count=len(gt),
            settings=MissingEvidenceSettings(unknown_policy="fail"),
            clip_id=clip_id,
        )
        evidence_raw = json.loads(evidence_path.read_text(encoding="utf-8"))
        if (
            not clip.get("evidence_rule_version")
            or evidence_raw.get("rule_version") != clip["evidence_rule_version"]
        ):
            raise ValueError(f"{clip_id} 缺失证据规则版本不匹配")
        reliable = np.array(
            [item == EvidenceStatus.RELIABLE for item in evidence.statuses]
        )
        source = load_blink_source_reference(
            blink_path, expected_clip_id=clip_id, frame_count=len(gt)
        )
        if source.rule_version != clip.get("blink_rule_version"):
            raise ValueError(f"{clip_id} 眨眼参照版本不匹配")
        rebuilt = build_blink_source_reference(
            clip_id=clip_id,
            sequence=gt,
            evidence_statuses=evidence.statuses,
            fps=source.fps,
            settings=BlinkDetectionSettings(
                close_threshold=source.close_threshold,
                pair_tolerance_frames=source.pair_tolerance_frames,
                plateau_atol=source.plateau_atol,
                source_start_known=source.source_start_known,
                source_end_known=source.source_end_known,
            ),
            rule_version=source.rule_version,
        )
        if rebuilt != source:
            raise ValueError(f"{clip_id} 眨眼参照与 GT 或证据不一致")
        if len(gt) % 3 or not reliable.any():
            reason = "source_tail_not_encoded" if len(gt) % 3 else "no_reliable_frames"
            rows.append(
                {
                    "clip_id": clip_id,
                    "quality": {
                        name: {
                            "status": "insufficient_evidence",
                            "units": 0,
                            "reason": reason,
                        }
                        for name in ("mouth", "blink", "static")
                    },
                    "unevaluated_tail_frames": len(gt) % 3,
                }
            )
            continue
        pred, panel = diagnose_reconstruction(model, gt, reliable, protocol)
        cached_codes = np.load(codes_path, allow_pickle=False)
        if cached_codes.shape != (len(gt) // 3,) or not np.array_equal(
            cached_codes, np.asarray(panel["selection"]["indices"])
        ):
            raise ValueError(f"{clip_id} 离散码缓存与权重及 GT 不一致")
        blink = _stage1_blink(gt, pred, source, reliable, limits)
        quality_result = evaluate_quality_source(
            gt,
            pred,
            reference=sample_entry,
            evidence=evidence.statuses,
            blink=None,
            protocol=quality,
        )
        quality_result["blink"] = blink
        rows.append(
            {
                "clip_id": clip_id,
                "quality": quality_result,
                "diagnostics": panel,
                "input_fingerprints": {
                    k: clip[k]["sha256"]
                    for k in ("ground_truth", "blink_reference", "evidence", "codes")
                },
            }
        )
    coverage = {}
    for name, requirement in quality.coverage().items():
        entries = [row["quality"][name] for row in rows]
        applicable = [item for item in entries if item["status"] in ("pass", "fail")]
        units = sum(item["units"] for item in applicable)
        failed = any(item["status"] == "fail" for item in entries)
        insufficient = (
            any(item["status"] == "insufficient_evidence" for item in entries)
            or len(applicable) < requirement["min_clips"]
            or units < requirement["min_units"]
        )
        coverage[name] = {
            "status": "fail"
            if failed
            else ("insufficient_evidence" if insufficient else "pass"),
            "clips": len(applicable),
            "units": units,
            "requirement": requirement,
        }
    status = (
        "fail"
        if any(v["status"] == "fail" for v in coverage.values())
        else (
            "insufficient_evidence"
            if any(v["status"] != "pass" for v in coverage.values())
            else "pass"
        )
    )
    report = {
        "status": status,
        "stage2_admitted": status == "pass",
        "manifest": manifest,
        "manifest_sha256": file_sha256(manifest_path),
        "checkpoint_sha256": file_sha256(checkpoint),
        "cache_manifest_sha256": file_sha256(cache_path),
        "cache_version": cache["version"],
        "cache_extraction_version": cache["extraction_version"],
        "sample_version": sample["sample_version"],
        "implementation": {
            "admission_sha256": file_sha256(Path(__file__)),
            "model_sha256": file_sha256(Path(__file__).parents[1] / "models/vq_vae.py"),
            "quality_sha256": file_sha256(
                Path(__file__).parent / "quality_evaluation.py"
            ),
            "activity_sha256": file_sha256(
                Path(__file__).parents[1] / "data/activity_references.py"
            ),
            "anchor_sha256": file_sha256(
                Path(__file__).parents[1] / "data/key_state_anchors.py"
            ),
            "blink_reference_sha256": file_sha256(
                Path(__file__).parents[1] / "data/blink_references.py"
            ),
            "torch_version": str(torch.__version__),
        },
        "protocol": protocol,
        "coverage": coverage,
        "clips": rows,
        "note": "能力检查不自动训练、修订、解冻或重提取缓存；单次重建不能证明码本容量不足。",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vqvae_admission.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return 0 if status == "pass" else 1
