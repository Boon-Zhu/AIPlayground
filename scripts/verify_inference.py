"""推理验收：分层抽样 → 双模式推理 → 指标阶梯 → 复核视频 → 报告。

见 docs/plans/inference-visualization-plan.md（决议 V-1…V-13）。

抽样（V-6/V-7）：按来源 etk / cncvs / cs2_video 分层，每层 ``--per-source`` 条，
固定 seed 保证可复现；排除 alignment 越界清单、preprocess 失败清单、六件套缺失、
时长越界（>30s 或 <0.5s）的片段。

两种验收模式（V-4）：
  - ``isolated``（主指标）：注入真值时间对齐信号与真值文本摘要 → 只测模型本身
  - ``end2end``（次指标）：走 ASRAligner + 确定性摘要 → 端到端误差

门禁（V-9）：契约违规 / 推理失败 / 主模型整体 MAE 未赢 copy-last 基线 → 退出码 1。

Usage:
    python scripts/verify_inference.py --dry-run          # 只看抽样清单
    python scripts/verify_inference.py --device cuda --dtype bfloat16
    python scripts/verify_inference.py --sources cs2_video --per-source 1 --no-videos
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import statistics
import subprocess
import sys
import time
import wave
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.api import (  # noqa: E402
    BlendshapeInference,
    InferenceRequest,
    codes_sha1,
    load_config,
    resolve_weights_path,
)
from src.inference.evaluation import (  # noqa: E402
    compute_metrics,
    constant_baseline,
    check_contract,
    copy_last_baseline,
    per_channel_mae,
    vqvae_roundtrip,
)
from src.inference.blink_evaluation import (
    BlinkEvaluationProtocol,
    evaluate_blink_source,
)  # noqa: E402
from src.data.fingerprints import file_sha256 as _sha256
from src.data.preprocess_lifecycle import LifecycleError, read_results
from src.data.blink_references import (  # noqa: E402
    BlinkSourceReference,
    BlinkWindowReference,
    blink_reference_path,
    build_blink_window_reference,
    load_blink_source_reference,
    unknown_blink_window_reference,
)
from src.data.missing_evidence import (  # noqa: E402
    EVIDENCE_SUFFIX,
    MissingEvidenceSettings,
    load_blendshape_evidence,
    long_gap_record,
)
from src.inference.quality_evaluation import (  # noqa: E402
    QualityProtocol,
    evaluate_quality_source,
)
from src.inference.visualize import (  # noqa: E402
    BLENDSHAPE_NAMES,
    plot_channel_ranking,
    plot_comparison,
    plot_error_vs_duration,
    plot_metric_distribution,
    render_comparison_video,
)
from src.models.vq_vae import VQVAE  # noqa: E402

logger = logging.getLogger("verify_inference")

#: 批次目录（preprocess 产物）
BATCHES: tuple[str, ...] = ("B1", "B2", "B3", "B4", "B5")
#: 来源分层（按 clip_id 前缀判定）
SOURCES: tuple[str, ...] = ("etk", "cncvs", "cs2_video")
#: 抽样默认值（V-7）
DEFAULT_SEED: int = 20261008
DEFAULT_PER_SOURCE: int = 15
#: 推理时长契约（I-4）与被排除的过短片段
MAX_DURATION_S: float = 30.0
MIN_DURATION_S: float = 0.5
#: 片段六件套
ARTIFACT_SUFFIXES: tuple[str, ...] = (
    "_blendshape.npy",
    "_vocals.wav",
    "_alignment.json",
    "_summary.json",
    "_video_status.json",
    "_audio_status.json",
)


# ---------------------------------------------------------------------------
# 抽样
# ---------------------------------------------------------------------------


# 历史冻结清单仍保留 sidecar 的原 SHA；新批次不依赖这些文件。
REQUIRED_PREPROCESS_SUFFIXES = ARTIFACT_SUFFIXES[:4]


@dataclass(frozen=True)
class ClipRef:
    """一个可验收片段的引用（V-6）。"""

    clip_id: str
    source: str
    batch: str
    processed_dir: Path
    raw_dir: Path
    duration_s: float

    def artifact(self, suffix: str) -> Path:
        """片段产物路径。"""
        return self.processed_dir / f"{self.clip_id}{suffix}"


@dataclass
class SampleResult:
    """抽样结果与排除计数（V-7）。"""

    selected: list[ClipRef] = field(default_factory=list)
    excluded: Counter[str] = field(default_factory=Counter)
    candidates: Counter[str] = field(default_factory=Counter)
    isolation_records: list[dict[str, Any]] = field(default_factory=list)


def source_of(clip_id: str) -> str:
    """按 clip_id 前缀判定来源；未知前缀返回 ``other``。"""
    for source in SOURCES:
        if clip_id.startswith(source):
            return source
    return "other"


def wav_duration(path: Path) -> float:
    """读取 WAV 时长（秒）。"""
    with wave.open(str(path)) as handle:
        rate = handle.getframerate()
        return handle.getnframes() / rate if rate else 0.0


def load_preprocess_results(
    processed_root: Path, batches: Iterable[str]
) -> dict[str, Any]:
    """仅通过生命周期模块读取批次结果；未迁移/损坏记录保持不可用。"""
    results: dict[str, Any] = {}
    for batch in batches:
        if not (processed_root / batch).is_dir():
            continue
        try:
            results[batch] = read_results(processed_root / batch)
        except LifecycleError as exc:
            logger.warning("%s: 预处理结果不可用: %s", batch, exc)
            results[batch] = None
    return results


def load_overrun_ids(quality_path: Path) -> set[str]:
    """读取 alignment 越界排除清单（data/quality/alignment-overrun.json）。"""
    if not quality_path.is_file():
        return set()
    payload = json.loads(quality_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        entries = payload.get("clip_ids") or payload.get("clips") or []
    else:
        entries = payload
    ids: set[str] = set()
    for entry in entries:
        if isinstance(entry, str):
            ids.add(entry)
        elif isinstance(entry, dict) and "clip_id" in entry:
            ids.add(str(entry["clip_id"]))
    return ids


def collect_clips(
    processed_root: Path,
    batches: Sequence[str] = BATCHES,
    *,
    raw_root: Path | None = None,
    failure_ids: set[str] | None = None,
    overrun_ids: set[str] | None = None,
    long_gap_frames: int | None = None,
    clip_ids: set[str] | None = None,
) -> SampleResult:
    """扫描 ``data/processed`` 并按排除规则收集候选片段。"""
    result = SampleResult()
    failed = failure_ids if failure_ids is not None else set()
    batch_results = load_preprocess_results(processed_root, batches)
    overrun = overrun_ids if overrun_ids is not None else set()
    raw_base = raw_root if raw_root is not None else Path("data/raw_shards")

    for batch in batches:
        batch_dir = processed_root / batch
        if not batch_dir.is_dir():
            continue
        for clip_dir in sorted(
            p for p in batch_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
        ):
            clip_id = clip_dir.name
            if clip_ids is not None and clip_id not in clip_ids:
                continue
            source = source_of(clip_id)
            if source == "other":
                result.excluded["未知来源"] += 1
                continue
            lifecycle_batch = batch_results.get(batch)
            lifecycle_result = (
                lifecycle_batch.get(clip_id) if lifecycle_batch is not None else None
            )
            if lifecycle_result is None or lifecycle_result.outcome != "success":
                result.excluded["预处理未确认成功"] += 1
                continue
            if clip_id in failed:
                result.excluded["已登记失败"] += 1
                continue
            if clip_id in overrun:
                result.excluded["alignment 越界清单"] += 1
                continue
            missing = [
                suffix
                for suffix in REQUIRED_PREPROCESS_SUFFIXES
                if not (clip_dir / f"{clip_id}{suffix}").is_file()
            ]
            if missing:
                result.excluded["预处理产物缺失"] += 1
                continue
            if long_gap_frames is not None:
                blendshape_path = clip_dir / f"{clip_id}_blendshape.npy"
                frame_count = int(np.load(blendshape_path, mmap_mode="r").shape[0])
                evidence = load_blendshape_evidence(
                    blendshape_path,
                    frame_count=frame_count,
                    settings=MissingEvidenceSettings(
                        enabled=True,
                        long_gap_frames=long_gap_frames,
                        unknown_policy="mask",
                    ),
                    clip_id=clip_id,
                )
                isolation = long_gap_record(
                    evidence,
                    clip_id=clip_id,
                    threshold_frames=long_gap_frames,
                )
                if isolation is not None:
                    result.excluded["长缺失隔离"] += 1
                    result.isolation_records.append(isolation.to_dict())
                    continue
            duration = wav_duration(clip_dir / f"{clip_id}_vocals.wav")
            if duration > MAX_DURATION_S or duration < MIN_DURATION_S:
                result.excluded["时长越界"] += 1
                continue
            result.candidates[source] += 1
            result.selected.append(
                ClipRef(
                    clip_id=clip_id,
                    source=source,
                    batch=batch,
                    processed_dir=clip_dir,
                    raw_dir=raw_base / batch / clip_id,
                    duration_s=duration,
                )
            )
    return result


def sample_clips(
    candidates: Sequence[ClipRef],
    per_source: int,
    seed: int = DEFAULT_SEED,
    sources: Sequence[str] = SOURCES,
) -> list[ClipRef]:
    """按来源分层随机抽样（固定 seed → 确定性、可复现）。"""
    rng = random.Random(seed)
    picked: list[ClipRef] = []
    for source in sources:
        pool = sorted(
            (clip for clip in candidates if clip.source == source),
            key=lambda clip: clip.clip_id,
        )
        if not pool:
            continue
        count = min(per_source, len(pool))
        picked.extend(rng.sample(pool, count))
    return sorted(picked, key=lambda clip: (clip.source, clip.clip_id))


# ---------------------------------------------------------------------------
# 推理与指标
# ---------------------------------------------------------------------------


def build_requests(clip: ClipRef) -> tuple[InferenceRequest, InferenceRequest]:
    """构造两种模式的推理请求（V-4）。

    ``isolated`` 注入真值时间对齐信号与真值文本摘要；``end2end`` 只给当前台词与
    对话上下文/角色概述，由推理 API 自行对齐与装配摘要。
    """
    transcript = (clip.raw_dir / "transcript.txt").read_text(encoding="utf-8").strip()
    context_path = clip.raw_dir / "context.json"
    dialogue_context = ""
    character_overview: dict[str, Any] | str = ""
    if context_path.is_file():
        context = json.loads(context_path.read_text(encoding="utf-8"))
        dialogue_context = str(context.get("dialogue_context", "") or "")
        character_overview = context.get("character_overview", "") or ""
    alignment = json.loads(clip.artifact("_alignment.json").read_text(encoding="utf-8"))
    summary = json.loads(clip.artifact("_summary.json").read_text(encoding="utf-8"))
    audio = clip.artifact("_vocals.wav")

    isolated = InferenceRequest(
        audio=audio,
        current_line=transcript,
        dialogue_context=dialogue_context,
        character_overview=character_overview,
        summary=summary,
        alignment=alignment,
    )
    end2end = InferenceRequest(
        audio=audio,
        current_line=transcript,
        dialogue_context=dialogue_context,
        character_overview=character_overview,
    )
    return isolated, end2end


def load_vqvae(cfg: Any, device: str = "cpu") -> VQVAE:
    """加载 VQ-VAE（用于「解码器天花板」基线）。"""
    import torch

    inference_cfg = cfg.pipeline.inference
    weights_dir = str(inference_cfg.get("weights_dir", "checkpoints/full"))
    checkpoint = resolve_weights_path(
        inference_cfg.get("vqvae_checkpoint"), weights_dir, "vqvae/vqvae_final.pt"
    )
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"VQ-VAE 权重不存在: {checkpoint}")
    vqvae = VQVAE(cfg.model)
    vqvae.load_state_dict(
        torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True
    )
    vqvae = vqvae.to(device)
    vqvae.eval()
    return vqvae


def _sha1(path: Path) -> str:
    """文件 SHA1（权重指纹，V-11）。"""
    import hashlib

    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_fingerprints(clip: ClipRef) -> dict[str, str | None]:
    """冻结每个推理和评价消费输入，缺失文件显式记录。"""
    paths = {suffix: clip.artifact(suffix) for suffix in ARTIFACT_SUFFIXES}
    paths["evidence"] = clip.processed_dir / f"{clip.clip_id}{EVIDENCE_SUFFIX}"
    paths["blink_reference"] = blink_reference_path(clip.artifact("_blendshape.npy"))
    paths["transcript"] = clip.raw_dir / "transcript.txt"
    paths["context"] = clip.raw_dir / "context.json"
    return {
        name: _sha256(path) if path.is_file() else None for name, path in paths.items()
    }


def audit_frozen_sample(
    outcomes: Sequence[ClipOutcome],
    manifest: Mapping[str, Any],
    manifest_text: str,
    protocol: QualityProtocol,
) -> list[str]:
    """可在 report-only 重算清单与每个实际输入的冻结关系。"""
    reasons: list[str] = []
    try:
        if not isinstance(manifest, Mapping) or not isinstance(manifest_text, str):
            raise ValueError("清单或其快照类型无效")
        if (
            hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
            != protocol.sample_sha256
        ):
            raise ValueError("清单 SHA256 不匹配")
        if json.loads(manifest_text) != manifest:
            raise ValueError("清单快照不一致")
        if (
            not isinstance(manifest.get("sample_version"), str)
            or not manifest["sample_version"]
        ):
            raise ValueError("清单版本缺失")
        entries = manifest["clips"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("清单为空")
        ids = [entry["clip_id"] for entry in entries]
        if (
            len(ids) != len(set(ids))
            or len(outcomes) != len(ids)
            or set(ids) != {outcome.clip_id for outcome in outcomes}
        ):
            raise ValueError("清单与源片段集合不一致或重复")
        by_id = {entry["clip_id"]: entry for entry in entries}
        for outcome in outcomes:
            entry = by_id[outcome.clip_id]
            if (
                not entry.get("evidence_version")
                or entry.get("input_fingerprints") != outcome.input_fingerprints
            ):
                reasons.append(f"{outcome.clip_id}: 冻结输入指纹或适用帧证据版本不匹配")
            contract_version = manifest.get("preprocess_contract_version", 1)
            if type(contract_version) is not int or contract_version not in (1, 2):
                raise ValueError("预处理输入契约版本不支持")
            artifacts = (
                ARTIFACT_SUFFIXES
                if contract_version == 1
                else REQUIRED_PREPROCESS_SUFFIXES
            )
            required = (*artifacts, "evidence", "blink_reference", "transcript")
            if any(not outcome.input_fingerprints.get(key) for key in required):
                reasons.append(f"{outcome.clip_id}: 必需输入或证据缺失")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        reasons.append(f"冻结样本清单无效: {exc}")
    return reasons


def _git_commit() -> str:
    """当前提交（复现信息）。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:  # pragma: no cover - 环境缺少 git 时降级
        return "unknown"


@dataclass
class ClipOutcome:
    """单个片段的验收记录。"""

    clip_id: str
    source: str
    duration_s: float
    frames_gt: int
    frames_pred: int
    metrics: dict[str, dict[str, float]]
    violations: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    codes_sha1: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)
    channel_mae: list[tuple[str, float]] = field(default_factory=list)
    video: str | None = None
    blink_reference: dict[str, Any] = field(default_factory=dict)
    blink_event_score: float | None = None
    blink_evaluation: dict[str, Any] = field(default_factory=dict)
    quality: dict[str, Any] = field(default_factory=dict)
    input_fingerprints: dict[str, str | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转成可 JSON 序列化的字典。"""
        return {
            "clip_id": self.clip_id,
            "source": self.source,
            "duration_s": round(self.duration_s, 4),
            "frames_ground_truth": self.frames_gt,
            "frames_prediction": self.frames_pred,
            "metrics": self.metrics,
            "violations": self.violations,
            "errors": self.errors,
            "warnings": self.warnings,
            "codes_sha1": self.codes_sha1,
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
            "worst_channels": [
                {"channel": name, "mae": round(value, 5)}
                for name, value in self.channel_mae
            ],
            "video": self.video,
            "blink_reference": self.blink_reference,
            "blink_reference_scope": "diagnostic_window_not_formal_denominator",
            "blink_event_score": self.blink_event_score,
            "blink_evaluation": self.blink_evaluation,
            "quality": self.quality,
            "input_fingerprints": self.input_fingerprints,
        }


def evaluate_clip(
    clip: ClipRef,
    engine: BlendshapeInference,
    vqvae: VQVAE,
    *,
    video_source: str,
    out_dir: Path,
    make_video: bool,
    blink_protocol: BlinkEvaluationProtocol | None = None,
    quality_protocol: QualityProtocol | None = None,
    quality_reference: Mapping[str, Any] | None = None,
) -> ClipOutcome:
    """跑单片段两种模式的推理、指标阶梯与复核视频。"""
    ground_truth = np.load(clip.artifact("_blendshape.npy")).astype(np.float32)
    blink_reference = _clip_blink_reference(
        clip, frame_count=int(ground_truth.shape[0])
    )
    isolated_request, end2end_request = build_requests(clip)
    outcome = ClipOutcome(
        clip_id=clip.clip_id,
        source=clip.source,
        duration_s=clip.duration_s,
        frames_gt=int(ground_truth.shape[0]),
        frames_pred=0,
        metrics={},
        blink_reference=blink_reference.to_dict(),
        input_fingerprints=input_fingerprints(clip),
    )

    predictions: dict[str, np.ndarray] = {}
    results: dict[str, Any] = {}
    for mode, request in (("isolated", isolated_request), ("end2end", end2end_request)):
        try:
            result = engine.infer(request)
            prediction = np.asarray(result.blendshape)
            violations = check_contract(ground_truth, prediction)
        except Exception as exc:
            outcome.errors.append(f"{mode}: {type(exc).__name__}: {exc}")
            continue
        if violations:
            outcome.violations.extend(f"{mode}: {item}" for item in violations)
            continue
        predictions[mode] = prediction
        results[mode] = result

    if not predictions:
        return outcome

    primary = predictions.get("isolated", next(iter(predictions.values())))
    primary_mode = "isolated" if "isolated" in predictions else next(iter(predictions))
    primary_result = results[primary_mode]
    outcome.frames_pred = int(primary.shape[0])
    blink_source: BlinkSourceReference | None = None
    blink_statuses: tuple[Any, ...] | None = None
    if blink_protocol is not None:
        blend_path = clip.artifact("_blendshape.npy")
        source_path = blink_reference_path(blend_path)
        if source_path.is_file():
            source = load_blink_source_reference(
                source_path,
                expected_clip_id=clip.clip_id,
                frame_count=len(ground_truth),
                blendshape_path=blend_path,
            )
            evidence = load_blendshape_evidence(
                blend_path,
                frame_count=len(ground_truth),
                settings=MissingEvidenceSettings(enabled=True, unknown_policy="mask"),
                clip_id=clip.clip_id,
            )
            blink_source = source
            blink_statuses = evidence.statuses
            outcome.blink_evaluation = evaluate_blink_source(
                ground_truth,
                primary,
                source=source,
                evidence_statuses=evidence.statuses,
                protocol=blink_protocol,
            )
        else:
            outcome.blink_evaluation = {
                "status": "insufficient_evidence",
                "reason": "missing_reference",
            }
    else:
        outcome.blink_evaluation = {
            "status": "insufficient_evidence",
            "reason": "protocol_not_frozen",
        }
    outcome.warnings.extend(list(primary_result.warnings))
    outcome.codes_sha1 = codes_sha1(primary_result.codes)
    outcome.timings_ms = dict(primary_result.timings_ms)

    ladder: dict[str, np.ndarray] = {
        "zero": constant_baseline(ground_truth, mode="zero"),
        "mean": constant_baseline(ground_truth, mode="mean"),
        "copy_last": copy_last_baseline(ground_truth),
    }
    try:
        roundtrip = vqvae_roundtrip(ground_truth, vqvae)
        violations = check_contract(ground_truth, roundtrip)
        if violations:
            outcome.violations.extend(f"vqvae_roundtrip: {item}" for item in violations)
        else:
            ladder["vqvae_roundtrip"] = roundtrip
    except Exception as exc:
        outcome.warnings.append(f"VQ-VAE 往返基线失败: {exc}")
    ladder.update(predictions)

    if (
        blink_protocol is not None
        and blink_source is not None
        and blink_statuses is not None
    ):
        stage2_result = outcome.blink_evaluation.get("stage2")
        if isinstance(stage2_result, dict):
            stage2_result["trajectory"] = primary_mode
        if "vqvae_roundtrip" in ladder:
            reconstruction = evaluate_blink_source(
                ground_truth,
                ladder["vqvae_roundtrip"],
                source=blink_source,
                evidence_statuses=blink_statuses,
                protocol=blink_protocol,
            )
            stage1_result = reconstruction.get("stage1")
            if isinstance(stage1_result, dict):
                stage1_result["trajectory"] = "vqvae_roundtrip"
                outcome.blink_evaluation["stage1"] = stage1_result
            else:
                outcome.blink_evaluation["stage1"] = {
                    "trajectory": "vqvae_roundtrip",
                    "status": "insufficient_evidence",
                    "reason": reconstruction.get("reason"),
                }
        else:
            outcome.blink_evaluation["stage1"] = {
                "trajectory": "vqvae_roundtrip",
                "status": "insufficient_evidence",
                "reason": "roundtrip_unavailable",
            }

    if quality_protocol is not None and quality_reference is not None:
        if primary_mode != quality_protocol.generation_mode:
            outcome.errors.append("quality: frozen generation mode unavailable")
        else:
            evidence = load_blendshape_evidence(
                clip.artifact("_blendshape.npy"),
                frame_count=len(ground_truth),
                settings=MissingEvidenceSettings(enabled=True, unknown_policy="mask"),
                clip_id=clip.clip_id,
            )
            outcome.quality = evaluate_quality_source(
                ground_truth,
                primary,
                reference=quality_reference,
                evidence=evidence.statuses,
                blink=outcome.blink_evaluation,
                protocol=quality_protocol,
            )

    for name, prediction in ladder.items():
        metrics = compute_metrics(ground_truth, prediction)
        outcome.metrics[name] = dict(metrics.to_dict())
    outcome.channel_mae = per_channel_mae(ground_truth, primary, BLENDSHAPE_NAMES)
    plot_comparison(
        ground_truth,
        primary,
        out_dir / "figures" / "clips" / f"{clip.clip_id}.png",
        title=clip.clip_id,
    )

    if make_video and video_source != "none":
        target = (
            primary
            if video_source != "end2end"
            else predictions.get("end2end", primary)
        )
        video_path = out_dir / "videos" / f"{clip.clip_id}.mp4"
        video = render_comparison_video(
            ground_truth,
            target,
            output_path=video_path,
            audio_path=clip.artifact("_vocals.wav"),
            source_video=(clip.raw_dir / "video.mp4")
            if (clip.raw_dir / "video.mp4").is_file()
            else None,
            caption=isolated_request.current_line,
            words=isolated_request.alignment,
        )
        outcome.video = str(video)
    return outcome


def _clip_blink_reference(clip: ClipRef, *, frame_count: int) -> BlinkWindowReference:
    """读取片段验收用的源片段三态参照；硬事件指标由票 09 后续接入。"""
    blendshape_path = clip.artifact("_blendshape.npy")
    path = blink_reference_path(blendshape_path)
    if not path.is_file():
        return unknown_blink_window_reference(
            clip_id=clip.clip_id,
            start_frame=0,
            end_frame=frame_count,
        )
    source = load_blink_source_reference(
        path,
        expected_clip_id=clip.clip_id,
        frame_count=frame_count,
        blendshape_path=blendshape_path,
    )
    evidence = load_blendshape_evidence(
        blendshape_path,
        frame_count=frame_count,
        settings=MissingEvidenceSettings(enabled=True, unknown_policy="mask"),
        clip_id=clip.clip_id,
    )
    return build_blink_window_reference(
        source,
        evidence_statuses=evidence.statuses,
        start_frame=0,
        end_frame=frame_count,
    )


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    """均值（空序列返回 nan）。"""
    return float(statistics.fmean(values)) if values else float("nan")


def _fmt(value: float, digits: int = 4) -> str:
    """数字格式化（nan 显示为 ``-``）。"""
    return "-" if value != value else f"{value:.{digits}f}"


def summarize_ladder(outcomes: Sequence[ClipOutcome]) -> dict[str, dict[str, float]]:
    """按基线/模式汇总指标（均值为跨片段平均）。"""
    keys = sorted({name for outcome in outcomes for name in outcome.metrics})
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        maes = [o.metrics[key]["mae"] for o in outcomes if key in o.metrics]
        mses = [o.metrics[key]["mse"] for o in outcomes if key in o.metrics]
        velocities = [
            o.metrics[key]["velocity_mae"] for o in outcomes if key in o.metrics
        ]
        summary[key] = {
            "clips": float(len(maes)),
            "mae_mean": _mean(maes),
            "mae_median": float(statistics.median(maes)) if maes else float("nan"),
            "mse_mean": _mean(mses),
            "velocity_mae_mean": _mean(velocities),
        }
    return summary


def load_outcomes(metrics_path: Path) -> tuple[list[ClipOutcome], dict[str, Any]]:
    """从 ``metrics.json`` 还原片段记录与元信息（供 ``--report-only`` 重建报告）。"""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    outcomes: list[ClipOutcome] = []
    for entry in payload.get("clips", []):
        outcomes.append(
            ClipOutcome(
                clip_id=str(entry["clip_id"]),
                source=str(entry["source"]),
                duration_s=float(entry["duration_s"]),
                frames_gt=int(entry["frames_ground_truth"]),
                frames_pred=int(entry["frames_prediction"]),
                metrics={
                    str(name): {k: float(v) for k, v in values.items()}
                    for name, values in entry["metrics"].items()
                },
                violations=list(entry.get("violations", [])),
                errors=list(entry.get("errors", [])),
                warnings=list(entry.get("warnings", [])),
                codes_sha1=str(entry.get("codes_sha1", "")),
                timings_ms={
                    str(name): float(value)
                    for name, value in (entry.get("timings_ms") or {}).items()
                },
                channel_mae=[
                    (str(item["channel"]), float(item["mae"]))
                    for item in entry.get("worst_channels", [])
                ],
                video=entry.get("video"),
                blink_reference=dict(entry.get("blink_reference") or {}),
                blink_evaluation=dict(entry.get("blink_evaluation") or {}),
                quality=dict(entry.get("quality") or {}),
                input_fingerprints=dict(entry.get("input_fingerprints") or {}),
                blink_event_score=(
                    None
                    if entry.get("blink_event_score") is None
                    else float(entry["blink_event_score"])
                ),
            )
        )
    return outcomes, payload


def aggregate_channel_mae(
    outcomes: Sequence[ClipOutcome],
) -> list[tuple[str, float]]:
    """跨片段平均的逐通道 MAE 排名（降序）。"""
    totals: dict[str, list[float]] = {}
    for outcome in outcomes:
        for name, value in outcome.channel_mae:
            totals.setdefault(name, []).append(value)
    ranking = [(name, _mean(values)) for name, values in totals.items()]
    return sorted(ranking, key=lambda item: item[1], reverse=True)


def summarize_quality_coverage(outcomes: Sequence[ClipOutcome]) -> dict[str, Any]:
    """按源片段统计覆盖；失败独立保留，不按平均抵消。"""
    summary: dict[str, Any] = {}
    for capability in ("mouth", "blink", "static"):
        counts: Counter[str] = Counter()
        units = 0
        for outcome in outcomes:
            result = outcome.quality.get(capability, {})
            status = str(result.get("status", "insufficient_evidence"))
            counts[status] += 1
            if status in ("pass", "fail"):
                units += int(result.get("units", 0))
        summary[capability] = {"clips_by_status": dict(counts), "units": units}
    return summary


def build_report(
    outcomes: Sequence[ClipOutcome],
    ladder: dict[str, dict[str, float]],
    ranking: Sequence[tuple[str, float]],
    meta: dict[str, Any],
    excluded: Counter[str],
    out_dir: Path,
    gate_ok: bool,
    gate_reasons: Sequence[str],
) -> str:
    """生成验收报告 Markdown（V-12）。"""
    lines: list[str] = []
    lines.append(f"# 推理验收报告（{meta['date']}）")
    lines.append("")
    lines.append(
        "> 抽样分层、双模式口径与门禁定义见 "
        "[inference-visualization-plan.md](../plans/inference-visualization-plan.md)。"
    )
    lines.append("")
    lines.append("## 一、结论")
    lines.append("")
    lines.append(
        f"- 门禁：**{'通过' if gate_ok else '不通过'}**"
        + ("（" + "；".join(gate_reasons) + "）" if gate_reasons else "")
    )
    lines.append("- 独立 free 质量（逐源片段；not_applicable 不计覆盖）：")
    lines.append(
        f"- 集合覆盖：`{json.dumps(summarize_quality_coverage(outcomes), ensure_ascii=False, sort_keys=True)}`。"
    )
    for outcome in outcomes:
        for capability in ("mouth", "blink", "static"):
            result = outcome.quality.get(
                capability, {"status": "insufficient_evidence", "reason": "missing"}
            )
            lines.append(
                f"  - `{outcome.clip_id}` {capability}: `{json.dumps(result, ensure_ascii=False, sort_keys=True)}`"
            )
    lines.append(
        "- 训练 loss：未由本入口评价；教师强制：未由本入口评价；free 生成：见上述独立结果。"
    )
    lines.append(
        f"- 冻结协议与样本版本：`{json.dumps(meta.get('quality_protocol'), ensure_ascii=False, sort_keys=True)}`；`{meta.get('sample_version', '未冻结')}`。"
    )
    lines.append(
        "- 眨眼正式分母为源片段；窗口参照仅为诊断，不进入正式事件分母。逐通道动作诊断及输入指纹见 metrics.json。"
    )
    lines.append(
        f"- 片段数：{len(outcomes)}（"
        + "、".join(
            f"{source} {count}"
            for source, count in sorted(Counter(o.source for o in outcomes).items())
        )
        + "）"
    )
    blink_states: Counter[str] = Counter()
    for outcome in outcomes:
        for eye in ("left", "right"):
            state = (
                outcome.blink_reference.get(eye, {}).get("state")
                if outcome.blink_reference
                else None
            )
            blink_states[str(state or "missing")] += 1
    lines.append(
        "- 眨眼参照三态："
        + "、".join(f"{state} {count}" for state, count in sorted(blink_states.items()))
        + (
            "；硬事件评分：已按显式协议生成"
            if any(o.blink_evaluation.get("status") == "evaluated" for o in outcomes)
            else "；硬事件评分：未生成（无正式冻结协议或证据不足）"
        )
    )
    lines.append("- 三项质量能力须分别通过；缺少证据不构成通过。")
    lines.append(
        "- 眨眼阶段 1 使用 VQ-VAE 往返重建的原时间轨迹；阶段 2 使用生成器所选模式的事件轨迹，具体模式见片段记录。"
    )
    evaluation_states = Counter(
        o.blink_evaluation.get("status", "not_available") for o in outcomes
    )
    lines.append(
        "- 眨眼硬事件证据状态："
        + "、".join(
            f"{state} {count}" for state, count in sorted(evaluation_states.items())
        )
    )
    isolated = ladder.get("isolated", {})
    copy_last = ladder.get("copy_last", {})
    lines.append(
        "- 主指标（模型隔离）：MAE 均值 "
        f"{_fmt(isolated.get('mae_mean', float('nan')))}"
        f"、中位 {_fmt(isolated.get('mae_median', float('nan')))}"
        f"、MSE 均值 {_fmt(isolated.get('mse_mean', float('nan')))}"
    )
    lines.append(
        f"- 对照：copy-last MAE 均值 {_fmt(copy_last.get('mae_mean', float('nan')))}"
        f"、VQ-VAE 往返上界 {_fmt(ladder.get('vqvae_roundtrip', {}).get('mae_mean', float('nan')))}"
        f"、端到端模式 {_fmt(ladder.get('end2end', {}).get('mae_mean', float('nan')))}"
    )
    main_mae = isolated.get("mae_mean", float("nan"))
    conclusions: list[str] = []
    for name, label in (
        ("mean", "逐通道均值常数"),
        ("copy_last", "copy-last"),
    ):
        reference = ladder.get(name, {}).get("mae_mean", float("nan"))
        if reference == reference and main_mae == main_mae and main_mae > reference:
            conclusions.append(f"劣于{label} {_fmt(reference)}")
    if main_mae == main_mae and ladder.get("vqvae_roundtrip"):
        upper = ladder["vqvae_roundtrip"].get("mae_mean", float("nan"))
        if upper and upper == upper and upper > 0:
            conclusions.append(
                f"距离解码器天花板（VQ-VAE 往返 {_fmt(upper)}）{main_mae / upper:.1f}×"
            )
    if conclusions:
        lines.append(f"- 主要发现：主模型{'、'.join(conclusions)}")
    lines.append("")
    lines.append("## 二、指标阶梯（跨片段均值）")
    lines.append("")
    lines.append("| 序列 | 片段数 | MAE 均值 | MAE 中位 | MSE 均值 | velocity MAE |")
    lines.append("|---|---|---|---|---|---|")
    order = [
        "zero",
        "mean",
        "copy_last",
        "vqvae_roundtrip",
        "isolated",
        "end2end",
    ]
    for key in order:
        if key not in ladder:
            continue
        row = ladder[key]
        lines.append(
            f"| {key} | {int(row.get('clips', 0))} | {_fmt(row.get('mae_mean', float('nan')))} | "
            f"{_fmt(row.get('mae_median', float('nan')))} | "
            f"{_fmt(row.get('mse_mean', float('nan')))} | "
            f"{_fmt(row.get('velocity_mae_mean', float('nan')))} |"
        )
    for key in sorted(set(ladder) - set(order)):
        row = ladder[key]
        lines.append(
            f"| {key} | {int(row.get('clips', 0))} | {_fmt(row.get('mae_mean', float('nan')))} | "
            f"{_fmt(row.get('mae_median', float('nan')))} | "
            f"{_fmt(row.get('mse_mean', float('nan')))} | "
            f"{_fmt(row.get('velocity_mae_mean', float('nan')))} |"
        )
    lines.append("")
    lines.append("## 三、分层结果（主指标）")
    lines.append("")
    lines.append("| 来源 | 片段数 | MAE 均值 | 时长均值(s) |")
    lines.append("|---|---|---|---|")
    for source in sorted({o.source for o in outcomes}):
        rows = [o for o in outcomes if o.source == source]
        maes = [o.metrics["isolated"]["mae"] for o in rows if "isolated" in o.metrics]
        lines.append(
            f"| {source} | {len(rows)} | {_fmt(_mean(maes))} | "
            f"{_fmt(_mean([o.duration_s for o in rows]), 2)} |"
        )
    lines.append("")
    lines.append("## 四、最差通道（跨片段平均）")
    lines.append("")
    lines.append("| 通道 | 平均 MAE |")
    lines.append("|---|---|")
    for name, value in list(ranking)[:10]:
        lines.append(f"| {name} | {_fmt(value, 5)} |")
    lines.append("")
    lines.append("## 五、违规、失败与最差片段")
    lines.append("")
    violations = [o for o in outcomes if o.violations]
    errors = [o for o in outcomes if o.errors]
    lines.append(f"- 契约违规：{len(violations)} 条")
    for outcome in violations[:10]:
        lines.append(f"  - `{outcome.clip_id}`：{'；'.join(outcome.violations)}")
    lines.append(f"- 推理失败：{len(errors)} 条")
    for outcome in errors[:10]:
        lines.append(f"  - `{outcome.clip_id}`：{'；'.join(outcome.errors)}")
    scored = [o for o in outcomes if "isolated" in o.metrics]
    lines.append("")
    lines.append(
        "最差片段（按主指标 MAE 降序，最多 10 条；复核视频在产物目录 `videos/` 下）："
    )
    lines.append("")
    lines.append("| 片段 | 来源 | 时长(s) | MAE |")
    lines.append("|---|---|---|---|")
    for outcome in sorted(
        scored, key=lambda item: item.metrics["isolated"]["mae"], reverse=True
    )[:10]:
        lines.append(
            f"| `{outcome.clip_id}` | {outcome.source} | {outcome.duration_s:.2f} | "
            f"{outcome.metrics['isolated']['mae']:.4f} |"
        )
    lines.append("")
    lines.append("## 六、人工复核指引")
    lines.append("")
    lines.append(
        f"- 复核视频目录：`{out_dir / 'videos'}`（左侧原视频、右侧真值/预测热力图与关键通道曲线）"
    )
    lines.append(
        "- 看什么：口型是否随语音开合、表情强度是否合理、有无整段不动或异常抖动"
    )
    lines.append("")
    lines.append("## 七、环境与复现信息")
    lines.append("")
    lines.append(f"- 日期：{meta['date']}｜git commit：`{meta['commit']}`")
    lines.append(
        f"- 设备/精度：{meta['device']} / {meta['dtype']}｜抽样 seed：{meta['seed']}"
        f"｜每来源 {meta['per_source']} 条"
    )
    lines.append(
        f"- VQ-VAE 权重 SHA1：`{meta['vqvae_sha1']}`｜主模型权重 SHA1：`{meta['generator_sha1']}`"
    )
    lines.append(
        "- 排除计数："
        + "、".join(f"{key} {value}" for key, value in sorted(excluded.items()))
    )
    lines.append("")
    lines.append("## 八、已知限制")
    lines.append("")
    lines.append(
        "- 当前模型受 VQ-VAE 离散化瓶颈限制（见云端全量训练报告 §5.3），本报告只给证据不做调优。"
    )
    lines.append("- 仅按来源分层抽样，未做时长分层与边界场景专项（留 v0.2）。")
    lines.append("- 复核视频仅内部研究使用，不对外发布。")
    lines.append("")
    return "\n".join(lines)


def gate_reasons(
    outcomes: Sequence[ClipOutcome],
    ladder: Mapping[str, Mapping[str, float]],
    *,
    quality_coverage: Mapping[str, Any] | None = None,
) -> list[str]:
    """门禁判定（V-9）：契约违规 / 推理失败 / 主模型未赢 copy-last 基线。

    Returns:
        违规原因列表；空列表表示门禁通过。
    """
    reasons: list[str] = []
    if not outcomes:
        reasons.append("空样本：证据不足")
    if len({outcome.clip_id for outcome in outcomes}) != len(outcomes):
        reasons.append("重复源片段：不能计入正式分母")
    for capability in ("mouth", "blink", "static"):
        requirement = (quality_coverage or {}).get(capability)
        if not isinstance(requirement, Mapping):
            reasons.append(f"{capability}: 覆盖协议未冻结")
            continue
        applicable = []
        for outcome in outcomes:
            result = outcome.quality.get(capability, {})
            status = result.get("status", "insufficient_evidence")
            if status not in ("pass", "not_applicable"):
                reasons.append(f"{outcome.clip_id}: {capability} {status}")
            if status in ("pass", "fail"):
                applicable.append(result)
        units = sum(int(item.get("units", 0)) for item in applicable)
        if len(applicable) < int(requirement["min_clips"]) or units < int(
            requirement["min_units"]
        ):
            reasons.append(
                f"{capability}: 覆盖不足 clips={len(applicable)} units={units}"
            )
    for outcome in outcomes:
        for name in (
            "zero",
            "mean",
            "copy_last",
            "vqvae_roundtrip",
            "isolated",
            "end2end",
        ):
            if name not in outcome.metrics:
                reasons.append(f"{outcome.clip_id}: 基线或生成模式 {name} 缺失")
    error_count = sum(len(outcome.errors) for outcome in outcomes)
    violation_count = sum(len(outcome.violations) for outcome in outcomes)
    if error_count:
        reasons.append(f"{error_count} 条推理失败")
    if violation_count:
        reasons.append(f"{violation_count} 项契约违规")
    main_mae = ladder.get("isolated", {}).get("mae_mean", float("nan"))
    copy_last_mae = ladder.get("copy_last", {}).get("mae_mean", float("nan"))
    if not (main_mae < copy_last_mae):
        reasons.append(
            f"主模型 MAE {_fmt(main_mae)} 未优于 copy-last {_fmt(copy_last_mae)}"
        )
    return reasons


def rebuild_report(out_dir: Path, report_path: Path | None) -> int:
    """``--report-only``：从既有 ``metrics.json`` / ``sampling.json`` 重新生成报告。

    Returns:
        门禁结论对应的退出码（0 通过 / 1 不通过）。
    """
    metrics_path = out_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"缺少 {metrics_path}，无法重建报告")
    outcomes, payload = load_outcomes(metrics_path)
    ladder = {
        str(name): {str(k): float(v) for k, v in values.items()}
        for name, values in payload.get("ladder", {}).items()
    }
    ranking = [
        (str(item["channel"]), float(item["mae"]))
        for item in payload.get("channel_ranking", [])
    ]
    gate = payload.get("gate", {})
    reasons = [str(reason) for reason in gate.get("reasons", [])]
    protocol_data = payload.get("meta", {}).get("quality_protocol")
    coverage = None
    quality_protocol = None
    if protocol_data:
        try:
            protocol_data = dict(protocol_data)
            protocol_data["mouth_channels"] = tuple(protocol_data["mouth_channels"])
            protocol_data["static_channels"] = tuple(protocol_data["static_channels"])
            quality_protocol = QualityProtocol(**protocol_data)
            coverage = quality_protocol.coverage()
        except (TypeError, KeyError, ValueError):
            reasons.append("质量协议无法重建")
    for reason in gate_reasons(outcomes, ladder, quality_coverage=coverage):
        if reason not in reasons:
            reasons.append(reason)
    if quality_protocol is not None:
        for reason in audit_frozen_sample(
            outcomes,
            payload.get("sample_manifest", {}),
            payload.get("sample_manifest_text", ""),
            quality_protocol,
        ):
            if reason not in reasons:
                reasons.append(reason)
    if not gate.get("passed", False) and not reasons:
        reasons.append("原始门禁未通过或缺失")
    gate_ok = not reasons
    sampling_path = out_dir / "sampling.json"
    excluded: Counter[str] = Counter()
    if sampling_path.is_file():
        excluded = Counter(
            json.loads(sampling_path.read_text(encoding="utf-8")).get("excluded", {})
        )
    meta = dict(payload.get("meta", {}))
    report = build_report(
        outcomes, ladder, ranking, meta, excluded, out_dir, gate_ok, reasons
    )
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
        logger.info("验收报告已重建: %s", report_path)
    return 0 if gate_ok else 1


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """命令行参数。"""
    parser = argparse.ArgumentParser(description="推理验收：抽样、指标阶梯与复核视频")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Hydra 入口配置路径"
    )
    parser.add_argument(
        "--out", default=None, help="产物目录（默认 outputs/verification/{时间戳}）"
    )
    parser.add_argument(
        "--processed-root", default="data/processed", help="预处理产物根目录"
    )
    parser.add_argument(
        "--raw-root", default="data/raw_shards", help="原始片段农场根目录"
    )
    parser.add_argument(
        "--quality", default="data/quality/alignment-overrun.json", help="越界排除清单"
    )
    parser.add_argument(
        "--long-gap-frames",
        type=int,
        default=None,
        help="显式长缺失判据（帧）；缺省不启用，不提供生产默认值",
    )
    parser.add_argument(
        "--per-source", type=int, default=DEFAULT_PER_SOURCE, help="每个来源抽样条数"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="抽样随机种子")
    parser.add_argument(
        "--sources", default=",".join(SOURCES), help="参与抽样的来源（逗号分隔）"
    )
    parser.add_argument("--device", default=None, help="覆盖推理设备（默认取配置）")
    parser.add_argument("--dtype", default=None, help="覆盖推理精度（默认取配置）")
    parser.add_argument(
        "--video-source",
        choices=("isolated", "end2end", "none"),
        default="isolated",
        help="复核视频展示哪种预测（默认 isolated）",
    )
    parser.add_argument("--no-videos", action="store_true", help="跳过复核视频合成")
    parser.add_argument(
        "--dry-run", action="store_true", help="只出抽样清单，不加载模型"
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="从既有 metrics.json 重建报告（不加载模型、不重新推理）",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="入库报告路径（默认 docs/reports/inference-acceptance-{date}.md）",
    )
    parser.add_argument("--no-report", action="store_true", help="不写入 docs/reports")
    parser.add_argument("--vqvae-admission", default=None, help="冻结的阶段 1 准入清单")
    parser.add_argument(
        "--vqvae-admission-sha256", default=None, help="阶段 1 准入清单的冻结 SHA256"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口；门禁不通过时返回 1。"""
    args = parse_args(argv)
    if args.vqvae_admission:
        from src.inference.vqvae_admission import run_admission

        if not args.out:
            raise ValueError("阶段 1 准入必须显式指定 --out")
        if (
            not args.vqvae_admission_sha256
            or _sha256(Path(args.vqvae_admission)) != args.vqvae_admission_sha256
        ):
            raise ValueError("阶段 1 准入清单 SHA256 未冻结或不匹配")
        return run_admission(Path(args.vqvae_admission), Path(args.out))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    stamp = time.strftime("%Y%m%d-%H%M")
    out_dir = Path(args.out) if args.out else Path("outputs/verification") / stamp
    if args.report_only:
        report_path = None
        if not args.no_report:
            report_path = (
                Path(args.report)
                if args.report
                else Path("docs/reports")
                / f"inference-acceptance-{time.strftime('%Y-%m-%d')}.md"
            )
        return rebuild_report(out_dir, report_path)

    cfg = load_config(args.config)
    quality_protocol = None
    sample_manifest: dict[str, Any] = {}
    sample_manifest_text = ""
    manifest_errors: list[str] = []
    raw_quality = cfg.pipeline.get("quality_evaluation")
    if raw_quality is not None:
        quality_values = dict(raw_quality)
        if any(value is not None for value in quality_values.values()):
            if set(quality_values) != set(QualityProtocol.__dataclass_fields__) or any(
                value is None for value in quality_values.values()
            ):
                raise ValueError("质量评价协议必须完整冻结，不能使用部分参数")
            quality_values["mouth_channels"] = tuple(quality_values["mouth_channels"])
            quality_values["static_channels"] = tuple(quality_values["static_channels"])
            quality_protocol = QualityProtocol(**quality_values)
            manifest_path = Path(quality_protocol.sample_manifest)
            if _sha256(manifest_path) != quality_protocol.sample_sha256:
                raise ValueError("冻结样本清单 SHA256 不匹配")
            sample_manifest_text = manifest_path.read_bytes().decode("utf-8")
            sample_manifest = json.loads(sample_manifest_text)
            if (
                not isinstance(sample_manifest.get("sample_version"), str)
                or not sample_manifest["sample_version"]
            ):
                raise ValueError("样本清单缺少版本")
            contract_version = sample_manifest.get("preprocess_contract_version", 1)
            if type(contract_version) is not int or contract_version not in (1, 2):
                raise ValueError("预处理输入契约版本不支持")
            entries = sample_manifest.get("clips")
            if not isinstance(entries, list) or any(
                not isinstance(e, dict) or not isinstance(e.get("clip_id"), str)
                for e in entries
            ):
                raise ValueError("样本清单 clips 格式无效")
            if not entries:
                raise ValueError("样本清单不能为空")
            ids = [e["clip_id"] for e in entries]
            if len(ids) != len(set(ids)):
                raise ValueError("样本清单含重复源片段")

    sources = tuple(s for s in args.sources.split(",") if s)
    processed_root = Path(args.processed_root)
    sample = collect_clips(
        processed_root,
        raw_root=Path(args.raw_root),
        overrun_ids=load_overrun_ids(Path(args.quality)),
        long_gap_frames=args.long_gap_frames,
        clip_ids={entry["clip_id"] for entry in sample_manifest["clips"]}
        if quality_protocol
        else None,
    )
    if quality_protocol is None:
        selected = sample_clips(
            sample.selected, args.per_source, args.seed, sources=sources
        )
    else:
        candidates_by_id: dict[str, list[ClipRef]] = {}
        for clip in sample.selected:
            candidates_by_id.setdefault(clip.clip_id, []).append(clip)
        selected = []
        for entry in sample_manifest["clips"]:
            clip_id = entry["clip_id"]
            matches = candidates_by_id.get(clip_id, [])
            paths = [processed_root / batch / clip_id for batch in BATCHES]
            existing_count = sum(path.is_dir() for path in paths)
            if len(matches) != 1 or existing_count != 1:
                manifest_errors.append(
                    f"冻结清单片段 {clip_id} 缺失、被排除或重复：目录数 {existing_count}，候选数 {len(matches)}"
                )
                continue
            selected.append(matches[0])
    out_dir.mkdir(parents=True, exist_ok=True)

    sampling = {
        "selection_mode": "frozen_manifest"
        if quality_protocol
        else "stratified_sample",
        "seed": args.seed,
        "per_source": args.per_source,
        "sources": list(sources),
        "manifest_errors": manifest_errors,
        "candidates": dict(sample.candidates),
        "excluded": dict(sample.excluded),
        "isolation_records": sample.isolation_records,
        "selected": [
            {
                "clip_id": clip.clip_id,
                "source": clip.source,
                "batch": clip.batch,
                "duration_s": round(clip.duration_s, 4),
            }
            for clip in selected
        ],
    }
    (out_dir / "sampling.json").write_text(
        json.dumps(sampling, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "候选 %s｜排除 %s｜入选 %d 条 → %s",
        dict(sample.candidates),
        dict(sample.excluded),
        len(selected),
        out_dir / "sampling.json",
    )
    if args.dry_run:
        for clip in selected:
            print(f"{clip.source:10s} {clip.clip_id:28s} {clip.duration_s:6.2f}s")
        return 1 if manifest_errors else 0

    if not selected:
        logger.error("没有可验收片段，请检查 --processed-root / 排除清单")
        meta = {
            "date": time.strftime("%Y-%m-%d"),
            "commit": _git_commit(),
            "device": args.device or "unknown",
            "dtype": args.dtype or "unknown",
            "seed": args.seed,
            "per_source": args.per_source,
            "vqvae_sha1": "not_loaded",
            "generator_sha1": "not_loaded",
            "quality_protocol": quality_protocol.to_dict()
            if quality_protocol
            else None,
            "sample_version": sample_manifest.get("sample_version"),
        }
        reasons = gate_reasons([], {}) + manifest_errors
        payload = {
            "meta": meta,
            "clips": [],
            "sample_manifest": sample_manifest,
            "sample_manifest_text": sample_manifest_text,
            "ladder": {},
            "channel_ranking": [],
            "quality_coverage": summarize_quality_coverage([]),
            "gate": {"passed": False, "reasons": reasons},
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "report.md").write_text(
            build_report([], {}, [], meta, sample.excluded, out_dir, False, reasons),
            encoding="utf-8",
        )
        return 1

    inference_cfg = cfg.pipeline.inference
    raw_protocol = cfg.pipeline.get("blink_evaluation")
    blink_protocol = None
    if raw_protocol is not None:
        values = dict(raw_protocol)
        if any(value is not None for value in values.values()):
            fields = set(BlinkEvaluationProtocol.__dataclass_fields__)
            if set(values) != fields or any(value is None for value in values.values()):
                raise ValueError("眨眼评价协议必须完整冻结，不能使用部分参数")
            values["natural_duration_frames"] = tuple(values["natural_duration_frames"])
            blink_protocol = BlinkEvaluationProtocol(**values)
    engine = BlendshapeInference(cfg, device=args.device, dtype=args.dtype)
    vqvae = load_vqvae(cfg)
    weights_dir = Path(str(inference_cfg.get("weights_dir", "checkpoints/full")))
    meta = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": _git_commit(),
        "device": args.device or str(inference_cfg.get("device")),
        "dtype": args.dtype or str(inference_cfg.get("dtype")),
        "seed": args.seed,
        "per_source": args.per_source,
        "quality_protocol": quality_protocol.to_dict() if quality_protocol else None,
        "sample_version": sample_manifest.get("sample_version"),
        "generation_history": "continuous_self_predicted",
        "generation_modes": ["isolated", "end2end"],
        "blink_protocol": asdict(blink_protocol) if blink_protocol else None,
        "config_sha256": hashlib.sha256(
            json.dumps(
                OmegaConf.to_container(cfg, resolve=True),
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest(),
        "vqvae_sha1": _sha1(
            resolve_weights_path(
                inference_cfg.get("vqvae_checkpoint"),
                weights_dir,
                "vqvae/vqvae_final.pt",
            )
        ),
        "generator_sha1": _sha1(
            resolve_weights_path(
                inference_cfg.get("generator_checkpoint"),
                weights_dir,
                "transformer/generator_final.pt",
            )
        ),
    }

    outcomes: list[ClipOutcome] = []
    manifest_by_id = {
        entry["clip_id"]: entry for entry in sample_manifest.get("clips", [])
    }
    started = time.perf_counter()
    for index, clip in enumerate(selected, start=1):
        logger.info("[%d/%d] %s", index, len(selected), clip.clip_id)
        reference = manifest_by_id.get(clip.clip_id)
        try:
            outcome = evaluate_clip(
                clip,
                engine,
                vqvae,
                video_source=args.video_source,
                out_dir=out_dir,
                make_video=not args.no_videos,
                blink_protocol=blink_protocol,
                quality_protocol=quality_protocol,
                quality_reference=reference,
            )
            if quality_protocol is not None:
                if (
                    reference is None
                    or reference.get("input_fingerprints") != outcome.input_fingerprints
                ):
                    outcome.errors.append("冻结输入指纹缺失或不匹配")
                if reference is None or not reference.get("evidence_version"):
                    outcome.errors.append("适用帧证据版本缺失")
                if any(
                    outcome.input_fingerprints.get(key) is None
                    for key in ("evidence", "blink_reference", "transcript")
                ):
                    outcome.errors.append("必需源片段证据缺失")
        except Exception as exc:
            outcome = ClipOutcome(
                clip.clip_id,
                clip.source,
                clip.duration_s,
                0,
                0,
                {},
                errors=[f"source: {type(exc).__name__}: {exc}"],
                input_fingerprints=input_fingerprints(clip),
            )
        outcomes.append(outcome)
    wall_seconds = time.perf_counter() - started

    ladder = summarize_ladder(outcomes)
    ranking = aggregate_channel_mae(outcomes)
    if ladder:
        plot_metric_distribution(
            {
                key: [o.metrics[key]["mae"] for o in outcomes if key in o.metrics]
                for key in (
                    "zero",
                    "mean",
                    "copy_last",
                    "vqvae_roundtrip",
                    "isolated",
                    "end2end",
                )
                if any(key in o.metrics for o in outcomes)
            },
            out_dir / "figures" / "mae_distribution.png",
        )
        plot_error_vs_duration(
            [
                (o.duration_s, o.metrics["isolated"]["mae"], o.source)
                for o in outcomes
                if "isolated" in o.metrics
            ],
            out_dir / "figures" / "error_vs_duration.png",
        )
        plot_channel_ranking(ranking, out_dir / "figures" / "channel_ranking.png")

    reasons = gate_reasons(
        outcomes,
        ladder,
        quality_coverage=quality_protocol.coverage() if quality_protocol else None,
    )
    reasons.extend(manifest_errors)
    if quality_protocol is not None:
        reasons.extend(
            audit_frozen_sample(
                outcomes, sample_manifest, sample_manifest_text, quality_protocol
            )
        )
    gate_ok = not reasons

    metrics_payload = {
        "meta": {**meta, "wall_seconds": round(wall_seconds, 1)},
        "sample_manifest": sample_manifest,
        "sample_manifest_text": sample_manifest_text,
        "quality_coverage": summarize_quality_coverage(outcomes),
        "ladder": ladder,
        "channel_ranking": [{"channel": n, "mae": v} for n, v in ranking],
        "gate": {"passed": gate_ok, "reasons": reasons},
        "clips": [o.to_dict() for o in outcomes],
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = build_report(
        outcomes,
        ladder,
        ranking,
        meta,
        sample.excluded,
        out_dir,
        gate_ok,
        reasons,
    )
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    if not args.no_report:
        report_path = (
            Path(args.report)
            if args.report
            else Path("docs/reports") / f"inference-acceptance-{meta['date']}.md"
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
        logger.info("验收报告已写入: %s", report_path)

    for key in ("zero", "mean", "copy_last", "vqvae_roundtrip", "isolated", "end2end"):
        if key in ladder:
            logger.info(
                "%s: MAE 均值 %.4f｜MSE 均值 %.4f",
                key,
                ladder[key]["mae_mean"],
                ladder[key]["mse_mean"],
            )
    logger.info(
        "门禁：%s%s",
        "通过" if gate_ok else "不通过",
        f"（{'; '.join(reasons)}）" if reasons else "",
    )
    logger.info("产物目录: %s（耗时 %.1fs）", out_dir, wall_seconds)
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
