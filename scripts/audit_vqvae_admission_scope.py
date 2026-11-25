"""① 训练准入范围审计：独立准入/排除清单与消费链入口核对。

只读 `data/context/cs2_video/family_classification.json`、`data/full/{splits,dataset_manifest}.json`、
生产批次清单与既有诊断产物，在独立目录 `outputs/vqvae_admission_scope_round1/` 生成：
  - 家族级准入规则与 deferred 隔离清单（category / defer_reason 逐项）与待核实项；
  - 片段级准入/排除清单（保留原 split 归属，只记录不修改）；
  - 与原始划分按来源/家族/片段/时长/窗口数的对账（阶段 1 与阶段 2 两套窗口契约）；
  - 分类产物 → 生产批次 → 训练划分 → 阶段 1/阶段 2 → 诊断采样的入口审计；
  - 诊断样本 900/45 的过滤配对清单（815/41）与来源平衡新样本组（补足 300/15 每来源）；
  - 人工复核 05/06 的准入来源补充候选（固定排名规则，不做人工质量判断）；
  - 输入/输出指纹与 git 状态记录。

边界：不修改 data/、checkpoints/、既有 outputs/ 与工作区改动；不读测试标签；
不训练、不写缓存；遵守本脚本 root 目录（建议同时指定 hydra.run.dir 到 root 下）。
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_vqvae_window_contract import windows_for
from scripts.investigate_vqvae import save
from src.training.vqvae_diagnostics import file_sha256, source_of

FAMILY_PATTERN = re.compile(r"^(cs2_video_[0-9a-z]+)_\d+$")
SPLIT_NAMES = ("train", "val", "test")
EXPECTED_REASONS = {"variety", "brand_multi_story", "annotation_infeasible"}
RESOLVED_STATUS = {"resolved_by_human", "resolved_by_vote", "not_required"}


def parse_family(clip_id: str) -> str | None:
    """cs2_video 片段 → 家族 id；其他来源返回 None。"""
    if not clip_id.startswith("cs2_video_"):
        return None
    match = FAMILY_PATTERN.match(clip_id)
    return match.group(1) if match else None


def frames_of(root: Path, clip_id: str) -> int:
    """只读 Blendshape 数组头获取帧数。"""
    return int(
        np.load(root / clip_id / f"{clip_id}_blendshape.npy", mmap_mode="r").shape[0]
    )


def stage1_windows(frames: int, seq_len: int, stride: int) -> int:
    """复刻 BlendshapeDataset（阶段 1）的窗口数：尾部窗口起点 = T - seq_len。"""
    if frames < seq_len:
        return 1
    starts = list(range(0, frames - seq_len + 1, stride))
    last = (frames - seq_len) // stride * stride
    if frames - last - seq_len > 0:
        starts.append(frames - seq_len)
    return len(starts)


def stage2_windows(frames: int, codes_len: int, seq_len: int, stride: int) -> int:
    """复刻 MultimodalDataset（阶段 2）的窗口数：尾部窗口起点对齐 3 的倍数。"""
    return len(windows_for(frames, codes_len, seq_len, stride))


def anchor_lines(path: Path, needle: str) -> list[int]:
    """返回文件中包含 needle 的行号（1 起），用于入口审计定位。"""
    return [
        number
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if needle in line
    ]


def git_status() -> str:
    """记录当前工作区状态（只读）。"""
    result = subprocess.run(
        ["git", "status", "--porcelain=v1", "-b"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def family_rows(
    classification: dict[str, Any],
    clip_family: list[tuple[str, str | None, str]],
) -> list[dict[str, Any]]:
    """按家族汇总片段数与窗口数（clip_family: (split, family, clip_id)）。"""
    per_family: dict[str, dict[str, int]] = {}
    for split, family, _clip_id in clip_family:
        if family is not None:
            counts = per_family.setdefault(family, {})
            counts[split] = counts.get(split, 0) + 1
    rows: list[dict[str, Any]] = []
    for family in sorted(classification):
        entry = classification[family]
        counts = per_family.get(family, {})
        rows.append(
            {
                "family": family,
                "category": entry.get("category"),
                "deferred": bool(entry.get("deferred")),
                "defer_reason": entry.get("defer_reason"),
                "review_status": entry.get("review_status"),
                "verified_confidence": entry.get("verified_confidence"),
                "clips_train": counts.get("train", 0),
                "clips_val": counts.get("val", 0),
                "clips_test": counts.get("test", 0),
                "clips_total": sum(counts.values()),
            }
        )
    return rows


def status_conflicts(classification: dict[str, Any]) -> list[dict[str, Any]]:
    """按固定规则列出需人工核实的家族状态冲突（期望为空）。"""
    issues: list[dict[str, Any]] = []
    for family, entry in sorted(classification.items()):
        found: list[str] = []
        if entry.get("category") not in {"film_or_tv", "variety", "short_drama"}:
            found.append("unknown_category")
        if entry.get("deferred"):
            if not entry.get("defer_reason"):
                found.append("deferred_without_reason")
            elif entry.get("defer_reason") not in EXPECTED_REASONS:
                found.append("unexpected_defer_reason")
        elif entry.get("category") != "film_or_tv":
            found.append("undeferred_non_film")
        if entry.get("review_status") not in RESOLVED_STATUS:
            found.append("unresolved_review_status")
        if found:
            issues.append(
                {
                    "family": family,
                    "issues": found,
                    "category": entry.get("category"),
                    "deferred": entry.get("deferred"),
                    "defer_reason": entry.get("defer_reason"),
                    "review_status": entry.get("review_status"),
                }
            )
    return issues


def cross_split_report(splits: dict[str, list[str]]) -> dict[str, Any]:
    """按来源统计跨划分共享的家族/组/说话人（只描述，不修改划分）。"""
    cs2: dict[str, set[str]] = defaultdict(set)
    etk: dict[str, set[str]] = defaultdict(set)
    cncvs: dict[str, set[str]] = defaultdict(set)
    for split in SPLIT_NAMES:
        for clip_id in splits[split]:
            if clip_id.startswith("cs2_video_"):
                family = parse_family(clip_id)
                if family is not None:
                    cs2[family].add(split)
            elif clip_id.startswith("etk_"):
                etk[clip_id.split("_")[1]].add(split)
            elif clip_id.startswith("cncvs_"):
                cncvs[clip_id.split("_")[1]].add(split)

    def shared(groups: dict[str, set[str]]) -> dict[str, Any]:
        crossing = {
            key: sorted(value) for key, value in groups.items() if len(value) > 1
        }
        return {
            "groups": len(groups),
            "crossing_groups": len(crossing),
            "train_val_shared": sum(
                1 for value in groups.values() if {"train", "val"} <= value
            ),
            "examples": dict(list(crossing.items())[:8]),
        }

    train_families = {
        parse_family(clip_id)
        for clip_id in splits["train"]
        if clip_id.startswith("cs2_video_")
    }
    val_families = {
        parse_family(clip_id)
        for clip_id in splits["val"]
        if clip_id.startswith("cs2_video_")
    }
    shared_families = train_families & val_families
    clips_in_shared_train = sum(
        1
        for clip_id in splits["train"]
        if clip_id.startswith("cs2_video_") and parse_family(clip_id) in shared_families
    )
    clips_in_shared_val = sum(
        1
        for clip_id in splits["val"]
        if clip_id.startswith("cs2_video_") and parse_family(clip_id) in shared_families
    )
    return {
        "cs2_video": {
            **shared(cs2),
            "train_val_shared_clips": [clips_in_shared_train, clips_in_shared_val],
        },
        "etk": shared(etk),
        "cncvs": shared(cncvs),
        "note": (
            "cs2_video 沿用官方 meta.csv mode（逐片段），同一视频/人物跨划分；"
            "etk 按录制组、CN-CVS 按说话人划分，未见跨组/跨说话人共享。"
        ),
    }


def reconcile(
    splits: dict[str, list[str]],
    frames: dict[str, int],
    excluded_ids: dict[str, dict[str, Any]],
    seq_len: int,
    stride: int,
    expected: DictConfig,
) -> dict[str, Any]:
    """与首批复核报告的对账：计数、窗口；不一致直接报错。"""
    report: dict[str, Any] = {}
    for split in SPLIT_NAMES:
        ids = splits[split]
        excluded = [clip_id for clip_id in ids if clip_id in excluded_ids]
        windows_s1_all = sum(stage1_windows(frames[c], seq_len, stride) for c in ids)
        windows_s2_all = sum(
            stage2_windows(frames[c], frames[c] // 3, seq_len, stride) for c in ids
        )
        windows_s1_ex = sum(
            stage1_windows(frames[c], seq_len, stride) for c in excluded
        )
        windows_s2_ex = sum(
            stage2_windows(frames[c], frames[c] // 3, seq_len, stride) for c in excluded
        )
        report[split] = {
            "clips_total": len(ids),
            "clips_excluded": len(excluded),
            "clips_admitted": len(ids) - len(excluded),
            "seconds_total": sum(frames[c] for c in ids) / 30.0,
            "seconds_excluded": sum(frames[c] for c in excluded) / 30.0,
            "windows_stage1_total": windows_s1_all,
            "windows_stage1_excluded": windows_s1_ex,
            "windows_stage2_total": windows_s2_all,
            "windows_stage2_excluded": windows_s2_ex,
        }
    checks = {
        "test_deferred_clips": (
            report["test"]["clips_excluded"],
            int(expected.test_deferred_clips),
        ),
        "train_deferred_clips": (
            report["train"]["clips_excluded"],
            int(expected.train_deferred_clips),
        ),
        "val_deferred_clips": (
            report["val"]["clips_excluded"],
            int(expected.val_deferred_clips),
        ),
        "train_windows_stage2": (
            report["train"]["windows_stage2_total"],
            int(expected.train_windows_stage2),
        ),
        "val_windows_stage2": (
            report["val"]["windows_stage2_total"],
            int(expected.val_windows_stage2),
        ),
        "train_deferred_windows_stage2": (
            report["train"]["windows_stage2_excluded"],
            int(expected.train_deferred_windows_stage2),
        ),
        "val_deferred_windows_stage2": (
            report["val"]["windows_stage2_excluded"],
            int(expected.val_deferred_windows_stage2),
        ),
    }
    mismatched = {
        name: {"measured": measured, "expected": wanted}
        for name, (measured, wanted) in checks.items()
        if measured != wanted
    }
    if mismatched:
        raise ValueError(f"对账不一致: {mismatched}")
    return {"by_split": report, "checks": {k: list(v) for k, v in checks.items()}}


def source_aggregate(
    rows: dict[str, dict[str, Any]], splits: dict[str, list[str]]
) -> dict[str, Any]:
    """按来源×划分汇总片段/时长/窗口（准入与排除两侧）。"""
    result: dict[str, Any] = {}
    for split in SPLIT_NAMES:
        for source in ("cncvs", "cs2_video", "etk"):
            ids = [c for c in splits[split] if source_of(c) == source]
            admitted = [c for c in ids if not rows[c]["excluded"]]
            excluded = [c for c in ids if rows[c]["excluded"]]
            key = f"{source}/{split}"
            result[key] = {
                "clips": len(ids),
                "clips_admitted": len(admitted),
                "clips_excluded": len(excluded),
                "minutes_admitted": sum(rows[c]["frames"] for c in admitted)
                / 30.0
                / 60.0,
                "minutes_excluded": sum(rows[c]["frames"] for c in excluded)
                / 30.0
                / 60.0,
                "windows_stage1_admitted": sum(
                    rows[c]["windows_stage1"] for c in admitted
                ),
                "windows_stage2_admitted": sum(
                    rows[c]["windows_stage2"] for c in admitted
                ),
            }
    return result


def diagnostic_samples(
    cfg: DictConfig,
    splits: dict[str, list[str]],
    admitted: set[str],
    excluded: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """诊断采样审计：固定 900/45、过滤配对 815/41、补足新样本组。"""
    settings = cfg.training.vqvae_admission_scope
    investigation = Path(str(settings.investigation_root))
    round1 = Path(str(settings.round1_root))
    probes = json.loads((investigation / "B0/linear_probes.json").read_text())
    probes_r1 = json.loads((investigation / "R1/linear_probes.json").read_text())
    train_probe: list[str] = probes["train_clip_ids"]
    val_probe: list[str] = probes["val_clip_ids"]
    if (
        train_probe != probes_r1["train_clip_ids"]
        or val_probe != probes_r1["val_clip_ids"]
    ):
        raise ValueError("B0/R1 诊断样本清单不一致")
    if len(train_probe) != int(settings.expected.diagnostic_train_probe):
        raise ValueError("诊断训练样本数不符")
    if len(val_probe) != int(settings.expected.diagnostic_val_clips):
        raise ValueError("诊断验证样本数不符")
    splits_sha = file_sha256(Path(str(settings.splits_file)))
    if splits_sha != str(settings.expected.splits_sha256):
        raise ValueError("splits.json 指纹与首批复核不一致")

    # 复现 900：seed 42 的 np shuffle，每来源取前 300（investigate_vqvae.phase_training）。
    rng = np.random.default_rng(int(cfg.seed))
    reproduced: list[str] = []
    shuffled_by_source: dict[str, list[str]] = {}
    for source in dict.fromkeys(source_of(i) for i in val_probe):
        candidates = sorted(i for i in splits["train"] if source_of(i) == source)
        rng.shuffle(candidates)  # type: ignore[arg-type]
        shuffled_by_source[source] = list(candidates)
        reproduced.extend(list(candidates)[:300])
    if reproduced != train_probe:
        raise ValueError("诊断训练样本无法按 seed 42 复现")

    # 复现 45：round1 diagnostic_sample.json（100/来源）每来源前 15（run_vqvae_round1.evaluate_stage2）。
    sample_path = round1 / "diagnostic_sample.json"
    sample = json.loads(sample_path.read_text())
    if sample["splits_sha256"] != splits_sha:
        raise ValueError("round1 诊断抽样指纹与 splits 不一致")
    sample_ids: list[str] = sample["clip_ids"]
    val_order: dict[str, list[str]] = {}
    for source in ("cncvs", "cs2_video", "etk"):
        val_order[source] = [i for i in sample_ids if source_of(i) == source]
    reproduced_val = [
        c for source in ("cncvs", "cs2_video", "etk") for c in val_order[source][:15]
    ]
    if reproduced_val != val_probe:
        raise ValueError("诊断验证样本无法按既有产物复现")

    train_filtered = [c for c in train_probe if c in admitted]
    val_filtered = [c for c in val_probe if c in admitted]
    train_new: list[dict[str, str]] = []
    per_source_counts: dict[str, int] = defaultdict(int)
    for source, order in shuffled_by_source.items():
        for clip_id in order:
            if per_source_counts[source] >= 300:
                break
            if clip_id in admitted:
                per_source_counts[source] += 1
                train_new.append(
                    {
                        "clip_id": clip_id,
                        "origin": "old_sample"
                        if clip_id in train_probe
                        else "backfill",
                    }
                )
    if any(count != 300 for count in per_source_counts.values()):
        raise ValueError("训练新样本组来源不平衡")
    val_new: list[dict[str, str]] = []
    for source in ("cncvs", "cs2_video", "etk"):
        taken = 0
        for clip_id in val_order[source]:
            if taken >= 15:
                break
            if clip_id in admitted:
                taken += 1
                val_new.append(
                    {
                        "clip_id": clip_id,
                        "origin": "old_sample" if clip_id in val_probe else "backfill",
                    }
                )
        if taken != 15:
            raise ValueError(f"{source} 验证补充样本不足")

    def excluded_rows(ids: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "clip_id": clip_id,
                "family": excluded[clip_id]["family"],
                "category": excluded[clip_id]["category"],
                "defer_reason": excluded[clip_id]["defer_reason"],
            }
            for clip_id in ids
            if clip_id not in admitted
        ]

    result = {
        "fixed_sample": {
            "train_probe": {
                "clips": len(train_probe),
                "codes": int(probes["train_codes"]),
                "source": "scripts/investigate_vqvae.py phase_training（seed 42，每来源 300）",
            },
            "val_clips": {
                "clips": len(val_probe),
                "codes": int(probes["val_codes"]),
                "source": "outputs/vqvae_round1/diagnostic_sample.json 每来源前 15（100/来源抽样，seed 42）",
            },
            "sha256_list": file_sha256(investigation / "B0/linear_probes.json"),
            "reproduced": True,
        },
        "filtered_paired": {
            "train": train_filtered,
            "val": val_filtered,
            "train_excluded": excluded_rows(train_probe),
            "val_excluded": excluded_rows(val_probe),
            "counts": {
                "train": len(train_filtered),
                "val": len(val_filtered),
                "train_excluded": len(train_probe) - len(train_filtered),
                "val_excluded": len(val_probe) - len(val_filtered),
            },
        },
        "new_balanced": {
            "train": train_new,
            "val": val_new,
            "counts": {
                "train": len(train_new),
                "val": len(val_new),
                "train_backfill": sum(
                    1 for row in train_new if row["origin"] == "backfill"
                ),
                "val_backfill": sum(
                    1 for row in val_new if row["origin"] == "backfill"
                ),
            },
            "note": "补足到每来源 300/15 的新样本组；结果不得与旧样本结果混同。",
        },
        "checks": {
            "train_probe_deferred": len(train_probe) - len(train_filtered),
            "val_deferred": len(val_probe) - len(val_filtered),
        },
    }
    if result["checks"]["train_probe_deferred"] != int(
        settings.expected.diagnostic_train_probe_deferred
    ) or result["checks"]["val_deferred"] != int(
        settings.expected.diagnostic_val_deferred
    ):
        raise ValueError("诊断样本 deferred 计数与复核报告不一致")
    return result


def review_candidates(
    cfg: DictConfig,
    splits: dict[str, list[str]],
    admitted: set[str],
) -> dict[str, Any]:
    """人工复核 05/06 的准入来源补充候选（沿用固定排名，不做质量判断）。"""
    settings = cfg.training.vqvae_admission_scope
    review = settings.review
    latent = Path(str(settings.latent_root))
    course = Path(str(settings.course_root))
    controls = Path(str(settings.controls_root))
    runs = json.loads((latent / "results.json").read_text())["runs"]
    baselines = json.loads((latent / "results.json").read_text())["baselines"]
    audit = json.loads((latent / "gradient_audit.json").read_text())["runs"]
    course_runs = json.loads((course / "results.json").read_text())["runs"]
    durations = {
        row["clip_id"]: row["duration_seconds"]
        for row in json.loads((controls / "B0/results.json").read_text())["clips"]
    }
    continuous_run = next(
        r
        for r in runs
        if r["group"] == "B0"
        and r["input"] == str(review.input)
        and r["target"] == "codebook_vectors"
        and r["rank"] == int(review.rank)
        and r["strength"] == float(review.strength)
    )
    category_run = next(
        r
        for r in course_runs
        if r["group"] == "B0"
        and r["target"] == "codes_matched"
        and r["input"] == str(review.input)
        and r["strength"] == float(review.strength)
    )
    continuous = {
        r["clip_id"]: r for r in continuous_run["branches"]["direct"]["val"]["clips"]
    }
    categorical = {r["clip_id"]: r for r in category_run["val"]["clips"]}
    baseline = {r["clip_id"]: r for r in baselines["B0"]["training_mean"]["clips"]}
    gradient = {r["clip_id"]: r for r in audit}

    val_ids = [clip_id for clip_id in splits["val"] if clip_id in continuous]
    cs2_admitted = [
        clip_id
        for clip_id in val_ids
        if clip_id.startswith("cs2_video_") and clip_id in admitted
    ]
    used = {str(c) for c in review.used_cs2_clips}

    def rank(case: str) -> list[str]:
        def value(clip_id: str) -> float:
            if case == "padding":
                return -float(
                    gradient.get(clip_id, {}).get(
                        "padding_velocity_gradient_fraction", -1.0
                    )
                )
            if case == "category_gap":
                return -(
                    categorical[clip_id]["mouth_centered_mse_10hz"]
                    - continuous[clip_id]["mouth_centered_mse_10hz"]
                )
            if case == "continuous_failure":
                return -(
                    continuous[clip_id]["mouth_centered_mse_10hz"]
                    - baseline[clip_id]["mouth_centered_mse_10hz"]
                )
            return (
                continuous[clip_id]["mouth_centered_mse_10hz"]
                - baseline[clip_id]["mouth_centered_mse_10hz"]
            )

        return sorted(cs2_admitted, key=lambda clip_id: (value(clip_id), clip_id))

    candidates = {
        case: [
            {
                "clip_id": clip_id,
                "seconds": durations[clip_id],
                "padding_velocity_gradient_fraction": gradient.get(clip_id, {}).get(
                    "padding_velocity_gradient_fraction"
                ),
                "category_gap": categorical[clip_id]["mouth_centered_mse_10hz"]
                - continuous[clip_id]["mouth_centered_mse_10hz"],
                "continuous_failure": continuous[clip_id]["mouth_centered_mse_10hz"]
                - baseline[clip_id]["mouth_centered_mse_10hz"],
            }
            for clip_id in [c for c in rank(case) if c not in used][:6]
        ]
        for case in review.cases
    }
    shortest: dict[str, list[dict[str, Any]]] = {}
    for source in ("cncvs", "cs2_video", "etk"):
        rows = [
            clip_id
            for clip_id in val_ids
            if source_of(clip_id) == source and clip_id in admitted
        ]
        shortest[source] = [
            {"clip_id": clip_id, "seconds": durations[clip_id]}
            for clip_id in sorted(rows, key=lambda c: (durations[c], c))[
                : int(review.extra_short_per_source)
            ]
        ]
    inputs = [
        latent / "results.json",
        latent / "gradient_audit.json",
        course / "results.json",
        controls / "B0/results.json",
    ]
    return {
        "rule": (
            "沿用 summarize_vqvae_latent_prediction.select_reviews 的四种 case 排名，"
            "限定在准入的 cs2_video 验证片段内，去掉已用于 07/08 的两段；只排候选，"
            "不代表人工质量结论。"
        ),
        "candidates": candidates,
        "extra_short": shortest,
        "inputs_sha256": {str(path): file_sha256(path) for path in inputs},
    }


def entry_audit(
    cfg: DictConfig,
    classification_referenced: dict[str, bool],
    counts: dict[str, Any],
) -> dict[str, Any]:
    """静态入口定位 + 运行证据：两个训练阶段与诊断采样消费了哪份清单。"""
    settings = cfg.training.vqvae_admission_scope
    files = {
        "batches": Path("scripts/make_preprocess_batches.py"),
        "splits": Path("scripts/make_dataset_splits.py"),
        "stage1": Path("src/training/vqvae_experiment.py"),
        "stage2": Path("src/training/stage2_preparation.py"),
        "runner": Path("scripts/run_vqvae_round1.py"),
        "diagnostics": Path("src/training/vqvae_diagnostics.py"),
        "investigate": Path("scripts/investigate_vqvae.py"),
    }
    return {
        "production": {
            "file": str(files["batches"]),
            "anchors": {
                "collect_ids": anchor_lines(files["batches"], "def collect_ids("),
            },
            "consumes": "data/raw 下全部 cs2_video_* 目录（按前缀收集）",
            "classification_referenced": classification_referenced["batches"],
            "evidence": {
                "B4_clips": counts["B4_total"],
                "B4_cs2_clips": counts["B4_cs2"],
            },
        },
        "splits": {
            "file": str(files["splits"]),
            "anchors": {
                "scan_clips": anchor_lines(files["splits"], "def scan_clips("),
                "partition_excluded": anchor_lines(
                    files["splits"], "def partition_excluded("
                ),
                "assign_splits": anchor_lines(files["splits"], "def assign_splits("),
            },
            "consumes": "preprocess 产物齐备性 + 时长上限 + 追加排除清单；不读分类产物",
            "classification_referenced": classification_referenced["splits"],
            "evidence": {
                "splits_sha256": file_sha256(Path(str(settings.splits_file))),
                "excluded": counts["manifest_excluded"],
            },
        },
        "stage1": {
            "file": str(files["stage1"]),
            "anchors": {
                "load_experiment_splits": anchor_lines(
                    files["stage1"], "def load_experiment_splits("
                ),
                "train_experiment": anchor_lines(
                    files["stage1"], "def train_experiment("
                ),
                "dataset": anchor_lines(
                    files["stage1"], "ExperimentBlendshapeDataset(cfg, splits"
                ),
            },
            "consumes": "data/full/splits.json 的 train/val 片段（窗口契约：BlendshapeDataset）",
            "classification_referenced": False,
            "evidence": {
                **counts["stage1_log"],
                "resolved_config": {
                    "file": str(Path(str(settings.round1_root)) / "B0/config.yaml"),
                    "splits_file": str(
                        OmegaConf.load(
                            Path(str(settings.round1_root)) / "B0/config.yaml"
                        ).training.vqvae_experiment.splits_file
                    ),
                    "action": str(
                        OmegaConf.load(
                            Path(str(settings.round1_root)) / "B0/config.yaml"
                        ).training.vqvae_experiment.action
                    ),
                },
            },
        },
        "stage2": {
            "file": str(files["stage2"]),
            "anchors": {
                "load_splits": anchor_lines(files["stage2"], "def load_splits("),
                "prepare_stage2": anchor_lines(files["stage2"], "def prepare_stage2("),
                "build_data": anchor_lines(files["stage2"], "def build_data("),
            },
            "runner": {
                "file": str(files["runner"]),
                "anchors": {
                    "stage2_config": anchor_lines(
                        files["runner"], "def stage2_config("
                    ),
                    "prepare_stage2_data": anchor_lines(
                        files["runner"], "def prepare_stage2_data("
                    ),
                },
                "note": "training.data_dir=data/vqvae_round1_codes/{组}，splits_file=data/full/splits.json",
            },
            "consumes": "data/full/splits.json 的 train/val 片段（窗口契约：MultimodalDataset）",
            "classification_referenced": False,
            "evidence": {
                **counts["stage2_log"],
                "codes_root_clip_dirs": sum(
                    1
                    for path in (Path(str(settings.codes_root)) / "B0").iterdir()
                    if path.is_dir()
                ),
            },
        },
        "diagnostics": {
            "train_probe": {
                "file": str(files["investigate"]),
                "anchors": {
                    "phase_training": anchor_lines(
                        files["investigate"], "train_probe_per_source"
                    ),
                },
                "consumes": "splits['train'] 每来源 seed 42 shuffle 前 300（900）",
                "evidence": str(
                    Path(str(settings.investigation_root)) / "B0/linear_probes.json"
                ),
            },
            "val_sample": {
                "file": str(files["diagnostics"]),
                "anchors": {
                    "select_validation_clips": anchor_lines(
                        files["diagnostics"], "def select_validation_clips("
                    ),
                    "diagnose": anchor_lines(files["diagnostics"], "def diagnose("),
                },
                "consumes": "splits['val'] 按来源×时长分层 seed 42 抽样（round1 100/来源），评估取每来源前 15（45）",
                "evidence": str(
                    Path(str(settings.round1_root)) / "diagnostic_sample.json"
                ),
            },
        },
    }


def write_report(root: Path, payload: dict[str, Any]) -> None:
    """人读汇总：规则、计数、对账与入口。"""
    lines = [
        "# VQ-VAE 训练准入范围审计（① 第一批）",
        "",
        f"生成时间：{payload['generated_at']}；输入指纹见 `fingerprints.json`。",
        "",
        "## 准入规则（第一版）",
        "",
        "- 依据用户范围：综艺 / 短剧排除；复用 `family_classification.json` 的 "
        "`category` 与 `deferred`。",
        "- 第一版隔离集合 = 全部 14 个 `deferred=true` 家族"
        "（综艺 10 + 短剧 3 + 人工不可标注 1）。",
        "- 其余 cs2_video 家族与 etk/cncvs 全量进入准入；本批不改划分。",
        "- 待核实项见 `review_pending.json`（期望为空）。",
        "",
        "## 计数与对账",
        "",
        "| 划分 | 片段 | 排除（deferred） | 阶段 1 窗口 | 阶段 2 窗口 | 排除窗口(阶段 2) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, row in payload["reconciliation"]["by_split"].items():
        lines.append(
            f"| {split} | {row['clips_total']} | {row['clips_excluded']} | "
            f"{row['windows_stage1_total']} | {row['windows_stage2_total']} | "
            f"{row['windows_stage2_excluded']} |"
        )
    lines += [
        "",
        "## 来源×划分（准入侧）",
        "",
        "| 键 | 片段 | 准入 | 排除 | 准入分钟 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, row in payload["sources"].items():
        lines.append(
            f"| {key} | {row['clips']} | {row['clips_admitted']} | "
            f"{row['clips_excluded']} | {row['minutes_admitted']:.1f} |"
        )
    lines += [
        "",
        "## 诊断样本",
        "",
        f"- 旧样本过滤后配对：train {payload['diagnostic']['filtered_paired']['counts']['train']}、"
        f"val {payload['diagnostic']['filtered_paired']['counts']['val']}；"
        f"剔除 train {payload['diagnostic']['filtered_paired']['counts']['train_excluded']}、"
        f"val {payload['diagnostic']['filtered_paired']['counts']['val_excluded']}。",
        f"- 新样本组（补足每来源 300/15）：train {payload['diagnostic']['new_balanced']['counts']['train']}、"
        f"val {payload['diagnostic']['new_balanced']['counts']['val']}，"
        f"补入 {payload['diagnostic']['new_balanced']['counts']['train_backfill']}/"
        f"{payload['diagnostic']['new_balanced']['counts']['val_backfill']}；**不得与旧样本结果混同**。",
        "",
        "## 跨划分与元数据",
        "",
        f"- cs2_video 家族跨划分：{payload['cross_split']['cs2_video']['crossing_groups']}"
        f"/{payload['cross_split']['cs2_video']['groups']}，train∩val 家族 "
        f"{payload['cross_split']['cs2_video']['train_val_shared']} 个，涉及片段 "
        f"{payload['cross_split']['cs2_video']['train_val_shared_clips']}（train/val）。",
        f"- etk 跨组：{payload['cross_split']['etk']['crossing_groups']}；"
        f"cncvs 跨说话人：{payload['cross_split']['cncvs']['crossing_groups']}。",
        "",
        "## 入口审计",
        "",
        "- 阶段 1 与阶段 2 均消费 `data/full/splits.json` 的 train/val；均未消费分类产物。",
        "- 诊断训练样本 900、验证样本 45 均由 seed 42 固定程序复现；剔除范围见上。",
        "- 详见 `entry_audit.json`（含文件行号与运行日志证据）。",
        "",
        "## 生产漏斗与排除原因",
        "",
        f"- cs2_video：生产输入 {payload['production']['cs2_funnel']['production']} → "
        f"进入划分 {payload['production']['cs2_funnel']['in_splits']} + "
        f"划分阶段排除 {payload['production']['cs2_funnel']['split_excluded']} + "
        f"预处理失败 {payload['production']['cs2_funnel']['preprocess_failures']}。",
        f"- 14 个 deferred 家族在生产输入中共 "
        f"{payload['production']['B4_deferred_families']} 条（按计划使用空上下文）。",
        "- 排除原因计数（按划分）："
        + "；".join(
            f"{split}: {dict(counter)}"
            for split, counter in payload["exclusion_reasons"].items()
        ),
        "",
        "## 人工复核补充候选",
        "",
        f"- 规则：{payload['review_candidates']['rule']}",
        "- 候选明细见 `review_candidates.json`（只列候选，不代表质量结论）。",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """只读审计；独立目录落盘，重复运行覆盖本项目自己的产物。"""
    settings = cfg.training.vqvae_admission_scope
    root = Path(str(settings.root))
    root.mkdir(parents=True, exist_ok=True)
    status_before = git_status()

    splits_raw = json.loads(Path(str(settings.splits_file)).read_text())
    splits: dict[str, list[str]] = {s: list(splits_raw[s]) for s in SPLIT_NAMES}
    classification = json.loads(
        Path(str(settings.classification_file)).read_text(encoding="utf-8")
    )
    manifest = json.loads(Path(str(settings.manifest_file)).read_text())
    overrides = json.loads(
        Path(str(settings.clip_overrides_file)).read_text(encoding="utf-8")
    )
    data_root = Path(str(settings.data_root))
    seq_len = int(cfg.data.seq_len)
    stride = int(cfg.data.stride)

    # 重复/跨划分/目录完整性检查
    seen: set[str] = set()
    duplicates: list[str] = []
    for split in SPLIT_NAMES:
        for clip_id in splits[split]:
            if clip_id in seen:
                duplicates.append(clip_id)
            seen.add(clip_id)
    if duplicates:
        raise ValueError(f"划分内/跨划分存在重复片段: {duplicates[:5]}")
    directories = {
        path.name
        for path in data_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    }
    if directories != seen:
        missing = sorted(seen - directories)[:5]
        extra = sorted(directories - seen)[:5]
        raise ValueError(
            f"data/full 与 splits 不一致: missing={missing}, extra={extra}"
        )

    # 片段级准入判定
    rows: dict[str, dict[str, Any]] = {}
    unparsed: list[str] = []
    missing_families: list[str] = []
    for split in SPLIT_NAMES:
        for clip_id in splits[split]:
            source = source_of(clip_id)
            family = parse_family(clip_id)
            if source == "cs2_video" and family is None:
                unparsed.append(clip_id)
            entry = classification.get(family) if family else None
            if family is not None and entry is None:
                missing_families.append(clip_id)
            deferred = bool(entry.get("deferred")) if entry else False
            frames = frames_of(data_root, clip_id)
            rows[clip_id] = {
                "split": split,
                "source": source,
                "family": family,
                "excluded": deferred,
                "category": entry.get("category") if entry else None,
                "defer_reason": entry.get("defer_reason") if entry else None,
                "frames": frames,
                "seconds": frames / 30.0,
                "windows_stage1": stage1_windows(frames, seq_len, stride),
                "windows_stage2": stage2_windows(frames, frames // 3, seq_len, stride),
            }
    if unparsed or missing_families:
        raise ValueError(
            f"存在无法解析/缺分类的片段: unparsed={unparsed[:5]}, missing={missing_families[:5]}"
        )

    admitted = {clip_id for clip_id, row in rows.items() if not row["excluded"]}
    excluded_rows = [
        {
            "clip_id": clip_id,
            "split": row["split"],
            "family": row["family"],
            "category": row["category"],
            "defer_reason": row["defer_reason"],
            "seconds": round(row["seconds"], 3),
            "windows_stage1": row["windows_stage1"],
            "windows_stage2": row["windows_stage2"],
        }
        for clip_id, row in sorted(rows.items())
        if row["excluded"]
    ]
    admission_lists = {
        split: [
            clip_id for clip_id in splits[split] if rows[clip_id]["excluded"] is False
        ]
        for split in SPLIT_NAMES
    }
    excluded_ids = {row["clip_id"]: row for row in excluded_rows}

    # 对账与来源汇总
    frames = {clip_id: row["frames"] for clip_id, row in rows.items()}
    reconciliation = reconcile(
        splits, frames, excluded_ids, seq_len, stride, settings.expected
    )
    sources = source_aggregate(rows, splits)
    reason_counts: dict[str, Counter[str]] = {split: Counter() for split in SPLIT_NAMES}
    for row in excluded_rows:
        reason_counts[row["split"]][str(row["defer_reason"])] += 1

    # 诊断样本与复核候选
    diagnostic = diagnostic_samples(cfg, splits, admitted, excluded_ids)
    review = review_candidates(cfg, splits, admitted)

    # 生产批次清单证据
    batches_manifest = json.loads(Path(str(settings.production_manifest)).read_text())
    b4_ids = json.loads(Path(str(settings.production_batch_ids)).read_text())
    b4_record = batches_manifest["batches"]["B4"]
    if int(b4_record["clips"]) != len(b4_ids):
        raise ValueError("B4 批次清单与 clip_ids 不一致")
    cs2_ids = [clip_id for clip_id in b4_ids if clip_id.startswith("cs2_video_")]
    manifest_excluded = manifest.get("excluded", {})
    manifest_excluded_ids = {
        str(row.get("clip_id"))
        for key in ("duration_over_limit", "explicit")
        for row in manifest_excluded.get(key, [])
    }
    cs2_in_splits = [clip_id for clip_id in cs2_ids if clip_id in seen]
    cs2_split_excluded = [
        clip_id for clip_id in cs2_ids if clip_id in manifest_excluded_ids
    ]
    cs2_failures = [
        clip_id
        for clip_id in cs2_ids
        if clip_id not in set(cs2_in_splits) and clip_id not in manifest_excluded_ids
    ]
    if len(cs2_in_splits) + len(cs2_split_excluded) + len(cs2_failures) != len(cs2_ids):
        raise ValueError("cs2 生产漏斗对账不闭合")
    deferred_families = {
        family for family, entry in classification.items() if entry.get("deferred")
    }
    deferred_raw = [
        clip_id for clip_id in cs2_ids if parse_family(clip_id) in deferred_families
    ]
    counts = {
        "B4_total": len(b4_ids),
        "B4_cs2": len(cs2_ids),
        "B4_deferred_families": len(deferred_raw),
        "cs2_funnel": {
            "production": len(cs2_ids),
            "in_splits": len(cs2_in_splits),
            "split_excluded": len(cs2_split_excluded),
            "preprocess_failures": len(cs2_failures),
        },
        "manifest_excluded": {
            "duration_over_limit": len(
                manifest_excluded.get("duration_over_limit", [])
            ),
            "explicit": len(manifest_excluded.get("explicit", [])),
            "cs2_duration_over_limit": sum(
                1
                for row in manifest_excluded.get("duration_over_limit", [])
                if str(row.get("clip_id", "")).startswith("cs2_video_")
            ),
            "cs2_explicit": sum(
                1
                for row in manifest_excluded.get("explicit", [])
                if str(row.get("clip_id", "")).startswith("cs2_video_")
            ),
        },
        "stage1_log": {
            "file": str(Path(str(settings.round1_root)) / "B0/train.log"),
            "first_line": Path(str(Path(str(settings.round1_root)) / "B0/train.log"))
            .read_text(encoding="utf-8")
            .splitlines()[0],
        },
        "stage2_log": {
            "file": str(
                Path(str(settings.round1_root)) / "B0/stage2/train_transformer.log"
            ),
            "first_line": Path(
                str(Path(str(settings.round1_root)) / "B0/stage2/train_transformer.log")
            )
            .read_text(encoding="utf-8")
            .splitlines()[0],
        },
    }
    classification_referenced = {
        "batches": "family_classification"
        in Path("scripts/make_preprocess_batches.py").read_text(),
        "splits": "family_classification"
        in Path("scripts/make_dataset_splits.py").read_text(),
    }
    entries = entry_audit(cfg, classification_referenced, counts)

    # 家族表与待核实
    clip_family = [
        (row["split"], row["family"], clip_id) for clip_id, row in sorted(rows.items())
    ]
    families = family_rows(classification, clip_family)
    pending = {
        "unparsed_cs2_clips": unparsed,
        "families_missing_classification": missing_families,
        "status_conflicts": status_conflicts(classification),
        "clip_overrides_entries": len(
            [key for key in overrides if not key.startswith("_")]
        ),
        "note": "clip_overrides.json 仅影响上下文角色名，不参与训练准入判定。",
    }
    cross = cross_split_report(splits)
    metadata_coverage = {
        "cs2_video_clips_total": sum(
            1 for row in rows.values() if row["source"] == "cs2_video"
        ),
        "cs2_video_clips_with_family": sum(
            1
            for row in rows.values()
            if row["source"] == "cs2_video" and row["family"] is not None
        ),
        "etk_cncvs_family_classification": "不适用（第 1 层分类产物仅覆盖 cs2_video）",
    }

    payload = {
        "generated_at": str(np.datetime64("now", "s")),
        "rules": {
            "scope": "排除综艺/短剧；第一版隔离集合 = deferred 全部家族",
            "isolation_families": sorted(deferred_families),
            "notes": [
                "生产批次（B4）收集全部 2,356 个 cs2_video 输入；训练划分不做家族准入。",
                "本清单只记录，不改动 data/full/splits.json。",
            ],
        },
        "families": families,
        "exclusion_reasons": {
            split: dict(counter) for split, counter in reason_counts.items()
        },
        "reconciliation": reconciliation,
        "sources": sources,
        "diagnostic": diagnostic,
        "review_candidates": review,
        "entry_audit": entries,
        "cross_split": cross,
        "metadata_coverage": metadata_coverage,
        "review_pending": pending,
        "production": counts,
    }

    save(root / "admission_rules.json", payload["rules"])
    save(root / "families.json", families)
    save(root / "excluded_clips.json", excluded_rows)
    save(root / "admitted_clips.json", admission_lists)
    save(root / "reconciliation.json", reconciliation)
    save(root / "sources.json", sources)
    save(root / "diagnostic_samples.json", diagnostic)
    save(root / "review_candidates.json", review)
    save(root / "entry_audit.json", entries)
    save(root / "cross_split.json", cross)
    save(root / "metadata_coverage.json", metadata_coverage)
    save(root / "review_pending.json", pending)
    save(root / "production_counts.json", counts)
    save(root / "exclusion_reasons.json", payload["exclusion_reasons"])
    OmegaConf.save(cfg, root / "config.yaml", resolve=True)

    output_fingerprints = {
        name: file_sha256(root / name)
        for name in (
            "admission_rules.json",
            "families.json",
            "excluded_clips.json",
            "admitted_clips.json",
            "reconciliation.json",
            "diagnostic_samples.json",
            "exclusion_reasons.json",
        )
    }
    fingerprints = {
        "inputs": {
            str(path): file_sha256(path)
            for path in (
                Path(str(settings.splits_file)),
                Path(str(settings.classification_file)),
                Path(str(settings.clip_overrides_file)),
                Path(str(settings.manifest_file)),
                Path(str(settings.production_manifest)),
                Path(str(settings.production_batch_ids)),
                Path(str(settings.round1_root)) / "diagnostic_sample.json",
                Path(str(settings.investigation_root)) / "B0/linear_probes.json",
                Path("scripts/audit_vqvae_admission_scope.py"),
                Path("configs/training/vqvae_admission_scope.yaml"),
            )
        },
        "outputs": output_fingerprints,
        "git_status_before": status_before,
        "git_status_after": git_status(),
    }
    save(root / "fingerprints.json", fingerprints)
    write_report(root, payload)
    print(
        json.dumps(
            {
                "root": str(root),
                "excluded": {
                    split: reconciliation["by_split"][split]["clips_excluded"]
                    for split in SPLIT_NAMES
                },
                "diagnostic": diagnostic["checks"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
