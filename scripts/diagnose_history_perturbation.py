"""冻结主模型：单个历史离散码替换后的教师强制与自主反馈。

只评分离散码 logits，不调用 VQ-VAE Decoder。四个分支共用正确音频、
文本与时间对齐信号，仅改变 j=k-1 的一个历史离散码及后续反馈来源。
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diagnose_vqvae_controls import save_json
from src.data.dataset import MultimodalDataset, multimodal_collate
from src.models.model import BlendshapeGenerator
from src.training.train_transformer import build_model
from src.training.vqvae_controls import controlled_logits
from src.training.vqvae_diagnostics import file_sha256

logger = logging.getLogger("history_perturbation")

BRANCH_NAMES = ("clean_tf", "perturbed_tf", "clean_free", "perturbed_free")
CORRESPONDING_CLEAN = {
    "clean_tf": "clean_tf",
    "perturbed_tf": "clean_tf",
    "clean_free": "clean_free",
    "perturbed_free": "clean_free",
}
METRIC_NAMES = (
    "ce",
    "accuracy",
    "agreement_with_clean_tf",
    "agreement_with_corresponding_clean",
)
DELTA_NAMES = (
    "delta_ce_tf",
    "delta_ce_free",
    "interaction_delta_free_minus_delta_tf",
)


@dataclass(frozen=True)
class ReplacementChoice:
    """旧教师强制在错误位置给出的确定性替换候选及原始预测状态。"""

    code: int
    truth_code: int
    probability: float
    rank: int
    original_argmax_code: int
    original_argmax_probability: float
    original_argmax_wrong: bool


def select_replacement_code(logits: torch.Tensor, truth_code: int) -> ReplacementChoice:
    """排除真值后取最高分码；稳定排序固定 tie 并给出替换码排名。"""
    if logits.ndim != 1:
        raise ValueError(f"logits 必须是一维，实际为 {tuple(logits.shape)}")
    if logits.numel() < 2:
        raise ValueError("码本至少需要两个离散码")
    values = logits.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("logits 含非有限值")
    if not 0 <= truth_code < values.numel():
        raise ValueError(f"truth_code={truth_code} 超出码本范围")

    probabilities = values.softmax(-1)
    original_argmax = int(values.argmax())
    candidates = values.clone()
    candidates[truth_code] = -torch.inf
    code = int(candidates.argmax())
    order = torch.argsort(values, descending=True, stable=True)
    rank = int(torch.nonzero(order == code, as_tuple=False)[0, 0]) + 1
    return ReplacementChoice(
        code=code,
        truth_code=truth_code,
        probability=float(probabilities[code]),
        rank=rank,
        original_argmax_code=original_argmax,
        original_argmax_probability=float(probabilities[original_argmax]),
        original_argmax_wrong=original_argmax != truth_code,
    )


def run_branches(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    memory: torch.Tensor,
    mask: torch.Tensor | None,
    target: torch.Tensor,
    prefix: torch.Tensor,
    count: int,
    replacement: torch.Tensor,
) -> dict[str, dict[str, torch.Tensor]]:
    """执行四个固定反馈分支，返回各自评分 logits 与完整 feedback。

    Args:
        model: 已加载的冻结 BlendshapeGenerator。
        audio: 投影后的固定窗口音频特征 (B, T_audio, d_model)。
        memory: 文本与时间对齐信号拼接的内存序列 (B, T_memory, d_model)。
        mask: memory 的 padding mask。
        target: 窗口真值离散码 (B, T)。
        prefix: 干净真值前缀 (B, k)；perturbed 分支只把末位改为 replacement。
        count: 释放后评分步数。
        replacement: 每个样本一个非真值替换码 (B,)。

    Returns:
        固定四键字典；每支含 `logits` (B, count, K) 与
        `feedback` (B, k + count)。feedback 的最后一个 argmax 或真值也保存，
        尽管它未再用于下一次推理。
    """
    if target.ndim != 2 or prefix.ndim != 2:
        raise ValueError("target 与 prefix 必须是二维张量")
    if target.shape[0] != prefix.shape[0]:
        raise ValueError("target 与 prefix 的批大小必须一致")
    if replacement.ndim != 1 or replacement.shape[0] != target.shape[0]:
        raise ValueError("replacement 必须是形状 (B,) 的张量")
    prefix_length = int(prefix.shape[1])
    if prefix_length < 1:
        raise ValueError("prefix_length 必须 >= 1")
    if count < 1:
        raise ValueError("count 必须 >= 1")
    if target.shape[1] < prefix_length + count:
        raise ValueError("target 长度不足以容纳 prefix + count")
    if not torch.equal(prefix, target[:, :prefix_length]):
        raise ValueError("prefix 必须是 target 的干净真值前缀")
    replacement = replacement.to(device=prefix.device, dtype=prefix.dtype)
    if bool((replacement == target[:, prefix_length - 1]).any()):
        raise ValueError("replacement 必须逐样本改变 j 位置的真值离散码")
    perturbed_prefix = prefix.clone()
    perturbed_prefix[:, prefix_length - 1] = replacement

    def unroll(initial: torch.Tensor, teacher_forcing: bool) -> dict[str, torch.Tensor]:
        history = initial
        steps: list[torch.Tensor] = []
        for offset in range(count):
            step = controlled_logits(model, audio, memory, history, mask)[:, -1]
            steps.append(step)
            appended = (
                target[:, prefix_length + offset]
                if teacher_forcing
                else step.argmax(-1)
            )
            history = torch.cat([history, appended[:, None]], dim=1)
        return {"logits": torch.stack(steps, dim=1), "feedback": history}

    branches = {
        "clean_tf": unroll(prefix, teacher_forcing=True),
        "perturbed_tf": unroll(perturbed_prefix, teacher_forcing=True),
        "clean_free": unroll(prefix, teacher_forcing=False),
        "perturbed_free": unroll(perturbed_prefix, teacher_forcing=False),
    }
    expected_tf = target[:, : prefix_length + count]
    expected_perturbed_tf = expected_tf.clone()
    expected_perturbed_tf[:, prefix_length - 1] = replacement
    if not torch.equal(branches["clean_tf"]["feedback"], expected_tf):
        raise AssertionError("clean_tf feedback 必须逐项使用真值")
    if not torch.equal(branches["perturbed_tf"]["feedback"], expected_perturbed_tf):
        raise AssertionError("perturbed_tf feedback 必须在 j 注入后逐项使用真值")
    if not torch.equal(branches["clean_free"]["feedback"][:, :prefix_length], prefix):
        raise AssertionError("clean_free feedback 前缀必须是干净真值")
    if not torch.equal(
        branches["perturbed_free"]["feedback"][:, :prefix_length],
        perturbed_prefix,
    ):
        raise AssertionError("perturbed_free feedback 前缀必须在 j 注入")
    for name in ("clean_free", "perturbed_free"):
        if not torch.equal(
            branches[name]["feedback"][:, prefix_length:],
            branches[name]["logits"].argmax(-1),
        ):
            raise AssertionError(f"{name} feedback 后缀必须来自每步 argmax")
    if not torch.equal(
        branches["perturbed_tf"]["logits"][:, 0],
        branches["perturbed_free"]["logits"][:, 0],
    ):
        raise AssertionError("第1步 perturbed_tf/perturbed_free 同输入 logits 不一致")
    if not torch.equal(
        branches["clean_tf"]["logits"][:, 0],
        branches["clean_free"]["logits"][:, 0],
    ):
        raise AssertionError("第1步 clean_tf/clean_free 同输入 logits 不一致")
    return branches


def score_branches(
    target_segment: torch.Tensor,
    branches: dict[str, dict[str, torch.Tensor]],
) -> dict[str, dict[str, torch.Tensor]]:
    """逐片段逐步计算 CE、准确率及两种一致率，不汇总或解码。"""
    target = target_segment.long()
    clean_tf_codes = branches["clean_tf"]["logits"].argmax(-1)
    output: dict[str, dict[str, torch.Tensor]] = {}
    for name in BRANCH_NAMES:
        logits = branches[name]["logits"]
        codes = logits.argmax(-1)
        corresponding = branches[CORRESPONDING_CLEAN[name]]["logits"].argmax(-1)
        ce = F.cross_entropy(
            logits.double().flatten(0, 1),
            target.flatten(),
            reduction="none",
        ).reshape_as(target)
        output[name] = {
            "ce": ce,
            "accuracy": (codes == target).double(),
            "agreement_with_clean_tf": (codes == clean_tf_codes).double(),
            "agreement_with_corresponding_clean": (codes == corresponding).double(),
        }
    return output


def paired_differences(
    metrics: dict[str, dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """同片段同位置做差；交互项只描述两种反馈策略的差值。"""
    delta_tf = metrics["perturbed_tf"]["ce"] - metrics["clean_tf"]["ce"]
    delta_free = metrics["perturbed_free"]["ce"] - metrics["clean_free"]["ce"]
    return {
        "delta_ce_tf": delta_tf,
        "delta_ce_free": delta_free,
        "interaction_delta_free_minus_delta_tf": delta_free - delta_tf,
    }


def _json_tensor(values: torch.Tensor) -> list[Any]:
    return values.detach().cpu().tolist()


def _metrics_to_json(metrics: dict[str, dict[str, torch.Tensor]]) -> dict[str, Any]:
    return {
        branch: {name: _json_tensor(values[name][0]) for name in METRIC_NAMES}
        for branch, values in metrics.items()
    }


def _per_clip_means(
    metrics: dict[str, dict[str, torch.Tensor]],
    deltas: dict[str, torch.Tensor],
) -> dict[str, Any]:
    return {
        "metrics": {
            branch: {name: float(values[name][0].mean()) for name in METRIC_NAMES}
            for branch, values in metrics.items()
        },
        "paired_delta": {
            name: float(values[0].mean()) for name, values in deltas.items()
        },
    }


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _delta_description(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {
            "n_clips": 0,
            "mean": None,
            "median": None,
            "positive_clips": 0,
            "zero_clips": 0,
            "negative_clips": 0,
        }
    return {
        "n_clips": len(values),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "positive_clips": int((array > 0).sum()),
        "zero_clips": int((array == 0).sum()),
        "negative_clips": int((array < 0).sum()),
    }


def aggregate_prefix(
    rows: list[dict[str, Any]], prefix_length: int, count: int
) -> dict[str, Any]:
    """片段等权聚合；每个片段先算 10 步均值，再跨片段平均。"""
    prefix = str(prefix_length)
    selected = [row for row in rows if prefix in row["prefixes"]]
    if not selected:
        return {
            "n_clips": 0,
            "clip_ids": [],
            "steps": [],
            "per_clip_mean": {"metrics": {}, "paired_delta": {}},
        }

    steps = []
    for offset in range(count):
        steps.append(
            {
                "distance_from_release": offset + 1,
                "absolute_code_index": prefix_length + offset,
                "n_clips": len(selected),
                "metrics": {
                    branch: {
                        name: _mean(
                            [
                                float(
                                    row["prefixes"][prefix]["metrics"][branch][name][
                                        offset
                                    ]
                                )
                                for row in selected
                            ]
                        )
                        for name in METRIC_NAMES
                    }
                    for branch in BRANCH_NAMES
                },
                "paired_delta": {
                    name: _mean(
                        [
                            float(row["prefixes"][prefix]["paired_delta"][name][offset])
                            for row in selected
                        ]
                    )
                    for name in DELTA_NAMES
                },
            }
        )

    return {
        "n_clips": len(selected),
        "clip_ids": [row["clip_id"] for row in selected],
        "steps": steps,
        "per_clip_mean": {
            "metrics": {
                branch: {
                    name: _mean(
                        [
                            float(
                                row["prefixes"][prefix]["per_clip_mean"]["metrics"][
                                    branch
                                ][name]
                            )
                            for row in selected
                        ]
                    )
                    for name in METRIC_NAMES
                }
                for branch in BRANCH_NAMES
            },
            "paired_delta": {
                name: _delta_description(
                    [
                        float(
                            row["prefixes"][prefix]["per_clip_mean"]["paired_delta"][
                                name
                            ]
                        )
                        for row in selected
                    ]
                )
                for name in DELTA_NAMES
            },
        },
    }


def aggregate_bucket(
    rows: list[dict[str, Any]], prefixes: list[int], count: int
) -> dict[str, Any]:
    """按前缀聚合，并在每个前缀内分列原 argmax 已错/正确两层。"""
    output: dict[str, Any] = {}
    for prefix in prefixes:
        cohort = {
            row["clip_id"]: row["prefixes"][str(prefix)]["replacement"][
                "original_argmax_wrong"
            ]
            for row in rows
            if str(prefix) in row["prefixes"]
        }
        result = aggregate_prefix(rows, prefix, count)
        result["by_original_argmax"] = {
            state: aggregate_prefix(
                [row for row in rows if cohort.get(row["clip_id"]) == expected],
                prefix,
                count,
            )
            for state, expected in (("wrong", True), ("correct", False))
        }
        output[str(prefix)] = result
    return output


def _expected_counts(
    rows: list[dict[str, Any]], prefixes: list[int]
) -> dict[str, dict[str, int]]:
    output: dict[str, dict[str, int]] = {}
    for prefix in prefixes:
        selected = [row for row in rows if str(prefix) in row["prefixes"]]
        output[str(prefix)] = {
            "all": len(selected),
            "admitted": sum(row["admitted"] for row in selected),
            "original_argmax_wrong": sum(
                row["prefixes"][str(prefix)]["replacement"]["original_argmax_wrong"]
                for row in selected
            ),
            "admitted_original_argmax_wrong": sum(
                row["admitted"]
                and row["prefixes"][str(prefix)]["replacement"]["original_argmax_wrong"]
                for row in selected
            ),
        }
    return output


def _verify_counts(
    cfg: DictConfig, group: str, rows: list[dict[str, Any]], prefixes: list[int]
) -> None:
    exp = cfg.training.history_perturbation
    if int(exp.per_source) != int(exp.expected_counts_per_source):
        return
    observed = _expected_counts(rows, prefixes)
    expected = OmegaConf.to_container(exp.expected_counts[group], resolve=True)
    assert isinstance(expected, dict)
    if observed != expected:
        raise AssertionError(
            f"{group} 固定队列计数不符: observed={observed}, expected={expected}"
        )


def _prepare_root(root: Path, exp: DictConfig) -> None:
    artifacts = (
        any(root.glob("*/results.json"))
        or any(root.glob("*/*.pt"))
        or any(
            path.is_file()
            for group in exp.groups
            for path in (root / str(group)).rglob("*")
        )
        or any(
            (root / name).is_file()
            for name in (
                "run_manifest.json",
                "config.yaml",
                "fingerprints.json",
                "complete.json",
            )
        )
    )
    if not artifacts:
        return
    raise FileExistsError("结果目录已存在实验产物；请使用新目录，禁止覆盖")


def _group_paths(
    cfg: DictConfig,
    group: str,
) -> tuple[Path, Path, Path, Path, Path]:
    exp = cfg.training.history_perturbation
    baseline = Path(str(exp.baseline_root)) / group / "results.json"
    controls = Path(str(exp.controls_root)) / group / "results.json"
    admission = Path(str(exp.admission_root)) / "admitted_clips.json"
    checkpoint = (
        Path(str(exp.weights_root)) / group / "stage2/transformer/generator_best.pt"
    )
    vqvae_checkpoint = Path(str(exp.weights_root)) / group / "vqvae_best.pt"
    return baseline, controls, admission, checkpoint, vqvae_checkpoint


def _collect_input_paths(
    cfg: DictConfig,
    group: str,
    selected: list[dict[str, Any]],
    baseline_path: Path,
    controls_path: Path,
    admission_path: Path,
    splits_path: Path,
    checkpoint: Path,
    vqvae_checkpoint: Path,
) -> list[Path]:
    exp = cfg.training.history_perturbation
    data_root = Path(str(exp.codes_root)) / group
    paths = [
        baseline_path,
        controls_path,
        admission_path,
        splits_path,
        checkpoint,
        vqvae_checkpoint,
        Path(__file__).resolve(),
        Path("configs/training/history_perturbation.yaml"),
        Path("configs/training/audio_history.yaml"),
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
        Path("src/training/vqvae_diagnostics.py"),
        Path("scripts/diagnose_vqvae_controls.py"),
        Path(str(exp.root)) / "config.yaml",
    ]
    for row in selected:
        clip_id = str(row["clip_id"])
        paths.append(Path(str(exp.baseline_root)) / group / f"{clip_id}.pt")
        paths.extend(
            data_root / clip_id / f"{clip_id}{suffix}"
            for suffix in (
                "_codes.npy",
                "_blendshape.npy",
                "_audio_features.pt",
                "_alignment.json",
                "_summary.json",
            )
        )
    return paths


def _replacement_json(
    choice: ReplacementChoice,
    original_tf_logits: torch.Tensor,
) -> dict[str, Any]:
    probabilities = original_tf_logits.double().softmax(-1)
    return {
        "target_code_j": choice.truth_code,
        "original_argmax_j": choice.original_argmax_code,
        "replacement_code": choice.code,
        "replacement_equals_original_argmax": (
            choice.code == choice.original_argmax_code
        ),
        "original_argmax_wrong": choice.original_argmax_wrong,
        "replacement_probability": choice.probability,
        "replacement_rank": choice.rank,
        "original_argmax_probability": choice.original_argmax_probability,
        "truth_probability": float(probabilities[choice.truth_code]),
    }


def run_group(
    cfg: DictConfig, group: str, root: Path
) -> tuple[dict[str, Any], dict[str, str]]:
    """复验全部旧指纹后执行一组；结果完成标志延后到最终哈希复验之后。"""
    exp = cfg.training.history_perturbation
    baseline_path, controls_path, admission_path, checkpoint, vqvae_checkpoint = (
        _group_paths(cfg, group)
    )
    splits_path = Path(str(cfg.training.vqvae_experiment.splits_file))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    controls = json.loads(controls_path.read_text(encoding="utf-8"))
    if not baseline.get("complete") or not controls.get("complete"):
        raise ValueError(f"{group} 既有基线未完成")

    sources = list(dict.fromkeys(str(row["source"]) for row in controls["clips"]))
    selected = [
        row
        for source in sources
        for row in [
            candidate
            for candidate in controls["clips"]
            if str(candidate["source"]) == source
        ][: int(exp.per_source)]
    ]
    ids = [str(row["clip_id"]) for row in selected]
    all_ids = [str(row["clip_id"]) for row in controls["clips"]]
    baseline_ids = {str(row["clip_id"]) for row in baseline["clips"]}
    if set(all_ids) != baseline_ids:
        raise ValueError("既有对照组与音频历史基线不是同一批 45 个片段")
    if len(ids) != len(set(ids)) or not set(all_ids).issubset(
        json.loads(splits_path.read_text(encoding="utf-8"))["val"]
    ):
        raise ValueError("必须复用无重复的既有验证片段")
    admitted = set(json.loads(admission_path.read_text(encoding="utf-8"))["val"])

    # 旧基线指纹是加载模型、张量与共用实现前的硬门禁。
    for path, expected in baseline["fingerprints"].items():
        if file_sha256(Path(path)) != expected:
            raise ValueError(f"既有基线输入已改变: {path}")

    if file_sha256(checkpoint) != controls["checkpoint_sha256"]:
        raise ValueError("主模型权重不匹配原对照")
    input_paths = _collect_input_paths(
        cfg,
        group,
        selected,
        baseline_path,
        controls_path,
        admission_path,
        splits_path,
        checkpoint,
        vqvae_checkpoint,
    )
    fingerprints = {
        str(path): str(expected) for path, expected in baseline["fingerprints"].items()
    }
    fingerprints.update(
        {str(path): file_sha256(path) for path in dict.fromkeys(input_paths)}
    )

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
    dataset = MultimodalDataset(
        str(data_root),
        all_ids,
        seq_len=int(cfg.data.seq_len),
        stride=int(cfg.data.stride),
        fps=int(cfg.data.fps),
        max_words=int(cfg.data.max_words),
        audio_feature_fps=float(cfg.data.audio_feature_fps),
        max_cached_clips=int(cfg.data.max_cached_clips),
    )
    first_windows = {
        all_ids[clip_index]: index
        for index, (clip_index, start) in enumerate(dataset.windows)
        if start == 0
    }
    prefixes = [int(value) for value in exp.prefix_codes]
    count = int(exp.scoring_codes)
    if int(cfg.data.seq_len) != int(exp.window_codes) * 3:
        raise ValueError("data.seq_len 必须对应配置的 window_codes")
    if any(prefix + count > int(exp.window_codes) for prefix in prefixes):
        raise ValueError("评分区间超出首个 3 秒窗口")

    group_root = root / group
    group_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for index, clip_id in enumerate(ids):
            old_path = Path(str(exp.baseline_root)) / group / f"{clip_id}.pt"
            old = torch.load(old_path, weights_only=True, map_location="cpu")
            sample = dataset[first_windows[clip_id]]
            batch = multimodal_collate([sample])
            codes = batch["codes"].to(device)
            valid = int(sample["valid_codes"])
            if codes.shape[1] != int(exp.window_codes):
                raise AssertionError("首窗口离散码数不符合 3 秒契约")
            if not torch.equal(codes.cpu(), old["target_codes"]):
                raise AssertionError("真值离散码未复现旧音频历史产物")

            audio = model.audio_encoder(batch["audio_features"].to(device))
            mask = batch["memory_mask"].to(device)
            memory = torch.cat(
                [
                    model.text_encoder(batch["text"]).to(audio.dtype),
                    model.alignment(batch["timestamps"].to(device)).to(audio.dtype),
                ],
                dim=1,
            )
            prefix_rows: dict[str, Any] = {}
            tensor_prefixes: dict[str, Any] = {}
            for prefix_length in prefixes:
                if valid < prefix_length + count:
                    continue
                position = prefix_length - 1
                old_tf = old["logits"]["tf_correct"].to(device)
                original_logits = old_tf[0, position]
                choice = select_replacement_code(
                    original_logits, int(codes[0, position])
                )
                replacement = torch.tensor(
                    [choice.code], device=device, dtype=torch.long
                )
                branches = run_branches(
                    model,
                    audio,
                    memory,
                    mask,
                    codes,
                    codes[:, :prefix_length],
                    count,
                    replacement,
                )

                old_segment = old_tf[:, prefix_length : prefix_length + count]
                clean_tf_old_error = float(
                    (branches["clean_tf"]["logits"] - old_segment).abs().max()
                )
                torch.testing.assert_close(
                    branches["clean_tf"]["logits"],
                    old_segment,
                    atol=float(exp.atol),
                    rtol=float(exp.rtol),
                )
                if not torch.equal(
                    branches["clean_tf"]["logits"].argmax(-1),
                    old_segment.argmax(-1),
                ):
                    raise AssertionError("clean_tf argmax 未复现旧教师强制")

                continuation_key = str(prefix_length)
                if continuation_key not in old["continuations"]:
                    raise AssertionError(f"旧真值前缀续写缺少 k={prefix_length} 队列")
                old_continuation = old["continuations"][continuation_key]
                old_free_logits = old_continuation["logits"].to(device)
                old_feedback = old_continuation["feedback"].to(device)
                clean_free_old_error = float(
                    (branches["clean_free"]["logits"] - old_free_logits).abs().max()
                )
                torch.testing.assert_close(
                    branches["clean_free"]["logits"],
                    old_free_logits,
                    atol=float(exp.atol),
                    rtol=float(exp.rtol),
                )
                if not torch.equal(
                    branches["clean_free"]["logits"].argmax(-1),
                    old_free_logits.argmax(-1),
                ):
                    raise AssertionError("clean_free argmax 未复现旧续写")
                if not torch.equal(branches["clean_free"]["feedback"], old_feedback):
                    raise AssertionError("clean_free feedback 未复现旧续写")

                clean_first_step_error = float(
                    (
                        branches["clean_tf"]["logits"][:, 0]
                        - branches["clean_free"]["logits"][:, 0]
                    )
                    .abs()
                    .max()
                )
                perturbed_first_step_error = float(
                    (
                        branches["perturbed_tf"]["logits"][:, 0]
                        - branches["perturbed_free"]["logits"][:, 0]
                    )
                    .abs()
                    .max()
                )
                target_segment = codes[:, prefix_length : prefix_length + count]
                metrics = score_branches(target_segment, branches)
                deltas = paired_differences(metrics)
                prefix_rows[str(prefix_length)] = {
                    "target_codes": _json_tensor(target_segment[0]),
                    "replacement": _replacement_json(choice, original_logits),
                    "parity": {
                        "j": position,
                        "k": prefix_length,
                        "absolute_indices": list(
                            range(prefix_length, prefix_length + count)
                        ),
                        "clean_tf_vs_old_max_error": clean_tf_old_error,
                        "clean_free_vs_old_max_error": clean_free_old_error,
                        "clean_first_step_tf_free_max_error": clean_first_step_error,
                        "perturbed_first_step_tf_free_max_error": (
                            perturbed_first_step_error
                        ),
                        "clean_tf_vs_old_argmax_exact": torch.equal(
                            branches["clean_tf"]["logits"].argmax(-1),
                            old_segment.argmax(-1),
                        ),
                        "clean_free_vs_old_argmax_exact": torch.equal(
                            branches["clean_free"]["logits"].argmax(-1),
                            old_free_logits.argmax(-1),
                        ),
                        "clean_first_step_argmax_exact": torch.equal(
                            branches["clean_tf"]["logits"][:, 0].argmax(-1),
                            branches["clean_free"]["logits"][:, 0].argmax(-1),
                        ),
                        "perturbed_first_step_argmax_exact": torch.equal(
                            branches["perturbed_tf"]["logits"][:, 0].argmax(-1),
                            branches["perturbed_free"]["logits"][:, 0].argmax(-1),
                        ),
                    },
                    "metrics": _metrics_to_json(metrics),
                    "paired_delta": {
                        name: _json_tensor(values[0]) for name, values in deltas.items()
                    },
                    "per_clip_mean": _per_clip_means(metrics, deltas),
                }
                tensor_prefixes[str(prefix_length)] = {
                    "target_codes": target_segment[0].cpu(),
                    "original_tf_logits_at_j": original_logits.cpu(),
                    "branches": {
                        name: {
                            key: value[0].cpu() for key, value in branches[name].items()
                        }
                        for name in BRANCH_NAMES
                    },
                }

            source = str(
                next(row["source"] for row in selected if row["clip_id"] == clip_id)
            )
            rows.append(
                {
                    "clip_id": clip_id,
                    "source": source,
                    "admitted": clip_id in admitted,
                    "valid_codes": valid,
                    "prefixes": prefix_rows,
                }
            )
            torch.save(
                {
                    "clip_id": clip_id,
                    "group": group,
                    "valid_codes": valid,
                    "target_codes": codes[0].cpu(),
                    "prefixes": tensor_prefixes,
                },
                group_root / f"{clip_id}.pt",
            )
            save_json(
                group_root / "results.json",
                {
                    "group": group,
                    "complete": False,
                    "fingerprint_verified": False,
                    "selected_ids": ids,
                    "clips": rows,
                },
            )
            logger.warning(
                "[history_perturbation] %s %d/%d %s",
                group,
                index + 1,
                len(ids),
                clip_id,
            )

    _verify_counts(cfg, group, rows, prefixes)
    for path, expected in fingerprints.items():
        if file_sha256(Path(path)) != expected:
            raise AssertionError(f"运行期间输入已改变: {path}")

    sources = list(dict.fromkeys(row["source"] for row in rows))
    summary = {
        "all": aggregate_bucket(rows, prefixes, count),
        "admitted": aggregate_bucket(
            [row for row in rows if row["admitted"]], prefixes, count
        ),
        "excluded": aggregate_bucket(
            [row for row in rows if not row["admitted"]], prefixes, count
        ),
        "by_source": {
            source: aggregate_bucket(
                [row for row in rows if row["source"] == source], prefixes, count
            )
            for source in sources
        },
    }
    report = {
        "group": group,
        "complete": True,
        "fingerprint_verified": True,
        "per_source": int(exp.per_source),
        "scoring": "discrete_codes_only",
        "n_clips": len(rows),
        "n_admitted": sum(row["admitted"] for row in rows),
        "n_excluded": sum(not row["admitted"] for row in rows),
        "selected_ids": ids,
        "cohort_counts": _expected_counts(rows, prefixes),
        "clips": rows,
        "summary": summary,
        "fingerprints": fingerprints,
        "interpretation_boundaries": {
            "original_argmax_wrong_subset": (
                "选择性非随机子集，仅作补充，不代表总体错误发生率"
            ),
            "prefix_length_cohorts": (
                "不同 k 使用不同固定队列，不作前缀长度的因果比较"
            ),
            "interaction_delta": (
                "interaction_delta_free_minus_delta_tf 只描述配对差值之差，"
                "不是责任比例或因果归因"
            ),
            "decoder": "不调用 VQ-VAE Decoder，不报告 Blendshape 物理指标",
        },
    }
    save_json(group_root / "results.json", report)
    return report, fingerprints


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """不训练、不解码；完成标志只在全部指纹与门禁复验后写入。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    exp = cfg.training.history_perturbation
    root = Path(str(exp.root))
    _prepare_root(root, exp)
    root.mkdir(parents=True, exist_ok=True)
    save_json(
        root / "run_manifest.json",
        {
            "per_source": int(exp.per_source),
            "groups": [str(group) for group in exp.groups],
            "prefix_codes": [int(value) for value in exp.prefix_codes],
            "scoring_codes": int(exp.scoring_codes),
        },
    )
    OmegaConf.save(cfg, root / "config.yaml", resolve=True)

    all_fingerprints: dict[str, str] = {}
    for group in exp.groups:
        _, fingerprints = run_group(cfg, str(group), root)
        all_fingerprints.update(fingerprints)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for path, expected in all_fingerprints.items():
        if file_sha256(Path(path)) != expected:
            raise AssertionError(f"全部运行结束后输入已改变: {path}")
    save_json(
        root / "fingerprints.json",
        {
            "verified": True,
            "files": all_fingerprints,
        },
    )
    save_json(
        root / "complete.json",
        {
            "complete": True,
            "fingerprints_verified": True,
            "groups": [str(group) for group in exp.groups],
            "per_source": int(exp.per_source),
        },
    )


if __name__ == "__main__":
    main()
