"""冻结主模型：固定历史的音频错配，以及真值前缀释放后的逐步预测。

A 完整窗口解码后裁有效帧；B 只评分续写 logits，避免 Decoder 上下文混杂。
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diagnose_main_model_decoding import mouth_correlation, summarize
from scripts.diagnose_vqvae_controls import save_json
from src.data.dataset import MultimodalDataset, multimodal_collate
from src.models.model import BlendshapeGenerator
from src.training.train_transformer import build_model
from src.training.vqvae_controls import controlled_logits
from src.training.vqvae_diagnostics import file_sha256
from src.training.vqvae_predictability import physical_metrics

logger = logging.getLogger("audio_history")


def fixed_history_logits(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    memory: torch.Tensor,
    mask: torch.Tensor | None,
    history: torch.Tensor,
) -> torch.Tensor:
    """按旧逐步计算形状回放固定历史；当前预测绝不改变后续历史。"""
    return torch.stack(
        [
            controlled_logits(model, audio, memory, history[:, :k], mask)[:, -1]
            for k in range(history.shape[1] + 1)
        ],
        dim=1,
    )


def continuation_logits(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    memory: torch.Tensor,
    mask: torch.Tensor | None,
    prefix: torch.Tensor,
    count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """真值前缀只作为历史；保存的每一步预测均来自当前 logits。"""
    history = prefix.clone()
    steps = []
    for _ in range(count):
        step = controlled_logits(model, audio, memory, history, mask)[:, -1]
        steps.append(step)
        history = torch.cat([history, step.argmax(-1)[:, None]], dim=1)
    return torch.stack(steps, dim=1), history


def decode_endpoints(
    model: BlendshapeGenerator, logits: torch.Tensor, temperature: float
) -> dict[str, torch.Tensor]:
    """只比较两个既定末端，全部位置解码后再由调用方裁有效帧。"""
    vectors = (logits.double() / temperature).softmax(-1)
    codebook = model.vqvae.quantizer.codebook
    return {
        "argmax": model.decode_codes(logits.argmax(-1)),
        "soft_direct": model.vqvae.decoder(
            (vectors @ codebook.double()).to(codebook.dtype)
        ),
    }


def code_statistics(
    logits: torch.Tensor, target: torch.Tensor, teacher: torch.Tensor
) -> dict[str, torch.Tensor]:
    """保留逐位置 CE、准确率及与同位置 TF argmax 一致率。"""
    return {
        "ce": -logits.double()
        .log_softmax(-1)
        .gather(-1, target[..., None])
        .squeeze(-1),
        "accuracy": (logits.argmax(-1) == target).double(),
        "agreement_with_tf": (logits.argmax(-1) == teacher.argmax(-1)).double(),
    }


def mean_statistics(values: dict[str, torch.Tensor]) -> dict[str, float]:
    return {key: float(value.mean()) for key, value in values.items()}


def aggregate_a(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """片段等权；音频配对差均定义为 donor 减 correct。"""
    result = summarize(rows)
    if not rows:
        return result
    result["codes"] = {
        branch: {
            key: float(np.mean([r["codes"][branch][key] for r in rows]))
            for key in rows[0]["codes"][branch]
        }
        for branch in rows[0]["codes"]
    }
    paired = {}
    for history in ["tf", "free"]:
        paired[history] = {
            "ce_donor_minus_correct": float(
                np.mean(
                    [
                        r["codes"][f"{history}_donor"]["ce"]
                        - r["codes"][f"{history}_correct"]["ce"]
                        for r in rows
                    ]
                )
            ),
            "correct_audio_lower_ce_clips": sum(
                r["codes"][f"{history}_correct"]["ce"]
                < r["codes"][f"{history}_donor"]["ce"]
                for r in rows
            ),
        }
        for endpoint in ["argmax", "soft_direct"]:
            for metric in ["mouth_centered_mse_10hz", "mouth_velocity_mae"]:
                differences = [
                    r["metrics"][f"{history}_donor_{endpoint}"][metric]
                    - r["metrics"][f"{history}_correct_{endpoint}"][metric]
                    for r in rows
                ]
                paired[history][f"{endpoint}_{metric}_donor_minus_correct"] = float(
                    np.mean(differences)
                )
                paired[history][f"{endpoint}_{metric}_correct_better_clips"] = sum(
                    d > 0 for d in differences
                )
    result["paired_audio"] = paired
    return result


def aggregate_b(rows: list[dict[str, Any]], prefixes: list[int]) -> dict[str, Any]:
    """每个前缀固定队列，每个距离片段等权；不同前缀队列不直接比较。"""
    output = {}
    for prefix in prefixes:
        selected = [r for r in rows if str(prefix) in r["continuations"]]
        output[str(prefix)] = {
            "n_clips": len(selected),
            "clip_ids": [r["clip_id"] for r in selected],
            "source_counts": {
                s: sum(r["source"] == s for r in selected)
                for s in sorted({r["source"] for r in rows})
            },
            "steps": [],
        }
        if not selected:
            continue
        count = len(selected[0]["continuations"][str(prefix)]["warm"]["ce"])
        for h in range(count):
            values = {
                mode: {
                    key: float(
                        np.mean(
                            [
                                r["continuations"][str(prefix)][mode][key][h]
                                for r in selected
                            ]
                        )
                    )
                    for key in ["ce", "accuracy", "agreement_with_tf"]
                }
                for mode in ["tf", "free", "warm"]
            }
            output[str(prefix)]["steps"].append(
                {
                    "distance_from_release": h + 1,
                    "absolute_code_index": prefix + h,
                    "n_clips": len(selected),
                    "metrics": values,
                }
            )
    return output


def run_group(cfg: DictConfig, group: str, root: Path) -> None:
    exp = cfg.training.audio_history
    baseline_root = Path(str(exp.baseline_root)) / group
    baseline_path = baseline_root / "results.json"
    controls_path = Path(str(exp.controls_root)) / group / "results.json"
    admission_path = Path(str(exp.admission_root)) / "admitted_clips.json"
    splits_path = Path(str(cfg.training.vqvae_experiment.splits_file))
    baseline = json.loads(baseline_path.read_text())
    controls = json.loads(controls_path.read_text())
    if not baseline["complete"] or not controls["complete"]:
        raise ValueError("既有基线未完成")
    sources = list(dict.fromkeys(r["source"] for r in controls["clips"]))
    selected = [
        r
        for s in sources
        for r in [r for r in controls["clips"] if r["source"] == s][
            : int(exp.per_source)
        ]
    ]
    ids = [r["clip_id"] for r in selected]
    all_ids = [r["clip_id"] for r in controls["clips"]]
    references = {r["clip_id"]: r for r in baseline["clips"]}
    controls_by_id = {r["clip_id"]: r for r in controls["clips"]}
    admitted = set(json.loads(admission_path.read_text())["val"])
    if len(ids) != len(set(ids)) or not set(all_ids).issubset(
        json.loads(splits_path.read_text())["val"]
    ):
        raise ValueError("必须复用无重复的既有验证片段")
    checkpoint = (
        Path(str(exp.weights_root)) / group / "stage2/transformer/generator_best.pt"
    )
    vqvae_checkpoint = Path(str(exp.weights_root)) / group / "vqvae_best.pt"
    paths = [
        baseline_path,
        controls_path,
        admission_path,
        splits_path,
        checkpoint,
        vqvae_checkpoint,
        Path(__file__),
        Path("configs/training/audio_history.yaml"),
        Path("scripts/diagnose_main_model_decoding.py"),
    ]
    fingerprints = {str(p): file_sha256(p) for p in paths}
    if fingerprints[str(checkpoint)] != controls["checkpoint_sha256"]:
        raise ValueError("主模型权重不匹配原对照")
    # 基线已有指纹是契约的一部分，加载前核验权重、输入与共用实现。
    for path, expected in baseline["fingerprints"].items():
        if file_sha256(Path(path)) != expected:
            raise ValueError(f"既有基线输入已改变: {path}")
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
    windows = {
        all_ids[c]: i for i, (c, start) in enumerate(dataset.windows) if start == 0
    }
    group_root = root / group
    group_root.mkdir(parents=True, exist_ok=True)
    prefixes = [int(k) for k in exp.prefix_codes]
    rows = []
    with torch.inference_mode():
        for index, reference in enumerate(selected):
            clip_id, donor_id = reference["clip_id"], reference["donor_clip_id"]
            if (
                donor_id == clip_id
                or controls_by_id[donor_id]["source"] != reference["source"]
            ):
                raise ValueError("音频 donor 必须同来源且不是目标片段")
            old_path = baseline_root / f"{clip_id}.pt"
            input_paths = [old_path]
            input_paths += [
                data_root / c / f"{c}{suffix}"
                for c in [clip_id, donor_id]
                for suffix in [
                    "_codes.npy",
                    "_blendshape.npy",
                    "_audio_features.pt",
                    "_alignment.json",
                    "_summary.json",
                ]
            ]
            fingerprints.update({str(p): file_sha256(p) for p in input_paths})
            old = torch.load(old_path, weights_only=True, map_location="cpu")
            sample, donor = dataset[windows[clip_id]], dataset[windows[donor_id]]
            batch = multimodal_collate([sample])
            codes = batch["codes"].to(device)
            valid = int(sample["valid_codes"])
            frames = 3 * valid
            truth = sample["blendshape"][:frames].cpu()
            if not torch.equal(codes.cpu(), old["codes"]["truth"]) or not torch.equal(
                truth, old["truth"]
            ):
                raise AssertionError("真值输入未复现上轮")
            audio = model.audio_encoder(batch["audio_features"].to(device))
            donor_audio = model.audio_encoder(donor["audio_features"][None].to(device))
            if donor_audio.shape != audio.shape:
                raise AssertionError("错配音频必须保持固定窗口长度")
            mask = batch["memory_mask"].to(device)
            memory = torch.cat(
                [
                    model.text_encoder(batch["text"]).to(audio.dtype),
                    model.alignment(batch["timestamps"].to(device)).to(audio.dtype),
                ],
                dim=1,
            )
            histories = {
                "tf": codes[:, :-1],
                "free": old["codes"]["free_history"][:, :-1].to(device),
            }
            logits, predictions, statistics, parity = {}, {}, {}, {}
            for history_name, history in histories.items():
                for audio_name, audio_value in [
                    ("correct", audio),
                    ("donor", donor_audio),
                ]:
                    name = f"{history_name}_{audio_name}"
                    values = (
                        controlled_logits(model, audio_value, memory, history, mask)
                        if history_name == "tf"
                        else fixed_history_logits(
                            model, audio_value, memory, mask, history
                        )
                    )
                    logits[name] = values
                    decoded = decode_endpoints(model, values, float(exp.temperature))
                    predictions.update(
                        {f"{name}_{k}": v[0, :frames].cpu() for k, v in decoded.items()}
                    )
                replay = logits[f"{history_name}_correct"]
                previous = old["logits"][history_name].to(device)
                torch.testing.assert_close(
                    replay, previous, atol=float(exp.atol), rtol=float(exp.rtol)
                )
                if not torch.equal(
                    replay.argmax(-1).cpu(), old["codes"][f"{history_name}_argmax"]
                ):
                    raise AssertionError("固定历史重放未复现全30码轨迹")
                parity[f"{history_name}_baseline_logits_max_error"] = float(
                    (replay - previous).abs().max()
                )
                for audio_name in ["correct", "donor"]:
                    name = f"{history_name}_{audio_name}"
                    statistics[name] = mean_statistics(
                        code_statistics(
                            logits[name][:, :valid],
                            codes[:, :valid],
                            logits["tf_correct"][:, :valid],
                        )
                    )
                    statistics[name]["changed_vs_correct"] = float(
                        (
                            logits[name][:, :valid].argmax(-1)
                            != replay[:, :valid].argmax(-1)
                        )
                        .double()
                        .mean()
                    )
            legacy_ce = reference["conditional"]["teacher_wrong_audio"]["ce"]
            parity["tf_donor_legacy_ce_error"] = abs(
                statistics["tf_donor"]["ce"] - legacy_ce
            )
            if parity["tf_donor_legacy_ce_error"] > float(exp.atol):
                raise AssertionError("音频 donor 未复现原TF错配对照")
            predictions["training_phase_mean"] = old["predictions"][
                "training_phase_mean"
            ]
            predictions["training_channel_mean"] = old["predictions"][
                "training_channel_mean"
            ]
            predictions["truth"] = truth
            metrics = {}
            for name, prediction in predictions.items():
                metrics[name] = physical_metrics(
                    prediction.reshape(valid, -1),
                    truth.reshape(valid, -1),
                    [clip_id],
                    [valid],
                )["aggregate"]
                metrics[name].update(
                    mouth_correlation(
                        prediction, truth, float(exp.correlation_std_floor)
                    )
                )
            errors = []
            for history_name in ["tf", "free"]:
                for endpoint in ["argmax", "soft_direct"]:
                    old_metrics = references[clip_id]["metrics"][
                        f"{history_name}_{endpoint}"
                    ]
                    new_metrics = metrics[f"{history_name}_correct_{endpoint}"]
                    errors.extend(
                        (
                            abs(float(value) - float(old_metrics[key])),
                            history_name,
                            endpoint,
                            key,
                            float(value),
                            float(old_metrics[key]),
                        )
                        for key, value in new_metrics.items()
                        if value is not None and old_metrics[key] is not None
                    )
                    parity[f"{history_name}_{endpoint}_prediction_max_error"] = float(
                        (
                            predictions[f"{history_name}_correct_{endpoint}"]
                            - old["predictions"][f"{history_name}_{endpoint}"]
                        )
                        .abs()
                        .max()
                    )
            parity["baseline_physical_max_error"] = max(e[0] for e in errors)
            if parity["baseline_physical_max_error"] > float(exp.metric_atol):
                logger.error(
                    "[parity] %s %s logits/predictions: %s", group, clip_id, parity
                )
                for error, history_name, endpoint, key, new, previous in sorted(
                    errors, reverse=True
                )[:8]:
                    logger.error(
                        "[parity] %s_%s %s error=%.12g new=%.12g old=%.12g",
                        history_name,
                        endpoint,
                        key,
                        error,
                        new,
                        previous,
                    )
                raise AssertionError("正确音频固定历史物理指标未复现上轮")
            continuations, continuation_tensors = {}, {}
            for prefix in prefixes:
                count = int(exp.continuation_codes)
                if valid < prefix + count:
                    continue
                warm, feedback = continuation_logits(
                    model, audio, memory, mask, codes[:, :prefix], count
                )
                teacher = logits["tf_correct"][:, prefix : prefix + count]
                torch.testing.assert_close(
                    warm[:, 0],
                    teacher[:, 0],
                    atol=float(exp.atol),
                    rtol=float(exp.rtol),
                )
                if not torch.equal(warm[:, 0].argmax(-1), teacher[:, 0].argmax(-1)):
                    raise AssertionError("释放第一步 argmax 未复现 TF 同位置")
                if not torch.equal(feedback[:, prefix:], warm.argmax(-1)):
                    raise AssertionError("续写反馈必须来自argmax，禁止真值混入预测")
                parity[f"prefix_{prefix}_release_tf_logits_max_error"] = float(
                    (warm[:, 0] - teacher[:, 0]).abs().max()
                )
                modes = {
                    "tf": teacher,
                    "free": logits["free_correct"][:, prefix : prefix + count],
                    "warm": warm,
                }
                continuations[str(prefix)] = {
                    mode: {
                        key: value[0].cpu().tolist()
                        for key, value in code_statistics(
                            values, codes[:, prefix : prefix + count], teacher
                        ).items()
                    }
                    for mode, values in modes.items()
                }
                continuation_tensors[str(prefix)] = {
                    "logits": warm.cpu(),
                    "feedback": feedback.cpu(),
                }
            row = {
                "clip_id": clip_id,
                "donor_clip_id": donor_id,
                "source": reference["source"],
                "admitted": clip_id in admitted,
                "valid_codes": valid,
                "original_duration_group": references[clip_id][
                    "original_duration_group"
                ],
                "parity": parity,
                "metrics": metrics,
                "codes": statistics,
                "continuations": continuations,
            }
            rows.append(row)
            torch.save(
                {
                    "clip_id": clip_id,
                    "donor_clip_id": donor_id,
                    "valid_codes": valid,
                    "truth": truth,
                    "target_codes": codes.cpu(),
                    "histories": {k: v.cpu() for k, v in histories.items()},
                    "logits": {k: v.cpu() for k, v in logits.items()},
                    "predictions": predictions,
                    "continuations": continuation_tensors,
                },
                group_root / f"{clip_id}.pt",
            )
            save_json(
                group_root / "results.json",
                {
                    "group": group,
                    "complete": len(rows) == len(ids),
                    "fingerprints": fingerprints,
                    "selected_ids": ids,
                    "clips": rows,
                    "summary": {
                        "all": {
                            "audio": aggregate_a(rows),
                            "history": aggregate_b(rows, prefixes),
                        },
                        "admitted": {
                            "audio": aggregate_a([r for r in rows if r["admitted"]]),
                            "history": aggregate_b(
                                [r for r in rows if r["admitted"]], prefixes
                            ),
                        },
                        "excluded": {
                            "audio": aggregate_a(
                                [r for r in rows if not r["admitted"]]
                            ),
                            "history": aggregate_b(
                                [r for r in rows if not r["admitted"]], prefixes
                            ),
                        },
                        "by_source": {
                            s: {
                                "audio": aggregate_a(
                                    [r for r in rows if r["source"] == s]
                                ),
                                "history": aggregate_b(
                                    [r for r in rows if r["source"] == s], prefixes
                                ),
                            }
                            for s in sources
                        },
                        "by_original_duration": {
                            s: aggregate_a(
                                [r for r in rows if r["original_duration_group"] == s]
                            )
                            for s in ["short", "medium", "long"]
                        },
                    },
                },
            )
            logger.warning(
                "[audio_history] %s %d/%d %s", group, index + 1, len(ids), clip_id
            )
    for path, expected in fingerprints.items():
        if file_sha256(Path(path)) != expected:
            raise AssertionError(f"运行期间输入已改变: {path}")


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """不训练、不覆盖旧产物，两组按相同协议串行运行。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(str(cfg.training.audio_history.root))
    if any(root.glob("*/results.json")) or any(root.glob("*/*.pt")):
        raise FileExistsError("结果目录已存在，请使用新目录，禁止覆盖")
    root.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, root / "config.yaml", resolve=True)
    for group in cfg.training.audio_history.groups:
        run_group(cfg, str(group), root)
        gc.collect()
        torch.cuda.empty_cache()
    save_json(
        root / "complete.json",
        {"complete": True, "groups": list(cfg.training.audio_history.groups)},
    )


if __name__ == "__main__":
    main()
