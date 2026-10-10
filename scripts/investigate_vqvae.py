"""顺序诊断：历史与条件、训练拐点、编码上下文、数据时间契约。

主模型与 VQ-VAE 始终冻结；训练的仅是独立线性诊断分类头。
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import MultimodalDataset, multimodal_collate
from src.inference.visualize import BLENDSHAPE_NAMES
from src.training.train_transformer import build_model
from src.training.vqvae_controls import controlled_logits
from src.training.vqvae_diagnostics import file_sha256, source_of

logger = logging.getLogger("vqvae_investigation")


def save(path: Path, value: Any) -> None:
    """原子写入独立诊断目录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def dataset_for(cfg: DictConfig, group: str, ids: list[str]) -> MultimodalDataset:
    """严格沿用正式多模态 Dataset 的窗口与时间网格。"""
    return MultimodalDataset(
        str(Path(str(cfg.training.vqvae_controls.codes_root)) / group),
        ids,
        seq_len=int(cfg.data.seq_len),
        stride=int(cfg.data.stride),
        fps=int(cfg.data.fps),
        max_words=int(cfg.data.max_words),
        audio_feature_fps=float(cfg.data.audio_feature_fps),
        max_cached_clips=int(cfg.data.max_cached_clips),
    )


def first_samples(dataset: MultimodalDataset) -> list[Any]:
    """每片段只取首个窗口，避免长片段在诊断中权重更高。"""
    indices = {c: i for i, (c, start) in enumerate(dataset.windows) if start == 0}
    return [dataset[indices[c]] for c in range(len(dataset.clip_ids))]


def sequence_stats(codes: np.ndarray) -> dict[str, float]:
    """序列游程与经验熵；不同长度序列的熵不能直接解释为目标可预测性。"""
    _, counts = np.unique(codes, return_counts=True)
    p = counts / counts.sum()
    return {
        "switch_rate": float(np.mean(codes[1:] != codes[:-1]))
        if len(codes) > 1
        else 0.0,
        "unique_codes": float(len(counts)),
        "dominant_fraction": float(p.max()),
        "entropy_bits": float(-(p * np.log2(p)).sum()),
    }


def classification(logits: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """诊断分类头的 CE 与离散码准确率。"""
    if not torch.isfinite(logits).all():
        raise ValueError("消融产生非有限 logits，不能把无效实验纳入统计")
    return {
        "ce": float(F.cross_entropy(logits, target)),
        "accuracy": float((logits.argmax(-1) == target).float().mean()),
    }


def zero_code_embedding(
    module: nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor
) -> torch.Tensor:
    """诊断时清零历史码嵌入，保留起始嵌入与位置。"""
    return torch.zeros_like(output)


def phase_history(
    cfg: DictConfig,
    group: str,
    ids: list[str],
    splits: dict[str, list[str]],
    root: Path,
) -> None:
    """全训练码拟合 Markov 基线，再进行冻结消融与独立线性分类头训练。"""
    exp = cfg.training.vqvae_investigation
    controls = cfg.training.vqvae_controls
    data_root = Path(str(controls.codes_root)) / group
    current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(current, DictConfig)
    weights = Path(str(controls.weights_root)) / group
    current.training.transformer.vqvae_checkpoint = str(weights / "vqvae_best.pt")
    model = build_model(current)
    checkpoint = weights / "stage2/transformer/generator_best.pt"
    model.load_generator_checkpoint(str(checkpoint))
    model = model.to(str(cfg.training.device)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    device = next(model.parameters()).device
    k = model.vqvae.quantizer.K
    counts = np.zeros((k + 1, k), dtype=np.float64)
    unigram = np.zeros(k, dtype=np.float64)
    for clip_id in splits["train"]:
        c = np.load(data_root / clip_id / f"{clip_id}_codes.npy")
        unigram += np.bincount(c, minlength=k)
        np.add.at(counts, (np.r_[k, c[:-1]], c), 1)
    probabilities = counts + float(exp.markov_smoothing)
    probabilities /= probabilities.sum(1, keepdims=True)
    log_prob = torch.tensor(np.log(probabilities), device=device, dtype=torch.float32)
    prior = unigram + float(exp.markov_smoothing)
    prior = torch.tensor(
        np.log(prior / prior.sum()), device=device, dtype=torch.float32
    )
    most_common = int(unigram.argmax())
    samples = first_samples(dataset_for(cfg, group, ids))
    controls_previous = json.loads(
        (Path(str(controls.root)) / group / "results.json").read_text()
    )
    if file_sha256(checkpoint) != controls_previous["checkpoint_sha256"]:
        raise ValueError("最佳权重指纹改变")
    rows = []
    with torch.no_grad():
        for sample, previous in zip(samples, controls_previous["clips"], strict=True):
            if sample["clip_id"] != previous["clip_id"]:
                raise ValueError("验证样本顺序改变")
            batch = multimodal_collate([sample])
            audio = model.audio_encoder(batch["audio_features"].to(device))
            text = model.text_encoder(batch["text"]).to(audio.dtype)
            align = model.alignment(batch["timestamps"].to(device)).to(audio.dtype)
            memory = torch.cat([text, align], 1)
            mask = batch["memory_mask"].to(device)
            codes = batch["codes"].to(device)
            valid = int(batch["valid_codes"][0])
            target = codes[0, :valid]
            history = torch.cat([torch.full_like(target[:1], k), target[:-1]])
            copy = torch.cat([torch.full_like(target[:1], most_common), target[:-1]])
            row = {
                "clip_id": sample["clip_id"],
                "source": source_of(sample["clip_id"]),
                "valid_codes": valid,
                "copy_previous_accuracy": float((copy[1:] == target[1:]).float().mean())
                if valid > 1
                else None,
                "markov": classification(log_prob[history], target),
                "unigram": classification(prior[None].expand(valid, -1), target),
                "model_continuation_accuracy": float(
                    np.mean(
                        np.asarray(previous["traces"]["teacher"])[1:valid]
                        == np.asarray(previous["traces"]["truth"])[1:valid]
                    )
                ),
                "model_copy_previous_fraction": float(
                    np.mean(
                        np.asarray(previous["traces"]["teacher"])[1:valid]
                        == np.asarray(previous["traces"]["truth"])[0 : valid - 1]
                    )
                ),
                "model": previous["conditional"]["teacher"],
                "sequence": {
                    name: sequence_stats(np.asarray(trace[:valid]))
                    for name, trace in previous["traces"].items()
                    if name in ["truth", "teacher", "fixed_free"]
                },
                "ablations": {},
            }
            empty_memory = torch.zeros_like(memory)
            empty_mask = torch.ones_like(mask)
            empty_mask[:, 0] = False
            history_only = controlled_logits(
                model,
                torch.zeros_like(audio),
                empty_memory,
                codes[:, :-1],
                empty_mask,
                valid_audio_codes=1,
            )
            row["ablations"]["history_only"] = classification(
                history_only[0, :valid], target
            )
            # 去历史只清零投影后的码嵌入，不改变起始嵌入或位置编码。
            handle = model.code_proj.register_forward_hook(zero_code_embedding)
            try:
                for name, mem, mem_mask in [
                    ("audio_only", empty_memory, empty_mask),
                    (
                        "audio_text",
                        torch.cat([text, torch.zeros_like(align)], 1),
                        empty_mask,
                    ),
                    ("all_conditions_no_history", memory, mask),
                ]:
                    logits = controlled_logits(
                        model, audio, mem, codes[:, :-1], mem_mask
                    )
                    row["ablations"][name] = classification(logits[0, :valid], target)
            finally:
                handle.remove()
            rows.append(row)
    save(
        root / group / "history_controls.json",
        {
            "checkpoint_sha256": file_sha256(checkpoint),
            "clips": rows,
            "aggregate": {
                "copy_previous_accuracy": float(
                    np.mean(
                        [
                            r["copy_previous_accuracy"]
                            for r in rows
                            if r["copy_previous_accuracy"] is not None
                        ]
                    )
                ),
                "markov": {
                    key: float(np.mean([r["markov"][key] for r in rows]))
                    for key in ["ce", "accuracy"]
                },
                "unigram": {
                    key: float(np.mean([r["unigram"][key] for r in rows]))
                    for key in ["ce", "accuracy"]
                },
                "model_continuation_accuracy": float(
                    np.mean([r["model_continuation_accuracy"] for r in rows])
                ),
                "model_copy_previous_fraction": float(
                    np.mean([r["model_copy_previous_fraction"] for r in rows])
                ),
                "ablations": {
                    name: {
                        key: float(np.mean([r["ablations"][name][key] for r in rows]))
                        for key in ["ce", "accuracy"]
                    }
                    for name in rows[0]["ablations"]
                },
                "sequence": {
                    name: {
                        key: float(np.mean([r["sequence"][name][key] for r in rows]))
                        for key in rows[0]["sequence"][name]
                    }
                    for name in rows[0]["sequence"]
                },
            },
        },
    )
    rng = np.random.default_rng(int(cfg.seed))
    train_ids = []
    for source in dict.fromkeys(source_of(i) for i in ids):
        candidates = sorted(i for i in splits["train"] if source_of(i) == source)
        rng.shuffle(candidates)
        train_ids.extend(candidates[: int(exp.train_probe_per_source)])
    if set(train_ids) & set(ids):
        raise ValueError("诊断分类头训练/验证片段重叠")

    def features(
        clip_ids: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        audio_rows, text_rows, targets, histories = [], [], [], []
        with torch.no_grad():
            for index, sample in enumerate(
                first_samples(dataset_for(cfg, group, clip_ids))
            ):
                n = int(sample["valid_codes"])
                a = model.audio_encoder(sample["audio_features"][None].to(device))
                a = F.avg_pool1d(a.transpose(1, 2), 3, 3).transpose(1, 2)[0, :n]
                t = model.text_encoder([sample["text"]])[0].to(a.dtype).expand(n, -1)
                y = sample["codes"][:n].to(device)
                h = torch.cat([torch.full_like(y[:1], k), y[:-1]])
                audio_rows.append(a.detach())
                text_rows.append(t.detach())
                targets.append(y)
                histories.append(F.one_hot(h, k + 1).float())
                if (index + 1) % int(exp.probe_log_interval) == 0:
                    logger.warning(
                        "[investigation] %s probe features %d/%d",
                        group,
                        index + 1,
                        len(clip_ids),
                    )
        return tuple(
            torch.cat(values) for values in [audio_rows, text_rows, histories, targets]
        )  # type: ignore[return-value]

    train_audio, train_text, train_history, train_y = features(train_ids)
    val_audio, val_text, val_history, val_y = features(ids)
    probe_results = {
        "train_clip_ids": train_ids,
        "val_clip_ids": ids,
        "train_codes": len(train_y),
        "val_codes": len(val_y),
        "modes": {},
    }
    for name, train_x, val_x in [
        ("history", train_history, val_history),
        ("audio", train_audio, val_audio),
        (
            "audio_text",
            torch.cat([train_audio, train_text], 1),
            torch.cat([val_audio, val_text], 1),
        ),
        (
            "audio_history",
            torch.cat([train_audio, train_history], 1),
            torch.cat([val_audio, val_history], 1),
        ),
        ("audio_shuffled_target", train_audio, val_audio),
    ]:
        torch.manual_seed(int(cfg.seed))
        mean = train_x.mean(0)
        std = train_x.std(0).clamp_min(float(exp.epsilon))
        # 离散码 one-hot 不标准化，避免未见历史类别被放大 1/epsilon。
        if name in {"history", "audio_history"}:
            mean[-(k + 1) :] = 0
            std[-(k + 1) :] = 1
        train_x, val_x = (train_x - mean) / std, (val_x - mean) / std
        labels = train_y
        if name == "audio_shuffled_target":
            label_generator = torch.Generator(device=device).manual_seed(int(cfg.seed))
            labels = train_y[
                torch.randperm(len(train_y), device=device, generator=label_generator)
            ]
        head = nn.Linear(train_x.shape[1], k).to(device)
        optimizer = torch.optim.AdamW(
            head.parameters(),
            lr=float(exp.probe_lr),
            weight_decay=float(exp.probe_weight_decay),
        )
        history = []
        with SummaryWriter(str(root / group / "probe_tb" / name)) as writer:
            for step in range(int(exp.probe_steps)):
                index = torch.randint(
                    len(train_y), (int(exp.probe_batch_size),), device=device
                )
                loss = F.cross_entropy(head(train_x[index]), labels[index])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if (step + 1) % int(exp.probe_log_interval) == 0:
                    with torch.no_grad():
                        record = {
                            "step": step + 1,
                            "train": classification(head(train_x), labels),
                            "val": classification(head(val_x), val_y),
                        }
                    history.append(record)
                    writer.add_scalar("train/ce", record["train"]["ce"], step + 1)
                    writer.add_scalar("val/ce", record["val"]["ce"], step + 1)
        with torch.no_grad():
            result = {
                "train": classification(head(train_x), labels),
                "val": classification(head(val_x), val_y),
                "history": history,
            }
        probe_results["modes"][name] = result
        torch.save(
            {"model_state_dict": head.state_dict(), "mean": mean, "std": std},
            root / group / f"probe_{name}.pt",
        )
        save(root / group / "linear_probes.json", probe_results)
        logger.warning("[investigation] %s probe %s val=%s", group, name, result["val"])


def phase_training(cfg: DictConfig, root: Path) -> None:
    """从实际日志与 TensorBoard 恢复 epoch、step、学习率和样本暴露量。"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    result = {}
    for group in cfg.training.vqvae_controls.groups:
        directory = (
            Path(str(cfg.training.vqvae_controls.reference_root))
            / str(group)
            / "stage2"
        )
        text = (directory / "train_transformer.log").read_text()
        train_windows = int(re.search(r"train=(\d+)", text)[1])  # type: ignore[index]
        batch_size = int(cfg.training.transformer.batch_size)
        steps_per_epoch = math.ceil(train_windows / batch_size)
        train = {
            int(m[0]): {"train_loss": float(m[1]), "train_ce": float(m[2])}
            for m in re.findall(r"epoch (\d+): total=([\d.]+), ce=([\d.]+)", text)
        }
        val = {
            int(m[0]): {"val_loss": float(m[1]), "val_accuracy": float(m[2])}
            for m in re.findall(
                r"epoch (\d+) val: loss=([\d.]+).*code_acc=([\d.]+)", text
            )
        }
        events = EventAccumulator(
            str(directory / "tb/transformer"), size_guidance={"scalars": 0}
        )
        events.Reload()
        lr = [{"step": e.step, "lr": e.value} for e in events.Scalars("train/lr")]
        epochs = []
        for epoch, values in val.items():
            step = epoch * steps_per_epoch
            nearest = min(lr, key=lambda r: abs(r["step"] - step))
            epochs.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "windows_seen": epoch * train_windows,
                    "lr": nearest["lr"],
                    "lr_logged_step": nearest["step"],
                    **train[epoch],
                    **values,
                }
            )
        result[str(group)] = {
            "train_windows": train_windows,
            "steps_per_epoch": steps_per_epoch,
            "best": min(epochs, key=lambda e: e["val_loss"]),
            "epochs": epochs,
            "lr": lr,
            "event_tags": events.Tags()["scalars"],
        }
    result["cloud_reference"] = {
        "source": "docs/reports/cloud-full-training-run.md",
        "steps_per_epoch": int(cfg.training.vqvae_investigation.cloud_steps_per_epoch),
        "best_epoch": 4,
        "best_step": 4 * int(cfg.training.vqvae_investigation.cloud_steps_per_epoch),
        "raw_cloud_logs_available": Path("outputs/full").is_dir(),
        "note": "云端数据也是全量 28631 片段；文档报告每 epoch 1807 步。本地未保存云端逐步日志，不能声称验证过精确 LR 曲线。",
    }
    save(root / "training_turning_points.json", result)


def phase_context(cfg: DictConfig, group: str, ids: list[str], root: Path) -> None:
    """同一真实 Blendshape：整片段、独立窗口、带额外上下文的窗口。"""
    from src.models.vq_vae import VQVAE

    controls = cfg.training.vqvae_controls
    exp = cfg.training.vqvae_investigation
    # 正式 FeatureExtractor._encode_codes 在 CPU 上生成缓存。
    vqvae = VQVAE(cfg.model).eval()
    checkpoint = Path(str(controls.weights_root)) / group / "vqvae_best.pt"
    vqvae.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    gpu_vqvae = VQVAE(cfg.model).to(str(cfg.training.device)).eval()
    gpu_vqvae.load_state_dict(vqvae.state_dict())
    data_root = Path(str(controls.codes_root)) / group
    windows = dataset_for(cfg, group, ids).windows
    rows = []
    with torch.inference_mode():
        for clip_index, clip_id in enumerate(ids):
            x = torch.from_numpy(
                np.load(data_root / clip_id / f"{clip_id}_blendshape.npy")
            )[None]
            n = x.shape[1] // 3 * 3
            x = x[:, :n]
            full = vqvae.encode(x)
            cached = torch.from_numpy(
                np.load(data_root / clip_id / f"{clip_id}_codes.npy")
            ).to(full.device)[None]
            if not torch.equal(full, cached):
                raise AssertionError("CPU 整片段编码不匹配阶段 2 真值缓存")
            z = vqvae.encoder(x)
            z_flat = z.reshape(-1, z.shape[-1])
            book = vqvae.quantizer.codebook
            exact = (
                z_flat.double().square().sum(-1, keepdim=True)
                + book.double().square().sum(-1)[None]
                - 2 * z_flat.double() @ book.double().T
            ).argmin(-1)[None]
            gpu_codes = gpu_vqvae.encode(x.to(str(cfg.training.device))).cpu()
            gpu_same_z = gpu_vqvae.quantizer(z.to(str(cfg.training.device)))[
                "code_indices"
            ].cpu()
            numerical = {
                "gpu_switch_rate": float((gpu_codes != full).float().mean()),
                "gpu_quantizer_same_latent_switch_rate": float(
                    (gpu_same_z != full).float().mean()
                ),
                "float64_distance_switch_rate": float((exact != full).float().mean()),
                "latent_max": float(z.abs().max()),
            }
            for c, start in windows:
                if c != clip_index:
                    continue
                first = start // 3
                valid = min(n - start, int(cfg.data.seq_len)) // 3
                if valid < 1:
                    continue
                segment = x[:, start : start + valid * 3]
                local = vqvae.encode(segment)
                truth = full[:, first : first + valid]
                left = max(0, start - int(exp.context_codes) * 3)
                right = min(n, start + valid * 3 + int(exp.context_codes) * 3)
                contextual = vqvae.encode(x[:, left:right])[
                    :, (start - left) // 3 : (start - left) // 3 + valid
                ]
                edge = min(int(exp.edge_codes), valid // 2)
                interior = (
                    local[:, edge : valid - edge] != truth[:, edge : valid - edge]
                )
                row = {
                    "clip_id": clip_id,
                    "source": source_of(clip_id),
                    "start_frame": start,
                    "valid_codes": valid,
                    "local_switch_rate": float((local != truth).float().mean()),
                    "interior_codes": interior.numel(),
                    "interior_switch_rate": float(interior.float().mean())
                    if interior.numel()
                    else None,
                    "context_switch_rate": float((contextual != truth).float().mean()),
                    "reconstruction_mae": float(
                        (vqvae.decode_from_codes(local) - segment).abs().mean()
                    ),
                    "truth": truth[0].cpu().tolist(),
                    "local": local[0].cpu().tolist(),
                    "whole_clip_numerical": numerical,
                }
                if valid * 3 < int(cfg.data.seq_len):
                    padded = F.pad(
                        segment, (0, 0, 0, int(cfg.data.seq_len) - valid * 3)
                    )
                    padded_codes = vqvae.encode(padded)[:, :valid]
                    z = vqvae.encoder(padded)
                    row.update(
                        {
                            "padded_switch_rate": float(
                                (padded_codes != truth).float().mean()
                            ),
                            "padded_latent_max": float(z.abs().max()),
                            "unpadded_latent_max": float(
                                vqvae.encoder(segment).abs().max()
                            ),
                            "padded_valid_latent_rms": float(
                                z[:, :valid].square().mean().sqrt()
                            ),
                        }
                    )
                rows.append(row)
    interior_rows = [r for r in rows if r["interior_switch_rate"] is not None]
    padded_rows = [r for r in rows if "padded_switch_rate" in r]
    save(
        root / group / "encoding_context.json",
        {
            "checkpoint_sha256": file_sha256(checkpoint),
            "windows": rows,
            "aggregate": {
                "windows": len(rows),
                "local_switch_rate": float(
                    np.mean([r["local_switch_rate"] for r in rows])
                ),
                "context_switch_rate": float(
                    np.mean([r["context_switch_rate"] for r in rows])
                ),
                "interior_switch_rate": float(
                    np.mean([r["interior_switch_rate"] for r in interior_rows])
                ),
                "interior_windows": len(interior_rows),
                "padded_windows": len(padded_rows),
                "padded_switch_rate": float(
                    np.mean([r["padded_switch_rate"] for r in padded_rows])
                ),
                "max_padded_latent": max(r["padded_latent_max"] for r in padded_rows),
            },
        },
    )


def envelope(wave: np.ndarray, sr: int, fps: int) -> np.ndarray:
    """按 Blendshape 帧时间网格计算音频 RMS 包络。"""
    if wave.ndim > 1:
        wave = wave.mean(1)
    edges = np.rint(np.arange(int(len(wave) / sr * fps) + 1) * sr / fps).astype(int)
    return np.array(
        [
            np.sqrt(np.mean(wave[a:b] ** 2))
            for a, b in zip(edges[:-1], edges[1:], strict=True)
        ]
    )


def lag_scan(reference: np.ndarray, signal: np.ndarray, max_lag: int) -> dict[str, Any]:
    """正偏移代表 signal 的对应变化晚于 reference；仅为诊断相关性。"""
    n = min(len(reference), len(signal))
    a, b = reference[:n], signal[:n]
    pairs = []
    for lag in range(-max_lag, max_lag + 1):
        offset_a, offset_b = max(0, -lag), max(0, lag)
        size = n - abs(lag)
        x, y = a[offset_a : offset_a + size], b[offset_b : offset_b + size]
        if size < 3 or np.std(x) < 1e-8 or np.std(y) < 1e-8:
            continue
        pairs.append((lag, float(np.corrcoef(x, y)[0, 1])))
    if not pairs:
        return {
            "best_lag_frames": None,
            "best_correlation": None,
            "zero_correlation": None,
        }
    best = max(pairs, key=lambda p: p[1])
    return {
        "best_lag_frames": best[0],
        "best_correlation": best[1],
        "zero_correlation": next((c for lag, c in pairs if lag == 0), None),
    }


def phase_data(
    cfg: DictConfig, ids: list[str], splits: dict[str, list[str]], root: Path
) -> None:
    """原媒体时长、分离音频延迟、对齐边界、标签缺失与口部同步代理。"""
    exp = cfg.training.vqvae_investigation
    full_root = Path(str(cfg.training.vqvae_experiment.source_data_dir))
    fps = int(cfg.data.fps)
    jaw_channel = BLENDSHAPE_NAMES.index(str(exp.jaw_channel))
    max_lag = round(float(exp.alignment_lag_seconds) * fps)
    rows = []
    for clip_id in ids:
        directory = full_root / clip_id
        raw_dir = Path(str(exp.raw_dir)) / clip_id
        video = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=avg_frame_rate,nb_frames,duration",
                    "-of",
                    "json",
                    str(raw_dir / "video.mp4"),
                ],
                text=True,
            )
        )["streams"][0]
        wave, sr = sf.read(directory / f"{clip_id}_vocals.wav", dtype="float32")
        energy = envelope(wave, sr, fps)
        blendshape = np.load(directory / f"{clip_id}_blendshape.npy")
        words = json.loads((directory / f"{clip_id}_alignment.json").read_text())
        video_status_path = directory / f"{clip_id}_video_status.json"
        status = (
            json.loads(video_status_path.read_text())
            if video_status_path.exists()
            else {}
        )
        duration = len(wave) / sr
        video_duration = float(video["duration"])
        row = {
            "clip_id": clip_id,
            "source": source_of(clip_id),
            "audio_duration": duration,
            "video_duration": video_duration,
            "video_fps": video["avg_frame_rate"],
            "blendshape_frames": len(blendshape),
            "blendshape_duration": len(blendshape) / fps,
            "audio_blendshape_duration_difference": duration - len(blendshape) / fps,
            "expected_video_resample_frames": int(video_duration * fps),
            "words_out_of_audio": sum(
                float(w["start"]) < 0
                or float(w["end"]) > duration + float(exp.duration_tolerance_seconds)
                for w in words
            ),
            "invalid_word_ranges": sum(
                float(w["end"]) <= float(w["start"]) for w in words
            ),
            "word_end_max": max((float(w["end"]) for w in words), default=0),
            "frame_stats": status.get("stats"),
            "finite_blendshape": bool(np.isfinite(blendshape).all()),
            "duplicate_adjacent_fraction": float(
                np.mean(np.all(np.diff(blendshape, axis=0) == 0, axis=1))
            ),
            "mouth_energy_correlation": lag_scan(
                energy, blendshape[:, jaw_channel], max_lag
            ),
        }
        # EmotionTalk 的独立 WAV 才是真实原语音，遵守 ADR 0006。
        if (raw_dir / "audio.wav").exists():
            source_wave, source_sr = sf.read(raw_dir / "audio.wav", dtype="float32")
        else:
            audio_bytes = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(raw_dir / "video.mp4"),
                    "-vn",
                    "-f",
                    "f32le",
                    "-ac",
                    "1",
                    "-ar",
                    str(sr),
                    "pipe:1",
                ]
            )
            source_wave, source_sr = np.frombuffer(audio_bytes, dtype=np.float32), sr
        source_energy = envelope(source_wave, source_sr, fps)
        row["source_vs_vocals"] = lag_scan(source_energy, energy, max_lag)
        row["source_audio_duration"] = len(source_wave) / source_sr
        rows.append(row)
    # 全训练/验证划分的提取质量元数据，不读取 test。
    quality = {"train": {}, "val": {}}
    for split in quality:
        for clip_id in splits[split]:
            source = source_of(clip_id)
            record = quality[split].setdefault(
                source,
                {
                    "clips": 0,
                    "status_missing": 0,
                    "ratio_below_0_9": 0,
                    "valid_frames": 0,
                    "total_frames": 0,
                    "multi_face_frames": 0,
                    "word_count": 0,
                    "zero_duration_words": 0,
                    "negative_duration_words": 0,
                },
            )
            record["clips"] += 1
            path = full_root / clip_id / f"{clip_id}_video_status.json"
            stats = json.loads(path.read_text()).get("stats") if path.exists() else None
            if stats is None:
                record["status_missing"] += 1
                continue
            record["ratio_below_0_9"] += int(
                stats["valid_frame_ratio"] < float(exp.quality_valid_frame_ratio)
            )
            for key in ["valid_frames", "total_frames", "multi_face_frames"]:
                record[key] += int(stats[key])
            words = json.loads(
                (full_root / clip_id / f"{clip_id}_alignment.json").read_text()
            )
            record["word_count"] += len(words)
            record["zero_duration_words"] += sum(
                float(w["end"]) == float(w["start"]) for w in words
            )
            record["negative_duration_words"] += sum(
                float(w["end"]) < float(w["start"]) for w in words
            )
    save(
        root / "data_contracts.json",
        {
            "clips": rows,
            "quality": quality,
            "jaw_open_channel": jaw_channel,
            "note": "语音包络与 jawOpen 相关性仅为同步代理，最佳相关偏移不是已证实的音画延迟；独立原音频和分离音频包络更适合判断分离链路时钟。",
        },
    )


def phase_snapshots(cfg: DictConfig, ids: list[str], root: Path) -> None:
    """最佳与末轮快照：同一训练/验证片段的条件错配，区分拟合与泛化。"""
    results = {}
    for group in cfg.training.vqvae_controls.groups:
        probe = json.loads((root / str(group) / "linear_probes.json").read_text())
        train_ids = []
        for source in dict.fromkeys(source_of(i) for i in ids):
            train_ids.extend(
                [i for i in probe["train_clip_ids"] if source_of(i) == source][
                    : int(cfg.training.vqvae_investigation.snapshot_train_per_source)
                ]
            )
        current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        assert isinstance(current, DictConfig)
        directory = Path(str(cfg.training.vqvae_controls.weights_root)) / str(group)
        current.training.transformer.vqvae_checkpoint = str(directory / "vqvae_best.pt")
        result = {}
        for name in ["best", "final"]:
            model = build_model(current)
            model.load_generator_checkpoint(
                str(directory / f"stage2/transformer/generator_{name}.pt")
            )
            model = model.to(str(cfg.training.device)).eval()
            device = next(model.parameters()).device
            result[name] = {}
            with torch.inference_mode():
                for split, selected in [("train", train_ids), ("val", ids)]:
                    samples = first_samples(dataset_for(cfg, str(group), selected))
                    rows = []
                    for index, sample in enumerate(samples):
                        source_indices = [
                            i
                            for i, other in enumerate(samples)
                            if source_of(other["clip_id"])
                            == source_of(sample["clip_id"])
                        ]
                        donor = samples[
                            source_indices[
                                (source_indices.index(index) + 1) % len(source_indices)
                            ]
                        ]
                        batch = multimodal_collate([sample])
                        audio = model.audio_encoder(batch["audio_features"].to(device))
                        wrong_audio = model.audio_encoder(
                            donor["audio_features"][None].to(device)
                        )
                        text = model.text_encoder(batch["text"]).to(audio.dtype)
                        wrong_text = model.text_encoder([donor["text"]]).to(audio.dtype)
                        align = model.alignment(batch["timestamps"].to(device)).to(
                            audio.dtype
                        )
                        mask = batch["memory_mask"].to(device)
                        codes = batch["codes"].to(device)
                        valid = int(batch["valid_codes"][0])
                        row = {"clip_id": sample["clip_id"], "modes": {}}
                        for mode, a, t, h in [
                            ("correct", audio, text, codes[:, :-1]),
                            ("wrong_audio", wrong_audio, text, codes[:, :-1]),
                            ("wrong_text", audio, wrong_text, codes[:, :-1]),
                            (
                                "wrong_history",
                                audio,
                                text,
                                donor["codes"][None, :-1].to(device),
                            ),
                        ]:
                            logits = controlled_logits(
                                model, a, torch.cat([t, align], 1), h, mask
                            )
                            row["modes"][mode] = classification(
                                logits[0, :valid], codes[0, :valid]
                            )
                        rows.append(row)
                    result[name][split] = {
                        "clips": rows,
                        "aggregate": {
                            mode: {
                                key: float(
                                    np.mean([r["modes"][mode][key] for r in rows])
                                )
                                for key in ["ce", "accuracy"]
                            }
                            for mode in rows[0]["modes"]
                        },
                    }
        results[str(group)] = result
    save(root / "checkpoint_conditions.json", results)


def phase_extraction(cfg: DictConfig, ids: list[str], root: Path) -> None:
    """真实提取复跑两次；生产重采样只写临时目录，不覆盖数据。"""
    from src.data.blendshape_extract import BlendshapeExtractor
    from src.data.preprocess import ClipPreprocessor

    selected = []
    for source in dict.fromkeys(source_of(i) for i in ids):
        selected.extend(
            [i for i in ids if source_of(i) == source][
                : int(cfg.training.vqvae_investigation.extraction_per_source)
            ]
        )
    processor = ClipPreprocessor(cfg.pipeline.preprocess)
    extractor = BlendshapeExtractor(cfg.pipeline.blendshape_extract)
    rows = []
    with tempfile.TemporaryDirectory(prefix="vqvae_extract_", dir="/tmp") as temporary:
        for clip_id in selected:
            local = Path(temporary) / clip_id
            local.mkdir()
            source = (
                Path(str(cfg.training.vqvae_investigation.raw_dir))
                / clip_id
                / "video.mp4"
            )
            shutil.copyfile(source, local / "video.mp4")
            video = processor._resample_video(local / "video.mp4")  # pyright: ignore[reportPrivateUsage]
            first = extractor.extract(video)
            second = extractor.extract(video)
            old = np.load(
                Path(str(cfg.training.vqvae_experiment.source_data_dir))
                / clip_id
                / f"{clip_id}_blendshape.npy"
            )
            rows.append(
                {
                    "clip_id": clip_id,
                    "repeat_equal": bool(np.array_equal(first, second)),
                    "repeat_mae": float(np.abs(first - second).mean()),
                    "repeat_max_error": float(np.abs(first - second).max()),
                    "repeated_frames": len(first),
                    "cached_frames": len(old),
                    "cached_mae": float(np.abs(first - old).mean())
                    if first.shape == old.shape
                    else None,
                    "cached_max_error": float(np.abs(first - old).max())
                    if first.shape == old.shape
                    else None,
                }
            )
            logger.warning(
                "[investigation] extraction %s repeat=%s cached_mae=%s",
                clip_id,
                rows[-1]["repeat_equal"],
                rows[-1]["cached_mae"],
            )
    save(
        root / "extraction_repeat.json",
        {
            "clips": rows,
            "note": "三来源各一个短片段，小范围验证同输入同权重重复性，不能证明标签的物理准确性。",
        },
    )


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """按优先级串行运行，每阶段独立保存、不中途选择修复。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.manual_seed(int(cfg.seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(str(cfg.training.vqvae_investigation.root))
    root.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, root / "config.yaml", resolve=True)
    reference = json.loads(
        (Path(str(cfg.training.vqvae_controls.root)) / "B0/results.json").read_text()
    )
    ids = [r["clip_id"] for r in reference["clips"]]
    splits = json.loads(
        Path(str(cfg.training.vqvae_experiment.splits_file)).read_text()
    )
    if not set(ids).issubset(splits["val"]):
        raise ValueError("诊断片段越界")
    action = str(cfg.training.vqvae_investigation.action)
    if action not in {
        "all",
        "history",
        "training",
        "context",
        "data",
        "snapshots",
        "extraction",
    }:
        raise ValueError(action)
    for phase in ["history", "training", "snapshots", "context", "data", "extraction"]:
        if action not in {"all", phase}:
            continue
        save(root / "status.json", {"phase": phase, "state": "running"})
        logger.warning("[investigation] phase=%s", phase)
        if phase == "history":
            for group in cfg.training.vqvae_controls.groups:
                phase_history(cfg, str(group), ids, splits, root)
                gc.collect()
                torch.cuda.empty_cache()
        elif phase == "training":
            phase_training(cfg, root)
        elif phase == "context":
            for group in cfg.training.vqvae_controls.groups:
                phase_context(cfg, str(group), ids, root)
        elif phase == "data":
            phase_data(cfg, ids, splits, root)
        elif phase == "snapshots":
            phase_snapshots(cfg, ids, root)
        else:
            phase_extraction(cfg, ids, root)
        save(root / f"{phase}_complete.json", {"complete": True})
    save(root / "status.json", {"phase": action, "state": "complete"})


if __name__ == "__main__":
    main()
