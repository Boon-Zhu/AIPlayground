"""相同输入下比较连续 Blendshape、重建 Blendshape 与离散码目标。"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.investigate_vqvae import classification, dataset_for, save
from src.models.model import BlendshapeGenerator
from src.training.train_transformer import build_model
from src.training.vqvae_diagnostics import file_sha256, source_of
from src.training.vqvae_predictability import (
    blendshape_blocks,
    mismatched_rows,
    physical_metrics,
    training_normalization,
    temporal_context,
)

logger = logging.getLogger("vqvae_predictability")


def decode_blocks(
    model: BlendshapeGenerator, codes: torch.Tensor, lengths: list[int]
) -> torch.Tensor:
    """相同有效长度的片段批量解码，禁止把片段串起来产生跨片段上下文。"""
    offsets = np.cumsum([0, *lengths]).tolist()
    output = torch.empty(len(codes), 3 * 52, device=codes.device)
    for n in sorted(set(lengths)):
        indices = [i for i, length in enumerate(lengths) if length == n]
        batch = torch.stack([codes[offsets[i] : offsets[i + 1]] for i in indices])
        decoded = model.decode_codes(batch).reshape(len(indices), n, -1)
        for j, i in enumerate(indices):
            output[offsets[i] : offsets[i + 1]] = decoded[j]
    return output


def input_fingerprint(
    cfg: DictConfig, group: str, train_ids: list[str], val_ids: list[str]
) -> str:
    """记录权重、划分与所有输入文件的大小/修改时间，拒绝复用变化的缓存。"""
    controls = cfg.training.vqvae_controls
    weights = Path(str(controls.weights_root)) / group
    records: list[Any] = [
        file_sha256(weights / "vqvae_best.pt"),
        file_sha256(weights / "stage2/transformer/generator_best.pt"),
        file_sha256(Path(str(cfg.training.vqvae_experiment.splits_file))),
        train_ids,
        val_ids,
        OmegaConf.to_container(cfg.data, resolve=True),
    ]
    if cfg.training.vqvae_predictability.get("cache_raw_audio", False):
        records.append("unprojected_audio_v1")
    data = Path(str(controls.codes_root)) / group
    for clip_id in train_ids + val_ids:
        for suffix in (
            "_blendshape.npy",
            "_audio_features.pt",
            "_codes.npy",
            "_summary.json",
            "_alignment.json",
        ):
            path = data / clip_id / f"{clip_id}{suffix}"
            stat = path.stat()
            records.append([str(path), stat.st_size, stat.st_mtime_ns])
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def collect_features(
    cfg: DictConfig, model: BlendshapeGenerator, group: str, ids: list[str]
) -> dict[str, Any]:
    """沿用首窗口、30 FPS 投影与 3 帧池化；不输入历史或时间对齐信号。"""
    device = next(model.parameters()).device
    dataset = dataset_for(cfg, group, ids)
    windows = {c: i for i, (c, start) in enumerate(dataset.windows) if start == 0}
    audio_rows, text_rows, targets, codes = [], [], [], []
    raw_rows: list[torch.Tensor] = []
    projection_max_error = 0.0
    lengths: list[int] = []
    with torch.no_grad():
        for index, clip_id in enumerate(ids):
            sample = dataset[windows[index]]
            n = int(sample["valid_codes"])
            if sample["clip_id"] != clip_id or n > int(sample["valid_frames"]) // 3:
                raise ValueError("片段或有效目标时间网格不一致")
            audio = model.audio_encoder(sample["audio_features"][None].to(device))
            if cfg.training.vqvae_predictability.get("cache_raw_audio", False):
                raw = sample["audio_features"].to(device=device, dtype=audio.dtype)
                raw = F.interpolate(
                    raw.T[None], size=audio.shape[1], mode="linear", align_corners=False
                )
                raw = F.avg_pool1d(raw, 3, 3)[0, :, :n].T
                expected = F.avg_pool1d(audio.transpose(1, 2), 3, 3).transpose(1, 2)[
                    0, :n
                ]
                projected = model.audio_encoder.proj(raw)
                torch.testing.assert_close(
                    projected,
                    expected,
                    atol=float(cfg.training.vqvae_controls.atol),
                    rtol=float(cfg.training.vqvae_controls.rtol),
                )
                projection_max_error = max(
                    projection_max_error, float((projected - expected).abs().max())
                )
                raw_rows.append(raw.cpu())
            audio = F.avg_pool1d(audio.transpose(1, 2), 3, 3).transpose(1, 2)[0, :n]
            text = model.text_encoder([sample["text"]])[0].to(audio.dtype).expand(n, -1)
            audio_rows.append(audio.cpu())
            text_rows.append(text.cpu())
            targets.append(blendshape_blocks(sample["blendshape"], n))
            codes.append(sample["codes"][:n])
            lengths.append(n)
            if (index + 1) % int(cfg.training.vqvae_predictability.log_interval) == 0:
                logger.warning(
                    "[predictability] %s features %d/%d", group, index + 1, len(ids)
                )
        labels = torch.cat(codes)
        reconstructed = decode_blocks(model, labels.to(device), lengths).cpu()
    result = {
        "audio": torch.cat(audio_rows),
        "text": torch.cat(text_rows),
        "blendshape": torch.cat(targets),
        "reconstructed": reconstructed,
        "codes": labels,
        "clip_ids": ids,
        "lengths": lengths,
    }
    if raw_rows:
        result["raw_audio"] = torch.cat(raw_rows)
        result["raw_projection_max_error"] = projection_max_error
    return result


def probe_input(cfg: DictConfig, data: dict[str, Any], name: str) -> torch.Tensor:
    """按 Hydra 输入定义构造特征；旧配对实验保持原有输入。"""
    specs = cfg.training.vqvae_predictability.get("input_specs")
    if specs is not None:
        spec = specs[name]
        values = temporal_context(
            data[str(spec.feature)], data["lengths"], int(spec.radius)
        )
        return torch.cat([values, data["text"]], 1) if bool(spec.text) else values
    if name == "audio":
        return data["audio"]
    if name == "audio_text":
        return torch.cat([data["audio"], data["text"]], 1)
    raise ValueError(name)


def head_for(
    input_dim: int, output_dim: int, architecture: str, hidden_dim: int
) -> nn.Module:
    """输出目标改变时，MLP 的输入层尺寸与初始化保持相同。"""
    if architecture == "linear":
        return nn.Linear(input_dim, output_dim)
    if architecture == "mlp":
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
    raise ValueError(architecture)


def predict(head: nn.Module, x: torch.Tensor, batch_size: int) -> torch.Tensor:
    """固定批量评估，避免全训练输入产生大中间激活。"""
    with torch.no_grad():
        return torch.cat([head(chunk) for chunk in x.split(batch_size)])


def evaluate(
    model: BlendshapeGenerator,
    prediction: torch.Tensor,
    data: dict[str, Any],
    target_name: str,
    mean: torch.Tensor | None,
    std: torch.Tensor | None,
) -> dict[str, Any]:
    """所有目标都在原始 30 FPS Blendshape 上评分；CE 另计，不能与 MSE 直比。"""
    if target_name == "codes":
        discrete = classification(prediction, data["codes"].to(prediction.device))
        with torch.no_grad():
            physical = decode_blocks(model, prediction.argmax(-1), data["lengths"])
    else:
        assert mean is not None and std is not None
        physical = prediction * std + mean
        discrete = {}
    result = physical_metrics(
        physical.cpu(), data["blendshape"], data["clip_ids"], data["lengths"]
    )
    result["classification"] = discrete
    # 连续输出不裁剪为主口径，同时保存 [0,1] 限幅口径避免解释歧义。
    result["bounded_aggregate"] = physical_metrics(
        physical.cpu().clamp(0, 1),
        data["blendshape"],
        data["clip_ids"],
        data["lengths"],
    )["aggregate"]
    return result


def run_group(cfg: DictConfig, group: str, root: Path) -> None:
    """片段、归一化、采样和评估条件配对；只更新新诊断预测器。"""
    exp = cfg.training.vqvae_predictability
    reference_path = Path(str(exp.reference_root)) / group / "linear_probes.json"
    reference = json.loads(reference_path.read_text())
    train_ids, val_ids = reference["train_clip_ids"], reference["val_clip_ids"]
    splits = json.loads(
        Path(str(cfg.training.vqvae_experiment.splits_file)).read_text()
    )
    if (
        set(train_ids) & set(val_ids)
        or not set(train_ids).issubset(splits["train"])
        or not set(val_ids).issubset(splits["val"])
    ):
        raise ValueError("训练/验证清单越界或重叠")
    controls = cfg.training.vqvae_controls
    weights = Path(str(controls.weights_root)) / group
    checkpoint = weights / "stage2/transformer/generator_best.pt"
    previous = json.loads(
        (Path(str(controls.root)) / group / "results.json").read_text()
    )
    if file_sha256(checkpoint) != previous["checkpoint_sha256"]:
        raise ValueError("已有对照权重指纹发生变化")
    current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(current, DictConfig)
    current.training.transformer.vqvae_checkpoint = str(weights / "vqvae_best.pt")
    model = build_model(current)
    model.load_generator_checkpoint(str(checkpoint))
    model = model.to(str(cfg.training.device)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    device = next(model.parameters()).device
    group_root = root / group
    group_root.mkdir(parents=True, exist_ok=True)
    fingerprint = input_fingerprint(cfg, group, train_ids, val_ids)
    cache_path = group_root / "features.pt"
    if cache_path.exists():
        cache = torch.load(cache_path, weights_only=True)
        if cache["fingerprint"] != fingerprint:
            raise ValueError("输入指纹改变，禁止复用诊断特征")
        train, val = cache["train"], cache["val"]
    else:
        train, val = (
            collect_features(cfg, model, group, train_ids),
            collect_features(cfg, model, group, val_ids),
        )
        torch.save({"fingerprint": fingerprint, "train": train, "val": val}, cache_path)
    if (
        len(train["codes"]) != reference["train_codes"]
        or len(val["codes"]) != reference["val_codes"]
    ):
        raise ValueError("与上一轮有效码计数不同")
    k = model.vqvae.quantizer.K
    counts = torch.bincount(train["codes"], minlength=k).float()
    prior = counts + float(exp.prior_smoothing)
    prior = (prior / prior.sum()).log().to(device)
    baseline: dict[str, Any] = {}
    train_sources = [
        source_of(clip_id)
        for clip_id, length in zip(train_ids, train["lengths"], strict=True)
        for _ in range(length)
    ]
    source_means = {
        source: train["blendshape"][
            torch.tensor([s == source for s in train_sources])
        ].mean(0)
        for source in dict.fromkeys(train_sources)
    }
    for split, data in (("train", train), ("val", val)):
        means = train["blendshape"].mean(0).expand_as(data["blendshape"])
        source_mean_prediction = torch.cat(
            [
                source_means[source_of(clip_id)][None].expand(length, -1)
                for clip_id, length in zip(
                    data["clip_ids"], data["lengths"], strict=True
                )
            ]
        )
        baseline[split] = {
            "training_mean": physical_metrics(
                means, data["blendshape"], data["clip_ids"], data["lengths"]
            ),
            "vqvae_oracle": physical_metrics(
                data["reconstructed"],
                data["blendshape"],
                data["clip_ids"],
                data["lengths"],
            ),
            "training_source_mean": physical_metrics(
                source_mean_prediction,
                data["blendshape"],
                data["clip_ids"],
                data["lengths"],
            ),
            "prior": evaluate(
                model, prior.expand(len(data["codes"]), -1), data, "codes", None, None
            ),
        }
    results: dict[str, Any] = {
        "group": group,
        "fingerprint": fingerprint,
        "reference_sha256": file_sha256(reference_path),
        "train_clip_ids": train_ids,
        "val_clip_ids": val_ids,
        "train_codes": len(train["codes"]),
        "val_codes": len(val["codes"]),
        "baseline": baseline,
        "runs": [],
    }
    save(group_root / "results.json", results)
    wrong = mismatched_rows(val_ids, val["lengths"]).to(device)
    for input_name in exp.inputs:
        train_x, val_x = (
            probe_input(cfg, train, str(input_name)),
            probe_input(cfg, val, str(input_name)),
        )
        x_mean, x_std = training_normalization(train_x, float(exp.epsilon))
        train_x = ((train_x - x_mean) / x_std).to(device)
        val_x = ((val_x - x_mean) / x_std).to(device)
        for architecture in exp.architectures:
            for seed in exp.seeds:
                # 独立 CPU RNG 生成同一序列，目标维数和初始化不得影响采样。
                generator = torch.Generator().manual_seed(int(seed))
                batches = torch.randint(
                    len(train_x),
                    (int(exp.steps), int(exp.batch_size)),
                    generator=generator,
                )
                sampling_sha = hashlib.sha256(batches.numpy().tobytes()).hexdigest()
                batches = batches.to(device)
                for target_name in exp.targets:
                    if target_name not in {"blendshape", "reconstructed", "codes"}:
                        raise ValueError(target_name)
                    torch.manual_seed(int(seed))
                    output_dim = (
                        k if target_name == "codes" else train[target_name].shape[1]
                    )
                    head = head_for(
                        train_x.shape[1],
                        output_dim,
                        str(architecture),
                        int(exp.hidden_dim),
                    ).to(device)
                    mean, std = None, None
                    labels = train[target_name].to(device)
                    if target_name != "codes":
                        mean, std = training_normalization(
                            labels, float(exp.target_std_floor)
                        )
                        labels = (labels - mean) / std
                    optimizer = torch.optim.AdamW(
                        head.parameters(),
                        lr=float(exp.lr),
                        weight_decay=float(exp.weight_decay),
                    )
                    name = f"{input_name}_{architecture}_{target_name}_seed{seed}"
                    trace: list[dict[str, float]] = []
                    save(
                        root / "status.json",
                        {
                            "state": "running",
                            "group": group,
                            "run": name,
                            "finished_runs": len(results["runs"]),
                        },
                    )
                    with SummaryWriter(str(group_root / "tb" / name)) as writer:
                        for step, indices in enumerate(batches):
                            predicted = head(train_x[indices])
                            loss = (
                                F.cross_entropy(predicted, labels[indices])
                                if target_name == "codes"
                                else F.mse_loss(predicted, labels[indices])
                            )
                            if not torch.isfinite(loss):
                                raise ValueError(f"{name}: 非有限训练损失")
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            optimizer.step()
                            if (step + 1) % int(exp.log_interval) == 0:
                                with torch.no_grad():
                                    val_prediction = predict(
                                        head, val_x, int(exp.evaluation_batch_size)
                                    )
                                    val_labels = val[target_name].to(device)
                                    if target_name != "codes":
                                        assert mean is not None and std is not None
                                        val_labels = (val_labels - mean) / std
                                    val_loss = (
                                        F.cross_entropy(val_prediction, val_labels)
                                        if target_name == "codes"
                                        else F.mse_loss(val_prediction, val_labels)
                                    )
                                trace.append(
                                    {
                                        "step": step + 1,
                                        "batch_loss": float(loss.detach()),
                                        "val_loss": float(val_loss),
                                    }
                                )
                                writer.add_scalar(
                                    "train/batch_loss", float(loss.detach()), step + 1
                                )
                                writer.add_scalar("val/loss", float(val_loss), step + 1)
                    train_prediction = predict(
                        head, train_x, int(exp.evaluation_batch_size)
                    )
                    val_prediction = predict(
                        head, val_x, int(exp.evaluation_batch_size)
                    )
                    wrong_prediction = predict(
                        head, val_x[wrong], int(exp.evaluation_batch_size)
                    )
                    record = {
                        "name": name,
                        "input": str(input_name),
                        "architecture": str(architecture),
                        "target": str(target_name),
                        "seed": int(seed),
                        "parameters": sum(p.numel() for p in head.parameters()),
                        "input_dim": train_x.shape[1],
                        "sampling_sha256": sampling_sha,
                        "trace": trace,
                        "train": evaluate(
                            model, train_prediction, train, str(target_name), mean, std
                        ),
                        "val": evaluate(
                            model, val_prediction, val, str(target_name), mean, std
                        ),
                        "val_mismatched": evaluate(
                            model, wrong_prediction, val, str(target_name), mean, std
                        ),
                    }
                    # 训练片段逐项统计可从缓存与预测复算；JSON 保留来源与整体。
                    record["train"].pop("clips")
                    results["runs"].append(record)
                    save(group_root / "results.json", results)
                    torch.save(
                        {
                            "model_state_dict": head.state_dict(),
                            "x_mean": x_mean,
                            "x_std": x_std,
                            "target_mean": mean,
                            "target_std": std,
                            "val_prediction": val_prediction.cpu(),
                            "train_prediction": train_prediction.cpu(),
                            "record": {
                                key: record[key]
                                for key in ("name", "parameters", "sampling_sha256")
                            },
                        },
                        group_root / f"{name}.pt",
                    )
                    logger.warning(
                        "[predictability] %s %s mouth_mae=%.6f",
                        group,
                        name,
                        record["val"]["aggregate"]["mouth_mae"],
                    )
    results["complete"] = True
    save(group_root / "results.json", results)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def rescore_group(cfg: DictConfig, group: str, root: Path) -> None:
    """复用预测器与缓存补充指标；保持训练预算和原始预测不变。"""
    exp = cfg.training.vqvae_predictability
    group_root = root / group
    results = json.loads((group_root / "results.json").read_text())
    if not results.get("complete"):
        raise ValueError("只能复核完整的配对实验")
    cache = torch.load(group_root / "features.pt", weights_only=True)
    train, val = cache["train"], cache["val"]
    if (
        input_fingerprint(cfg, group, train["clip_ids"], val["clip_ids"])
        != cache["fingerprint"]
    ):
        raise ValueError("复核时原始输入已改变")
    current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(current, DictConfig)
    weights = Path(str(cfg.training.vqvae_controls.weights_root)) / group
    current.training.transformer.vqvae_checkpoint = str(weights / "vqvae_best.pt")
    model = build_model(current)
    model.load_generator_checkpoint(
        str(weights / "stage2/transformer/generator_best.pt")
    )
    model = model.to(str(cfg.training.device)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    device = next(model.parameters()).device
    for split, data in (("train", train), ("val", val)):
        for name, old in results["baseline"][split].items():
            if name == "prior":
                counts = torch.bincount(
                    train["codes"], minlength=model.vqvae.quantizer.K
                ).float() + float(exp.prior_smoothing)
                log_prior = (counts / counts.sum()).log().to(device)
                new = evaluate(
                    model,
                    log_prior.expand(len(data["codes"]), -1),
                    data,
                    "codes",
                    None,
                    None,
                )
            else:
                prediction = (
                    data["reconstructed"]
                    if name == "vqvae_oracle"
                    else train["blendshape"].mean(0).expand_as(data["blendshape"])
                )
                if name == "training_source_mean":
                    train_sources = [
                        source_of(c)
                        for c, n in zip(
                            train["clip_ids"], train["lengths"], strict=True
                        )
                        for _ in range(n)
                    ]
                    prediction = torch.cat(
                        [
                            train["blendshape"][
                                torch.tensor([s == source_of(c) for s in train_sources])
                            ]
                            .mean(0)[None]
                            .expand(n, -1)
                            for c, n in zip(
                                data["clip_ids"], data["lengths"], strict=True
                            )
                        ]
                    )
                new = physical_metrics(
                    prediction, data["blendshape"], data["clip_ids"], data["lengths"]
                )
            if abs(
                new["aggregate"]["mouth_mae"] - old["aggregate"]["mouth_mae"]
            ) > float(exp.epsilon):
                raise ValueError("基线复核改变了原有结果")
            results["baseline"][split][name] = new
    wrong = mismatched_rows(val["clip_ids"], val["lengths"]).to(device)
    for record in results["runs"]:
        name, target = record["name"], record["target"]
        state = torch.load(
            group_root / f"{name}.pt", weights_only=True, map_location="cpu"
        )
        val_x = probe_input(cfg, val, record["input"])
        val_x = ((val_x - state["x_mean"]) / state["x_std"]).to(device)
        output_dim = (
            model.vqvae.quantizer.K if target == "codes" else train[target].shape[1]
        )
        head = head_for(
            val_x.shape[1], output_dim, record["architecture"], int(exp.hidden_dim)
        ).to(device)
        head.load_state_dict(state["model_state_dict"])
        head.eval()
        prediction = predict(head, val_x, int(exp.evaluation_batch_size))
        torch.testing.assert_close(
            prediction.cpu(),
            state["val_prediction"],
            atol=float(exp.epsilon),
            rtol=float(exp.epsilon),
        )
        mean = (
            state["target_mean"].to(device)
            if state["target_mean"] is not None
            else None
        )
        std = (
            state["target_std"].to(device) if state["target_std"] is not None else None
        )
        for split, data in (("train", train), ("val", val)):
            new = evaluate(
                model, state[f"{split}_prediction"].to(device), data, target, mean, std
            )
            if abs(
                new["aggregate"]["mouth_mae"] - record[split]["aggregate"]["mouth_mae"]
            ) > float(exp.epsilon):
                raise ValueError("复核改变了原始预测误差")
            if split == "train":
                new.pop("clips")
            record[split] = new
        record["val_mismatched"] = evaluate(
            model,
            predict(head, val_x[wrong], int(exp.evaluation_batch_size)),
            val,
            target,
            mean,
            std,
        )
    results["rescored_without_training"] = True
    save(group_root / "results.json", results)
    del model
    gc.collect()
    torch.cuda.empty_cache()


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """全离线、固定预算诊断，所有产物保存到独立目录。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    root = Path(str(cfg.training.vqvae_predictability.root))
    root.mkdir(parents=True, exist_ok=True)
    action = str(cfg.training.vqvae_predictability.action)
    OmegaConf.save(
        cfg,
        root / ("config.yaml" if action == "run" else "rescore_config.yaml"),
        resolve=True,
    )
    if action not in {"run", "rescore"}:
        raise ValueError(cfg.training.vqvae_predictability.action)
    try:
        for group in cfg.training.vqvae_predictability.groups:
            if action == "run":
                run_group(cfg, str(group), root)
            else:
                rescore_group(cfg, str(group), root)
    except Exception as error:
        save(root / "status.json", {"state": "failed", "error": str(error)})
        raise
    save(root / "status.json", {"state": "complete"})


if __name__ == "__main__":
    main()
