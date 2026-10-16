"""冻结 B0/R1 主模型，固定首窗口与 argmax 历史，仅比较末端解码。

复用历史验证片段与输入，不训练，不覆盖旧权重、缓存或实验产物。
三种末端均解码完整窗口，再在共同的 3*valid_codes 帧评分。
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

from scripts.diagnose_vqvae_controls import save_json
from src.data.dataset import MultimodalDataset, multimodal_collate
from src.models.model import BlendshapeGenerator
from src.training.train_transformer import build_model
from src.training.vqvae_controls import controlled_logits
from src.training.vqvae_diagnostics import file_sha256
from src.training.vqvae_experiment import MOUTH_CHANNELS
from src.training.vqvae_predictability import nearest_codes, physical_metrics

logger = logging.getLogger("main_model_decoding")


def free_logits(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    memory: torch.Tensor,
    mask: torch.Tensor | None,
    count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """只走一次 argmax 反馈；三种末端解码均读取这一份 logits。"""
    history = torch.empty(audio.shape[0], 0, dtype=torch.long, device=audio.device)
    steps = []
    for _ in range(count):
        step = controlled_logits(model, audio, memory, history, mask)[:, -1]
        steps.append(step)
        history = torch.cat([history, step.argmax(-1)[:, None]], dim=1)
    return torch.stack(steps, dim=1), history


def decode_branches(
    model: BlendshapeGenerator, logits: torch.Tensor, temperature: float
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """同一 logits 的硬码、概率加权向量、概率加权后最近码；不修改历史。"""
    probabilities = (logits.double() / temperature).softmax(-1)
    codebook = model.vqvae.quantizer.codebook
    vectors = probabilities @ codebook.double()
    argmax = logits.argmax(-1)
    nearest = nearest_codes(vectors.flatten(0, 1), codebook.double()).reshape_as(argmax)
    predictions = {
        "argmax": model.decode_codes(argmax),
        "soft_direct": model.vqvae.decoder(vectors.to(codebook.dtype)),
        "soft_nearest": model.decode_codes(nearest),
    }
    return predictions, {"argmax": argmax, "soft_nearest": nearest}


def mouth_correlation(
    prediction: torch.Tensor, truth: torch.Tensor, floor: float
) -> dict[str, Any]:
    """逐口部通道严格 Pearson；任一侧标准差不足时排除并报告覆盖率。"""
    p, y = prediction.double()[:, MOUTH_CHANNELS], truth.double()[:, MOUTH_CHANNELS]
    pc, yc = p - p.mean(0), y - y.mean(0)
    ps, ys = pc.square().mean(0).sqrt(), yc.square().mean(0).sqrt()
    valid = (ps > floor) & (ys > floor)
    values = (pc[:, valid] * yc[:, valid]).mean(0) / (ps[valid] * ys[valid])
    return {
        "mouth_pearson": float(values.mean()) if bool(valid.any()) else None,
        "mouth_pearson_valid_channels": int(valid.sum()),
        "mouth_pearson_total_channels": len(MOUTH_CHANNELS),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """片段等权；Pearson 对有效片段等权，并单列通道/片段覆盖。"""
    if not rows:
        return {"n_clips": 0, "metrics": {}}
    result: dict[str, Any] = {"n_clips": len(rows), "metrics": {}}
    for branch in rows[0]["metrics"]:
        values = [r["metrics"][branch] for r in rows]
        aggregate = {
            key: float(np.mean([v[key] for v in values if v[key] is not None]))
            if any(v[key] is not None for v in values)
            else None
            for key in values[0]
        }
        aggregate["mouth_pearson_valid_clips"] = sum(
            v["mouth_pearson"] is not None for v in values
        )
        baseline = np.mean(
            [
                r["metrics"]["training_phase_mean"]["mouth_centered_mse_10hz"]
                for r in rows
            ]
        )
        centered_mse = aggregate["mouth_centered_mse_10hz"]
        assert centered_mse is not None
        aggregate["centered_mse_gain_vs_phase_mean"] = (
            1 - centered_mse / baseline if baseline > 0 else None
        )
        result["metrics"][branch] = aggregate
    return result


def run_group(cfg: DictConfig, group: str, root: Path) -> None:
    """只读已完成权重和缓存，保存可独立复核的逐片段 logits 与预测。"""
    exp = cfg.training.main_model_decoding
    controls_path = Path(str(exp.reference_root)) / group / "results.json"
    evaluation_path = Path(str(exp.evaluation_root)) / group / "stage2/evaluation.json"
    cache_path = Path(str(exp.features_root)) / group / "features.pt"
    admission_path = Path(str(exp.admission_root)) / "admitted_clips.json"
    splits_path = Path(str(cfg.training.vqvae_experiment.splits_file))
    controls = json.loads(controls_path.read_text())
    evaluation = json.loads(evaluation_path.read_text())
    sources = list(dict.fromkeys(r["source"] for r in controls["clips"]))
    selected = [
        r
        for source in sources
        for r in [r for r in controls["clips"] if r["source"] == source][
            : int(exp.per_source)
        ]
    ]
    ids = [r["clip_id"] for r in selected]
    splits = json.loads(splits_path.read_text())
    admitted = set(json.loads(admission_path.read_text())["val"])
    if len(ids) != len(set(ids)) or not set(ids).issubset(splits["val"]):
        raise ValueError("只允许无重复的已有验证片段")
    weights = Path(str(exp.weights_root)) / group
    checkpoint = weights / "stage2/transformer/generator_best.pt"
    vqvae_checkpoint = weights / "vqvae_best.pt"
    fingerprints = {
        str(p): file_sha256(p)
        for p in [
            controls_path,
            evaluation_path,
            cache_path,
            admission_path,
            splits_path,
            checkpoint,
            vqvae_checkpoint,
            Path(__file__),
            Path("configs/training/main_model_decoding.yaml"),
        ]
    }
    if fingerprints[str(checkpoint)] != controls["checkpoint_sha256"]:
        raise ValueError("主模型权重不匹配既有对照")
    if fingerprints[str(checkpoint)] != evaluation["checkpoint_sha256"]:
        raise ValueError("主模型权重不匹配原始评估")
    cache = torch.load(cache_path, weights_only=True, map_location="cpu")
    if not set(ids).issubset(cache["val"]["clip_ids"]):
        raise ValueError("训练均值参照缓存未覆盖当前验证片段")
    phase_mean = cache["train"]["blendshape"].double().mean(0).reshape(3, 52)
    channel_mean = phase_mean.mean(0)
    baseline_train_ids = cache["train"]["clip_ids"]
    del cache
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
        ids,
        seq_len=int(cfg.data.seq_len),
        stride=int(cfg.data.stride),
        fps=int(cfg.data.fps),
        max_words=int(cfg.data.max_words),
        audio_feature_fps=float(cfg.data.audio_feature_fps),
        max_cached_clips=int(cfg.data.max_cached_clips),
    )
    windows = {c: i for i, (c, start) in enumerate(dataset.windows) if start == 0}
    rows: list[dict[str, Any]] = []
    group_root = root / group
    group_root.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for index, reference in enumerate(selected):
            clip_id = ids[index]
            sample = dataset[windows[index]]
            batch = multimodal_collate([sample])
            valid = int(sample["valid_codes"])
            frames = valid * 3
            codes = batch["codes"].to(device)
            raw_audio = batch["audio_features"].to(device)
            timestamps = batch["timestamps"].to(device)
            mask = batch["memory_mask"].to(device)
            audio = model.audio_encoder(raw_audio)
            memory = torch.cat(
                [
                    model.text_encoder(batch["text"]).to(audio.dtype),
                    model.alignment(timestamps).to(audio.dtype),
                ],
                dim=1,
            )
            teacher = controlled_logits(model, audio, memory, codes[:, :-1], mask)
            public_teacher = model(raw_audio, batch["text"], timestamps, codes, mask)[
                "logits"
            ]
            torch.testing.assert_close(
                teacher, public_teacher, atol=float(exp.atol), rtol=float(exp.rtol)
            )
            free, history = free_logits(model, audio, memory, mask, codes.shape[1])
            if not torch.equal(free.argmax(-1), history):
                raise AssertionError("自由生成 logits 与共享反馈历史不一致")
            torch.testing.assert_close(
                teacher[:, 0], free[:, 0], atol=float(exp.atol), rtol=float(exp.rtol)
            )
            logits = {"tf": teacher, "free": free}
            predictions: dict[str, torch.Tensor] = {}
            traces: dict[str, torch.Tensor] = {
                "truth": codes.cpu(),
                "free_history": history.cpu(),
            }
            for mode, values in logits.items():
                decoded, discrete = decode_branches(
                    model, values, float(exp.temperature)
                )
                predictions.update(
                    {f"{mode}_{k}": v[0].cpu() for k, v in decoded.items()}
                )
                traces.update({f"{mode}_{k}": v.cpu() for k, v in discrete.items()})
            for mode, old_name in [("tf", "teacher"), ("free", "fixed_free")]:
                if (
                    traces[f"{mode}_argmax"][0].tolist()
                    != reference["traces"][old_name]
                ):
                    raise AssertionError("argmax 轨迹未复现既有权重对照")
            full_codes_path = data_root / clip_id / f"{clip_id}_codes.npy"
            full_codes = (
                torch.from_numpy(np.load(full_codes_path).copy())
                .long()
                .to(device)[None]
            )
            predictions["roundtrip_full"] = model.decode_codes(full_codes)[0].cpu()
            predictions["roundtrip_window"] = model.decode_codes(codes)[0].cpu()
            truth = sample["blendshape"][:frames].cpu()
            predictions["truth"] = truth
            predictions["training_phase_mean"] = phase_mean.repeat(valid, 1)
            predictions["training_channel_mean"] = channel_mean.expand(frames, -1)
            parity = {
                "teacher_public_max_error": float(
                    (teacher - public_teacher).abs().max()
                )
            }
            for mode, old_name in [("tf", "teacher"), ("free", "fixed_free")]:
                # 旧 controls 也先将原片段尾部裁为 3 帧整数倍。
                old_frames = frames
                old_mae = float(
                    (
                        predictions[f"{mode}_argmax"][:old_frames]
                        - sample["blendshape"][:old_frames]
                    )
                    .abs()
                    .mean()
                )
                error = abs(old_mae - reference["metrics"][old_name]["mae"])
                if error > float(exp.atol):
                    raise AssertionError("既有 MAE 未复现")
                parity[f"{mode}_legacy_mae_error"] = error
            metrics = {}
            for name, prediction in predictions.items():
                prediction = prediction[:frames]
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
            boundaries = list(exp.original_duration_boundaries_seconds)
            duration = float(reference["duration_seconds"])
            row = {
                "clip_id": clip_id,
                "source": reference["source"],
                "admitted": clip_id in admitted,
                "valid_codes": valid,
                "scored_frames": frames,
                "original_duration_seconds": duration,
                "original_duration_group": "short"
                if duration < boundaries[0]
                else "medium"
                if duration < boundaries[1]
                else "long",
                "parity": parity,
                "metrics": metrics,
            }
            rows.append(row)
            input_files = [
                data_root / clip_id / f"{clip_id}{s}"
                for s in [
                    "_codes.npy",
                    "_blendshape.npy",
                    "_audio_features.pt",
                    "_alignment.json",
                    "_summary.json",
                ]
            ]
            fingerprints.update({str(p): file_sha256(p) for p in input_files})
            torch.save(
                {
                    "clip_id": clip_id,
                    "valid_codes": valid,
                    "logits": {k: v.cpu() for k, v in logits.items()},
                    "codes": traces,
                    "truth": truth,
                    "predictions": {k: v[:frames] for k, v in predictions.items()},
                },
                group_root / f"{clip_id}.pt",
            )
            payload = {
                "group": group,
                "complete": len(rows) == len(ids),
                "fingerprints": fingerprints,
                "selected_ids": ids,
                "baseline_train_ids": baseline_train_ids,
                "clips": rows,
                "summary": {
                    "all": summarize(rows),
                    "admitted": summarize([r for r in rows if r["admitted"]]),
                    "excluded": summarize([r for r in rows if not r["admitted"]]),
                    "by_source": {
                        s: summarize([r for r in rows if r["source"] == s])
                        for s in sources
                    },
                    "by_original_duration": {
                        s: summarize(
                            [r for r in rows if r["original_duration_group"] == s]
                        )
                        for s in ["short", "medium", "long"]
                    },
                },
            }
            save_json(group_root / "results.json", payload)
            logger.warning(
                "[decoding] %s %d/%d %s", group, index + 1, len(ids), clip_id
            )
    for path, expected in fingerprints.items():
        if file_sha256(Path(path)) != expected:
            raise AssertionError(f"运行期间输入发生改变: {path}")


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """离线串行运行两组，不接受已存在的诊断结果目录。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(str(cfg.training.main_model_decoding.root))
    if any(root.glob("*/results.json")):
        raise FileExistsError("新实验目录已有结果，请用新目录，禁止覆盖")
    root.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, root / "config.yaml", resolve=True)
    for group in cfg.training.main_model_decoding.groups:
        run_group(cfg, str(group), root)
        gc.collect()
        torch.cuda.empty_cache()
    save_json(
        root / "complete.json",
        {"complete": True, "groups": list(cfg.training.main_model_decoding.groups)},
    )


if __name__ == "__main__":
    main()
