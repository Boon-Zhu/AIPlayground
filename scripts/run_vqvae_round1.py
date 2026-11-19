"""首轮串行编排：五组阶段 1 → 验证筛选 → 独立码缓存 → 阶段 2。

可接管已经启动的 B0，阶段失败即记录错误并停止，不继续消费未完成权重。
所有训练参数来自 Hydra；恢复编排仅复用带完成标记和匹配指纹的产物。
"""

from __future__ import annotations

import fcntl
import gc
import json
import logging
import os
import subprocess
import shutil
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import MultimodalDataset, multimodal_collate
from src.data.feature_extract import FeatureExtractor
from src.inference.evaluation import constant_baseline, copy_last_baseline
from src.inference.visualize import plot_comparison, render_comparison_video
from src.inference.api import smooth_blendshape
from src.training.metrics import code_accuracy
from src.training.losses import cross_entropy_loss
from src.training.vqvae_diagnostics import (
    diagnose,
    file_sha256,
    reconstruction_metrics,
    source_of,
)
from src.training.vqvae_experiment import load_experiment_splits
from src.training.train_transformer import build_model

logger = logging.getLogger("vqvae_round1")


def write_json(path: Path, payload: Any) -> None:
    """避免中断留下半份状态文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    )
    os.replace(temporary, path)


def group_config(
    cfg: DictConfig, name: str, temporal: float, robustness: float
) -> DictConfig:
    """每组独立复制完整配置，避免跨组状态残留。"""
    result = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(result, DictConfig)
    result.training.vqvae_experiment.group = name
    result.training.vqvae_experiment.temporal_weight = temporal
    result.training.vqvae_experiment.robustness_weight = robustness
    return result


def select_candidates(
    cfg: DictConfig, diagnostics: dict[str, dict[str, Any]]
) -> tuple[list[str], dict[str, Any]]:
    """重建、动态和使用分布均通过后，才按扰动稳定性排序。"""
    exp = cfg.training.vqvae_experiment
    baseline = diagnostics["B0"]["aggregate"]
    noise_key = f"noise_{exp.noise_std}_switch_rate"
    candidates: list[tuple[float, str]] = []
    audit: dict[str, Any] = {}
    for name, result in diagnostics.items():
        if name == "B0":
            continue
        values = result["aggregate"]
        tests = {
            "mae": values["mae"]
            <= baseline["mae"] * (1 + float(exp.reconstruction_tolerance)),
            "mouth_mae": values["mouth_mae"]
            <= baseline["mouth_mae"] * (1 + float(exp.reconstruction_tolerance)),
            "dynamic": values["dynamic_mouth_velocity_mae"]
            <= baseline["dynamic_mouth_velocity_mae"]
            * (1 + float(exp.dynamic_tolerance)),
            "amplitude": values["amplitude_relative_error"]
            <= baseline["amplitude_relative_error"]
            * (1 + float(exp.dynamic_tolerance)),
            "stability": values[noise_key]
            <= baseline[noise_key] * (1 - float(exp.minimum_stability_gain)),
            "usage": values["effective_codes"] >= int(exp.minimum_effective_codes),
            "top_code": values["top_code_fraction"]
            <= float(exp.maximum_top_code_fraction),
        }
        audit[name] = {"checks": tests, "passed": all(tests.values())}
        if all(tests.values()):
            candidates.append((values[noise_key], name))
    selected = [name for _, name in sorted(candidates)[: int(exp.max_candidates)]]
    return selected, audit


def _baseline_pid() -> int | None:
    """读取同一执行环境中 B0 的进程，不依赖沙箱内的进程视图。"""
    candidates: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if (
            b"src.training.vqvae_experiment" in args
            and b"training.vqvae_experiment.group=B0" in args
        ):
            candidates.append(int(entry.name))
    return min(candidates) if candidates else None


def run_stage1(cfg: DictConfig) -> None:
    """使用子进程隔离每组 RNG、DataLoader 与 CUDA 分配。"""
    exp = cfg.training.vqvae_experiment
    group_root = Path(str(exp.root)) / str(exp.group)
    completed = group_root / "training_complete.json"
    if completed.exists():
        saved = OmegaConf.load(group_root / "config.yaml")
        assert isinstance(saved, DictConfig)
        for section in ("model", "data"):
            if OmegaConf.to_container(
                saved[section], resolve=True
            ) != OmegaConf.to_container(cfg[section], resolve=True):
                raise ValueError(f"{exp.group}: 已完成训练配置不一致: {section}")
        for key in (
            "epochs",
            "lr",
            "batch_size",
            "num_workers",
            "optimizer",
            "lr_scheduler",
            "grad_clip_norm",
        ):
            if saved.training[key] != cfg.training[key]:
                raise ValueError(f"{exp.group}: 已完成训练配置不一致: {key}")
        if saved.seed != cfg.seed:
            raise ValueError(f"{exp.group}: 已完成训练 seed 不一致")
        for key in ("temporal_weight", "robustness_weight", "noise_std", "splits_file"):
            if saved.training.vqvae_experiment[key] != exp[key]:
                raise ValueError(f"{exp.group}: 已完成训练配置不一致: {key}")
        return
    pid = _baseline_pid() if exp.group == "B0" else None
    if pid is not None:
        logger.warning("接管 B0：等待现有进程 %d", pid)
        while not completed.exists():
            if not Path(f"/proc/{pid}").exists():
                raise RuntimeError("现有 B0 进程结束但未产生完成标记")
            time.sleep(float(exp.poll_seconds))
        return
    group_root.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, group_root / "experiment.yaml", resolve=True)
    command = [
        sys.executable,
        "-m",
        "src.training.vqvae_experiment",
        "--config-dir",
        str(group_root.resolve()),
        "--config-name",
        "experiment",
        "training.vqvae_experiment.action=train",
    ]
    with (group_root / "process.log").open("a") as handle:
        subprocess.run(command, check=True, stdout=handle, stderr=subprocess.STDOUT)


def prepare_stage2_data(cfg: DictConfig, names: list[str]) -> dict[str, Path]:
    """Whisper 只提取一次；各组离散码缓存单独记录权重指纹。"""
    exp = cfg.training.vqvae_experiment
    source_root = Path(str(cfg.training.data_dir))
    splits_path = Path(str(exp.splits_file))
    splits = load_experiment_splits(splits_path)
    # 阶段 2 仍保留 test 清单，但首轮只读取 train/val，测试权重留作最终验收。
    ids = splits["train"] + splits["val"]
    features = Path(str(exp.feature_dir))
    features.mkdir(parents=True, exist_ok=True)
    feature_metadata = features / "metadata.json"
    expected_features = {
        "splits_sha256": file_sha256(splits_path),
        "model": str(cfg.model.audio_encoder.model_name),
        "dtype": str(cfg.model.audio_encoder.dtype),
        "sample_rate": int(cfg.model.audio_encoder.sample_rate),
    }
    if (
        feature_metadata.exists()
        and json.loads(feature_metadata.read_text()) != expected_features
    ):
        raise ValueError("音频特征缓存配置不匹配")
    write_json(feature_metadata, expected_features)
    baseline_checkpoint = (
        Path(str(cfg.training.checkpoint_dir)) / "B0" / "vqvae_best.pt"
    )
    extractor = FeatureExtractor(cfg.model, str(baseline_checkpoint))
    paths: dict[str, Path] = {}
    for name in names:
        group_root = Path(str(exp.codes_dir)) / name
        group_root.mkdir(parents=True, exist_ok=True)
        checkpoint = Path(str(cfg.training.checkpoint_dir)) / name / "vqvae_best.pt"
        extractor._vqvae.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )  # pyright: ignore[reportPrivateUsage]
        expected = {
            "checkpoint_sha256": file_sha256(checkpoint),
            "splits_sha256": file_sha256(splits_path),
            "frames_per_code": 3,
        }
        metadata = group_root / "metadata.json"
        if metadata.exists() and json.loads(metadata.read_text()) != expected:
            raise ValueError(f"{name}: 离散码缓存指纹不匹配")
        write_json(metadata, expected)
        for number, clip_id in enumerate(ids):
            destination = group_root / clip_id
            destination.mkdir(exist_ok=True)
            for suffix in ("_blendshape.npy", "_summary.json", "_alignment.json"):
                source = source_root / clip_id / f"{clip_id}{suffix}"
                target = destination / source.name
                if not target.exists():
                    os.link(source, target)
            audio_path = features / f"{clip_id}_audio_features.pt"
            if not audio_path.exists():
                audio_features = extractor._extract_audio_features(
                    source_root / clip_id / f"{clip_id}_vocals.wav"
                )  # pyright: ignore[reportPrivateUsage]
                extractor._atomic_write_torch(audio_path, audio_features)  # pyright: ignore[reportPrivateUsage]
            link = destination / audio_path.name
            if not link.exists():
                os.link(audio_path, link)
            codes_path = destination / f"{clip_id}_codes.npy"
            if not codes_path.exists():
                codes = extractor._encode_codes(
                    source_root / clip_id / f"{clip_id}_blendshape.npy"
                )  # pyright: ignore[reportPrivateUsage]
                extractor._atomic_write_npy(codes_path, codes)  # pyright: ignore[reportPrivateUsage]
            if number % 500 == 0:
                logger.warning("缓存 %s: %d/%d", name, number, len(ids))
        paths[name] = group_root
        write_json(group_root / "complete.json", {**expected, "clips": len(ids)})
    del extractor
    gc.collect()
    torch.cuda.empty_cache()
    return paths


def stage2_config(cfg: DictConfig, name: str, data_root: Path) -> DictConfig:
    """训练与评估使用同一明确配置；测试集在首轮保持未读。"""
    result = group_config(cfg, name, 0, 0)
    result.training.data_dir = str(data_root)
    result.training.transformer.vqvae_checkpoint = str(
        Path(str(cfg.training.checkpoint_dir)) / name / "vqvae_best.pt"
    )
    result.training.checkpoint_dir = str(
        Path(str(cfg.training.checkpoint_dir)) / name / "stage2"
    )
    result.training.output_dir = str(
        Path(str(cfg.training.vqvae_experiment.root)) / name / "stage2"
    )
    result.training.transformer.splits_file = str(
        cfg.training.vqvae_experiment.splits_file
    )
    result.training.transformer.build_test_dataset = False
    return result


def evaluate_stage2(cfg: DictConfig) -> dict[str, Any]:
    """验证集固定样本：教师强制、3 秒自回归和整片段自回归。"""
    exp = cfg.training.vqvae_experiment
    root = Path(str(exp.root))
    splits = load_experiment_splits(Path(str(exp.splits_file)))
    sample = json.loads((root / "diagnostic_sample.json").read_text())["clip_ids"]
    selected: list[str] = []
    for source in ("cncvs", "cs2_video", "etk"):
        selected.extend(
            [i for i in sample if source_of(i) == source][
                : int(exp.evaluation_clips_per_source)
            ]
        )
    if not set(selected).issubset(splits["val"]):
        raise ValueError("阶段 2 验证样本越界")
    model = build_model(cfg)
    best = Path(str(cfg.training.checkpoint_dir)) / "transformer" / "best.pt"
    state = torch.load(best, map_location="cpu", weights_only=True)
    bare = best.with_name("generator_best.pt")
    torch.save(state["model_state_dict"], bare)
    model.load_generator_checkpoint(str(bare))
    device = torch.device(str(cfg.training.device))
    model = model.to(device).eval()
    data_root = Path(str(cfg.training.data_dir))
    frames_per_window = int(cfg.data.seq_len)
    dataset = MultimodalDataset(
        str(data_root),
        selected,
        seq_len=frames_per_window,
        stride=int(cfg.data.stride),
        max_words=int(cfg.data.max_words),
        max_cached_clips=int(cfg.data.max_cached_clips),
    )
    rows: list[dict[str, Any]] = []
    plots = root / str(exp.group) / "stage2" / "figures"
    metrics = partial(
        reconstruction_metrics,
        minimum_activity_span=float(exp.minimum_activity_span),
        dynamic_quantile=float(exp.dynamic_quantile),
    )
    with torch.inference_mode():
        for clip_index, clip_id in enumerate(selected):
            clip_root = data_root / clip_id
            target = np.load(clip_root / f"{clip_id}_blendshape.npy").astype(np.float32)
            n = len(target) // 3 * 3
            target = target[:n]
            codes = np.load(clip_root / f"{clip_id}_codes.npy")
            # 只评估各片段首个窗口，按原多模态 Dataset 契约构造教师强制输入。
            window_index = next(
                i
                for i, (c, start) in enumerate(dataset.windows)
                if c == clip_index and start == 0
            )
            batch = multimodal_collate([dataset[window_index]])
            for key in (
                "audio_features",
                "codes",
                "timestamps",
                "memory_mask",
                "valid_codes",
            ):
                batch[key] = batch[key].to(device)  # type: ignore[literal-required]
            logits = model(
                batch["audio_features"],
                batch["text"],
                batch["timestamps"],
                batch["codes"],
                batch["memory_mask"],
            )["logits"]
            teacher = model.decode_codes(logits.argmax(-1))[0].cpu().numpy()
            fixed = (
                model.generate(
                    batch["audio_features"],
                    batch["text"],
                    batch["timestamps"],
                    frames_per_window // 3,
                    batch["memory_mask"],
                )[0]
                .cpu()
                .numpy()
            )
            valid_frames = min(n, frames_per_window)
            audio_features = torch.load(
                clip_root / f"{clip_id}_audio_features.pt",
                weights_only=True,
                map_location="cpu",
            )
            # 序列时长跟随 Blendshape，与缓存特征的 50 Hz 时间网格换算。
            audio_frames = int(
                round(n / int(cfg.data.fps) * int(cfg.data.audio_feature_fps))
            )
            full_audio = audio_features[:audio_frames].unsqueeze(0).to(device)
            words = json.loads((clip_root / f"{clip_id}_alignment.json").read_text())
            timestamps = torch.tensor(
                [
                    [float(w["start"]), float(w["end"])]
                    for w in words[: int(cfg.data.max_words)]
                ],
                device=device,
            ).reshape(1, -1, 2)
            full = (
                model.generate(full_audio, batch["text"], timestamps, n // 3)[0]
                .cpu()
                .numpy()
            )
            roundtrip = (
                model.decode_codes(torch.from_numpy(codes[: n // 3])[None].to(device))[
                    0
                ]
                .cpu()
                .numpy()
            )
            row: dict[str, Any] = {
                "clip_id": clip_id,
                "source": source_of(clip_id),
                "pure_ce": float(
                    cross_entropy_loss(logits, batch["codes"], batch["valid_codes"])[
                        "ce"
                    ]
                ),
                "code_accuracy": code_accuracy(
                    logits, batch["codes"], batch["valid_codes"]
                ),
                "teacher": metrics(target[:valid_frames], teacher[:valid_frames]),
                "fixed": metrics(target[:valid_frames], fixed[:valid_frames]),
                "full": metrics(target, full),
                "full_smoothed": metrics(
                    target,
                    smooth_blendshape(
                        full,
                        enabled=True,
                        window_length=int(
                            cfg.pipeline.inference.smoothing.window_length
                        ),
                        polyorder=int(cfg.pipeline.inference.smoothing.polyorder),
                    ),
                ),
                "roundtrip": metrics(target, roundtrip),
                "train_mean": metrics(
                    target,
                    np.broadcast_to(
                        np.asarray(json.loads((root / "train_mean.json").read_text()))[
                            None
                        ],
                        target.shape,
                    ).astype(np.float32),
                ),
                "oracle_mean": metrics(target, constant_baseline(target)),
                "first_frame": metrics(target, copy_last_baseline(target)),
            }
            rows.append(row)
            if clip_index % int(exp.evaluation_clips_per_source) < int(
                exp.videos_per_source
            ):
                plot_comparison(
                    target,
                    full,
                    plots / f"{clip_id}.png",
                    title=f"{exp.group} autoregressive: {clip_id}",
                )
                source_video = Path(str(exp.raw_dir)) / clip_id / "video.mp4"
                render_comparison_video(
                    target,
                    full,
                    output_path=plots.parent / "videos" / f"{clip_id}.mp4",
                    audio_path=Path(str(cfg.training.vqvae_experiment.source_data_dir))
                    / clip_id
                    / f"{clip_id}_vocals.wav",
                    source_video=source_video if source_video.exists() else None,
                    caption=" ".join(str(w.get("text", "")) for w in words),
                    words=words,
                )
    aggregate = {
        mode: {
            key: float(np.mean([row[mode][key] for row in rows]))
            for key in rows[0][mode]
        }
        for mode in (
            "teacher",
            "fixed",
            "full",
            "full_smoothed",
            "roundtrip",
            "train_mean",
            "oracle_mean",
            "first_frame",
        )
    }
    result = {
        "group": str(exp.group),
        "clips": rows,
        "aggregate": aggregate,
        "checkpoint_sha256": file_sha256(bare),
        "smooth": False,
        "pure_ce": float(np.mean([r["pure_ce"] for r in rows])),
    }
    write_json(root / str(exp.group) / "stage2" / "evaluation.json", result)
    return result


def report(
    cfg: DictConfig,
    stage1: dict[str, Any],
    audit: dict[str, Any],
    stage2: dict[str, Any],
) -> None:
    """当前状态和最终指标写在同一报告，明确未完成阶段。"""
    root = Path(str(cfg.training.vqvae_experiment.root))
    lines = [
        "# VQ-VAE 10 Hz 首轮实验",
        "",
        "配置：100 epoch 阶段 1 / 30 epoch 阶段 2；三个来源固定验证样本；测试集未使用。",
        "",
        "| 组 | 重建 MAE | 口部 MAE | 小扰动换码率 | 有效码数 |",
        "|---|---:|---:|---:|---:|",
    ]
    noise_key = f"noise_{cfg.training.vqvae_experiment.noise_std}_switch_rate"
    for name, result in stage1.items():
        value = result["aggregate"]
        lines.append(
            f"| {name} | {value['mae']:.5f} | {value['mouth_mae']:.5f} | {value[noise_key]:.3%} | {value['effective_codes']:.1f} |"
        )
    lines.extend(
        [
            "",
            "筛选记录：",
            "",
            "```json",
            json.dumps(audit, ensure_ascii=False, indent=2),
            "```",
            "",
            "| 组 | 教师强制 MAE | 3 秒自回归 MAE | 整片段自回归 MAE |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, result in stage2.items():
        value = result["aggregate"]
        lines.append(
            f"| {name} | {value['teacher']['mae']:.5f} | {value['fixed']['mae']:.5f} | {value['full']['mae']:.5f} |"
        )
    if not stage2:
        lines.extend(["", "阶段 2 尚未完成。"])
    (root / "report.md").write_text("\n".join(lines) + "\n")


def preflight(cfg: DictConfig) -> None:
    """真实资产小样本验证缓存、阶段 2 和自回归评估整个后续路径。"""
    exp = cfg.training.vqvae_experiment
    current = group_config(cfg, "B0", 0, 0)
    root = Path(str(exp.root)) / "preflight"
    root.mkdir(parents=True, exist_ok=True)
    splits = load_experiment_splits(Path(str(exp.splits_file)))
    count = int(exp.preflight_clips_per_split)
    small = {name: values[:count] for name, values in splits.items()}
    split_path = root / "splits.json"
    write_json(split_path, small)
    current.training.vqvae_experiment.root = str(root)
    current.training.vqvae_experiment.splits_file = str(split_path)
    current.training.vqvae_experiment.feature_dir = str(
        Path(str(exp.feature_dir)) / "preflight"
    )
    current.training.vqvae_experiment.codes_dir = str(
        Path(str(exp.codes_dir)) / "preflight"
    )
    current.training.vqvae_experiment.evaluation_clips_per_source = count
    current.training.vqvae_experiment.videos_per_source = count
    current.training.checkpoint_dir = str(
        Path(str(cfg.training.checkpoint_dir)) / "preflight"
    )
    checkpoint = Path(str(current.training.checkpoint_dir)) / "B0" / "vqvae_best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(str(exp.historical_checkpoint), checkpoint)
    write_json(root / "diagnostic_sample.json", {"clip_ids": small["val"]})
    # 全局均值预检只用训练样本；正式运行将从全量训练划分重新计算。
    arrays = [
        np.load(Path(str(cfg.training.data_dir)) / i / f"{i}_blendshape.npy")
        for i in small["train"]
    ]
    write_json(root / "train_mean.json", np.concatenate(arrays).mean(0).tolist())
    paths = prepare_stage2_data(current, ["B0"])
    current = stage2_config(current, "B0", paths["B0"])
    current.training.transformer.epochs = 1
    current.training.transformer.batch_size = 1
    current.training.transformer.lr_scheduler.warmup_steps = 0
    current.training.transformer.generate_smoke_interval = 0
    current.training.num_workers = 0
    os.environ["HF_HUB_OFFLINE"] = "1"
    from src.training.train_transformer import run

    run(current)
    evaluation = evaluate_stage2(current)
    write_json(
        root / "complete.json",
        {"phase": "preflight_complete", "evaluation": evaluation["aggregate"]},
    )


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """串行执行，异常记录在状态文件，不覆盖原有全量训练产物。"""
    exp = cfg.training.vqvae_experiment
    if exp.action == "preflight":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        torch.set_num_threads(int(exp.cpu_threads))
        preflight(cfg)
        return
    root = Path(str(exp.root))
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(int(exp.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    stage1: dict[str, Any] = {}
    stage2: dict[str, Any] = {}
    audit: dict[str, Any] = {}

    def status(phase: str, group: str = "", **extra: Any) -> None:
        write_json(
            root / "status.json",
            {
                "phase": phase,
                "group": group,
                "pid": os.getpid(),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                **extra,
            },
        )
        logger.warning("phase=%s group=%s", phase, group)

    try:
        OmegaConf.save(cfg, root / "runner_config.yaml", resolve=True)
        groups = [("B0", 0.0, 0.0)]
        groups.extend(
            (f"T{i + 1}", float(weight), 0.0)
            for i, weight in enumerate(exp.temporal_weights)
        )
        groups.extend(
            (f"R{i + 1}", 0.0, float(weight))
            for i, weight in enumerate(exp.robustness_weights)
        )
        for name, temporal, robustness in groups:
            current = group_config(cfg, name, temporal, robustness)
            status("stage1_training", name)
            run_stage1(current)
            status("stage1_diagnostics", name)
            checkpoint = Path(str(cfg.training.checkpoint_dir)) / name / "vqvae_best.pt"
            current.training.vqvae_experiment.historical_checkpoint = str(checkpoint)
            stage1[name] = diagnose(current)
            gc.collect()
            torch.cuda.empty_cache()
            report(cfg, stage1, audit, stage2)
        selected, audit = select_candidates(cfg, stage1)
        write_json(root / "selection.json", {"selected": selected, "audit": audit})
        report(cfg, stage1, audit, stage2)
        status("feature_extraction", selected=selected)
        splits = load_experiment_splits(Path(str(exp.splits_file)))
        if not (root / "train_mean.json").exists():
            sums = np.zeros(int(cfg.model.n_blendshape), dtype=np.float64)
            frames = 0
            for clip_id in splits["train"]:
                array = np.load(
                    Path(str(cfg.training.data_dir))
                    / clip_id
                    / f"{clip_id}_blendshape.npy"
                )
                sums += array.sum(0, dtype=np.float64)
                frames += len(array)
            write_json(root / "train_mean.json", (sums / frames).tolist())
        names = ["B0", *selected]
        data_paths = prepare_stage2_data(cfg, names)
        # 首轮不构造 test Dataset，不提取测试集特征，也不读取测试集 Blendshape。
        for name in names:
            current = stage2_config(cfg, name, data_paths[name])
            status("stage2_training", name)
            if not (
                Path(str(current.training.output_dir)) / "training_complete.json"
            ).exists():
                from src.training.train_transformer import run

                run(current)
                write_json(
                    Path(str(current.training.output_dir)) / "training_complete.json",
                    {"epochs": int(current.training.transformer.epochs)},
                )
            status("stage2_evaluation", name)
            stage2[name] = evaluate_stage2(current)
            gc.collect()
            torch.cuda.empty_cache()
            report(cfg, stage1, audit, stage2)
        status("complete", selected=selected)
    except BaseException as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
