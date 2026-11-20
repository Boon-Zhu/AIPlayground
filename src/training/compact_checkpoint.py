"""Opt-in experiment checkpoint ownership and failure records."""

from __future__ import annotations

import hashlib
import json
import math
import re
import traceback
import copy
import os
import random

import numpy as np
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf


def enabled(cfg: DictConfig) -> bool:
    return bool(cfg.training.get("compact_checkpoint", False))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_rng() -> dict[str, Any]:
    """保存可由 weights_only 加载的随机状态。"""
    name, keys, position, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict[str, Any]) -> None:
    rng = state.get("rng_state")
    if not isinstance(rng, dict):
        raise ValueError("紧凑 checkpoint 缺少随机状态")
    random.setstate(rng["python"])
    name, keys, position, gaussian, cached = rng["numpy"]
    np.random.set_state(
        (name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached)
    )
    torch.set_rng_state(rng["torch"].cpu())
    cuda = rng["cuda"]
    if cuda:
        if not torch.cuda.is_available() or torch.cuda.device_count() != len(cuda):
            raise ValueError("CUDA 随机状态与当前设备不匹配")
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda])


def atomic_save(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def restore_best(
    state: dict[str, Any],
    provenance: dict[str, Any],
    resume_path: Path,
    directory: Path,
) -> float:
    fork = provenance.get("fork")
    is_fork = bool(fork and resume_path.parent.resolve() != directory.resolve())
    expected = fork["source_provenance"] if is_fork and fork is not None else provenance
    baseline = state.get("best_val_loss")
    if state.get("run_provenance") != expected:
        raise ValueError("续跑 checkpoint 不属于当前实验")
    if not isinstance(baseline, (int, float)) or not math.isfinite(baseline):
        raise ValueError("续跑 checkpoint 的 best 基线无效")
    path = directory / "best.pt"
    try:
        best = torch.load(path, weights_only=True, map_location="cpu")
        previous = best.get("best_val_loss")
        if (
            best.get("run_provenance") != provenance
            or not isinstance(previous, (int, float))
            or not math.isfinite(previous)
        ):
            raise ValueError("best.pt 无效")
    except Exception as exc:
        if is_fork or state.get("val_metrics", {}).get("loss") != baseline:
            raise ValueError("best.pt 无法恢复") from exc
        atomic_save(path, state)
        return float(baseline)
    if is_fork:
        return float(previous)
    if baseline < previous:
        if state.get("val_metrics", {}).get("loss") != baseline:
            raise ValueError("续跑 checkpoint 的 best 基线无法恢复")
        atomic_save(path, state)
    elif baseline != previous:
        raise ValueError("续跑 checkpoint 与 best.pt 基线不一致")
    return float(baseline)


def _data_assets(cfg: DictConfig, stage: str) -> dict[str, str]:
    if cfg.data.synthetic.enabled:
        return {}
    root = Path(str(cfg.training.data_dir))
    files: set[Path] = set()
    if stage == "vqvae":
        blends = sorted(root.rglob("*_blendshape.npy"))
        if not blends:
            blends = sorted(root.glob("*.npy")) + sorted(root.glob("*.pt"))
        for blend in blends:
            files.add(blend)
            clip = blend.stem.removesuffix("_blendshape")
            for suffix in ("_blendshape_evidence.json", "_blink_reference.json"):
                files.add(blend.with_name(clip + suffix))
    else:
        suffixes = (
            "_blendshape.npy",
            "_audio_features.pt",
            "_codes.npy",
            "_alignment.json",
            "_summary.json",
            "_blendshape_evidence.json",
            "_blink_reference.json",
        )
        for directory in sorted(p for p in root.iterdir() if p.is_dir()):
            for suffix in suffixes:
                files.add(directory / (directory.name + suffix))
    return {str(p): _sha256(p) if p.is_file() else "<missing>" for p in sorted(files)}


def prepare(cfg: DictConfig, stage: str) -> dict[str, Any]:
    if (
        int(cfg.training.keep_last_epochs) != 2
        or int(cfg.training.milestone_interval) != 0
    ):
        raise ValueError("紧凑保存要求 keep_last_epochs=2 且 milestone_interval=0")
    if not cfg.training.checkpoint_dir or not cfg.training.output_dir:
        raise ValueError("紧凑实验必须显式指定 checkpoint_dir 与 output_dir")
    directory = Path(str(cfg.training.checkpoint_dir)) / stage
    resume = cfg.training.resume
    marker = directory / "compact_run.json"
    output_dir = Path(str(cfg.training.output_dir))
    config = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(config, dict):
        raise ValueError("训练配置必须为映射")
    comparable = copy.deepcopy(config)
    comparable["training"].pop("resume", None)
    comparable["training"].pop("epochs", None)
    if "transformer" in comparable["training"]:
        comparable["training"]["transformer"].pop("epochs", None)
    path = Path(str(resume)).resolve() if resume else None
    fork = path is not None and path.parent != directory.resolve()
    source_marker = path.parent / "compact_run.json" if path else marker
    if resume:
        assert path is not None
    if resume and not source_marker.is_file():
        raise ValueError("续跑来源缺少紧凑实验标记")
    if path is not None and (
        not path.is_file()
        or not (
            path.name == "best.pt"
            or re.fullmatch(r"checkpoint_epoch_\d+\.pt", path.name)
        )
    ):
        raise ValueError("续跑来源不是完整 checkpoint")
    if path is not None and not fork:
        match = re.fullmatch(r"checkpoint_epoch_(\d+)\.pt", path.name)
        epochs = [
            int(m.group(1))
            for item in directory.glob("checkpoint_epoch_*.pt")
            if (m := re.fullmatch(r"checkpoint_epoch_(\d+)\.pt", item.name))
        ]
        if match is None or not epochs or int(match.group(1)) != max(epochs):
            raise ValueError("紧凑续跑必须使用最近的完整 epoch checkpoint")
    if not resume or fork:
        pending = directory / "compact_preparing.json"
        if directory.exists() and any(directory.iterdir()):
            allowed = {"compact_preparing.json", "failures.jsonl", "best.pt"}
            if not pending.is_file() or any(
                p.name not in allowed for p in directory.iterdir()
            ):
                raise ValueError(f"紧凑实验目录必须为空: {directory}")
            if json.loads(pending.read_text(encoding="utf-8")) != {
                "stage": stage,
                "resume": str(path) if path else None,
            }:
                raise ValueError("准备中的实验与本次请求不一致")
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError(f"紧凑实验输出目录必须为空: {output_dir}")
    sources = sorted(Path("src").rglob("*.py"))
    code = {str(path): _sha256(path) for path in sources}
    assets: dict[str, str] = {}

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str) and len(value) < 4096:
            path = Path(value)
            if path.is_file():
                assets[str(path)] = _sha256(path)

    visit(comparable)
    assets.update(_data_assets(cfg, stage))
    provenance = {
        "config": config,
        "seed": int(cfg.seed),
        "code_sha256": code,
        "asset_sha256": assets,
    }
    if path is not None:
        previous = json.loads(source_marker.read_text(encoding="utf-8"))
        old_comparable = copy.deepcopy(previous["config"])
        old_comparable["training"].pop("resume", None)
        old_comparable["training"].pop("epochs", None)
        if "transformer" in old_comparable["training"]:
            old_comparable["training"]["transformer"].pop("epochs", None)
        if fork:
            source_dirs = (
                path.parent,
                Path(str(previous["config"]["training"]["output_dir"])).resolve(),
            )
            target_dirs = (directory.resolve(), output_dir.resolve())
            if any(
                target == source
                or target.is_relative_to(source)
                or source.is_relative_to(target)
                for target in target_dirs
                for source in source_dirs
            ):
                raise ValueError("fork 目标与来源目录必须相互独立")
            for key in ("checkpoint_dir", "output_dir"):
                old_comparable["training"].pop(key, None)
                comparable["training"].pop(key, None)
        if (
            old_comparable != comparable
            or previous["code_sha256"] != code
            or previous["asset_sha256"] != assets
        ):
            raise ValueError("续跑配置、代码或配置文件资产发生变化")
        if not fork:
            return previous
        source_best = path.parent / "best.pt"
        if not source_best.is_file():
            raise ValueError("fork 来源缺少 best.pt")
        source_state = torch.load(path, weights_only=True, map_location="cpu")
        best_state = torch.load(source_best, weights_only=True, map_location="cpu")
        if (
            source_state.get("run_provenance") != previous
            or best_state.get("run_provenance") != previous
        ):
            raise ValueError("fork 来源 checkpoint 不属于来源实验")
        if not isinstance(
            best_state.get("best_val_loss"), (int, float)
        ) or not math.isfinite(best_state["best_val_loss"]):
            raise ValueError("fork 来源 best 基线无效")
        provenance["fork"] = {
            "source_checkpoint": str(path),
            "source_checkpoint_sha256": _sha256(path),
            "source_best": str(source_best),
            "source_best_sha256": _sha256(source_best),
            "source_provenance": previous,
        }
        directory.mkdir(parents=True, exist_ok=True)
        pending = directory / "compact_preparing.json"
        tmp_pending = pending.with_name(pending.name + ".tmp")
        try:
            tmp_pending.write_text(
                json.dumps({"stage": stage, "resume": str(path)}), encoding="utf-8"
            )
            os.replace(tmp_pending, pending)
        finally:
            tmp_pending.unlink(missing_ok=True)
        best_state["run_provenance"] = provenance
        atomic_save(directory / "best.pt", best_state)
    directory.mkdir(parents=True, exist_ok=True)
    tmp_marker = marker.with_name(marker.name + ".tmp")
    try:
        tmp_marker.write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp_marker, marker)
    finally:
        tmp_marker.unlink(missing_ok=True)
    (directory / "compact_preparing.json").unlink(missing_ok=True)
    return provenance


def check_metrics(metrics: dict[str, float], name: str) -> None:
    for key, value in metrics.items():
        if not math.isfinite(value):
            raise FloatingPointError(f"{name}.{key} 非有限值: {value}")


def record_failure(cfg: DictConfig, stage: str, exc: BaseException) -> None:
    directory = Path(str(cfg.training.checkpoint_dir)) / stage
    if not (
        (directory / "compact_run.json").is_file()
        or (directory / "compact_preparing.json").is_file()
    ):
        return
    with (directory / "failures.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
