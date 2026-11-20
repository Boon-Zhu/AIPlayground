"""B0/R1 最佳权重的单因素对照，不训练、不覆盖首轮产物。"""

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
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import MultimodalDataset, multimodal_collate
from src.training.train_transformer import build_model
from src.training.vqvae_controls import controlled_generate, controlled_logits
from src.training.vqvae_diagnostics import file_sha256, reconstruction_metrics

logger = logging.getLogger("vqvae_controls")


def save_json(path: Path, payload: Any) -> None:
    """原子保存，以便运行过程中查看完整进度。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    )
    temporary.replace(path)


def run_group(cfg: DictConfig, group: str, root: Path) -> None:
    """同样本、同权重、同解码器，逐片段保存指标与离散码轨迹。"""
    controls = cfg.training.vqvae_controls
    reference_path = (
        Path(str(controls.reference_root)) / group / "stage2/evaluation.json"
    )
    reference = json.loads(reference_path.read_text())
    sources = list(dict.fromkeys(row["source"] for row in reference["clips"]))
    selected = [
        row
        for source in sources
        for row in [r for r in reference["clips"] if r["source"] == source][
            : int(controls.per_source)
        ]
    ]
    clip_ids = [row["clip_id"] for row in selected]
    splits_path = Path(str(cfg.training.vqvae_experiment.splits_file))
    splits = json.loads(splits_path.read_text())
    if not set(clip_ids).issubset(splits["val"]):
        raise ValueError("对照只能读取验证划分")
    checkpoint = (
        Path(str(controls.weights_root))
        / group
        / "stage2/transformer/generator_best.pt"
    )
    checkpoint_sha = file_sha256(checkpoint)
    if checkpoint_sha != reference["checkpoint_sha256"]:
        raise ValueError("对照权重与首轮评估指纹不一致")
    current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(current, DictConfig)
    current.training.transformer.vqvae_checkpoint = str(
        Path(str(controls.weights_root)) / group / "vqvae_best.pt"
    )
    model = build_model(current)
    model.load_generator_checkpoint(str(checkpoint))
    device = torch.device(str(cfg.training.device))
    model = model.to(device).eval()
    data_root = Path(str(controls.codes_root)) / group
    dataset = MultimodalDataset(
        str(data_root),
        clip_ids,
        seq_len=int(cfg.data.seq_len),
        stride=int(cfg.data.stride),
        fps=int(cfg.data.fps),
        max_words=int(cfg.data.max_words),
        audio_feature_fps=float(cfg.data.audio_feature_fps),
        max_cached_clips=int(cfg.data.max_cached_clips),
    )
    first_windows = {c: i for i, (c, start) in enumerate(dataset.windows) if start == 0}
    samples = [dataset[first_windows[i]] for i in range(len(clip_ids))]
    # 同来源循环错配。保持固定窗口长度，不改变对齐信号和真值历史。
    donors = {
        i: indices[(j + 1) % len(indices)]
        for source in sources
        for indices in [
            [i for i, row in enumerate(selected) if row["source"] == source]
        ]
        for j, i in enumerate(indices)
    }
    if any(i == donor for i, donor in donors.items()):
        raise ValueError("错配对照每来源至少需要两个片段")
    rows: list[dict[str, Any]] = []
    window_codes = int(cfg.data.seq_len) // 3
    experiment = cfg.training.vqvae_experiment

    def metrics(target: np.ndarray, predicted: torch.Tensor) -> dict[str, Any]:
        blendshape = model.decode_codes(predicted)[0].cpu().numpy()[: len(target)]
        return reconstruction_metrics(
            target,
            blendshape,
            minimum_activity_span=float(experiment.minimum_activity_span),
            dynamic_quantile=float(experiment.dynamic_quantile),
        )

    with torch.inference_mode():
        for index, sample in enumerate(samples):
            clip_id = clip_ids[index]
            batch = multimodal_collate([sample])
            raw_audio = batch["audio_features"].to(device)
            timestamps = batch["timestamps"].to(device)
            mask = batch["memory_mask"].to(device)
            codes = batch["codes"].to(device)
            valid = int(batch["valid_codes"][0])
            audio = model.audio_encoder(raw_audio)
            text_emb = model.text_encoder(batch["text"]).to(audio.dtype)
            alignment = model.alignment(timestamps).to(audio.dtype)
            memory = torch.cat([text_emb, alignment], dim=1)
            teacher = controlled_logits(model, audio, memory, codes[:, :-1], mask)
            public_teacher = model(raw_audio, batch["text"], timestamps, codes, mask)[
                "logits"
            ]
            torch.testing.assert_close(
                teacher,
                public_teacher,
                atol=float(controls.atol),
                rtol=float(controls.rtol),
            )
            prefix_max_error = 0.0
            prefix_argmax_disagreements = 0
            for k in range(valid):
                prefix = controlled_logits(model, audio, memory, codes[:, :k], mask)[
                    :, -1
                ]
                expected = teacher[:, k]
                prefix_max_error = max(
                    prefix_max_error, float((prefix - expected).abs().max())
                )
                prefix_argmax_disagreements += int(
                    (prefix.argmax(-1) != expected.argmax(-1)).sum()
                )
                torch.testing.assert_close(
                    prefix,
                    expected,
                    atol=float(controls.atol),
                    rtol=float(controls.rtol),
                )
            free = controlled_generate(model, audio, memory, window_codes, mask)
            public_free = model.generate_codes(
                raw_audio, batch["text"], timestamps, window_codes, mask
            )
            if not torch.equal(free, public_free):
                raise AssertionError("缓存编码器后的逐码推理与生产 API 不一致")
            target = np.load(data_root / clip_id / f"{clip_id}_blendshape.npy").astype(
                np.float32
            )
            n = len(target) // 3 * 3
            target = target[:n]
            fixed_target = target[: min(n, int(cfg.data.seq_len))]
            row: dict[str, Any] = {
                "clip_id": clip_id,
                "source": selected[index]["source"],
                "duration_seconds": n / int(cfg.data.fps),
                "donor_clip_id": clip_ids[donors[index]],
                "parity": {
                    "prefix_max_logit_error": prefix_max_error,
                    "prefix_argmax_disagreements": prefix_argmax_disagreements,
                    "first_code_equal": bool(teacher[0, 0].argmax() == free[0, 0]),
                    "public_generate_equal": True,
                },
                "metrics": {},
                "traces": {"truth": codes[0, :valid].cpu().tolist()},
                "conditional": {},
            }

            def record(name: str, predicted: torch.Tensor, truth: np.ndarray) -> None:
                row["metrics"][name] = metrics(truth, predicted)
                row["traces"][name] = predicted[0].cpu().tolist()

            def conditional(name: str, logits: torch.Tensor) -> None:
                row["conditional"][name] = {
                    "ce": float(
                        F.cross_entropy(
                            logits[:, :valid].transpose(1, 2), codes[:, :valid]
                        )
                    ),
                    "accuracy": float(
                        (logits[:, :valid].argmax(-1) == codes[:, :valid])
                        .float()
                        .mean()
                    ),
                    "changed_predictions": float(
                        (logits[:, :valid].argmax(-1) != teacher[:, :valid].argmax(-1))
                        .float()
                        .mean()
                    ),
                }
                record(name, logits.argmax(-1), fixed_target)

            record("fixed_free", free, fixed_target)
            conditional("teacher", teacher)
            donor = samples[donors[index]]
            donor_audio = model.audio_encoder(donor["audio_features"][None].to(device))
            donor_text = model.text_encoder([donor["text"]]).to(audio.dtype)
            donor_memory = torch.cat([donor_text, alignment], dim=1)
            conditional(
                "teacher_wrong_audio",
                controlled_logits(model, donor_audio, memory, codes[:, :-1], mask),
            )
            conditional(
                "teacher_wrong_text",
                controlled_logits(model, audio, donor_memory, codes[:, :-1], mask),
            )
            conditional(
                "teacher_wrong_history",
                controlled_logits(
                    model, audio, memory, donor["codes"][None, :-1].to(device), mask
                ),
            )
            record(
                "free_wrong_audio",
                controlled_generate(model, donor_audio, memory, window_codes, mask),
                fixed_target,
            )
            record(
                "free_wrong_text",
                controlled_generate(model, audio, donor_memory, window_codes, mask),
                fixed_target,
            )
            record(
                "fixed_audio_mask",
                controlled_generate(
                    model, audio, memory, window_codes, mask, valid_audio_codes=valid
                ),
                fixed_target,
            )

            features = torch.load(
                data_root / clip_id / f"{clip_id}_audio_features.pt",
                weights_only=True,
                map_location="cpu",
            )
            audio_frames = round(
                n / int(cfg.data.fps) * float(cfg.data.audio_feature_fps)
            )
            full_audio = model.audio_encoder(features[None, :audio_frames].to(device))
            full_audio = full_audio[:, :n]
            words = json.loads(
                (data_root / clip_id / f"{clip_id}_alignment.json").read_text()
            )
            full_timestamps = torch.tensor(
                [
                    [float(w["start"]), float(w["end"])]
                    for w in words[: int(cfg.data.max_words)]
                ],
                device=device,
            ).reshape(1, -1, 2)
            full_memory = torch.cat(
                [text_emb, model.alignment(full_timestamps).to(audio.dtype)], dim=1
            )
            record(
                "full_free",
                controlled_generate(model, full_audio, full_memory, n // 3, None),
                target,
            )
            record(
                "full_position_anchor",
                controlled_generate(
                    model,
                    full_audio,
                    full_memory,
                    n // 3,
                    None,
                    position_anchor=window_codes,
                ),
                target,
            )

            if valid < window_codes:
                # 保留同一投影音频前缀，纯粹检验尾部和码块位置的影响。
                cropped = audio[:, : valid * 3]
                record(
                    "short_crop",
                    controlled_generate(model, cropped, memory, valid, mask),
                    fixed_target,
                )
                record(
                    "short_crop_anchor",
                    controlled_generate(
                        model,
                        cropped,
                        memory,
                        valid,
                        mask,
                        position_anchor=window_codes,
                    ),
                    fixed_target,
                )
                padded = torch.cat(
                    [cropped, torch.zeros_like(audio[:, valid * 3 :])], dim=1
                )
                padded_codes = controlled_generate(
                    model,
                    padded,
                    memory,
                    valid,
                    mask,
                    position_anchor=window_codes,
                    valid_audio_codes=valid,
                )
                record("short_zero_pad_mask_anchor", padded_codes, fixed_target)
                row["parity"]["masked_padding_invariant"] = (
                    row["traces"]["short_crop_anchor"] == padded_codes[0].cpu().tolist()
                )
                if not row["parity"]["masked_padding_invariant"]:
                    raise AssertionError(
                        "修正码块位置并遮蔽尾部后，纯补零仍改变生成离散码"
                    )

            later = next(
                (
                    i
                    for i, (c, start) in enumerate(dataset.windows)
                    if c == index and start > 0
                ),
                None,
            )
            if later is not None:
                later_sample = dataset[later]
                later_batch = multimodal_collate([later_sample])
                later_audio = model.audio_encoder(
                    later_batch["audio_features"].to(device)
                )
                later_mask = later_batch["memory_mask"].to(device)
                later_codes = later_batch["codes"].to(device)
                later_ts = later_batch["timestamps"].to(device)
                offset = later_sample["start_frame"] / int(cfg.data.fps)
                clock: dict[str, Any] = {
                    "offset_seconds": offset,
                    "words": later_ts.shape[1],
                }
                later_valid = int(later_batch["valid_codes"][0])
                for name, ts in [
                    ("absolute", later_ts),
                    ("relative", later_ts - offset),
                ]:
                    later_memory = torch.cat(
                        [text_emb, model.alignment(ts).to(audio.dtype)], dim=1
                    )
                    logits = controlled_logits(
                        model,
                        later_audio,
                        later_memory,
                        later_codes[:, :-1],
                        later_mask,
                    )
                    clock[name] = {
                        "ce": float(
                            F.cross_entropy(
                                logits[:, :later_valid].transpose(1, 2),
                                later_codes[:, :later_valid],
                            )
                        ),
                        "accuracy": float(
                            (
                                logits[:, :later_valid].argmax(-1)
                                == later_codes[:, :later_valid]
                            )
                            .float()
                            .mean()
                        ),
                    }
                row["window_clock"] = clock

            row["reference_mae_error"] = {
                name: abs(row["metrics"][control]["mae"] - selected[index][name]["mae"])
                for name, control in [
                    ("teacher", "teacher"),
                    ("fixed", "fixed_free"),
                    ("full", "full_free"),
                ]
            }
            if max(row["reference_mae_error"].values()) > float(controls.atol):
                raise AssertionError("基础对照未复现原始评估")
            rows.append(row)
            payload = {
                "group": group,
                "checkpoint_sha256": checkpoint_sha,
                "splits_sha256": file_sha256(splits_path),
                "clips": rows,
                "complete": len(rows) == len(clip_ids),
            }
            save_json(root / group / "results.json", payload)
            logger.warning(
                "[controls] %s %d/%d %s", group, index + 1, len(clip_ids), clip_id
            )


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """离线运行；单一 GPU 串行加载两组已完成权重。"""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(str(cfg.training.vqvae_controls.root))
    root.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, root / "config.yaml", resolve=True)
    for group in cfg.training.vqvae_controls.groups:
        run_group(cfg, str(group), root)
        gc.collect()
        torch.cuda.empty_cache()
    save_json(
        root / "complete.json",
        {"groups": list(cfg.training.vqvae_controls.groups), "complete": True},
    )


if __name__ == "__main__":
    main()
