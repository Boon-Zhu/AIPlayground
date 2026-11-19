"""汇总潜变量回归、梯度审计，并筛选分层人工复核片段及复核视频。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_vqvae_latent_prediction import decode_vectors
from scripts.compare_vqvae_predictability import decode_blocks
from scripts.investigate_vqvae import save
from scripts.summarize_vqvae_predictability import paired_interval
from src.inference.visualize import render_comparison_video
from src.training.train_transformer import build_model
from src.training.vqvae_diagnostics import source_of
from src.training.vqvae_predictability import nearest_codes, physical_metrics


def select_reviews(
    ids: list[str],
    continuous: dict[str, dict[str, Any]],
    categorical: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    audit: list[dict[str, Any]],
    cases: list[str],
) -> list[dict[str, Any]]:
    """按来源与诊断对照选择代表，不把自动排序当人工质量判断。"""
    selected: list[dict[str, Any]] = []
    for source in dict.fromkeys(source_of(c) for c in ids):
        candidates = [c for c in ids if source_of(c) == source]
        padding = {
            c: max(
                (
                    r["padding_velocity_gradient_fraction"]
                    for r in audit
                    if r["clip_id"] == c
                ),
                default=-1.0,
            )
            for c in candidates
        }
        rankings = {
            "padding": sorted(candidates, key=lambda c: (-padding[c], c)),
            "category_gap": sorted(
                candidates,
                key=lambda c: (
                    -(
                        categorical[c]["mouth_centered_mse_10hz"]
                        - continuous[c]["mouth_centered_mse_10hz"]
                    )
                ),
            ),
            "continuous_failure": sorted(
                candidates,
                key=lambda c: (
                    -(
                        continuous[c]["mouth_centered_mse_10hz"]
                        - baseline[c]["mouth_centered_mse_10hz"]
                    )
                ),
            ),
            "reference_good": sorted(
                candidates,
                key=lambda c: (
                    continuous[c]["mouth_centered_mse_10hz"]
                    - baseline[c]["mouth_centered_mse_10hz"]
                ),
            ),
        }
        used: set[str] = set()
        for case in cases:
            clip_id = next(c for c in rankings[case] if c not in used)
            used.add(clip_id)
            selected.append({"source": source, "case": case, "clip_id": clip_id})
    return selected


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """独立向量均值基线、全部预设组合和审计事实完整保留。"""
    exp = cfg.training.vqvae_predictability
    control = exp.latent_control
    root = Path(str(exp.root))
    result = json.loads((root / "results.json").read_text())
    audit = json.loads((root / "gradient_audit.json").read_text())
    expected = (
        len(exp.groups)
        * len(exp.inputs)
        * len(control.target_names)
        * len(control.target_ranks)
        * len(exp.ridge_control.strengths)
    )
    if (
        not result["complete"]
        or len(result["runs"]) != expected
        or not audit["complete"]
    ):
        raise ValueError("实验或梯度审计未完成")
    torch.set_num_threads(int(cfg.training.vqvae_experiment.cpu_threads))
    device = torch.device(str(cfg.training.device))
    baselines = result["baselines"]
    precision: list[dict[str, Any]] = []
    for group_value in exp.groups:
        group = str(group_value)
        targets = torch.load(root / group / "latent_targets.pt", weights_only=True)
        cache = torch.load(
            Path(str(control.feature_root)) / group / "features.pt", weights_only=True
        )
        val = cache["val"]
        current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        assert isinstance(current, DictConfig)
        current.training.transformer.vqvae_checkpoint = str(
            Path(str(cfg.training.vqvae_controls.weights_root))
            / group
            / "vqvae_best.pt"
        )
        model = build_model(current).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            for target_value in control.target_names:
                target = str(target_value)
                mean = (
                    targets["train"][target]
                    .mean(0)
                    .to(device)
                    .expand(len(val["codes"]), -1)
                )
                for branch in ("direct", "nearest"):
                    decoded = (
                        decode_vectors(model.vqvae, mean, val["lengths"])
                        if branch == "direct"
                        else decode_blocks(
                            model,
                            nearest_codes(mean, model.vqvae.quantizer.codebook),
                            val["lengths"],
                        )
                    )
                    baselines[group][f"training_{target}_mean_{branch}"] = (
                        physical_metrics(
                            decoded.cpu(),
                            val["blendshape"],
                            val["clip_ids"],
                            val["lengths"],
                        )
                    )
            for run in result["runs"]:
                if run["group"] != group:
                    continue
                saved = torch.load(
                    root
                    / group
                    / f"{run['input']}_{run['target']}_{run['rank']}_{run['strength']}.pt",
                    weights_only=True,
                )
                z = saved["predicted_vectors"].to(device)
                codebook = model.vqvae.quantizer.codebook
                disagreement = float(
                    (
                        nearest_codes(z, codebook)
                        != nearest_codes(z.double(), codebook.double())
                    )
                    .float()
                    .mean()
                )
                precision.append(
                    {
                        "group": group,
                        "input": run["input"],
                        "target": run["target"],
                        "rank": run["rank"],
                        "strength": run["strength"],
                        "nearest_float64_disagreement": disagreement,
                    }
                )
        del model
        torch.cuda.empty_cache()
    rows = []
    table = [
        "| 组 | 输入 | 目标 | 目标秩 | alpha | 解码 | 口部 MAE | 动态改善 | 相对向量均值的动态改善 |",
        "|---|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for run in result["runs"]:
        for branch, values in run["branches"].items():
            row = {
                key: run[key]
                for key in (
                    "group",
                    "input",
                    "target",
                    "rank",
                    "strength",
                    "coefficients",
                    "target_fraction",
                )
            }
            row["branch"] = branch
            row.update(values["val"]["aggregate"])
            mean_baseline = baselines[run["group"]]["training_mean"]["aggregate"]
            vector_baseline = baselines[run["group"]][
                f"training_{run['target']}_mean_{branch}"
            ]
            row["dynamic_gain"] = (
                1
                - row["mouth_centered_mse_10hz"]
                / mean_baseline["mouth_centered_mse_10hz"]
            )
            row["vector_mean_dynamic_gain"] = (
                1
                - row["mouth_centered_mse_10hz"]
                / vector_baseline["aggregate"]["mouth_centered_mse_10hz"]
            )
            delta = np.asarray(
                [
                    a["mouth_centered_mse_10hz"] - b["mouth_centered_mse_10hz"]
                    for a, b in zip(
                        values["val"]["clips"], vector_baseline["clips"], strict=True
                    )
                ]
            )
            row["paired_vector_mean"] = paired_interval(
                delta,
                vector_baseline["clips"],
                int(exp.bootstrap_repetitions),
                float(exp.bootstrap_confidence),
                int(cfg.seed),
            )
            row["paired_training_mean"] = values["paired_baseline"]
            row["code_accuracy"] = values["code_accuracy"]
            row["wrong_dynamic_delta"] = (
                values["val_mismatched"]["aggregate"]["mouth_centered_mse_10hz"]
                - row["mouth_centered_mse_10hz"]
            )
            rows.append(row)
            table.append(
                f"| {row['group']} | {row['input']} | {row['target']} | {row['rank']} | {row['strength']} | {branch} | {row['mouth_mae']:.6f} | {row['dynamic_gain']:.2%} | {row['vector_mean_dynamic_gain']:.2%} |"
            )
    (root / "paired_report.md").write_text("\n".join(table) + "\n")
    save(
        root / "summary.json",
        {
            "complete": True,
            "fits": len(result["runs"]),
            "branches": len(rows),
            "baselines": baselines,
            "rows": rows,
            "precision": precision,
            "gradient_audit": audit,
        },
    )

    # 复核固定首窗口对照，不从多个 alpha/rank/来源中挑选最优模型。
    main_group = str(exp.groups[0])
    continuous_run = next(
        r
        for r in result["runs"]
        if r["group"] == main_group
        and r["target"] == "codebook_vectors"
        and r["input"] == str(control.review_input)
        and r["rank"] == int(control.review_rank)
        and r["strength"] == float(control.review_strength)
    )
    category_result = json.loads(
        (Path(str(control.comparison_root)) / "results.json").read_text()
    )
    category_run = next(
        r
        for r in category_result["runs"]
        if r["group"] == main_group
        and r["target"] == "codes_matched"
        and r["input"] == str(control.review_input)
        and r["strength"] == float(control.review_strength)
    )
    cache = torch.load(
        Path(str(control.feature_root)) / main_group / "features.pt", weights_only=True
    )["val"]
    continuous = {
        r["clip_id"]: r for r in continuous_run["branches"]["direct"]["val"]["clips"]
    }
    categorical = {r["clip_id"]: r for r in category_run["val"]["clips"]}
    baseline = {
        r["clip_id"]: r for r in baselines[main_group]["training_mean"]["clips"]
    }
    selections = select_reviews(
        cache["clip_ids"],
        continuous,
        categorical,
        baseline,
        audit["runs"],
        [str(c) for c in control.review_cases],
    )
    if len(control.review_cases) != int(control.review_per_source):
        raise ValueError("复核类别数与每来源配额不一致")
    prediction = torch.load(
        root
        / main_group
        / f"{control.review_input}_codebook_vectors_{control.review_rank}_{float(control.review_strength)}.pt",
        weights_only=True,
    )["val_predictions"]["direct"]
    offsets = np.cumsum([0, *cache["lengths"]]).tolist()
    audio_paths = {
        p.stem.removesuffix("_vocals"): p
        for p in Path(str(control.review_audio_dir)).rglob("*_vocals.wav")
    }
    review_dir = root / "manual_review"
    review_dir.mkdir(exist_ok=True)
    reasons = {
        "padding": "短片段：补零码影响有效帧损失；检查末尾口型与长度",
        "category_gap": "类别预测比码本向量预测差距较大；检查实际口型与标签",
        "continuous_failure": "码本向量预测相对均值表现较差；排查音画配对、标签与条件缺失",
        "reference_good": "码本向量预测相对均值较好；作为同来源对照",
    }
    checklist = [
        "编号,clip_id,说话人与人脸一致,音素口型同步,关键Blendshape与嘴部动作一致,检测到画面切换或遮挡,问题时间秒,备注"
    ]
    review_table = [
        "# 人工复核清单",
        "",
        "请先看 01/05/09 的短片段，其余按同来源四段对照。排序不代表已确认标签有错。",
        "",
        "每段只评分首窗口有效完整三帧目标；原视频可用于查看更长上下文。复核视频音轨为实际消费的人声音频，EmotionTalk 不用原视频占位音轨。",
        "",
        "| 编号 | 来源 | clip_id | 首窗口秒 | 原因 | 复核视频 |",
        "|---:|---|---|---:|---|---|",
    ]
    for number, selection in enumerate(selections, 1):
        clip_id = selection["clip_id"]
        i = cache["clip_ids"].index(clip_id)
        target = (
            cache["blendshape"][offsets[i] : offsets[i + 1]].reshape(-1, 52).numpy()
        )
        pred = prediction[offsets[i] : offsets[i + 1]].reshape(-1, 52).numpy()
        raw = Path(str(control.raw_dir)) / clip_id
        data = Path(str(cfg.training.vqvae_controls.codes_root)) / main_group / clip_id
        audio = audio_paths.get(clip_id)
        if audio is None or not (raw / "video.mp4").exists():
            raise ValueError(f"复核媒体不齐全：{clip_id}")
        words = json.loads((data / f"{clip_id}_alignment.json").read_text())
        transcript_path = raw / "transcript.txt"
        caption = (
            transcript_path.read_text().strip() if transcript_path.exists() else clip_id
        )
        video = review_dir / f"{number:02d}_{clip_id}.mp4"
        if bool(control.render_review_videos):
            render_comparison_video(
                target,
                pred,
                output_path=video,
                audio_path=audio,
                source_video=raw / "video.mp4",
                caption=caption,
                words=words,
            )
        selection.update(
            {
                "number": number,
                "reason": reasons[selection["case"]],
                "seconds": len(target) / int(cfg.data.fps),
                "raw_video": str((raw / "video.mp4").resolve()),
                "raw_audio": str((raw / "audio.wav").resolve())
                if (raw / "audio.wav").exists()
                else "原视频音轨",
                "consumed_audio": str(audio.resolve()),
                "review_video": str(video.resolve()),
                "blendshape": str((data / f"{clip_id}_blendshape.npy").resolve()),
                "transcript": caption,
                "manual_status": "not_checked",
            }
        )
        review_table.append(
            f"| {number:02d} | {selection['source']} | {clip_id} | {selection['seconds']:.2f} | {selection['reason']} | [{video.name}]({video.name}) |"
        )
        checklist.append(f"{number:02d},{clip_id},,,,,,")
        print("review", number, clip_id, flush=True)
    save(review_dir / "manifest.json", selections)
    (review_dir / "README.md").write_text(
        "\n".join(review_table)
        + "\n\n每段记录：画面人物是否正在说当前台词；闭唇／开口是否随发音变化；jawOpen、mouthClose 等标签是否跟随可见嘴部动作；是否有画面切换、遮挡、侧脸或追踪跳变。将异常时间写入 review.csv；不要仅凭预测不佳判定真值有错。\n"
    )
    if not (review_dir / "review.csv").exists():
        (review_dir / "review.csv").write_text("\n".join(checklist) + "\n")
    save(
        root / "complete.json",
        {
            "complete": True,
            "fits": len(result["runs"]),
            "gradient_samples": len(audit["runs"]),
            "manual_review_clips": len(selections),
            "manual_review_status": "pending_human",
        },
    )


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    main()
