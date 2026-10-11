"""只读核对探针片段的文本摘要覆盖与来源划分，不自动判定音画配对正确。"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.investigate_vqvae import save
from src.training.vqvae_diagnostics import source_of


def recording_key(clip_id: str) -> str:
    """CN-CVS 说话人 ID、EmotionTalk 录制组、cs2_video 家族；不混称人物。"""
    return (
        clip_id.rsplit("_", 1)[0]
        if source_of(clip_id) == "cs2_video"
        else clip_id.split("_")[1]
    )


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """审查训练/验证元数据，输出覆盖率与明确标注为待人工核验的清单。"""
    exp = cfg.training.vqvae_predictability
    audit = exp.metadata_audit
    root = Path(str(exp.root))
    reference = json.loads(
        (Path(str(exp.reference_root)) / "B0/linear_probes.json").read_text()
    )
    splits = json.loads(
        Path(str(cfg.training.vqvae_experiment.splits_file)).read_text()
    )
    manifest = json.loads(Path(str(audit.manifest)).read_text())
    raw_root, data_root = Path(str(audit.raw_dir)), Path(str(cfg.training.data_dir))
    unknown = {str(v).lower() for v in audit.unknown_labels}
    sample_rows: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    selections = {
        "probe_train": reference["train_clip_ids"],
        "probe_val": reference["val_clip_ids"],
        "full_cs2_train": [c for c in splits["train"] if source_of(c) == "cs2_video"],
        "full_cs2_val": [c for c in splits["val"] if source_of(c) == "cs2_video"],
    }
    for name, ids in selections.items():
        counts: dict[str, Counter[str]] = {}
        for clip_id in ids:
            source = source_of(clip_id)
            tally = counts.setdefault(source, Counter())
            summary = json.loads(
                (data_root / clip_id / f"{clip_id}_summary.json").read_text()
            )
            context_path = raw_root / clip_id / "context.json"
            context = (
                json.loads(context_path.read_text()) if context_path.exists() else {}
            )
            overview = context.get("character_overview")
            known_emotion = (
                str(summary.get("emotion", "")).strip().lower() not in unknown
            )
            known_traits = any(
                str(v).strip().lower() not in unknown for v in summary.get("traits", [])
            )
            has_dialogue = bool(str(context.get("dialogue_context", "")).strip())
            has_overview = bool(overview)
            label_path = raw_root / clip_id / "labels.json"
            raw_labels = (
                json.loads(label_path.read_text()) if label_path.exists() else {}
            )
            raw_emotion = (
                raw_labels.get("modalities", {})
                .get("multimodal", {})
                .get("emotion_result", "")
            )
            tally.update(
                {
                    "clips": 1,
                    "raw_context": bool(context),
                    "dialogue_context": has_dialogue,
                    "character_overview": has_overview,
                    "known_emotion_in_consumed_summary": known_emotion,
                    "known_traits_in_consumed_summary": known_traits,
                    "raw_multimodal_emotion_available": str(raw_emotion).strip().lower()
                    not in unknown,
                }
            )
            if name == "probe_val":
                sample_rows.append(
                    {
                        "clip_id": clip_id,
                        "source": source,
                        "recording_key": recording_key(clip_id),
                        "raw_video": str(raw_root / clip_id / "video.mp4"),
                        "raw_audio": str(raw_root / clip_id / "audio.wav")
                        if (raw_root / clip_id / "audio.wav").exists()
                        else "video.mp4 音轨",
                        "consumed_summary": summary,
                        "raw_multimodal_emotion": raw_emotion,
                        "has_raw_context": bool(context),
                        "manual_speaker_face_pairing": "not_checked",
                        "manual_phoneme_lip_sync": "not_checked",
                    }
                )
        coverage[name] = {source: dict(tally) for source, tally in counts.items()}
    group_overlap = {}
    for source in ("cncvs", "cs2_video", "etk"):
        train = {recording_key(c) for c in splits["train"] if source_of(c) == source}
        val = {recording_key(c) for c in splits["val"] if source_of(c) == source}
        group_overlap[source] = {
            "train_groups": len(train),
            "val_groups": len(val),
            "shared_groups": sorted(train & val),
        }
    etk_speakers = {
        split: {c.split("_")[3] for c in splits[split] if source_of(c) == "etk"}
        for split in ("train", "val")
    }
    split_of = {c: split for split in ("train", "val") for c in splits[split]}
    roles = json.loads(Path(str(audit.roles)).read_text())
    known_role_groups: dict[str, list[str]] = {}
    for family, mapping in roles["families"].items():
        for role, numbers in mapping.items():
            if str(role).startswith("未知"):
                continue
            ids = [f"{family}_{n}" for n in numbers if f"{family}_{n}" in split_of]
            if ids:
                known_role_groups[f"{family}/{role}"] = ids
    scenes = json.loads(Path(str(audit.scenes)).read_text())
    known_scene_groups = {
        f"{scenes['family']}/scene_{index}": [
            f"{scenes['family']}_{n}"
            for n in numbers
            if f"{scenes['family']}_{n}" in split_of
        ]
        for index, numbers in enumerate(scenes["groups"])
    }

    def overlaps(groups: dict[str, list[str]]) -> list[dict[str, Any]]:
        return [
            {
                "group": name,
                "train": [c for c in ids if split_of[c] == "train"],
                "val": [c for c in ids if split_of[c] == "val"],
            }
            for name, ids in groups.items()
            if {split_of[c] for c in ids} == {"train", "val"}
        ]

    save(
        root / "metadata_audit.json",
        {
            "rules": manifest["rules"],
            "coverage": coverage,
            "recording_group_overlap": group_overlap,
            "etk_speaker_id_overlap": {
                "train": sorted(etk_speakers["train"]),
                "val": sorted(etk_speakers["val"]),
                "shared": sorted(etk_speakers["train"] & etk_speakers["val"]),
            },
            "human_role_train_val_overlap": overlaps(known_role_groups),
            "human_scene_train_val_overlap": overlaps(known_scene_groups),
            "human_role_coverage_groups": len(known_role_groups),
            "human_scene_coverage_groups": len(known_scene_groups),
            "validation_manual_review": sample_rows,
            "limitations": [
                "录制组/视频家族不是完整人物标识",
                "人工角色覆盖仅三家族，场景仅一家族",
                "文本摘要覆盖不证明视觉 Blendshape 准确",
                "人脸与说话人、音素口型同步尚未人工确认",
            ],
        },
    )
    print(root / "metadata_audit.json")


if __name__ == "__main__":
    main()
