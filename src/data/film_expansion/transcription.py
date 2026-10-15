"""Qwen3-ASR 独立转写，保存分段结果与重叠冲突。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from src.data.utils import resolve_device, resolve_dtype


class Transcriber:
    """阶段内复用模型；与给定文本 ForcedAligner 分离。"""

    def __init__(self, cfg: DictConfig) -> None:
        from qwen_asr import Qwen3ASRModel

        self.cfg = cfg
        self.model: Any = Qwen3ASRModel.from_pretrained(
            str(cfg.asr_model),
            dtype=resolve_dtype(str(cfg.dtype)),
            device_map=str(resolve_device(str(cfg.device))),
            attn_implementation=str(cfg.attention),
            max_inference_batch_size=int(cfg.batch_size),
            max_new_tokens=int(cfg.max_new_tokens),
            forced_aligner=None,
        )

    def transcribe(self, path: Path) -> str:
        """原音轨识别，不输入字幕/剧本作为提示。"""
        result = self.model.transcribe(
            audio=str(path), language=str(self.cfg.language), return_time_stamps=False
        )
        return str(result[0].text).strip()

    def close(self) -> None:
        """显式释放阶段模型。"""
        del self.model
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def merge_transcripts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """重叠补扫仅作为证据，未经定位不能新增另一份当前台词。"""
    if any(r.get("category") == "supplement" for r in rows):
        main = merge_transcripts([r for r in rows if r.get("category") != "supplement"])
        supplement = merge_transcripts(
            [
                {**r, "category": "supplement_merged"}
                for r in rows
                if r.get("category") == "supplement"
            ]
        )
        for row in supplement:
            overlaps = [
                r for r in main if r["start"] < row["end"] and r["end"] > row["start"]
            ]

            def normalize(value: str) -> str:
                return "".join(c for c in value if c.isalnum())

            reference = normalize("".join(r["text"] for r in overlaps))
            if overlaps and normalize(row["text"]) in reference:
                continue
            if overlaps:
                for prior in overlaps:
                    prior.setdefault("alternate_transcripts", []).append(row)
                    if (
                        "supplement_overlap_requires_localization"
                        not in prior["doubts"]
                    ):
                        prior["doubts"].append(
                            "supplement_overlap_requires_localization"
                        )
            else:
                main.append(row)
        return sorted(main, key=lambda r: r["start"])
    result: list[dict[str, Any]] = []
    for source in sorted(rows, key=lambda r: r["start"]):
        if not source.get("text") or source.get("error"):
            continue
        row = {
            **source,
            "sources": [source["id"]],
            "doubts": list(source.get("doubts", [])),
        }
        if result and row["start"] < result[-1]["end"]:
            prior = result[-1]
            left, right = prior["text"], row["text"]
            common = max(
                (
                    n
                    for n in range(1, min(len(left), len(right)) + 1)
                    if left[-n:] == right[:n]
                ),
                default=0,
            )
            if common:
                prior["text"] += right[common:]
                prior["end"] = max(prior["end"], row["end"])
                prior["sources"].extend(row["sources"])
                prior["doubts"].extend(row["doubts"])
                continue
            prior["doubts"].append("overlap_conflict")
            row["doubts"].append("overlap_conflict")
        result.append(row)
    return result
