"""同一原片音轨上比较 Qwen3-ASR 转写，不输入字幕或剧本提示。"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf


def prepare(cfg: DictConfig) -> None:
    """从原片提取相同音频样本，保留可听取的原始混合音轨。"""
    output = Path(str(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    for sample in cfg.samples:
        path = output / f"{sample.id}.wav"
        if cfg.refresh_audio or not path.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    str(sample.start),
                    "-i",
                    str(cfg.source),
                    "-t",
                    str(sample.duration),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(cfg.sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(path),
                ],
                check=True,
            )
    OmegaConf.save(cfg, output / "config.yaml")


@hydra.main(
    config_path="../../../configs/pipeline",
    config_name="film_asr_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """单模型进程离线加载，逐样本记录转写与 GPU 同步计时。"""
    prepare(cfg)
    if cfg.prepare_only:
        return
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.cuda.is_available():
        raise RuntimeError("GPU 验证须在沙箱外运行")
    output = Path(str(cfg.output_dir))
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    model: Any = Qwen3ASRModel.from_pretrained(
        str(cfg.models[cfg.selected_model]),
        dtype=getattr(torch, str(cfg.dtype)),
        device_map=str(cfg.device),
        attn_implementation=str(cfg.attention),
        max_inference_batch_size=int(cfg.batch_size),
        max_new_tokens=int(cfg.max_new_tokens),
        forced_aligner=None,
    )
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - began
    # 同一真实样本用于预热，不将首次初始化时间混入稳态识别计时。
    warm_began = time.perf_counter()
    model.transcribe(
        audio=str(output / f"{cfg.samples[0].id}.wav"),
        language=str(cfg.language),
        return_time_stamps=False,
    )
    torch.cuda.synchronize()
    warm_seconds = time.perf_counter() - warm_began
    rows = []
    for sample in cfg.samples:
        torch.cuda.synchronize()
        began = time.perf_counter()
        with torch.inference_mode():
            result = model.transcribe(
                audio=str(output / f"{sample.id}.wav"),
                language=str(cfg.language),
                return_time_stamps=False,
            )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - began
        row = dict(
            id=str(sample.id),
            start=float(sample.start),
            duration=float(sample.duration),
            text=result[0].text,
            language=result[0].language,
            seconds=seconds,
        )
        rows.append(row)
        print(row, flush=True)
        (output / f"{cfg.selected_model}_results.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2)
        )
    metadata = dict(
        model_path=str(cfg.models[cfg.selected_model]),
        load_seconds=load_seconds,
        warm_seconds=warm_seconds,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        gpu=torch.cuda.get_device_name(),
        samples=len(rows),
        audio_seconds=sum(r["duration"] for r in rows),
        recognition_seconds=sum(r["seconds"] for r in rows),
    )
    (output / f"{cfg.selected_model}_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    print(metadata, flush=True)


if __name__ == "__main__":
    main()
