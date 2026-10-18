"""整片原音轨一次交给 SDK；保留其原生分块及生成停止证据。"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import soundfile as sf
from omegaconf import DictConfig, OmegaConf

from src.data.film_expansion.records import digest, file_digest, model_digest
from src.data.film_expansion.records import read_json, write_json


def require_complete_chunk(row: dict[str, Any]) -> None:
    """没有正常结束的块不能伪装成完整转写，停止后续长块计算。"""
    if not row["generation"]["stopped_with_eos"]:
        raise RuntimeError(
            f"chunk {row['ordinal']} 未正常结束：生成 {row['generation']['output_units']}，"
            "已保存原始输出，停止后续分块"
        )


def repeated_period(units: list[int], minimum: int, maximum_period: int) -> int:
    """只检查新生成内容，重复跨度至少达到配置长度。"""
    for period in range(1, maximum_period + 1):
        span = (minimum + period - 1) // period * period
        if len(units) >= span and units[-span:] == units[-period:] * (span // period):
            return period
    return 0


@hydra.main(
    config_path="../../../configs/pipeline",
    config_name="film_asr_full_probe",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    """不输入字幕/剧本，不启用会改变 ASR 分块长度的 ForcedAligner。"""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.inference.utils import MAX_ASR_INPUT_SECONDS, parse_asr_output
    from transformers import StoppingCriteria, StoppingCriteriaList

    if not torch.cuda.is_available():
        raise RuntimeError("GPU 验证须在沙箱外运行")
    torch.manual_seed(int(cfg.seed))
    audio = Path(str(cfg.input_audio))
    if cfg.get("window_source_audio"):
        with sf.SoundFile(str(cfg.window_source_audio)) as source:
            if source.samplerate != int(cfg.sample_rate) or source.channels != 1:
                raise ValueError("窗口输入需与整片实验相同的单声道采样率")
            source.seek(round(float(cfg.window_start) * source.samplerate))
            window = source.read(
                frames=round(float(cfg.window_duration) * source.samplerate),
                dtype="int16",
            )
            audio.parent.mkdir(parents=True, exist_ok=True)
            sf.write(audio, window, source.samplerate, subtype="PCM_16")
    info = sf.info(audio)
    if info.samplerate != int(cfg.sample_rate) or info.channels != 1:
        raise ValueError("整片实验需已提取的 16kHz 单声道原音轨")
    output = Path(str(cfg.output_dir))
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml")
    signature = digest(
        {
            "audio": file_digest(audio),
            "model": model_digest(str(cfg.models[cfg.selected_model])),
            "config": OmegaConf.to_container(cfg, resolve=True),
            "sdk_asr_limit": MAX_ASR_INPUT_SECONDS,
        }
    )
    write_json(
        output / "input.json",
        {
            "signature": signature,
            "audio": str(audio),
            "duration": info.duration,
            "sample_rate": info.samplerate,
            "model": str(cfg.models[cfg.selected_model]),
            "sdk_asr_limit": MAX_ASR_INPUT_SECONDS,
            "text_context": "",
            "return_time_stamps": False,
        },
    )
    torch.cuda.reset_peak_memory_stats()
    monitor = None
    if cfg.get("monitor_windows_memory", False):
        from .probe_windows_gpu_memory import WindowsGpuMemory

        monitor = WindowsGpuMemory(
            output, float(cfg.memory_sample_interval), float(cfg.memory_query_timeout)
        )
        monitor.start()
        monitor.phase = "model_loading"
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
    warmup, sr = sf.read(
        audio,
        frames=round(float(cfg.warmup_seconds) * info.samplerate),
        dtype="float32",
    )
    model.transcribe(audio=(warmup, sr), language=str(cfg.language))
    torch.cuda.empty_cache()
    if monitor is not None:
        monitor.phase = "baseline_after_warmup"
        monitor.sample()
        monitor.sample()

    # 仅在 SDK 已经分块以后逐块保存；batch=1，与原生后端的计算批次一致。
    # 不修改 SDK 分块函数、窗口长度、音频内容或提示词。
    infer = model._infer_asr
    generate = model.model.generate
    chunks: list[dict[str, Any]] = []
    generation: dict[str, Any] = {}

    class RepeatedOutputStop(StoppingCriteria):
        """仅截停已经发生的重复，不调整预测分布。"""

        triggered = False
        period = 0
        input_units = 0

        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            generated = input_ids.shape[1] - self.input_units
            interval = int(cfg.get("generation_progress_interval", 0))
            if interval and generated % interval == 0:
                write_json(
                    output / "live_generation.json",
                    {
                        "generated_units": generated,
                        "raw_so_far": model.processor.tokenizer.decode(
                            input_ids[0, self.input_units :].tolist(),
                            skip_special_tokens=True,
                        ),
                        "time": time.time(),
                    },
                )
            count = int(cfg.get("repeat_stop_count", 0))
            maximum_period = int(cfg.get("repeat_pattern_max_units", 1))
            tail = input_ids[
                0, max(self.input_units, input_ids.shape[1] - count - maximum_period) :
            ].tolist()
            period = repeated_period(tail, count, maximum_period)
            repeated = bool(period)
            if repeated:
                self.triggered, self.period = True, period
            return torch.full(
                (input_ids.shape[0],),
                repeated,
                dtype=torch.bool,
                device=input_ids.device,
            )

    def capture_generation(*args: Any, **kwargs: Any) -> Any:
        stop = RepeatedOutputStop()
        stop.input_units = int(kwargs["input_ids"].shape[1])
        if int(cfg.get("repeat_stop_count", 0)) > 0:
            kwargs["stopping_criteria"] = StoppingCriteriaList([stop])
        result = generate(*args, **kwargs)
        ids = result.sequences[0, kwargs["input_ids"].shape[1] :]
        eos = model.model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        generation.update(
            input_units=int(kwargs["input_ids"].shape[1]),
            output_units=int(ids.numel()),
            stopped_with_eos=bool(ids.numel() and int(ids[-1]) in eos_ids),
            repetition_stop=stop.triggered,
            repetition_period=stop.period,
        )
        if monitor is not None:
            monitor.sample("generation_end")
        return result

    def capture_chunks(
        contexts: list[str], wavs: list[np.ndarray], languages: list[str | None]
    ) -> list[str]:
        raw_outputs = []
        offset = 0.0
        for ordinal, (context, wav, language) in enumerate(
            zip(contexts, wavs, languages, strict=True), start=1
        ):
            duration = len(wav) / info.samplerate
            path = output / "chunks" / f"chunk_{ordinal:04d}_{signature}.json"
            print(
                f"chunk {ordinal}/{len(wavs)}: {offset:.3f}–{offset + duration:.3f}s",
                flush=True,
            )
            if path.exists():
                row = read_json(path)
                row = {**row, "cache_hit": True}
            else:
                generation.clear()
                torch.cuda.synchronize()
                start = time.perf_counter()
                raw = infer([context], [wav], [language])[0]
                torch.cuda.synchronize()
                _, text = parse_asr_output(raw, user_language=language)
                row = {
                    "ordinal": ordinal,
                    "start": offset,
                    "end": offset + duration,
                    "text": text,
                    "raw": raw,
                    "seconds": time.perf_counter() - start,
                    "generation": dict(generation),
                    "cache_hit": False,
                }
                write_json(path, row)
            chunks.append(row)
            raw_outputs.append(row["raw"])
            (output / f"chunk_{ordinal:04d}.txt").write_text(
                row["text"], encoding="utf-8"
            )
            write_json(output / "progress.json", {"chunks": chunks, "total": len(wavs)})
            print(
                f"finished chunk {ordinal}: {len(row['text'])} chars, "
                f"{row['seconds']:.2f}s, {row['generation']}",
                flush=True,
            )
            require_complete_chunk(row)
            offset += duration
        return raw_outputs

    model.model.generate = capture_generation
    model._infer_asr = capture_chunks
    start = time.perf_counter()
    if monitor is not None:
        monitor.phase = "asr"
    try:
        with torch.inference_mode():
            result = model.transcribe(
                audio=str(audio),
                context="",
                language=str(cfg.language),
                return_time_stamps=False,
            )
        text = str(result[0].text)
        (output / "transcript.txt").write_text(text, encoding="utf-8")
        excerpts = []
        for term in cfg.comparison_terms:
            pos = 0
            for _ in range(int(cfg.excerpt_limit)):
                found = text.find(str(term), pos)
                if found < 0:
                    break
                padding = int(cfg.excerpt_padding)
                excerpts.append(
                    {
                        "term": str(term),
                        "character_offset": found,
                        "excerpt": text[
                            max(0, found - padding) : found + len(term) + padding
                        ],
                    }
                )
                pos = found + len(term)
        write_json(output / "excerpts.json", excerpts)
        metadata = {
            "status": "complete",
            "load_seconds": load_seconds,
            "transcribe_seconds": time.perf_counter() - start,
            "audio_seconds": info.duration,
            "chunks": len(chunks),
            "characters": len(text),
            "all_chunks_stopped_with_eos": all(
                c["generation"]["stopped_with_eos"] for c in chunks
            ),
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "gpu": torch.cuda.get_device_name(),
        }
        write_json(output / "metadata.json", metadata)
        print(metadata, flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        write_json(
            output / "failure.json",
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "seconds": time.perf_counter() - start,
                "completed_chunks": len(chunks),
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            },
        )
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    main()
