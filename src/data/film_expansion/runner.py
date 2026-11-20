"""独立阶段编排：成功项继续，疑问按版本复核后恢复。"""

from __future__ import annotations

import copy
import fcntl
import gc
import logging
import math
import os
import re
import resource
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import av
import cv2
import numpy as np
from omegaconf import DictConfig, OmegaConf

from src.data.asr_align import ASRAligner
from src.data.contracts import validate_context_payload
from src.data.face_cluster import create_embedding_session, create_landmarker
from src.data.script_parse import ScriptLine, parse_script, scene_blocks
from src.data.script_parse import normalize_speaker, similarity, speaker_roster

from .annotation import AnnotationConfigurationError, Annotator
from .audio import (
    complement,
    extract_audio,
    merge_ranges,
    probe,
    speech_ranges,
    windows,
)
from .cutting import aligned_words, manual_clip, safe_clips
from .doubts import DoubtResolver
from .export import Publisher, encode, review_preview
from .identity import (
    cluster_embeddings,
    embed_candidate,
    load_references,
    match_references,
)
from .joint_alignment import alignment_groups, distribute_alignment
from .records import (
    IdRegistry,
    digest,
    file_digest,
    model_digest,
    read_json,
    safe_id,
    write_json,
)
from .review import ReviewStore
from .script_matching import match_lines
from .state import StageState
from .subtitle_cleanup import clean_frame, consensus, learn_band
from .subtitle_ocr import model_signature as ocr_model_signature
from .subtitle_ocr import scan_subtitles
from .text_llm import cleanup_ocr, semantic_match
from .tracking import (
    Tracker,
    crop_for_interval,
    detect_faces,
    selection_candidates,
    split_crops,
)
from .transcription import Transcriber, merge_transcripts

logger = logging.getLogger(__name__)
STAGES = (
    "prepare",
    "transcribe",
    "match",
    "align",
    "track",
    "identify",
    "select",
    "annotate",
    "export",
)


class FilmRunner:
    """单影片持久工作目录；仅通过配置和产物连接阶段。"""

    def __init__(self, cfg: DictConfig) -> None:
        # 一次解析跨组引用，独立配置快照不会保留 Hydra struct 或悬空插值。
        self.pipeline = cast(
            DictConfig,
            OmegaConf.create(OmegaConf.to_container(cfg.pipeline, resolve=True)),
        )
        self.cfg = self.pipeline.film_expansion
        if self.cfg.manifest is None:
            raise ValueError("请指定 pipeline.film_expansion.manifest")
        self.manifest: dict[str, Any] = read_json(Path(str(self.cfg.manifest)))
        self.film_id = safe_id(self.manifest["film_id"])
        for key in (
            "source_version",
            "video_path",
            "script_path",
            "selected_characters",
        ):
            if not self.manifest.get(key):
                raise ValueError(f"影片清单缺少 {key}")
        if not isinstance(self.manifest["selected_characters"], list) or not all(
            isinstance(v, str) and v.strip()
            for v in self.manifest["selected_characters"]
        ):
            raise ValueError("selected_characters 必须为非空角色名列表")
        self.root = Path(str(self.cfg.work_root)) / self.film_id
        self.root.mkdir(parents=True, exist_ok=True)
        self._run_lock = (self.root / ".run.lock").open("a")
        if self.cfg.action != "status":
            try:
                fcntl.flock(self._run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                self._run_lock.close()
                raise RuntimeError(
                    "该影片已有处理进程，请使用 action=status 查看进度"
                ) from exc
        self.source = Path(self.manifest["video_path"])
        self.script = Path(self.manifest["script_path"])
        self.state = StageState(self.root)
        self.ids = IdRegistry(self.root / "ids.json")
        self.reviews = ReviewStore(self.root)
        self._model_signatures: dict[str, str] = {}
        self._source_signature: str | None = None

    def load(self, name: str) -> Any:
        """读取明确阶段产物，缺失时提示运行前置阶段。"""
        path = self.root / name
        if not path.is_file():
            raise ValueError(f"缺少前置产物 {name}，请先运行对应阶段或 action=run")
        return read_json(path)

    def save(self, name: str, payload: Any) -> Path:
        """原子保存阶段 JSON。"""
        path = self.root / name
        write_json(path, payload)
        return path

    def model_signature(self, name: str) -> str:
        """本次运行每个模型只计算一次内容标识。"""
        if name not in self._model_signatures:
            self._model_signatures[name] = model_digest(name)
        return self._model_signatures[name]

    def configuration(self, keys: list[str]) -> dict[str, Any]:
        """只签名阶段实际使用的配置，避免无关变更失效。"""
        return {
            key: OmegaConf.to_container(self.cfg[key], resolve=True)
            if OmegaConf.is_config(self.cfg[key])
            else self.cfg[key]
            for key in keys
        }

    def inputs(self, stage: str) -> dict[str, Any]:
        """显式依赖签名；track 只依赖相关范围而非角色名。"""
        value: dict[str, Any] = {
            "algorithm": self.cfg.algorithm_version,
            "stage": stage,
            "stage_version": self.cfg.stage_versions[stage],
        }
        if stage == "prepare":
            return {
                **value,
                "manifest": self.manifest,
                "video": file_digest(self.source),
                "script": file_digest(self.script),
            }
        source = self.load("source.json")
        if self._source_signature is None:
            self._source_signature = file_digest(self.source)
        if self._source_signature != source["video_sha256"]:
            raise ValueError("原片内容已变化，请先运行 prepare 或 action=run")
        value["video"] = source["video_sha256"]
        config_keys: dict[str, list[str]] = {
            "transcribe": [
                "sample_rate",
                "language",
                "device",
                "dtype",
                "attention",
                "batch_size",
                "max_new_tokens",
                "asr_limit",
                "asr_overlap",
                "audio_padding",
                "vad_window_samples",
                "vad_threshold",
                "vad_silence",
                "retry_strategy",
                "ocr_enabled",
                "ocr_interval",
                "retry_padding",
                "separation_model",
            ],
            "match": [
                "sample_rate",
                "crf",
                "preset",
                "audio_bitrate",
                "anchor_min_chars",
                "anchor_threshold",
                "match_threshold",
                "match_margin",
                "match_window",
                "short_min_chars",
                "short_context_window",
                "ocr_enabled",
                "ocr_interval",
                "retry_strategy",
                "retry_padding",
            ],
            "align": ["joint_alignment_gap", "asr_limit", "sample_rate"],
            "track": [
                "visual_padding",
                "dedup_iou",
                "association_iou",
                "ambiguity_margin",
                "overlap_iou",
                "letterbox_threshold",
                "letterbox_min_area",
                "letterbox_full_ratio",
                "tile_count",
                "tile_width_fraction",
                "upscale_factor",
                "upscale_below_height",
                "scene_size",
                "scene_difference",
                "min_track_frames",
                "crop_padding",
                "max_split_depth",
            ],
            "identify": [
                "reference_threshold",
                "reference_margin",
                "cluster_threshold",
                "max_matrix_bytes",
                "naming_threshold",
                "naming_consistency",
                "naming_sample_ratio",
                "naming_sample_min",
            ],
            "select": [
                "cpu_workers",
                "crf",
                "preset",
                "audio_bitrate",
                "crop_padding",
                "allow_unreviewed_drafts",
                "min_duration",
                "max_duration",
                "encoding_margin",
                "clip_padding",
                "min_pause",
                "pause_rms",
                "continuity_pause",
            ],
            "annotate": [
                "cpu_workers",
                "crf",
                "preset",
                "audio_bitrate",
                "sample_rate",
                "crop_padding",
                "allow_unreviewed_drafts",
                "annotation_prompt_version",
                "annotation_max_tokens",
                "annotation_temperature",
                "neighbor_span",
                "full_clip_review",
                "clip_sample_stride",
                "script_dialogue_fallback",
                "annotation_max_input_chars",
            ],
            "export": [
                "min_duration",
                "max_duration",
                "crf",
                "preset",
                "audio_bitrate",
                "sync_tolerance",
            ],
        }
        value["config"] = self.configuration(config_keys[stage])
        if stage in {"track", "select", "annotate"}:
            value["config"]["crop_padding_fallbacks"] = list(
                self.cfg.get("crop_padding_fallbacks", [])
            )
        if stage == "select":
            value["config"]["visual_join_tolerance"] = self.cfg.get(
                "visual_join_tolerance"
            )
            value["config"]["max_context_padding"] = self.cfg.get(
                "max_context_padding", self.cfg.clip_padding
            )
        if stage == "track":
            # 旧影片配置快照未配置暗场换镜判据。
            value["config"]["scene_changed_fraction"] = self.cfg.get(
                "scene_changed_fraction"
            )
        if stage == "transcribe":
            kind = str(self.cfg.transcription_source)
            value["config"] = self.configuration(
                ["transcription_source", "sample_rate"]
            )
            if kind == "ocr":
                value.update(
                    model=ocr_model_signature(),
                    roi=self.manifest.get("subtitle_roi"),
                    ocr=OmegaConf.to_container(self.cfg.ocr, resolve=True),
                    ranges=source["processing_ranges"],
                )
                value["text_llm"] = self.text_llm_signature()
                return value
            if kind != "asr":
                raise ValueError(f"无效 transcription_source：{kind}")
            value["config"].update(self.configuration(config_keys[stage]))
            value.update(
                model=self.model_signature(str(self.cfg.asr_model)),
                ranges=source["processing_ranges"],
            )
        elif stage == "match":
            value["text_llm"] = self.text_llm_signature()
            value["subtitle_roi"] = self.manifest.get("subtitle_roi")
            value["retry_model"] = (
                self.model_signature(
                    str(
                        self.cfg.asr_large_model
                        if self.cfg.retry_strategy == "large"
                        else self.cfg.asr_model
                    )
                )
                if self.cfg.retry_strategy
                else None
            )
            value.update(
                transcripts=self.load("transcripts/merged.json"),
                script=source["script_sha256"],
                decisions=self.reviews.relevant("text"),
            )
        elif stage == "align":
            value.update(
                timeline=self.load("script/timeline.json"),
                alignment=OmegaConf.to_container(self.pipeline.asr_align, resolve=True),
                model=self.model_signature(str(self.pipeline.asr_align.model_name)),
            )
        elif stage == "track":
            value.update(
                ranges=self.visual_ranges(),
                detector={
                    k: self.pipeline.face_cluster[k]
                    for k in (
                        "landmarker_model_path",
                        "max_num_faces",
                        "min_face_detection_confidence",
                    )
                },
                model=self.model_signature(
                    str(self.pipeline.face_cluster.landmarker_model_path)
                ),
            )
        elif stage == "identify":
            value["references"] = [
                {
                    **r,
                    "files": {
                        key: file_digest(Path(r[key]))
                        for key in ("image_path", "embedding_path")
                        if r.get(key)
                    },
                }
                for r in self.manifest.get("face_references", [])
            ]
            value.update(
                candidates=self.load("candidates/visual.json"),
                timeline=self.load("alignment/timeline.json"),
                face=OmegaConf.to_container(self.pipeline.face_cluster, resolve=True),
                model=self.model_signature(
                    str(self.pipeline.face_cluster.recognition_model_path)
                ),
                decisions=self.reviews.relevant("cluster", "naming_batch"),
            )
        elif stage == "select":
            value.update(
                identity=self.load("faces/identity.json"),
                timeline=self.load("alignment/timeline.json"),
                selected=self.manifest["selected_characters"],
                names=self.manifest.get("protected_words", []),
                decisions=self.reviews.relevant("cut"),
            )
        elif stage == "annotate":
            value.update(
                script=source["script_sha256"],
                clips=self.load("candidates/clips.json"),
                visual=self.load("candidates/selection_visual.json"),
                timeline=self.load("alignment/timeline.json"),
                llm=OmegaConf.to_container(
                    self.pipeline.context_generate, resolve=True
                ),
                decisions=self.reviews.relevant("clip", "clip_batch"),
            )
        elif stage == "export":
            value.update(
                clips=self.load("annotations/final.json"),
                directory=str(self.cfg.export_root),
                source=source,
            )
            published = Path(str(self.cfg.export_root)) / self.film_id
            manifest_path = published / "manifest.json"
            if manifest_path.exists():
                current = read_json(manifest_path)
                value["published"] = {
                    r["path"]: {
                        name: file_digest(published / r["path"] / name)
                        if (published / r["path"] / name).is_file()
                        else "missing"
                        for name in r.get("files", {"video.mp4": ""})
                    }
                    for r in current["clips"]
                }
        return value

    def text_llm_signature(self) -> dict[str, Any]:
        """文本核对配置和提示词变化使阶段缓存失效。"""
        return {
            "settings": OmegaConf.to_container(self.cfg.text_llm, resolve=True),
            "llm": OmegaConf.to_container(self.pipeline.context_generate, resolve=True),
            **self.configuration(
                [
                    "annotation_prompt_version",
                    "annotation_temperature",
                    "annotation_max_input_chars",
                ]
            ),
        }

    def text_annotator(self) -> Annotator:
        """共用后端及证据缓存，文本核对使用独立的输出预算。"""
        cfg = cast(
            DictConfig,
            OmegaConf.merge(
                self.pipeline.context_generate,
                self.cfg,
                {"annotation_max_tokens": int(self.cfg.text_llm.max_tokens)},
            ),
        )
        return Annotator(self.root, cfg)

    def run_stage(self, stage: str) -> None:
        """缓存命中跳过；异常登记后传播，不静默标为成功。"""
        if stage not in STAGES:
            raise ValueError(f"未知阶段: {stage}")
        inputs = self.inputs(stage)
        if self.state.valid(stage, inputs):
            logger.info("%s 缓存有效", stage)
            return
        start = time.perf_counter()
        import torch

        gpu = torch.cuda.is_available()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        logger.info("开始 %s", stage)
        try:
            artifacts = getattr(self, stage)()
            if stage == "export":
                inputs = self.inputs(stage)
            partial = False
            if stage == "transcribe":
                partial = any(
                    r.get("error") for r in self.load("transcripts/segments.json")
                )
            elif stage == "align":
                partial = any(
                    r.get("alignment_error")
                    for r in self.load("alignment/timeline.json")
                )
            elif stage == "annotate":
                partial = any(
                    r.get("annotation_error")
                    for r in self.load("annotations/final.json")
                )
            elif stage == "export":
                partial = bool(self.load("reports/export.json").get("failures"))
            self.state.record(
                stage,
                inputs,
                artifacts,
                status="partial" if partial else "complete",
                seconds=time.perf_counter() - start,
                metrics={
                    "process_peak_rss_kib": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                    "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated()
                    if gpu
                    else None,
                    "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved()
                    if gpu
                    else None,
                    "workspace_bytes": sum(
                        p.stat().st_size for p in self.root.rglob("*") if p.is_file()
                    ),
                },
            )
        except Exception as exc:
            self.state.record(
                stage,
                inputs,
                [],
                status="failed",
                error=str(exc),
                seconds=time.perf_counter() - start,
            )
            raise
        finally:
            gc.collect()
            if gpu:
                torch.cuda.empty_cache()

    def prepare(self) -> list[Path]:
        """核验媒体并登记来源，原片与剧本只读。"""
        media = probe(self.source, float(self.cfg.probe_timeout))
        duration = float(media["format"]["duration"])
        ranges = self.manifest.get("processing_ranges", [[0.0, duration]])
        if any(
            len(r) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in r)
            or not 0 <= r[0] < r[1] <= duration
            for r in ranges
        ):
            raise ValueError("processing_ranges 越过原片范围")
        lines = parse_script(self.script)
        if not lines:
            raise ValueError("剧本没有可解析台词")
        source = {
            **self.manifest,
            "video_sha256": file_digest(self.source),
            "script_sha256": file_digest(self.script),
            "duration": duration,
            "media": media,
            "processing_ranges": merge_ranges(ranges),
        }
        return [
            self.save("source.json", source),
            self.save("script/parsed.json", [asdict(line) for line in lines]),
            self.save("script/scenes.json", scene_blocks(self.script)[0]),
        ]

    def transcribe(self) -> list[Path]:
        """OCR 默认获取字幕候选；可选 ASR 保留原有 VAD 与补扫路径。"""
        source = self.load("source.json")
        audio = self.root / "audio" / "source.wav"
        audio_signature = digest([source["video_sha256"], self.cfg.sample_rate])
        metadata = self.root / "audio" / "source.meta.json"
        if (
            not audio.is_file()
            or not metadata.exists()
            or read_json(metadata).get("signature") != audio_signature
        ):
            extract_audio(
                self.source,
                audio,
                start=0,
                end=source["duration"],
                sample_rate=int(self.cfg.sample_rate),
                timeout=float(self.cfg.media_timeout),
                tolerance=float(self.cfg.audio_extract_tolerance),
            )
            write_json(
                metadata, {"signature": audio_signature, "sha256": file_digest(audio)}
            )
        elif file_digest(audio) != read_json(metadata)["sha256"]:
            raise ValueError("音频缓存内容损坏，请清理 source.wav 后恢复")
        if self.cfg.transcription_source == "ocr":
            return self.transcribe_ocr() + [audio, metadata]
        speech, probabilities, fallback = speech_ranges(
            audio, self.cfg, source["processing_ranges"]
        )
        priority = []
        supplement = []
        for low, high in source["processing_ranges"]:
            clipped = merge_ranges(
                [[max(low, a), min(high, b)] for a, b in speech if b > low and a < high]
            )
            priority.extend(
                windows(
                    clipped,
                    limit=float(self.cfg.asr_limit),
                    overlap=float(self.cfg.asr_overlap),
                )
            )
            gaps = complement([[a - low, b - low] for a, b in clipped], high - low)
            # 补扫边缘也留上下文，但仍受同一计算长度限制。
            supplement.extend(
                windows(
                    merge_ranges(
                        [
                            [
                                max(low, a + low - float(self.cfg.asr_overlap)),
                                min(high, b + low + float(self.cfg.asr_overlap)),
                            ]
                            for a, b in gaps
                        ]
                    ),
                    limit=float(self.cfg.asr_limit),
                    overlap=float(self.cfg.asr_overlap),
                )
            )
        model: Transcriber | None = None
        rows = []
        cache_inputs = {
            "model": self.model_signature(str(self.cfg.asr_model)),
            "config": self.configuration(
                [
                    "sample_rate",
                    "language",
                    "device",
                    "dtype",
                    "attention",
                    "batch_size",
                    "max_new_tokens",
                ]
            ),
            "audio": audio_signature,
        }
        try:
            for category, ranges in (("vad", priority), ("supplement", supplement)):
                for start, end in ranges:
                    key = self.ids.get("audio", [source["video_sha256"], start, end])
                    checksum = digest([cache_inputs, start, end])
                    cache = (
                        self.root / "transcripts" / "cache" / f"{key}_{checksum}.json"
                    )
                    if cache.exists():
                        rows.append(read_json(cache))
                        continue
                    if model is None:
                        model = Transcriber(self.cfg)
                    row = {"id": key, "start": start, "end": end, "category": category}
                    try:
                        wav = self.root / "audio" / f"{key}.wav"
                        extract_audio(
                            self.source,
                            wav,
                            start=start,
                            end=end,
                            sample_rate=int(self.cfg.sample_rate),
                            timeout=float(self.cfg.media_timeout),
                            tolerance=float(self.cfg.audio_extract_tolerance),
                        )
                        row["text"] = model.transcribe(wav)
                        row["doubts"] = (
                            ["vad_empty"]
                            if not row["text"] and category == "vad"
                            else []
                        )
                        write_json(cache, row)
                    except Exception as exc:
                        row.update(text="", error=str(exc), doubts=["runtime_failure"])
                    rows.append(row)
                    logger.info(
                        "识别 %s %.2f～%.2f: %s",
                        category,
                        start,
                        end,
                        row.get("text", ""),
                    )
        finally:
            if model is not None:
                model.close()
        merged = merge_transcripts(rows)
        merged.extend(
            r for r in rows if not r.get("text") and (r.get("doubts") or r.get("error"))
        )
        merged.sort(key=lambda r: r["start"])
        return [
            self.save("transcripts/segments.json", rows),
            self.save("transcripts/merged.json", merged),
            audio,
            metadata,
            self.save(
                "audio/vad.json",
                {
                    "ranges": speech,
                    "probabilities": probabilities,
                    "fallback": fallback,
                    "supplement_ranges": supplement,
                },
            ),
        ]

    def transcribe_ocr(self) -> list[Path]:
        """字幕位置清理与整句投票；显示范围仅用于后续音频定位搜索。"""
        source = self.load("source.json")
        ocr_config = cast(
            dict[str, Any], OmegaConf.to_container(self.cfg.ocr, resolve=True)
        )
        signature = digest(
            {
                "video": source["video_sha256"],
                "ranges": source["processing_ranges"],
                "roi": self.manifest.get("subtitle_roi"),
                "model": ocr_model_signature(),
                "config": {
                    k: v
                    for k, v in ocr_config.items()
                    if k not in ("cleanup", "audio_margin")
                },
            }
        )
        folder = self.root / "transcripts" / "ocr" / signature
        samples, stats = scan_subtitles(
            self.source,
            folder,
            source["processing_ranges"],
            self.manifest.get("subtitle_roi", []),
            self.cfg.ocr,
        )
        try:
            band = learn_band(samples, stats["crop_width"], self.cfg.ocr.cleanup)
        except ValueError:
            band = None
        if band is None:
            frames = [
                {**s, "raw_text": s["text"], "excluded_boxes": []} for s in samples
            ]
        else:
            frames = [clean_frame(s, band, self.cfg.ocr.cleanup) for s in samples]
        # 处理范围之间不能投票合并，即使两个范围在时间上恰好相邻。
        candidates = []
        for range_index in range(len(source["processing_ranges"])):
            selected = [
                f
                for f, s in zip(frames, samples, strict=True)
                if s["range_index"] == range_index
            ]
            for candidate in consensus(selected, self.cfg.ocr.cleanup):
                candidate["range_index"] = range_index
                candidate["id"] = self.ids.get(
                    "subtitle", [signature, candidate["source_samples"]]
                )
                if band is None:
                    candidate["status"] = "pending"
                    candidate["reasons"].append("subtitle_band_unknown")
                candidates.append(candidate)
        rows = []
        margin = float(self.cfg.ocr.audio_margin)
        if margin < 0:
            raise ValueError("ocr.audio_margin 必须非负")
        for candidate in candidates:
            low, high = source["processing_ranges"][candidate["range_index"]]
            rows.append(
                {
                    **candidate,
                    "start": max(low, candidate["first_seen"] - margin),
                    "end": min(
                        high,
                        candidate["last_seen"]
                        + float(self.cfg.ocr.fixed_interval)
                        + margin,
                    ),
                    "category": "ocr",
                    "sources": candidate["source_samples"],
                    "doubts": candidate["reasons"],
                    "time_scope": "subtitle_display_search_window",
                }
            )
        raw_rows = copy.deepcopy(rows)
        paths = [
            self.save("transcripts/ocr/rule_merged.json", raw_rows),
            self.save("transcripts/segments.json", samples),
            self.save("transcripts/merged.json", rows),
            self.save(
                "transcripts/ocr/cleanup.json",
                {"band": band, "frames": frames, "candidates": candidates},
            ),
            self.save(
                "transcripts/ocr/pending.json",
                [r for r in rows if r["status"] == "pending"],
            ),
            folder / "samples.jsonl",
            folder / "summary.json",
        ]
        if self.cfg.ocr.save_crops:
            paths.extend(folder / "crops" / f"{s['id']}.jpg" for s in samples)
        return paths

    def match(self) -> list[Path]:
        """生成有程序键的文本/角色/场次复核；修正后可局部恢复。"""
        merged = self.load("transcripts/merged.json")
        fragments = []
        for row in merged:
            if row.get("status") == "excluded":
                continue
            # 标点不是声学边界，也不能证明换人。没有逐句定位时保留整个计算段。
            parts = list(
                re.finditer(r"[^。！？!?；;\n]+[。！？!?；;]?", row.get("text", ""))
            )
            doubts = list(row.get("doubts", []))
            if len(parts) > 1:
                doubts.append("utterance_localization_required")
            fragments.append(
                {
                    **row,
                    "id": self.ids.get("utterance", [row["id"], 0]),
                    "parent_utterance": row["id"],
                    "doubts": doubts,
                    "time_scope": row.get("time_scope", "recognition_window"),
                }
            )
        lines = [ScriptLine(**r) for r in self.load("script/parsed.json")]
        matched = match_lines(fragments, lines, self.cfg)
        rules_path = self.save("script/rule_matches.json", copy.deepcopy(matched))
        if self.cfg.text_llm.script_match:
            matched = semantic_match(
                matched,
                lines,
                self.load("script/scenes.json"),
                self.text_annotator(),
                self.cfg.text_llm,
                self.root,
            )
        cleanup_paths = []
        if self.cfg.transcription_source == "ocr" and self.cfg.text_llm.ocr_cleanup:
            before_text = [r["text"] for r in matched]
            matched = cleanup_ocr(
                matched,
                self.text_annotator(),
                self.cfg.text_llm,
                self.root,
                self.load("script/scenes.json"),
            )
            cleanup_paths.append(self.root / "transcripts/ocr/llm_review.json")
            if (
                before_text != [r["text"] for r in matched]
                and self.cfg.text_llm.script_match
            ):
                cleanup_paths.append(
                    self.save(
                        "script/semantic_initial_review.json",
                        self.load("script/semantic_review.json"),
                    )
                )
                matched = semantic_match(
                    matched,
                    lines,
                    self.load("script/scenes.json"),
                    self.text_annotator(),
                    self.cfg.text_llm,
                    self.root,
                )
        self.save("script/cleaned_ocr.json", matched)
        records = {}
        timeline = []
        resolver = DoubtResolver(
            self.source,
            self.root,
            self.load("source.json")["duration"],
            self.manifest.get("subtitle_roi"),
            self.cfg,
        )
        for row in matched:
            if row.get("status") == "excluded":
                timeline.append(row)
                continue
            if row.get("doubts") and not row.get("error"):
                try:
                    strategies = (
                        ["expand"] if "overlap_conflict" in row["doubts"] else []
                    )
                    if self.cfg.retry_strategy is not None:
                        strategies.append(str(self.cfg.retry_strategy))
                    row["retry_evidence"] = {
                        strategy: resolver.retry(row, strategy)
                        for strategy in dict.fromkeys(strategies)
                    }
                    if self.cfg.ocr_enabled:
                        row["ocr_evidence"] = resolver.subtitles(row)
                except Exception as exc:
                    row["retry_error"] = str(exc)
            record = {
                "source": copy.deepcopy(row),
                "prefill": {
                    "current_line": row["text"],
                    "character_name": row.get("speaker", ""),
                    "scene_id": str(row["scene_id"])
                    if row.get("scene_id") is not None
                    else "",
                    "start": float(row["start"]),
                    "end": float(row["end"]),
                },
            }
            preview = (
                self.root
                / "review"
                / "text"
                / digest(
                    [
                        self.load("source.json")["video_sha256"],
                        row["start"],
                        row["end"],
                        "named-preview-v1",
                    ]
                )
            )
            media = preview / f"{row['id']}.mp4"
            if not media.exists():
                encode(self.source, media, row, self.cfg, crop=False)
            record["preview"] = str(media)
            audio_preview = preview / f"{row['id']}.wav"
            if not audio_preview.exists():
                extract_audio(
                    self.source,
                    audio_preview,
                    start=row["start"],
                    end=row["end"],
                    sample_rate=int(self.cfg.sample_rate),
                    timeout=float(self.cfg.media_timeout),
                    tolerance=float(self.cfg.audio_extract_tolerance),
                )
            record["audio_preview"] = str(audio_preview)
            record["reasons"] = row.get("doubts", [])
            records[row["id"]] = record
            decision = self.reviews.decision("text", row["id"], record)
            if decision.get("status") == "rejected":
                row["status"] = "rejected"
            elif decision.get("status") == "approved":
                start, end = decision["start"], decision["end"]
                if (
                    not 0 <= start < end <= self.load("source.json")["duration"]
                    or not decision["current_line"].strip()
                    or not decision["scene_id"].isdigit()
                ):
                    raise ValueError(f"无效文本复核内容: {row['id']}")
                row.update(
                    text=decision["current_line"],
                    speaker=decision["character_name"],
                    scene_id=int(decision["scene_id"]),
                    start=start,
                    end=end,
                    doubts=[],
                    status="ready",
                    human_verified=True,
                )
                roster = speaker_roster(lines)
                relevant = [
                    line
                    for line in lines
                    if line.scene_id == row["scene_id"]
                    and normalize_speaker(line.speaker, roster) == row["speaker"]
                ]
                if relevant:
                    best = max(
                        relevant, key=lambda line: similarity(row["text"], line.text)
                    )
                    row.update(
                        score=similarity(row["text"], best.text),
                        script_index=best.index,
                        script_text=best.text,
                    )
            else:
                row["status"] = (
                    "pending"
                    if row["doubts"] or decision.get("status") == "pending"
                    else "ready"
                )
            timeline.append(row)
        resolver.close()
        path = self.reviews.export(
            "text",
            records,
            {
                "current_line": "",
                "character_name": "",
                "scene_id": "",
                "start": 0.0,
                "end": 0.0,
            },
        )
        paths = [
            self.save("script/timeline.json", timeline),
            self.root / "script/cleaned_ocr.json",
            rules_path,
            path,
            *cleanup_paths,
        ]
        if self.cfg.text_llm.script_match:
            paths.append(self.root / "script/semantic_review.json")
        return paths

    def align(self) -> list[Path]:
        """给定最终文本对齐，保留原片坐标，不混用转写时间。"""
        rows = self.load("script/timeline.json")
        aligner = ASRAligner(self.pipeline.asr_align)
        groups = alignment_groups(rows, self.cfg)
        reports = []
        for group in groups:
            start = min(row["start"] for row in group)
            end = max(row["end"] for row in group)
            text = "".join(row["text"] for row in group)
            signature = digest(
                [
                    "joint-v1",
                    text,
                    start,
                    end,
                    self.inputs("align")["model"],
                    OmegaConf.to_container(self.pipeline.asr_align, resolve=True),
                ]
            )
            cache = self.root / "alignment/cache" / f"{signature}.json"
            report = {
                "utterance_ids": [r["id"] for r in group],
                "start": start,
                "end": end,
                "text": text,
            }
            try:
                if cache.exists():
                    result = read_json(cache)
                else:
                    wav = self.root / "audio" / f"joint_{signature}.wav"
                    extract_audio(
                        self.source,
                        wav,
                        start=start,
                        end=end,
                        sample_rate=int(self.cfg.sample_rate),
                        timeout=float(self.cfg.media_timeout),
                        tolerance=float(self.cfg.audio_extract_tolerance),
                    )
                    aligner._ensure_model_loaded()
                    result = aligner.align(wav, text)
                    distribute_alignment(group, result, start, end)
                    write_json(cache, result)
                distribute_alignment(group, result, start, end)
                report["status"] = "aligned"
            except RuntimeError:
                raise
            except Exception as exc:
                for row in group:
                    row.update(status="pending", alignment_error=str(exc))
                report.update(status="pending", error=str(exc))
            reports.append(report)
        del aligner
        return [
            self.save("alignment/timeline.json", rows),
            self.save("alignment/groups.json", reports),
            *self.reviews.alignment_page(
                rows, self.source, self.load("source.json")["video_sha256"], self.cfg
            ),
        ]

    def visual_ranges(self) -> list[list[float]]:
        """只按相关范围依赖视觉缓存；不跨未处理区间关联。"""
        rows = self.load("script/timeline.json")
        duration = self.load("source.json")["duration"]
        return merge_ranges(
            [
                [
                    max(0.0, r["start"] - float(self.cfg.visual_padding)),
                    min(duration, r["end"] + float(self.cfg.visual_padding)),
                ]
                for r in rows
                if r.get("text") and r["status"] != "rejected"
            ]
        )

    def track(self) -> list[Path]:
        """按原片 PTS 解码相关范围，存几何证据不保存整片帧图。"""
        candidates = []
        detector_cfg = self.pipeline.face_cluster
        source = self.load("source.json")
        with create_landmarker(detector_cfg) as detector:
            for start, end in self.visual_ranges():
                tracker = Tracker(self.cfg)
                with av.open(str(self.source)) as container:
                    stream = container.streams.video[0]
                    origin = float(source["media"]["format"].get("start_time", 0))
                    container.seek(
                        int((start + origin) / float(stream.time_base or 0)),
                        stream=stream,
                        backward=True,
                    )
                    pending = None
                    for frame in container.decode(stream):
                        if frame.time is None:
                            raise ValueError("原片视频帧缺少 PTS")
                        timestamp = frame.time - origin
                        if timestamp < start:
                            continue
                        if pending is not None:
                            prior_time, prior_frame = pending
                            image = prior_frame.to_ndarray(format="bgr24")
                            tracker.step(
                                image,
                                detect_faces(image, detector, self.cfg),
                                time=prior_time,
                                end=min(timestamp, end),
                            )
                        if timestamp >= end:
                            pending = None
                            break
                        pending = timestamp, frame
                    if pending is not None:
                        timestamp, frame = pending
                        image = frame.to_ndarray(format="bgr24")
                        tracker.step(
                            image,
                            detect_faces(image, detector, self.cfg),
                            time=timestamp,
                            end=min(
                                end, timestamp + 1 / float(stream.average_rate or 0)
                            ),
                        )
                for track in tracker.tracks.values():
                    frames = track["frames"]
                    key = self.ids.get(
                        "track",
                        [
                            source["video_sha256"],
                            frames[0]["time"],
                            frames[0]["bbox"],
                            self.configuration(["association_iou", "dedup_iou"]),
                        ],
                    )
                    for crop in split_crops(frames, self.cfg):
                        crop.update(track_id=key, termination=track["termination"])
                        crop["id"] = self.ids.get(
                            "candidate", [key, crop["start"], crop["end"]]
                        )
                        if len(crop["frames"]) < int(self.cfg.min_track_frames):
                            crop["status"] = "too_short_track"
                        candidates.append(crop)
                logger.info(
                    "定位范围 %.2f～%.2f，候选累计 %d", start, end, len(candidates)
                )
        return [self.save("candidates/visual.json", candidates)]

    def identify(self) -> list[Path]:
        """缓存嵌入，自动命名后生成抽查批次与疑问簇模板。"""
        candidates = self.load("candidates/visual.json")
        embedded = []
        vectors = []
        face_cfg = self.pipeline.face_cluster
        embedding_signature = digest(
            [
                self.model_signature(str(face_cfg.recognition_model_path)),
                OmegaConf.to_container(face_cfg, resolve=True),
            ]
        )
        session = create_embedding_session(face_cfg)
        with create_landmarker(face_cfg) as detector:
            reference_vectors, reference_names, reference_evidence = load_references(
                self.manifest.get("face_references", []), detector, session, face_cfg
            )
            for row in candidates:
                if row["status"] != "usable":
                    continue
                signature = digest(
                    [row, embedding_signature, self.load("source.json")["video_sha256"]]
                )
                cache = self.root / "faces" / "embeddings" / f"{signature}.npz"
                cache_meta = cache.with_suffix(".meta.json")
                try:
                    cache_valid = (
                        cache.is_file()
                        and cache_meta.is_file()
                        and read_json(cache_meta).get("sha256") == file_digest(cache)
                    )
                    if cache_valid:
                        with np.load(cache) as saved:
                            vector, image = saved["embedding"], saved["face"]
                    else:
                        hit = embed_candidate(
                            self.source, row, detector, session, face_cfg
                        )
                        if hit is None:
                            row.update(
                                status="pending",
                                identity_error="no_single_face_embedding",
                            )
                            continue
                        vector, image = hit
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        temporary = cache.with_suffix(".tmp.npz")
                        np.savez(temporary, embedding=vector, face=image)
                        os.replace(temporary, cache)
                        write_json(
                            cache_meta,
                            {"sha256": file_digest(cache), "signature": signature},
                        )
                    if (
                        vector.ndim != 1
                        or not np.all(np.isfinite(vector))
                        or np.linalg.norm(vector) == 0
                    ):
                        raise ValueError("身份嵌入无效")
                    image_path = self.root / "review" / "faces" / f"{row['id']}.jpg"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(image_path), image)
                    embedded.append(row)
                    vectors.append(vector)
                except Exception as exc:
                    row.update(status="pending", identity_error=str(exc))
        del session
        labels = cluster_embeddings(
            np.array(vectors),
            threshold=float(self.cfg.cluster_threshold),
            max_matrix_bytes=int(self.cfg.max_matrix_bytes),
        )
        clusters: dict[int, dict[str, Any]] = {}
        for row, label in zip(embedded, labels, strict=True):
            row["cluster"] = label
            clusters.setdefault(label, {"candidates": []})["candidates"].append(
                row["id"]
            )
        names, diagnostics = match_references(
            np.asarray(vectors), labels, reference_vectors, reference_names, self.cfg
        )
        for label, detail in diagnostics.items():
            for member in detail["members"]:
                row = embedded[member["vector_index"]]
                row["reference_name"] = (
                    member["reference_name"] if not detail["conflict"] else ""
                )
                row["reference_scores"] = member["scores"]
        records = {}
        for label, cluster in clusters.items():
            key = self.ids.get("cluster", sorted(cluster["candidates"]))
            cluster.update(
                id=key,
                auto_name=names.get(label, ""),
                diagnostics=diagnostics.get(str(label), {}),
                evidence=reference_evidence,
            )
            representative = max(
                (r for r in embedded if r["cluster"] == label),
                key=lambda r: r["end"] - r["start"],
            )
            preview = (
                self.root
                / "review"
                / "identity"
                / digest(
                    [
                        representative["id"],
                        representative["start"],
                        representative["end"],
                        representative["crop_box"],
                        self.load("source.json")["video_sha256"],
                    ]
                )
            )
            try:
                if not (preview / "crop.mp4").exists():
                    encode(
                        self.source,
                        preview / "original.mp4",
                        representative,
                        self.cfg,
                        crop=False,
                    )
                    encode(self.source, preview / "crop.mp4", representative, self.cfg)
                cluster["preview"] = str(preview)
            except Exception as exc:
                cluster["review_error"] = str(exc)
            records[key] = {
                **cluster,
                "prefill": {"character_name": cluster["auto_name"]},
            }
        cluster_path = self.reviews.export("cluster", records, {"character_name": ""})
        # 角色分层加稳定抽样，完整簇证据仍可查看。
        sample = []
        automatic = [r for r in clusters.values() if r["auto_name"]]
        for name in sorted({r["auto_name"] for r in automatic}):
            sample.append(next(r["id"] for r in automatic if r["auto_name"] == name))
        count = min(
            len(automatic),
            max(
                int(self.cfg.naming_sample_min),
                math.ceil(len(automatic) * float(self.cfg.naming_sample_ratio)),
            ),
        )
        for r in sorted(automatic, key=lambda v: digest(v["candidates"])):
            if len(sample) >= count:
                break
            if r["id"] not in sample:
                sample.append(r["id"])
        batch_record = {"clusters": records, "sample": sample}
        batch_path = self.reviews.export(
            "naming_batch", {"batch": batch_record}, {"notes": ""}
        )
        batch = self.reviews.decision("naming_batch", "batch", batch_record)
        cluster_decisions = {
            c["id"]: self.reviews.decision("cluster", c["id"], records[c["id"]])
            for c in clusters.values()
        }
        naming_error = batch.get("status") == "rejected" or any(
            c["auto_name"]
            and (
                cluster_decisions[c["id"]].get("status") == "rejected"
                or (
                    cluster_decisions[c["id"]].get("status") == "approved"
                    and cluster_decisions[c["id"]].get("character_name")
                    != c["auto_name"]
                )
            )
            for c in clusters.values()
        )
        full_checked = all(
            d.get("status") in ("approved", "rejected")
            for d in cluster_decisions.values()
        )
        for row in embedded:
            cluster = clusters[row["cluster"]]
            manual = self.reviews.decision(
                "cluster", cluster["id"], records[cluster["id"]]
            )
            approved = manual.get("status") == "approved" and (
                not naming_error or full_checked
            )
            batch_ok = (
                not naming_error
                and batch.get("status") == "approved"
                and manual.get("status") not in ("rejected", "pending")
            )
            row["character_name"] = (
                manual["character_name"]
                if approved
                else cluster["auto_name"]
                if batch_ok
                else ""
            )
            row["naming_status"] = (
                "human_approved"
                if approved
                else "auto_batch_approved"
                if batch_ok and row["character_name"]
                else "pending"
            )
        return [
            self.save(
                "faces/identity.json",
                {
                    "candidates": candidates,
                    "references": reference_evidence,
                    "clusters": clusters,
                    "sample": sample,
                    "batch_status": batch.get("status", "pending"),
                },
            ),
            cluster_path,
            batch_path,
        ]

    def select(self) -> list[Path]:
        """组织同角色连续发言，提供安全切点与人工修正入口。"""
        timeline = sorted(
            self.load("alignment/timeline.json"),
            key=lambda r: r.get("alignment", [{}])[0].get("start", r["start"]),
        )
        groups: list[dict[str, Any]] = []
        for row in timeline:
            if row["status"] != "ready" or not row.get("alignment"):
                continue
            start, end = row["alignment"][0]["start"], row["alignment"][-1]["end"]
            if (
                groups
                and row["speaker"] == groups[-1]["speaker"]
                and row["scene_id"] == groups[-1]["scene_id"]
                and 0
                <= start - groups[-1]["speech_end"]
                <= float(self.cfg.continuity_pause)
            ):
                group = groups[-1]
                group["text"] += row["text"]
                group["alignment"].extend(row["alignment"])
                group["utterance_ids"].append(row["id"])
                group["speech_end"] = end
            else:
                groups.append(
                    {
                        **row,
                        "utterance_ids": [row["id"]],
                        "speech_start": start,
                        "speech_end": end,
                        "alignment": list(row["alignment"]),
                    }
                )
        candidates = selection_candidates(
            self.load("faces/identity.json")["candidates"], self.cfg
        )
        for candidate in candidates:
            if candidate.get("source_candidate_ids"):
                candidate["id"] = self.ids.get(
                    "candidate",
                    ["selection-continuity-v1", candidate["source_candidate_ids"]],
                )
        selection_path = self.save("candidates/selection_visual.json", candidates)
        clips, pending, records = [], [], {}
        cut_previews = []
        source_sha = self.load("source.json")["video_sha256"]
        cfg = cast(
            DictConfig,
            OmegaConf.merge(
                self.cfg,
                {
                    "max_duration": float(self.cfg.max_duration)
                    - float(self.cfg.encoding_margin)
                },
            ),
        )
        for candidate in candidates:
            if (
                self.cfg.allow_unreviewed_drafts
                and not candidate.get("character_name")
                and candidate.get("cluster") is not None
            ):
                candidate = {
                    **candidate,
                    "character_name": candidate.get("reference_name", ""),
                }
            if (
                candidate.get("character_name")
                not in self.manifest["selected_characters"]
            ):
                continue
            for row in groups:
                if (
                    row["speaker"] != candidate["character_name"]
                    or row["speech_end"] <= candidate["start"]
                    or row["speech_start"] >= candidate["end"]
                ):
                    continue
                low, high = candidate["start"], candidate["end"]
                others = [
                    u
                    for u in timeline
                    if u["status"] == "ready"
                    and u.get("alignment")
                    and u["speaker"] != row["speaker"]
                ]
                overlap = any(
                    u["alignment"][0]["start"] < row["speech_end"]
                    and u["alignment"][-1]["end"] > row["speech_start"]
                    for u in others
                )
                for other in others:
                    start, end = (
                        other["alignment"][0]["start"],
                        other["alignment"][-1]["end"],
                    )
                    if end <= row["speech_start"]:
                        low = max(low, end)
                    elif start >= row["speech_end"]:
                        high = min(high, start)
                try:
                    words = aligned_words(
                        row["text"],
                        row["alignment"],
                        self.manifest["selected_characters"]
                        + self.manifest.get("protected_words", []),
                    )
                    specs, reasons = safe_clips(
                        row["text"],
                        words,
                        visible_start=low,
                        visible_end=high,
                        audio=self.root / "audio" / "source.wav",
                        cfg=cfg,
                    )
                    if overlap:
                        specs, reasons = [], ["overlapping_speakers"]
                    if not specs:
                        usable = [
                            i
                            for i, w in enumerate(words)
                            if w["start"] >= low and w["end"] <= high
                        ]
                        if not usable:
                            pending.append(
                                {
                                    "candidate_id": candidate["id"],
                                    "utterance_ids": row["utterance_ids"],
                                    "reasons": reasons,
                                }
                            )
                            continue
                        specs = [
                            {
                                "start": max(
                                    low,
                                    words[usable[0]]["start"] - float(cfg.clip_padding),
                                ),
                                "end": min(
                                    high,
                                    words[usable[-1]]["end"] + float(cfg.clip_padding),
                                ),
                                "word_start": usable[0],
                                "word_end": usable[-1],
                                "text": row["text"][
                                    words[usable[0]]["left"] : words[usable[-1]][
                                        "right"
                                    ]
                                ],
                            }
                        ]
                    for ordinal, proposed in enumerate(specs):
                        key = self.ids.get(
                            "clip", [candidate["id"], row["utterance_ids"], ordinal]
                        )
                        record = {
                            "candidate_id": candidate["id"],
                            "source_text": row["text"],
                            "words": words,
                            "proposed": proposed,
                            "visual_start": low,
                            "visual_end": high,
                            "crop_box": candidate["crop_box"],
                            "speaker": row["speaker"],
                            "scene_id": row["scene_id"],
                            "reasons": reasons,
                            "prefill": {
                                "start": float(proposed["start"]),
                                "end": float(proposed["end"]),
                                "notes": "",
                            },
                        }
                        preview = self.root / "review" / "cuts" / key / digest(record)
                        record["preview"] = str(preview)
                        record["preview_scope"] = "proposed_clip"
                        original = preview / f"{key}_original.mp4"
                        review_preview(
                            self.source,
                            original,
                            proposed,
                            self.cfg,
                            self.root / "review/originals",
                            source_sha,
                        )
                        cut_previews.append(original)
                        records[key] = record
                        decision = self.reviews.decision("cut", key, record)
                        if decision.get("status") == "rejected":
                            continue
                        if decision.get("status") == "approved" and not overlap:
                            proposed = manual_clip(
                                row["text"],
                                words,
                                start=decision["start"],
                                end=decision["end"],
                                visible_start=low,
                                visible_end=high,
                                cfg=cfg,
                            )
                        elif reasons or decision.get("status") == "pending":
                            pending.append(
                                {
                                    "id": key,
                                    "candidate_id": candidate["id"],
                                    "utterance_ids": row["utterance_ids"],
                                    "reasons": reasons or ["human_pending"],
                                }
                            )
                            preview_spec = {**proposed}
                            cropped = preview / f"{key}.mp4"
                            crop_error = preview / "crop_error.json"
                            try:
                                preview_spec["crop_box"] = crop_for_interval(
                                    candidate,
                                    proposed["start"],
                                    proposed["end"],
                                    self.cfg,
                                )
                            except ValueError as exc:
                                # 旧预览仍保留供追溯，但不再作为本次可播放的裁剪结果。
                                if cropped.is_file():
                                    old = (
                                        preview
                                        / "superseded"
                                        / f"{file_digest(cropped)}.mp4"
                                    )
                                    old.parent.mkdir(exist_ok=True)
                                    cropped.replace(old)
                                write_json(crop_error, {"error": str(exc)})
                                cut_previews.append(crop_error)
                            else:
                                review_preview(
                                    self.source,
                                    cropped,
                                    preview_spec,
                                    self.cfg,
                                    self.root / "review/cropped_cache",
                                    source_sha,
                                    crop=True,
                                )
                                cut_previews.append(cropped)
                                crop_error.unlink(missing_ok=True)
                            continue
                        clips.append(
                            {
                                **proposed,
                                "id": key,
                                "candidate_id": candidate["id"],
                                "crop_box": crop_for_interval(
                                    candidate,
                                    proposed["start"],
                                    proposed["end"],
                                    self.cfg,
                                ),
                                "speaker": row["speaker"],
                                "scene_id": row["scene_id"],
                                "utterance_ids": row["utterance_ids"],
                                "status": "candidate",
                                "naming_status": candidate["naming_status"],
                                "source_text": row["text"],
                                "words": words,
                                "visual_start": low,
                                "visual_end": high,
                            }
                        )
                except (ValueError, OSError) as exc:
                    pending.append(
                        {
                            "candidate_id": candidate["id"],
                            "utterance_ids": row["utterance_ids"],
                            "reasons": [str(exc)],
                        }
                    )
        template = self.reviews.export(
            "cut", records, {"start": 0.0, "end": 0.0, "notes": ""}
        )
        return [
            selection_path,
            self.save("candidates/clips.json", clips),
            self.save("candidates/pending.json", pending),
            template,
            *cut_previews,
        ]

    def annotate(self) -> list[Path]:
        """context 初稿和带音轨预览；人工覆盖仍重新校验文本及媒体。"""
        clips = self.load("candidates/clips.json")
        timeline = self.load("alignment/timeline.json")
        visual = {r["id"]: r for r in self.load("candidates/selection_visual.json")}
        llm_cfg = cast(
            DictConfig, OmegaConf.merge(self.pipeline.context_generate, self.cfg)
        )
        annotator = Annotator(self.root, llm_cfg)
        output, records = [], {}
        source_sha = self.load("source.json")["video_sha256"]
        batch_record = {
            "clips": clips,
            "sample": [
                r["id"] for r in clips[:: max(1, int(self.cfg.clip_sample_stride))]
            ],
        }
        batch_path = self.reviews.export(
            "clip_batch", {"batch": batch_record}, {"notes": ""}
        )
        batch = self.reviews.decision("clip_batch", "batch", batch_record)
        for original in clips:
            clip = {**original}
            try:
                context = annotator.context(
                    clip,
                    timeline,
                    self.load("script/scenes.json"),
                    self.load("script/parsed.json"),
                )
                record = {
                    "clip": original,
                    "context": copy.deepcopy(context),
                    "prefill": {
                        "start": float(clip["start"]),
                        "end": float(clip["end"]),
                        "current_emotion": context["character_overview"][
                            "current_emotion"
                        ],
                        "traits": context["character_overview"]["traits"],
                        "notes": "",
                    },
                }
                preview = (
                    self.root
                    / "review"
                    / "clips"
                    / clip["id"]
                    / digest({"clip": original, "context": context})
                )
                record["preview"] = str(preview)
                records[clip["id"]] = record
                manual = self.reviews.decision("clip", clip["id"], record)
                if manual.get("status") == "approved":
                    adjusted = manual_clip(
                        clip["source_text"],
                        clip["words"],
                        start=manual["start"],
                        end=manual["end"],
                        visible_start=clip["visual_start"],
                        visible_end=clip["visual_end"],
                        cfg=self.cfg,
                    )
                    clip.update(adjusted)
                    context["current_line"] = clip["text"]
                    context["character_overview"].update(
                        current_emotion=manual["current_emotion"],
                        traits=manual["traits"],
                    )
                    clip["status"] = "approved"
                elif manual.get("status") in ("pending", "rejected"):
                    clip["status"] = manual["status"]
                else:
                    clip["status"] = (
                        "approved"
                        if not self.cfg.full_clip_review
                        and batch.get("status") == "approved"
                        else "pending"
                    )
                if clip.get("naming_status") == "pending":
                    clip["status"] = "pending"
                    clip["draft_reason"] = "角色命名未经人工确认，隔离预览不可发布"
                issues = validate_context_payload(
                    context, expected_line=clip["text"], require_dialogue=False
                )
                if issues:
                    raise ValueError("; ".join(i.message for i in issues))
                clip["crop_box"] = crop_for_interval(
                    visual[clip["candidate_id"]], clip["start"], clip["end"], self.cfg
                )
                clip["context"] = context
                review_preview(
                    self.source,
                    preview / f"{clip['id']}_original.mp4",
                    clip,
                    self.cfg,
                    self.root / "review/originals",
                    source_sha,
                )
                media_signature = digest(
                    {
                        "clip": clip,
                        "context": context,
                        "output": self.configuration(
                            [
                                "cpu_workers",
                                "crf",
                                "preset",
                                "audio_bitrate",
                                "sample_rate",
                            ]
                        ),
                    }
                )
                metadata = preview / "media_signature.json"
                if not metadata.exists() or read_json(metadata) != media_signature:
                    encode(self.source, preview / f"{clip['id']}.mp4", clip, self.cfg)
                    extract_audio(
                        self.source,
                        preview / f"{clip['id']}.wav",
                        start=clip["start"],
                        end=clip["end"],
                        sample_rate=int(self.cfg.sample_rate),
                        timeout=float(self.cfg.media_timeout),
                        tolerance=float(self.cfg.audio_extract_tolerance),
                    )
                    write_json(metadata, media_signature)
                write_json(preview / "context.json", context)
                clip["preview"] = str(preview)
                output.append(clip)
            except AnnotationConfigurationError:
                raise
            except Exception as exc:
                output.append(
                    {**clip, "status": "pending", "annotation_error": str(exc)}
                )
        template = self.reviews.export(
            "clip",
            records,
            {
                "start": 0.0,
                "end": 0.0,
                "current_emotion": "",
                "traits": [],
                "notes": "",
            },
        )
        return [self.save("annotations/final.json", output), template, batch_path]

    def export(self) -> list[Path]:
        """只发布完整通过的片段，失败与待定明确汇总。"""
        clips = self.load("annotations/final.json")
        if not any(r.get("status") == "approved" for r in clips):
            return [
                self.save(
                    "reports/export.json",
                    {
                        "clips": [],
                        "failures": [],
                        "waiting": "没有已通过的片段；未改动已有交付",
                    },
                )
            ]
        manifest = Publisher(Path(str(self.cfg.export_root)) / self.film_id).publish(
            self.source,
            clips,
            {r["id"]: r["context"] for r in clips if r.get("context")},
            self.load("source.json"),
            self.cfg,
        )
        return [self.save("reports/export.json", manifest)]

    def status(self) -> dict[str, Any]:
        """汇总状态、疑问、有效数量与资源快照。"""
        report: dict[str, Any] = {
            "film_id": self.film_id,
            "stages": self.state.rows,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        for label, path in (
            (
                "timeline",
                "alignment/timeline.json"
                if (self.root / "alignment/timeline.json").exists()
                else "script/timeline.json",
            ),
            ("clips", "annotations/final.json"),
        ):
            if (self.root / path).exists():
                rows = self.load(path)
                report[label] = {
                    "total": len(rows),
                    "pending": sum(r.get("status") == "pending" for r in rows),
                    "errors": sum(
                        bool(
                            r.get("error")
                            or r.get("annotation_error")
                            or r.get("alignment_error")
                        )
                        for r in rows
                    ),
                }
        if (self.root / "reports/export.json").exists():
            report["export"] = self.load("reports/export.json")
        if (self.root / "candidates/pending.json").exists():
            report["cuts_pending"] = len(self.load("candidates/pending.json"))
        if (self.root / "faces/identity.json").exists():
            identity = self.load("faces/identity.json")
            report["identity"] = {
                "clusters": len(identity["clusters"]),
                "auto_named": sum(
                    bool(c["auto_name"]) for c in identity["clusters"].values()
                ),
                "pending_candidates": sum(
                    r.get("naming_status") == "pending" or r.get("status") == "pending"
                    for r in identity["candidates"]
                ),
            }
        report["review_files"] = {}
        alignment_page = self.root / "review/alignment.md"
        if alignment_page.is_file():
            report["review_files"]["alignment"] = str(alignment_page)
        for kind in ("text", "cluster", "naming_batch", "cut", "clip", "clip_batch"):
            index_path = self.root / "review" / f"{kind}.index.json"
            if index_path.exists():
                report["review_files"][kind] = str(
                    self.root
                    / "review"
                    / f"{kind}_{digest(read_json(index_path))}.json"
                )
        self.save("reports/status.json", report)
        return report
