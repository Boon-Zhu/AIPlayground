"""阶段级并行编排器：同一 shard 内并发「视频池（CPU）+ 音频池（GPU）」。

背景（2026-09-24）：串行全管线受 MediaPipe 逐帧推理主导（etk 单 clip ≈ 视频 9.2s /
音频 0.4s），CPU 实际只用 ~1.7/20 核。本模块把两个角色拆成独立进程池并发执行，
父进程只负责扫描、进度、门禁判定、文本摘要与报告；串行模式（`ClipPreprocessor.process`）
保持默认且产物 schema 不变。

Usage:
    # CLI（由 preprocess.main 分发）
    python -m src.data.preprocess <shard> -o <out> --mode split --video-workers 4

    # Python API
    from src.data.preprocess_split import run_split
    reports = run_split("data/raw_shards/B1", "data/processed/B1", cfg, video_workers=4)
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any, Callable, cast

from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.data.preprocess import (
    LLM_FAILURE_CATEGORY,
    ClipInfo,
    ClipPreprocessor,
    _categorize_av_failure,
)

logger = logging.getLogger(__name__)

VIDEO_STATUS_SUFFIX = "_video_status.json"
AUDIO_STATUS_SUFFIX = "_audio_status.json"
SPLIT_RUN_REPORT = "preprocess_split_run.json"

#: 测试注入用：返回 dict（并入对应角色的状态 sidecar）或 None。
StageRunner = Callable[[str, str, DictConfig, Path, Path, bool], dict[str, Any] | None]


# ---------------------------------------------------------------------------
# 状态 sidecar
# ---------------------------------------------------------------------------


def status_suffix(role: str) -> str:
    """角色 → 状态 sidecar 后缀。"""
    if role == "video":
        return VIDEO_STATUS_SUFFIX
    if role == "audio":
        return AUDIO_STATUS_SUFFIX
    raise ValueError(f"未知角色: {role}（可选 video / audio）")


def status_path(output_dir: Path, clip_id: str, role: str) -> Path:
    """状态 sidecar 路径：{output_dir}/{clip_id}/{clip_id}_{role}_status.json。"""
    return Path(output_dir) / clip_id / f"{clip_id}{status_suffix(role)}"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """临时文件 + os.replace 原子写 JSON（断点续跑以「文件存在 = 完整」为前提）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_status(output_dir: Path, clip_id: str, role: str) -> dict[str, Any] | None:
    """读取状态 sidecar；缺失或损坏返回 None。"""
    path = status_path(output_dir, clip_id, role)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# 分片与载荷
# ---------------------------------------------------------------------------


def partition(clip_ids: list[str], n_workers: int) -> list[list[str]]:
    """确定性轮询分片：clip_ids[i::n]。"""
    if n_workers < 1:
        raise ValueError(f"worker 数必须 >= 1，当前: {n_workers}")
    return [clip_ids[i::n_workers] for i in range(n_workers)]


def _clip_payload(clip: ClipInfo) -> dict[str, Any]:
    """ClipInfo → 可跨进程传递的轻量 dict。"""
    return {
        "clip_id": clip.clip_id,
        "video_path": str(clip.video_path),
        "transcript": clip.transcript,
        "dialogue_context": clip.dialogue_context,
        "character_overview": clip.character_overview,
        "audio_path": str(clip.audio_path) if clip.audio_path is not None else None,
        "transcript_path": (
            str(clip.transcript_path) if clip.transcript_path is not None else None
        ),
        "context_path": (
            str(clip.context_path) if clip.context_path is not None else None
        ),
    }


def _clip_from_payload(payload: dict[str, Any]) -> ClipInfo:
    """dict → ClipInfo。"""
    audio_path = payload.get("audio_path")
    transcript_path = payload.get("transcript_path")
    context_path = payload.get("context_path")
    return ClipInfo(
        clip_id=str(payload["clip_id"]),
        video_path=Path(str(payload["video_path"])),
        transcript=str(payload["transcript"]),
        dialogue_context=str(payload.get("dialogue_context", "")),
        character_overview=str(payload.get("character_overview", "")),
        audio_path=Path(str(audio_path)) if audio_path else None,
        transcript_path=Path(str(transcript_path)) if transcript_path else None,
        context_path=Path(str(context_path)) if context_path else None,
    )


# ---------------------------------------------------------------------------
# Worker（模块级函数，供 spawn 反序列化）
# ---------------------------------------------------------------------------


def run_video_worker(
    cfg_dict: dict[str, Any],
    clips: list[dict[str, Any]],
    output_dir: str,
    force: bool,
    worker_index: int,
) -> int:
    """视频 worker：视频重采样 → Blendshape → 状态 sidecar（不判阈值）。"""
    return _run_worker("video", cfg_dict, clips, output_dir, force, worker_index)


def run_audio_worker(
    cfg_dict: dict[str, Any],
    clips: list[dict[str, Any]],
    output_dir: str,
    force: bool,
    worker_index: int,
) -> int:
    """音频 worker：音轨提取 → demucs → 16k 重采样 → ASR 对齐 → 状态 sidecar。"""
    return _run_worker("audio", cfg_dict, clips, output_dir, force, worker_index)


def _run_worker(
    role: str,
    cfg_dict: dict[str, Any],
    clips: list[dict[str, Any]],
    output_dir: str,
    force: bool,
    worker_index: int,
) -> int:
    """单角色 worker 主体；返回失败数（供父进程日志/统计）。"""
    cfg = OmegaConf.create(cfg_dict)
    preprocessor = ClipPreprocessor(cfg)
    out_dir = Path(output_dir)
    failures = 0

    for payload in clips:
        clip = _clip_from_payload(payload)
        marker = status_path(out_dir, clip.clip_id, role)
        if marker.is_file() and not force:
            continue  # 阶段级续跑：本角色已完成
        try:
            if role == "video":
                result = preprocessor.extract_blendshape(clip, out_dir, force)
                status: dict[str, Any] = {
                    "clip_id": clip.clip_id,
                    "stage": "video",
                    "status": "ok",
                    "error": None,
                    "step": None,
                    "category": None,
                    "steps": result["steps"],
                    "stats": result["stats"],
                }
            else:
                vocals = preprocessor.prepare_vocals(clip, out_dir, force)
                aligned = preprocessor.align_transcript(clip, vocals, out_dir, force)
                status = {
                    "clip_id": clip.clip_id,
                    "stage": "audio",
                    "status": "ok",
                    "error": None,
                    "step": None,
                    "category": None,
                    "steps": {"audio": str(vocals), **aligned["steps"]},
                    "word_count": aligned["word_count"],
                }
        except Exception as exc:  # 单 clip 失败隔离，worker 继续
            step, category = _categorize_av_failure(exc)
            logger.error(
                "[%s#%d] %s: %s 失败（%s / %s）",
                role,
                worker_index,
                clip.clip_id,
                role,
                step,
                category,
            )
            status = {
                "clip_id": clip.clip_id,
                "stage": role,
                "status": "error",
                "error": str(exc),
                "step": step,
                "category": category,
                "steps": {},
            }
            failures += 1
        _atomic_write_json(marker, status)

    logger.info(
        "[%s#%d] 完成 %d 个 clip（失败 %d）", role, worker_index, len(clips), failures
    )
    return failures


# ---------------------------------------------------------------------------
# 父进程：监督与 finalize
# ---------------------------------------------------------------------------


def _unfinished_for(clip_ids: list[str], output_dir: Path, role: str) -> list[str]:
    """worker 退出后仍缺状态 sidecar 的 clip。"""
    return [cid for cid in clip_ids if not status_path(output_dir, cid, role).is_file()]


def _make_worker_item(
    role: str,
    worker_index: int,
    clip_ids: list[str],
    payloads: dict[str, dict[str, Any]],
    cfg_dict: dict[str, Any],
    output_dir: Path,
    force: bool,
    spawn_fn: Callable[..., Any],
) -> dict[str, Any]:
    """启动一个 worker 进程并返回监督条目。"""
    target = run_video_worker if role == "video" else run_audio_worker
    proc = spawn_fn(
        target=target,
        args=(
            cfg_dict,
            [payloads[cid] for cid in clip_ids],
            str(output_dir),
            force,
            worker_index,
        ),
        name=f"{role}-worker-{worker_index}",
    )
    proc.start()
    return {
        "role": role,
        "index": worker_index,
        "remaining": list(clip_ids),
        "proc": proc,
    }


def _supervise(
    role_lists: list[tuple[str, list[list[str]]]],
    payloads: dict[str, dict[str, Any]],
    cfg_dict: dict[str, Any],
    output_dir: Path,
    force: bool,
    restart_limit: int,
    poll_seconds: float,
    progress: tqdm,
    spawn_fn: Callable[..., Any],
) -> tuple[list[str], int]:
    """并发监督两个角色池；worker 异常退出时按剩余 clip 重启补跑。

    Returns:
        (未完成 clip 列表, 重启次数)。
    """
    active: list[dict[str, Any]] = []
    per_role_limit: dict[str, int] = {}
    for role, clip_lists in role_lists:
        per_role_limit[role] = restart_limit * max(len(clip_lists), 1)
        for index, clip_ids in enumerate(clip_lists):
            if clip_ids:
                active.append(
                    _make_worker_item(
                        role,
                        index,
                        clip_ids,
                        payloads,
                        cfg_dict,
                        output_dir,
                        force,
                        spawn_fn,
                    )
                )

    unfinished: list[str] = []
    restarts: dict[str, int] = {role: 0 for role, _ in role_lists}
    while active:
        time.sleep(poll_seconds)
        for item in list(active):
            proc = item["proc"]
            if proc.is_alive():
                continue
            active.remove(item)
            role = str(item["role"])
            still = _unfinished_for(item["remaining"], output_dir, role)
            if not still:
                continue
            if restarts[role] < per_role_limit[role]:
                restarts[role] += 1
                logger.warning(
                    "%s worker #%d 退出（exit=%s），重启补跑 %d 个 clip（累计重启 %d）",
                    role,
                    item["index"],
                    getattr(proc, "exitcode", None),
                    len(still),
                    restarts[role],
                )
                active.append(
                    _make_worker_item(
                        role,
                        int(item["index"]),
                        still,
                        payloads,
                        cfg_dict,
                        output_dir,
                        force,
                        spawn_fn,
                    )
                )
            else:
                logger.error(
                    "%s worker #%d 重启次数超限，%d 个 clip 标记未完成",
                    role,
                    item["index"],
                    len(still),
                )
                unfinished.extend(still)
        _update_progress(progress, payloads, output_dir)
    return unfinished, sum(restarts.values())


def _update_progress(
    progress: tqdm, payloads: dict[str, dict[str, Any]], output_dir: Path
) -> None:
    """按「双角色状态 sidecar 均存在」计数更新进度条。"""
    done = sum(
        1
        for cid in payloads
        if status_path(output_dir, cid, "video").is_file()
        and status_path(output_dir, cid, "audio").is_file()
    )
    progress.n = done
    progress.refresh()


def _finalize(
    preprocessor: ClipPreprocessor,
    clips: list[ClipInfo],
    output_dir: Path,
    force: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """合并双角色 sidecar → 报告/失败清单/checkpoint（门禁集中在此判定）。"""
    min_ratio = preprocessor._min_valid_frame_ratio()
    reports: list[dict[str, Any]] = []
    av_failures: list[dict[str, Any]] = []
    llm_failures: list[dict[str, Any]] = []

    for clip in clips:
        video = read_status(output_dir, clip.clip_id, "video")
        audio = read_status(output_dir, clip.clip_id, "audio")
        if video is None or audio is None:
            continue  # 未完成（仅可能出现在重启超限后）

        failure: tuple[str, str, str] | None = None
        if video.get("status") != "ok":
            failure = (
                str(video.get("step") or "blendshape"),
                str(video.get("category") or "其他"),
                str(video.get("error") or "视频阶段失败"),
            )
        else:
            stats = video.get("stats")
            if isinstance(stats, dict) and (
                float(stats.get("valid_frame_ratio", 1.0)) < min_ratio
            ):
                failure = (
                    "blendshape",
                    "有效帧占比不足",
                    f"有效帧占比 {float(stats.get('valid_frame_ratio', 0.0)):.1%} "
                    f"低于阈值 {min_ratio:.1%}"
                    f"（有效 {stats.get('valid_frames')}/{stats.get('total_frames')} 帧，"
                    f"无脸 {stats.get('no_face_frames')}，"
                    f"多人脸 {stats.get('multi_face_frames')}）",
                )
        if failure is None and audio.get("status") != "ok":
            failure = (
                str(audio.get("step") or "asr_align"),
                str(audio.get("category") or "其他"),
                str(audio.get("error") or "音频阶段失败"),
            )
        if failure is None and audio.get("word_count") == 0:
            failure = (
                "asr_align",
                "时间对齐信号为空",
                f"时间对齐信号为空: {clip.clip_id}_alignment.json 词数为 0",
            )

        if failure is not None:
            step, category, error = failure
            reports.append(
                {
                    "clip_id": clip.clip_id,
                    "status": "error",
                    "error": f"音视频处理失败: {error}",
                    "step": step,
                    "category": category,
                }
            )
            av_failures.append(
                {
                    "clip_id": clip.clip_id,
                    "step": step,
                    "error": error,
                    "category": category,
                }
            )
            preprocessor._checkpoint_save(clip.clip_id, output_dir)
            continue

        steps: dict[str, Any] = {}
        video_steps = video.get("steps")
        if isinstance(video_steps, dict):
            steps.update(video_steps)
        audio_steps = audio.get("steps")
        if isinstance(audio_steps, dict):
            steps.update(audio_steps)

        entry: dict[str, Any] = {
            "clip_id": clip.clip_id,
            "steps": steps,
            "status": "ok",
        }
        stats = video.get("stats")
        if isinstance(stats, dict):
            entry["stats"] = stats
        try:
            preprocessor._call_summarize(clip, output_dir, force)
            entry["steps"]["summary"] = str(
                Path(output_dir) / clip.clip_id / f"{clip.clip_id}_summary.json"
            )
        except Exception as exc:
            logger.exception("%s: 文本摘要失败", clip.clip_id)
            entry["status"] = "error"
            entry["error"] = f"文本摘要失败: {exc}"
            entry["step"] = "summary"
            entry["category"] = LLM_FAILURE_CATEGORY
            llm_failures.append(
                {
                    "clip_id": clip.clip_id,
                    "step": "summary",
                    "error": str(exc),
                    "category": LLM_FAILURE_CATEGORY,
                }
            )
        reports.append(entry)
        preprocessor._checkpoint_save(clip.clip_id, output_dir)

    return reports, av_failures, llm_failures


def _run_in_process(
    stage_runner: StageRunner,
    role: str,
    clip_lists: list[list[str]],
    payloads: dict[str, dict[str, Any]],
    cfg: DictConfig,
    input_dir: Path,
    output_dir: Path,
    force: bool,
) -> None:
    """测试路径：不启进程，顺序执行注入的 stage_runner 并写状态 sidecar。"""
    del payloads
    for clip_ids in clip_lists:
        for clip_id in clip_ids:
            marker = status_path(output_dir, clip_id, role)
            if marker.is_file() and not force:
                continue
            try:
                extra = stage_runner(role, clip_id, cfg, input_dir, output_dir, force)
                status: dict[str, Any] = {
                    "clip_id": clip_id,
                    "stage": role,
                    "status": "ok",
                    "error": None,
                    "step": None,
                    "category": None,
                    "steps": {},
                }
                if isinstance(extra, dict):
                    status.update(extra)
            except Exception as exc:
                step, category = _categorize_av_failure(exc)
                status = {
                    "clip_id": clip_id,
                    "stage": role,
                    "status": "error",
                    "error": str(exc),
                    "step": step,
                    "category": category,
                    "steps": {},
                }
            _atomic_write_json(marker, status)


# ---------------------------------------------------------------------------
# 主编排
# ---------------------------------------------------------------------------


def run_split(
    input_dir: str | Path | None,
    output_dir: str | Path | None,
    cfg: DictConfig,
    *,
    video_workers: int | None = None,
    audio_workers: int | None = None,
    restart_limit: int | None = None,
    force: bool = False,
    stage_runner: StageRunner | None = None,
    unfinished_sink: list[str] | None = None,
) -> list[dict[str, Any]]:
    """阶段级并行批量预处理（视频池 + 音频池并发）。

    Args:
        input_dir: 输入 shard 目录（含 {clip_id}/ 子目录）；None 时用配置默认值。
        output_dir: 输出根目录；None 时用配置默认值。
        cfg: pipeline ``preprocess`` 配置节。
        video_workers: 视频 worker 数；None 时取配置 ``video_workers``（默认 4）。
        audio_workers: 音频 worker 数；None 时取配置 ``audio_workers``（默认 1）。
        restart_limit: 每 worker 重启上限；None 时取配置 ``worker_restart_limit``（默认 2）。
        force: 覆盖已有产物与状态 sidecar。
        stage_runner: **仅供测试**注入；提供时不启进程、顺序执行。
        unfinished_sink: 可选；写入重启超限后仍未完成的 clip_id（CLI 据此设置退出码）。

    Returns:
        片段处理报告列表（与串行模式同 schema；报告条目可含 ``stats``）。
    """
    in_dir = Path(
        input_dir if input_dir is not None else cfg.get("input_dir", "data/raw")
    )
    out_dir = Path(
        output_dir
        if output_dir is not None
        else cfg.get("output_dir", "data/processed")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    n_video = int(
        video_workers if video_workers is not None else cfg.get("video_workers", 4)
    )
    n_audio = int(
        audio_workers if audio_workers is not None else cfg.get("audio_workers", 1)
    )
    if n_video < 1 or n_audio < 1:
        raise ValueError(
            f"video_workers / audio_workers 必须 >= 1，当前: {n_video} / {n_audio}"
        )
    limit = int(
        restart_limit
        if restart_limit is not None
        else cfg.get("worker_restart_limit", 2)
    )
    poll_seconds = float(cfg.get("progress_poll_seconds", 2))

    preprocessor = ClipPreprocessor(cfg)
    all_clips = preprocessor._scan_clips(in_dir)
    completed = preprocessor._checkpoint_load(out_dir)
    pending = [c for c in all_clips if c.clip_id not in completed]
    if not pending:
        logger.info("所有片段已完成，无需处理")
        return []

    logger.info(
        "阶段级并行：待处理 %d/%d，video_workers=%d，audio_workers=%d，restart_limit=%d",
        len(pending),
        len(all_clips),
        n_video,
        n_audio,
        limit,
    )
    wall_start = time.monotonic()
    clip_ids = [c.clip_id for c in pending]
    payloads = {c.clip_id: _clip_payload(c) for c in pending}
    cfg_dict = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))

    video_lists = partition(clip_ids, n_video)
    audio_lists = partition(clip_ids, n_audio)

    restarts = 0
    unfinished: list[str] = []
    with tqdm(
        total=len(pending), desc="阶段级并行", unit="clip", dynamic_ncols=True
    ) as progress:
        if stage_runner is not None:
            _run_in_process(
                stage_runner,
                "video",
                video_lists,
                payloads,
                cfg,
                in_dir,
                out_dir,
                force,
            )
            _run_in_process(
                stage_runner,
                "audio",
                audio_lists,
                payloads,
                cfg,
                in_dir,
                out_dir,
                force,
            )
            _update_progress(progress, payloads, out_dir)
        else:
            spawn_context = multiprocessing.get_context("spawn")
            unfinished, restarts = _supervise(
                [("video", video_lists), ("audio", audio_lists)],
                payloads,
                cfg_dict,
                out_dir,
                force,
                limit,
                poll_seconds,
                progress,
                spawn_context.Process,
            )
            unfinished = sorted(set(unfinished))
            _update_progress(progress, payloads, out_dir)

    reports, av_failures, llm_failures = _finalize(
        preprocessor, pending, out_dir, force
    )
    preprocessor._write_report(out_dir, reports)
    preprocessor._write_failures(out_dir, av_failures, llm_failures)
    wall = time.monotonic() - wall_start
    _atomic_write_json(
        Path(out_dir) / SPLIT_RUN_REPORT,
        {
            "mode": "split",
            "input_dir": str(in_dir),
            "output_dir": str(out_dir),
            "pending": len(pending),
            "video_workers": n_video,
            "audio_workers": n_audio,
            "restart_limit": limit,
            "restarts": restarts,
            "unfinished": unfinished,
            "wall_seconds": round(wall, 2),
            "succeeded": sum(1 for r in reports if r.get("status") == "ok"),
            "failed": sum(1 for r in reports if r.get("status") == "error"),
        },
    )
    if unfinished_sink is not None:
        unfinished_sink.extend(unfinished)
    logger.info(
        "阶段级并行完成：%d 成功 / %d 失败 / %d 未完成，wall=%.1fs（重启 %d 次）",
        sum(1 for r in reports if r.get("status") == "ok"),
        sum(1 for r in reports if r.get("status") == "error"),
        len(unfinished),
        wall,
        restarts,
    )
    return reports


if __name__ == "__main__":  # pragma: no cover - 由 preprocess CLI 分发
    raise SystemExit(
        "请通过 `python -m src.data.preprocess --mode split` 使用阶段级并行编排器"
    )
