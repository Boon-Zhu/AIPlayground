"""阶段级并行编排器：同一 shard 内并发「视频池（CPU）+ 音频池（GPU）」。

背景（2026-09-24）：串行全管线受 MediaPipe 逐帧推理主导（etk 单 clip ≈ 视频 9.2s /
音频 0.4s），CPU 实际只用 ~1.7/20 核。本模块把两个角色拆成独立进程池并发执行，
父进程负责调度、进度、worker 回收和执行结果提交；质量门、持久化、恢复与
问题发布由共享生命周期模块负责。串行模式（`ClipPreprocessor.process`）保持默认。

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
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, cast

from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.data.preprocess import (
    ClipInfo,
    ClipPreprocessor,
)

from src.data.preprocess_lifecycle import categorize_failure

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
        marker = status_path(
            Path(str(cfg_dict.get("_worker_status_dir", output_dir))),
            clip.clip_id,
            role,
        )
        if marker.is_file() and not force:
            continue  # 阶段级续跑：本角色已完成
        status = preprocessor.execute_stage(clip, out_dir, role)
        if status["status"] == "error":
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
    *,
    on_progress: Callable[[], None] | None = None,
    status_dir: Path | None = None,
) -> tuple[list[str], int]:
    """监督角色池，每轮将已结束片段交生命周期模块；异常时回收全部进程。"""
    markers = status_dir if status_dir is not None else output_dir
    active: list[dict[str, Any]] = []
    processes: list[Any] = []
    per_role_limit = {
        role: restart_limit * max(len(lists), 1) for role, lists in role_lists
    }
    restarts = {role: 0 for role, _ in role_lists}
    unfinished: list[str] = []
    try:
        for role, clip_lists in role_lists:
            for index, clip_ids in enumerate(clip_lists):
                if clip_ids:
                    item = _make_worker_item(
                        role,
                        index,
                        clip_ids,
                        payloads,
                        cfg_dict,
                        output_dir,
                        force,
                        spawn_fn,
                    )
                    active.append(item)
                    processes.append(item["proc"])
        while active:
            if on_progress is not None:
                on_progress()
            for item in list(active):
                proc = item["proc"]
                if proc.is_alive():
                    continue
                active.remove(item)
                if hasattr(proc, "join"):
                    proc.join()
                role = str(item["role"])
                still = _unfinished_for(item["remaining"], markers, role)
                if not still:
                    continue
                if restarts[role] < per_role_limit[role]:
                    restarts[role] += 1
                    logger.warning(
                        "%s worker #%d 退出，重启补跑 %d 个片段",
                        role,
                        item["index"],
                        len(still),
                    )
                    restarted = _make_worker_item(
                        role,
                        int(item["index"]),
                        still,
                        payloads,
                        cfg_dict,
                        output_dir,
                        force,
                        spawn_fn,
                    )
                    active.append(restarted)
                    processes.append(restarted["proc"])
                else:
                    unfinished.extend(still)
            _update_progress(progress, payloads, markers)
            if active:
                time.sleep(poll_seconds)
        if on_progress is not None:
            on_progress()
    finally:
        for proc in processes:
            if proc.is_alive() and hasattr(proc, "terminate"):
                proc.terminate()
            if hasattr(proc, "join"):
                proc.join(timeout=5)
                if proc.is_alive() and hasattr(proc, "kill"):
                    proc.kill()
                    proc.join()
    return sorted(set(unfinished)), sum(restarts.values())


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


def _run_in_process(
    stage_runner: StageRunner,
    role: str,
    clip_lists: list[list[str]],
    payloads: dict[str, dict[str, Any]],
    cfg: DictConfig,
    input_dir: Path,
    output_dir: Path,
    force: bool,
    *,
    status_dir: Path | None = None,
    on_progress: Callable[[], None] | None = None,
) -> None:
    """测试路径：不启进程，顺序执行注入的 stage_runner 并写状态 sidecar。"""
    del payloads
    for clip_ids in clip_lists:
        for clip_id in clip_ids:
            marker = status_path(
                status_dir if status_dir is not None else output_dir, clip_id, role
            )
            if marker.is_file() and not force:
                continue
            try:
                extra = stage_runner(role, clip_id, cfg, input_dir, output_dir, force)
                status: dict[str, Any] = {
                    "clip_id": clip_id,
                    "stage": role,
                    "status": "ok",
                    "steps": {},
                }
                if isinstance(extra, dict):
                    status.update(extra)
            except Exception as exc:
                step, category = categorize_failure(exc)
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
            if on_progress is not None:
                on_progress()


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
    retry_ids: tuple[str, ...] = (),
    migrate_legacy: bool = False,
) -> list[dict[str, Any]]:
    """双角色池只负责调度，片段判定与持久化统一交生命周期模块。

    stage_runner 为无需 GPU 的执行依赖注入；生产路径使用 spawn 进程。
    migrate_legacy 仅导入旧状态，不执行任何媒体与文本摘要任务。
    """
    if force:
        raise ValueError(
            "不再支持 --force；核查后使用 --retry-clip，来源变更使用新输出目录"
        )
    in_dir = Path(
        input_dir if input_dir is not None else cfg.get("input_dir", "data/raw")
    )
    out_dir = Path(
        output_dir
        if output_dir is not None
        else cfg.get("output_dir", "data/processed")
    )
    n_video = int(
        video_workers if video_workers is not None else cfg.get("video_workers", 4)
    )
    n_audio = int(
        audio_workers if audio_workers is not None else cfg.get("audio_workers", 1)
    )
    limit = int(
        restart_limit
        if restart_limit is not None
        else cfg.get("worker_restart_limit", 2)
    )
    poll_seconds = float(cfg.get("progress_poll_seconds", 2))
    if n_video < 1 or n_audio < 1 or limit < 0 or poll_seconds <= 0:
        raise ValueError("worker 数及轮询间隔须为正，restart_limit 须非负")
    preprocessor = ClipPreprocessor(cfg)
    clips = preprocessor._scan_clips(in_dir)
    lifecycle = preprocessor.lifecycle(out_dir)
    wall_start = time.monotonic()
    restarts = 0
    with lifecycle.batch(clips, retry_ids=retry_ids, migrate_legacy=migrate_legacy):
        if migrate_legacy:
            return lifecycle.reports()
        pending = set(lifecycle.pending_ids())
        selected = {clip.clip_id: clip for clip in clips if clip.clip_id in pending}
        scheduled = {
            role: [cid for cid in selected if lifecycle.needs_stage(cid, role)]
            for role in ("video", "audio")
        }
        status_dir = out_dir / ".preprocess_worker_results" / uuid.uuid4().hex
        payloads = {cid: _clip_payload(clip) for cid, clip in selected.items()}
        cfg_dict = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
        cfg_dict["_worker_status_dir"] = str(status_dir)
        role_lists = [
            ("video", partition(scheduled["video"], n_video)),
            ("audio", partition(scheduled["audio"], n_audio)),
        ]
        received: set[tuple[str, str]] = set()
        submitted: set[str] = set()
        futures: dict[Future, str] = {}
        with ThreadPoolExecutor(max_workers=preprocessor._max_workers) as executor:

            def drain() -> None:
                for role, ids in scheduled.items():
                    for cid in ids:
                        if (cid, role) in received:
                            continue
                        result = read_status(status_dir, cid, role)
                        if result is not None:
                            lifecycle.record_stage(cid, role, result)
                            received.add((cid, role))
                for cid, clip in selected.items():
                    if cid not in submitted and lifecycle.ready_for_summary(cid):
                        futures[
                            executor.submit(preprocessor.execute_summary, clip, out_dir)
                        ] = cid
                        submitted.add(cid)
                for future in list(futures):
                    if future.done():
                        lifecycle.record_summary(futures.pop(future), future.result())

            drain()
            with tqdm(total=len(selected), desc="阶段级并行", unit="clip") as progress:
                if stage_runner is not None:
                    for role, clip_lists in role_lists:
                        _run_in_process(
                            stage_runner,
                            role,
                            clip_lists,
                            payloads,
                            cfg,
                            in_dir,
                            out_dir,
                            True,
                            status_dir=status_dir,
                            on_progress=drain,
                        )
                else:
                    context = multiprocessing.get_context("spawn")
                    _, restarts = _supervise(
                        role_lists,
                        payloads,
                        cfg_dict,
                        out_dir,
                        False,
                        limit,
                        poll_seconds,
                        progress,
                        context.Process,
                        on_progress=drain,
                        status_dir=status_dir,
                    )
                drain()
            for future in as_completed(futures):
                lifecycle.record_summary(futures[future], future.result())
        reports = lifecycle.reports()
        lifecycle.publish()
        from src.data.preprocess_lifecycle import read_batch

        result = read_batch(out_dir)
        unfinished = list(result.unfinished_ids)
        _atomic_write_json(
            out_dir / SPLIT_RUN_REPORT,
            {
                "mode": "split",
                "input_dir": str(in_dir),
                "output_dir": str(out_dir),
                "pending": len(selected),
                "video_workers": n_video,
                "audio_workers": n_audio,
                "restart_limit": limit,
                "restarts": restarts,
                "unfinished": unfinished,
                "wall_seconds": round(time.monotonic() - wall_start, 2),
                "succeeded": sum(r.get("status") == "ok" for r in reports),
                "failed": sum(r.get("status") != "ok" for r in reports),
            },
        )
        if unfinished_sink is not None:
            unfinished_sink.extend(unfinished)
    return reports
