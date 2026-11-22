"""预处理产物体检：校验 data/processed/{批次}/ 下 Blendshape .npy 与配套文件的契约。

校验项（片段级）：
  1. 产物齐备：`_blendshape.npy` / `_vocals.wav` / `_alignment.json` / `_summary.json`
  2. Blendshape 格式：`(T, 52)`、float32、无 NaN/Inf、值域 [0, 1]
  3. Blendshape 帧数 T == video_status.stats.total_frames（同一次提取的口径自洽）
  4. Blendshape 帧数 T ≈ vocals.wav 时长 × 30fps（跨链路独立一致性，容差默认 3 帧）
  5. 时间对齐信号：字段齐全、时间单调不减、落在 [0, 时长] 内、词数 == word_count
  6. 文本摘要：emotion / traits / context 三字段齐备
  7. 阶段证据：通过生命周期模块查询 video / audio 结果
  8. 统计告警：全零帧（无人脸填充）与相邻帧完全一致的冻结帧占比
  9. 生命周期查询：仅确认预处理成功的片段可通过，历史结果须显式迁移
  10. 可选：若已跑 feature_extract，则校验 `_codes.npy` 为 (T//3,) int64、值域 [0, K)

Usage:
    python scripts/check_processed.py data/processed/B1
    python scripts/check_processed.py data/processed/ --jobs 8
    python scripts/check_processed.py data/processed/B5 --json /tmp/check_b5.json

退出码：0 = 无 ERROR；1 = 存在 ERROR。WARN 只计数、不影响退出码。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.preprocess_lifecycle import LifecycleError, read_results  # noqa: E402

logger = logging.getLogger("check_processed")

#: Blendshape 维度（arkit_52）
BLENDSHAPE_DIM = 52
#: 预处理目标帧率（configs/pipeline/default.yaml: target_fps）
TARGET_FPS = 30
#: 片段六件套（后缀 → 是否必需）
REQUIRED_SUFFIXES = (
    "_blendshape.npy",
    "_vocals.wav",
    "_alignment.json",
    "_summary.json",
)
#: 文本摘要必需字段
SUMMARY_KEYS = frozenset({"emotion", "traits", "context"})
#: 时间对齐信号必需字段
ALIGNMENT_KEYS = frozenset({"text", "start", "end", "score"})
#: VQ-VAE 码本大小（GLOSSARY.md：K=512）
CODEBOOK_SIZE = 512


@dataclass
class ClipReport:
    """单个片段的体检结果。"""

    clip_id: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    frames: int = 0
    zero_rows: int = 0
    frozen_rows: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def _iter_clip_dirs(paths: list[Path]) -> list[Path]:
    """收集片段目录（含 `*_blendshape.npy` 的目录）。"""
    clips: list[Path] = []
    for path in paths:
        if not path.is_dir():
            raise NotADirectoryError(f"路径不存在或不是目录: {path}")
        if any(path.glob("*_blendshape.npy")):
            clips.append(path)
        else:  # 批次根目录 → 下探一层
            clips.extend(
                sorted(
                    p
                    for p in path.iterdir()
                    if p.is_dir() and not p.name.startswith(".")
                )
            )
    return clips


def _load_preprocess_results(
    clips: list[Path],
) -> tuple[dict[Path, str], dict[Path, dict[str, Any]]]:
    """通过模块查询结果；不可用状态不放行，也不触发旧数据迁移。"""
    errors: dict[Path, str] = {}
    stages: dict[Path, dict[str, Any]] = {}
    batches = {}
    for clip in clips:
        root = clip.parent
        if root not in batches:
            try:
                batches[root] = read_results(root)
            except LifecycleError as exc:
                batches[root] = str(exc)
        batch = batches[root]
        if isinstance(batch, str):
            errors[clip] = f"预处理结果不可确认: {batch}"
            continue
        result = batch.get(clip.name)
        if result is None:
            errors[clip] = "预处理结果不可确认: 片段没有持久化记录"
            continue
        stages[clip] = result.stages
        if result.outcome != "success":
            detail = "; ".join(str(issue.get("message", "")) for issue in result.issues)
            errors[clip] = f"预处理结果 {result.outcome}: {detail}"
    return errors, stages


def _check_blendshape(clip_dir: Path, clip_id: str, report: ClipReport) -> None:
    """校验 Blendshape .npy 的结构契约与数值域。"""
    path = clip_dir / f"{clip_id}_blendshape.npy"
    if not path.is_file():
        return
    try:
        blend = np.load(path)
    except Exception as exc:  # 半截文件 / 非 .npy 内容
        report.errors.append(f"blendshape 无法读取（可能写入未完成）: {exc}")
        return

    if blend.ndim != 2 or blend.shape[1] != BLENDSHAPE_DIM:
        report.errors.append(
            f"blendshape 形状 {blend.shape}，期望 (T, {BLENDSHAPE_DIM})"
        )
        return
    if blend.dtype != np.float32:
        report.errors.append(f"blendshape dtype {blend.dtype}，期望 float32")
    if blend.shape[0] == 0:
        report.errors.append("blendshape 帧数为 0")
        return

    report.frames = int(blend.shape[0])
    if not np.isfinite(blend).all():
        nan_rows = int((~np.isfinite(blend)).any(axis=1).sum())
        report.errors.append(f"blendshape 含 NaN/Inf（{nan_rows} 帧）")
    if blend.min() < -1e-6 or blend.max() > 1.0 + 1e-6:
        report.errors.append(
            f"blendshape 值域 [{blend.min():.4f}, {blend.max():.4f}] 越出 [0, 1]"
        )

    report.zero_rows = int((np.abs(blend) < 1e-6).all(axis=1).sum())
    if blend.shape[0] > 1:
        report.frozen_rows = int(
            (np.abs(np.diff(blend, axis=0)).max(axis=1) < 1e-7).sum()
        )
    if report.zero_rows:
        report.warnings.append(
            f"全零帧 {report.zero_rows}/{report.frames}（无人脸插值填充）"
        )
    if report.frames > 1 and report.frozen_rows / (report.frames - 1) > 0.05:
        report.warnings.append(
            f"冻结帧 {report.frozen_rows}/{report.frames - 1}（相邻完全相同）"
        )


def _check_video_status(
    clip_dir: Path, clip_id: str, report: ClipReport, payload: dict[str, Any]
) -> None:
    """校验生命周期模块返回的视频阶段证据与实际产物的帧数口径。"""
    status = payload["video_status"]
    if status.get("status") != "ok":
        report.errors.append(
            f"video_status = {status.get('status')}（{status.get('error')}）"
        )
        return
    stats = status.get("stats") or {}
    total = stats.get("total_frames")
    if isinstance(total, int) and report.frames and total != report.frames:
        report.errors.append(
            f"帧数不一致: .npy T={report.frames} vs video_status.total_frames={total}"
        )
    valid = stats.get("valid_frames")
    ratio: Any = stats.get("valid_frame_ratio")
    if (
        isinstance(total, int)
        and isinstance(valid, int)
        and isinstance(ratio, (int, float))
        and total > 0
    ):
        if abs(valid / total - float(ratio)) > 1e-9:
            report.warnings.append("video_status.valid_frame_ratio 与 valid/total 不符")


def _check_vocals(
    clip_dir: Path, clip_id: str, report: ClipReport, frame_tolerance: int
) -> None:
    """校验人声音轨：采样率/声道 + 时长与 Blendshape 帧数的独立一致性。"""
    path = clip_dir / f"{clip_id}_vocals.wav"
    if not path.is_file():
        return
    try:
        with wave.open(str(path)) as handle:
            rate = handle.getframerate()
            channels = handle.getnchannels()
            duration = handle.getnframes() / rate
    except Exception as exc:
        report.errors.append(f"vocals.wav 无法读取: {exc}")
        return

    if rate != 16000 or channels != 1:
        report.errors.append(
            f"vocals.wav 为 {rate}Hz/{channels}ch，期望 16000Hz/单声道"
        )
    if not report.frames:
        return
    expected = duration * TARGET_FPS
    if abs(report.frames - expected) > frame_tolerance:
        report.errors.append(
            f"帧数与音频时长不符: T={report.frames} vs 时长{duration:.3f}s×"
            f"{TARGET_FPS}fps={expected:.2f}（容差 {frame_tolerance} 帧）"
        )


def _check_alignment(
    clip_dir: Path, clip_id: str, report: ClipReport, payload: dict[str, Any]
) -> None:
    """校验时间对齐信号：字段、单调性、越界、词数与 word_count 一致。"""
    path = clip_dir / f"{clip_id}_alignment.json"
    if not path.is_file():
        return
    words = payload["alignment"]
    audio_status = payload.get("audio_status") or {}
    duration = payload["duration"]

    if not isinstance(words, list) or not words:
        report.errors.append("时间对齐信号为空")
        return
    for index, word in enumerate(words):
        if not isinstance(word, dict) or set(word) != ALIGNMENT_KEYS:
            report.errors.append(f"时间对齐信号第 {index} 项字段异常: {word!r:.80}")
            return

    starts = [float(w["start"]) for w in words]
    ends = [float(w["end"]) for w in words]
    if any(b < a - 1e-6 for a, b in zip(starts, starts[1:])):
        report.errors.append("时间对齐信号 start 非单调不减")
    if any(end < start - 1e-6 for start, end in zip(starts, ends)):
        report.errors.append("时间对齐信号存在 end < start 的词")
    if duration and max(ends) > duration + 0.2:
        report.errors.append(
            f"时间对齐信号末尾 {max(ends):.3f}s 超出音频时长 {duration:.3f}s"
        )
    word_count = audio_status.get("word_count")
    if isinstance(word_count, int) and word_count != len(words):
        report.errors.append(
            f"词数不一致: alignment={len(words)} vs audio_status.word_count={word_count}"
        )


def _check_summary(clip_dir: Path, clip_id: str, report: ClipReport) -> None:
    """校验文本摘要三字段齐备。"""
    path = clip_dir / f"{clip_id}_summary.json"
    if not path.is_file():
        return
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        report.errors.append(f"summary.json 无法解析: {exc}")
        return
    if not isinstance(summary, dict) or set(summary) != SUMMARY_KEYS:
        report.errors.append(
            f"文本摘要字段异常: {sorted(summary) if isinstance(summary, dict) else summary!r:.80}"
        )


def _check_codes(clip_dir: Path, clip_id: str, report: ClipReport) -> None:
    """可选校验特征提取产物 `_codes.npy`（未跑 feature_extract 时跳过）。"""
    path = clip_dir / f"{clip_id}_codes.npy"
    if not path.is_file() or not report.frames:
        return
    try:
        codes = np.load(path)
    except Exception as exc:
        report.errors.append(f"离散码无法读取: {exc}")
        return
    expected = report.frames // 3  # 3 帧/码，T 非 3 倍数截尾（B3-30）
    if codes.ndim != 1:
        report.errors.append(f"离散码形状 {codes.shape}，期望 ({expected},) 一维")
        return
    if codes.shape[0] != expected:
        report.errors.append(
            f"离散码长度 {codes.shape[0]} != T//3 = {expected}（T={report.frames}）"
        )
    if not np.issubdtype(codes.dtype, np.integer):
        report.errors.append(f"离散码 dtype {codes.dtype}，期望 int64")
    elif codes.size and (codes.min() < 0 or codes.max() >= CODEBOOK_SIZE):
        report.errors.append(
            f"离散码取值 [{codes.min()}, {codes.max()}] 越出 [0, {CODEBOOK_SIZE})"
        )


def check_clip(
    clip_dir: Path,
    frame_tolerance: int,
    stages: dict[str, Any] | None = None,
) -> ClipReport:
    """对单个片段目录执行全部体检项。"""
    clip_id = clip_dir.name
    report = ClipReport(clip_id=clip_id)

    missing = [
        suffix
        for suffix in REQUIRED_SUFFIXES
        if not (clip_dir / f"{clip_id}{suffix}").is_file()
    ]
    if missing:
        report.errors.append(f"缺文件: {', '.join(missing)}")

    payload: dict[str, Any] = {}
    for key, suffix in (
        ("alignment", "_alignment.json"),
        ("summary", "_summary.json"),
    ):
        path = clip_dir / f"{clip_id}{suffix}"
        if not path.is_file():
            continue
        try:
            payload[key] = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            report.errors.append(f"{suffix} 无法解析: {exc}")

    if stages is not None:
        payload["video_status"] = stages.get("video", {})
        payload["audio_status"] = stages.get("audio", {})

    payload["duration"] = 0.0
    vocals = clip_dir / f"{clip_id}_vocals.wav"
    if vocals.is_file():
        try:
            with wave.open(str(vocals)) as handle:
                payload["duration"] = handle.getnframes() / handle.getframerate()
        except Exception:
            payload["duration"] = 0.0

    audio_status = payload.get("audio_status")
    if isinstance(audio_status, dict) and audio_status.get("status") != "ok":
        report.errors.append(f"audio_status = {audio_status.get('status')}")

    _check_blendshape(clip_dir, clip_id, report)
    if isinstance(payload.get("video_status"), dict):
        _check_video_status(clip_dir, clip_id, report, payload)
    _check_vocals(clip_dir, clip_id, report, frame_tolerance)
    if "alignment" in payload:
        _check_alignment(clip_dir, clip_id, report, payload)
    _check_summary(clip_dir, clip_id, report)
    _check_codes(clip_dir, clip_id, report)
    return report


def run(paths: list[Path], jobs: int, frame_tolerance: int) -> list[ClipReport]:
    """并发体检全部片段目录。"""
    clips = _iter_clip_dirs(paths)
    errors, stages = _load_preprocess_results(clips)
    logger.info("待体检片段: %d 个（jobs=%d）", len(clips), jobs)

    def inspect(clip: Path) -> ClipReport:
        report = check_clip(clip, frame_tolerance, stages.get(clip))
        if clip in errors:
            report.errors.insert(0, errors[clip])
        return report

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        reports = list(pool.map(inspect, clips))
    return reports


def _summarize(reports: list[ClipReport]) -> None:
    """打印汇总与失败样例。"""
    failed = [r for r in reports if not r.ok]
    warned = [r for r in reports if r.ok and r.warnings]
    total_frames = sum(r.frames for r in reports)
    zero_rows = sum(r.zero_rows for r in reports)
    frozen_rows = sum(r.frozen_rows for r in reports)

    print(
        f"\n片段总数: {len(reports)}｜通过: {len(reports) - len(failed)}｜"
        f"ERROR: {len(failed)}｜WARN: {len(warned)}"
    )
    print(
        f"总帧数: {total_frames}（≈{total_frames / TARGET_FPS / 3600:.2f} h @ "
        f"{TARGET_FPS}fps）"
    )
    print(
        f"全零帧: {zero_rows}（{zero_rows / max(total_frames, 1):.4%}）｜"
        f"冻结帧: {frozen_rows}"
    )

    if failed:
        print("\nERROR 样例（最多 20 条）:")
        for report in failed[:20]:
            print(f"  {report.clip_id}: {'; '.join(report.errors)}")
    if warned:
        print("\nWARN 样例（最多 5 条）:")
        for report in warned[:5]:
            print(f"  {report.clip_id}: {'; '.join(report.warnings)}")


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="校验预处理产物（Blendshape .npy 及配套文件）",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="批次目录（如 data/processed/B5）或片段目录",
    )
    parser.add_argument("--jobs", type=int, default=8, help="并发线程数（默认 8）")
    parser.add_argument(
        "--frame-tolerance",
        type=int,
        default=3,
        help="T 与音频时长×30fps 的允许偏差帧数（默认 3）",
    )
    parser.add_argument("--json", dest="json_path", help="把体检结果写入 JSON 文件")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    reports = run([Path(p) for p in args.paths], args.jobs, args.frame_tolerance)
    _summarize(reports)

    if args.json_path:
        payload = {
            "total": len(reports),
            "failed": sum(1 for r in reports if not r.ok),
            "warned": sum(1 for r in reports if r.ok and r.warnings),
            "clips": [
                {
                    "clip_id": r.clip_id,
                    "status": "error" if r.errors else ("warn" if r.warnings else "ok"),
                    "frames": r.frames,
                    "errors": r.errors,
                    "warnings": r.warnings,
                }
                for r in reports
            ],
        }
        Path(args.json_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("体检报告已写入: %s", args.json_path)

    if any(not r.ok for r in reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
