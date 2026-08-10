"""视频切分器：PyAV 流拷贝 → {clip_id}/ 片段目录。

按 segments.json 清单将长源视频切成 {clip_id}/ 片段目录
（video.mp4 + transcript.txt + context.json），供 preprocess.py 消费。

消费契约（G-P1）：preprocess._scan_clips() 要求每个片段目录含
- video.mp4（带音轨，供 ASR 对齐）
- transcript.txt（UTF-8 非空）
- context.json（可选，含嵌套 character_overview）

源路径 2 层优先级（Q2/Q13）：段级 source > manifest 顶层 source_video。
相对路径相对 manifest 所在目录解析；源文件缺失在加载阶段 fail-fast（Q3）。

Usage:
    # CLI
    python -m src.data.video_splitter segments.json -o data/raw [--force]

    # Python API（便捷函数）
    from src.data.video_splitter import split_video
    reports = split_video("segments.json")

    # Python API（有状态类，复用配置）
    from src.data.video_splitter import VideoSplitter
    splitter = VideoSplitter(cfg.video_splitter)
    reports = splitter.run("segments.json", force=True)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 异常类
# ---------------------------------------------------------------------------


class VideoSplitError(Exception):
    """视频切分过程中不可恢复的错误。"""


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class SegmentInfo:
    """单个片段切割指令（Manifest 中一条 segment 的校验结果）。"""

    clip_id: str
    source_video: str
    start: float
    end: float
    transcript: str
    dialogue_context: str = ""
    character_overview: dict[str, object] | None = None


# ---------------------------------------------------------------------------
# 视频切分器
# ---------------------------------------------------------------------------


class VideoSplitter:
    """将长源视频按 segments.json 清单切成 {clip_id}/ 片段目录。"""

    def __init__(self, cfg: DictConfig) -> None:
        """存储配置并校验 clip_id_template。

        Args:
            cfg: pipeline video_splitter 配置节。
        """
        self._output_dir: Path = Path(cfg.output_dir)
        self._clip_id_template: str = cfg.clip_id_template

        # 决策3 模板校验（Q1/Q6 移除 cut_mode、Q2/Q13 移除默认源后仅剩此校验）
        if "{" not in self._clip_id_template:
            raise ValueError(
                f"clip_id_template 必须包含占位符: {self._clip_id_template}"
            )

    # ---- Manifest 解析 -------------------------------------------------------

    def load_manifest(self, manifest_path: str | Path) -> list[SegmentInfo]:
        """加载并校验 segments.json 清单。

        Args:
            manifest_path: segments.json 路径。

        Returns:
            SegmentInfo 列表（保持清单顺序）。

        Raises:
            VideoSplitError: 清单缺失/非法/源缺失（Q3 fail-fast）。
        """
        manifest_path = Path(manifest_path)
        if not manifest_path.is_file():
            raise VideoSplitError(f"manifest 文件不存在: {manifest_path}")

        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_dir = manifest_path.parent

        segments = raw.get("segments")
        if not segments:
            raise VideoSplitError("manifest 缺少非空的 segments 列表")

        top_source = raw.get("source_video")

        result: list[SegmentInfo] = []
        for idx, seg in enumerate(segments):
            result.append(self._validate_segment(seg, manifest_dir, top_source, idx))

        # Q12: 重复 clip_id 报错（含 auto 与显式冲突）
        self._check_duplicate_clip_ids(result)
        # Q5: 重叠仅 warning
        self._check_overlaps(result)

        logger.info(f"manifest 加载完成: {len(result)} 个片段")
        return result

    def _validate_segment(
        self,
        raw: dict[str, object],
        manifest_dir: Path,
        top_source: str | None,
        idx: int,
    ) -> SegmentInfo:
        """校验单条 segment 并解析为 SegmentInfo。

        源路径 2 层优先级（Q13）：段级 source > manifest 顶层 source_video。
        相对路径相对 manifest 所在目录解析；源文件缺失在此 fail-fast（Q3）。

        Args:
            raw: manifest 中一条 segment。
            manifest_dir: manifest 所在目录（相对路径解析基准）。
            top_source: manifest 顶层 source_video。
            idx: 段序号（0 起，用于自动 clip_id 与报错定位）。

        Raises:
            VideoSplitError: 时间区间/台词/角色概述/源缺失非法。
        """
        if not isinstance(raw, dict):
            raise VideoSplitError(f"第 {idx} 个片段必须是对象")

        start = raw.get("start")
        end = raw.get("end")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            raise VideoSplitError(f"第 {idx} 个片段时间区间非法")
        if start < 0 or end <= start:
            raise VideoSplitError(f"第 {idx} 个片段时间区间非法")

        transcript = raw.get("transcript", "")
        if not isinstance(transcript, str) or not transcript.strip():
            raise VideoSplitError(f"第 {idx} 个片段台词文本不能为空")

        character_overview = raw.get("character_overview")
        if character_overview is not None and not isinstance(character_overview, dict):
            raise VideoSplitError(f"第 {idx} 个片段 character_overview 必须为嵌套对象")

        dialogue_context = raw.get("dialogue_context", "")
        if not isinstance(dialogue_context, str):
            dialogue_context = str(dialogue_context)

        # 源路径 2 层优先级（Q13）
        source_raw = raw.get("source")
        source_str = source_raw if isinstance(source_raw, str) else top_source
        if not source_str:
            raise VideoSplitError(
                f"第 {idx} 个片段缺少源视频（段级 source 与顶层 source_video 均为空）"
            )

        source_path = Path(source_str)
        if not source_path.is_absolute():
            source_path = manifest_dir / source_path
        # Q3: 源文件存在性 fail-fast
        if not source_path.is_file():
            raise VideoSplitError(f"源视频文件不存在: {source_path}")

        clip_id_raw = raw.get("clip_id")
        if isinstance(clip_id_raw, str) and clip_id_raw:
            clip_id = clip_id_raw
        else:
            clip_id = self._auto_clip_id(idx + 1)

        return SegmentInfo(
            clip_id=clip_id,
            source_video=str(source_path),
            start=float(start),
            end=float(end),
            transcript=transcript.strip(),
            dialogue_context=dialogue_context,
            character_overview=character_overview,  # type: ignore[arg-type]
        )

    def _auto_clip_id(self, n: int) -> str:
        """按模板生成缺省 clip_id（n 从 1 起，决策3）。"""
        return self._clip_id_template.format(n)

    def _check_duplicate_clip_ids(self, segments: list[SegmentInfo]) -> None:
        """检测重复 clip_id，报错（Q12，含 auto 与显式冲突）。"""
        seen: set[str] = set()
        for seg in segments:
            if seg.clip_id in seen:
                raise VideoSplitError(f"重复的 clip_id: {seg.clip_id}")
            seen.add(seg.clip_id)

    def _check_overlaps(self, segments: list[SegmentInfo]) -> None:
        """检测片段重叠，仅 warning（Q5，重叠区间不报错）。"""
        ordered = sorted(segments, key=lambda s: (s.start, s.end))
        for prev, cur in zip(ordered, ordered[1:]):
            if cur.start < prev.end:
                logger.warning(
                    f"片段重叠: {cur.clip_id}[{cur.start:.3f},{cur.end:.3f}) 与 "
                    f"{prev.clip_id}[{prev.start:.3f},{prev.end:.3f}) 重叠 "
                    f"({prev.end - cur.start:.3f}s)"
                )

    # ---- 容器助手 -----------------------------------------------------------

    @staticmethod
    def _open_source(source: str) -> tuple[Any, Any, Any]:
        """打开源视频，返回 (container, video_stream, audio_stream)。

        - 惰性 import av（Q11，mock 打真实 av 模块属性）
        - 无视频流 → VideoSplitError
        - 多音轨固定 streams.audio[0]（Q7）
        """
        import av

        if not os.path.isfile(source):
            raise VideoSplitError(f"源视频文件不存在: {source}")

        container = av.open(source)
        streams = container.streams
        if not streams.video:
            container.close()
            raise VideoSplitError(f"源视频无视频流: {source}")

        video = streams.video[0]
        audio = streams.audio[0] if streams.audio else None
        return container, video, audio

    @staticmethod
    def _duration_seconds(container: Any) -> float | None:
        """返回容器时长（秒），兼容 PyAV 新旧版本单位。

        新版 duration 为秒（int/Fraction），旧版为 AV_TIME_BASE 微秒。
        None 表示未知时长，由调用方跳过时长校验。
        """
        duration = container.duration
        if duration is None:
            return None
        if isinstance(duration, int):
            return duration / 1_000_000
        return float(duration)

    def _validate_range(self, segment: SegmentInfo, duration_sec: float | None) -> None:
        """校验 segment.end 未超源视频时长。

        duration_sec 为 None（时长未知）时跳过校验。
        """
        if duration_sec is None:
            logger.warning(f"{segment.clip_id}: 源视频时长未知，跳过区间越界校验")
            return
        if segment.end > duration_sec:
            raise VideoSplitError(
                f"{segment.clip_id}: 时间区间 "
                f"[start={segment.start}, end={segment.end}] "
                f"超出源视频时长 {duration_sec:.3f}s"
            )

    def _verify_output(self, output_path: str | Path) -> None:
        """重开输出文件校验 ≥1 视频帧（Q9，不解码）。

        兜住 mp4 muxer 陷阱（AAC priming、B 帧负 pts）与 seek 退化。
        """
        import av

        try:
            container = av.open(str(output_path))
        except Exception as e:
            raise VideoSplitError(f"输出文件无法打开: {output_path}: {e}") from e
        try:
            video_streams = container.streams.video
            frames = video_streams[0].frames if video_streams else 0
            if frames <= 0:
                raise VideoSplitError(f"输出文件无视频帧: {output_path}")
        finally:
            container.close()

    # ---- 切割 ---------------------------------------------------------------

    def _cut_stream_copy(self, segment: SegmentInfo, output_path: Path) -> None:
        """Stream copy 切分（唯一模式，决策2/Q1，无分派）。

        视频不做下界过滤（保留 keyframe 前卷帧，保证输出首个包是 keyframe）；
        音频做下界过滤（精确从 start 起）。双流各自 done 标志越右界即终止，
        无包越界时 demux() 自然到 EOF。
        """
        import av

        in_c, video, audio = self._open_source(segment.source_video)
        try:
            self._validate_range(segment, self._duration_seconds(in_c))
            # 决策2：向后定位到 start 前最近 keyframe
            in_c.seek(
                int(segment.start / video.time_base),
                stream=video,
                backward=True,
                any_frame=False,
            )

            if audio is None:
                logger.warning(
                    f"{segment.clip_id}: 源视频无音轨，产出无声视频"
                    f"（下游 _extract_audio 会失败，属预期）"
                )

            out_c: Any = av.open(str(output_path), "w", format="mp4")
            try:
                out_video = out_c.add_stream(template=video)
                out_audio = out_c.add_stream(template=audio) if audio else None

                video_done = False
                audio_done = False
                for packet in in_c.demux():
                    if packet.dts is None:
                        continue  # mkv 首包等无 dts 情形，跳过避免崩溃
                    t = packet.dts * packet.stream.time_base  # 秒
                    if packet.stream.type == "video":
                        if t > segment.end:
                            video_done = True
                            continue
                        packet.stream = out_video
                        out_c.mux(packet)
                    elif packet.stream.type == "audio" and out_audio is not None:
                        if t < segment.start:
                            continue  # 音频帧级精确起点
                        if t > segment.end:
                            audio_done = True
                            continue
                        packet.stream = out_audio
                        out_c.mux(packet)
                    if video_done and audio_done:
                        break
            finally:
                out_c.close()
        finally:
            in_c.close()

        self._verify_output(output_path)

    # ---- 单片段 -------------------------------------------------------------

    def _write_transcript(self, clip_dir: Path, segment: SegmentInfo) -> Path:
        """写入 transcript.txt（UTF-8 非空，消费契约）。"""
        path = clip_dir / "transcript.txt"
        path.write_text(segment.transcript, encoding="utf-8")
        return path

    def _write_context(self, clip_dir: Path, segment: SegmentInfo) -> Path | None:
        """写入 context.json（可选；全空则不写，G-P5）。

        character_overview 原样嵌套 dict 写出（不做 json.dumps，
        preprocess 内部自行 json.dumps 序列化）。
        """
        if not segment.dialogue_context and not segment.character_overview:
            return None

        payload: dict[str, object] = {"dialogue_context": segment.dialogue_context}
        if segment.character_overview is not None:
            payload["character_overview"] = segment.character_overview

        path = clip_dir / "context.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def _cleanup_partial(clip_dir: Path) -> None:
        """best-effort 清理片段目录中的部分产物（Q4）。"""
        for name in ("video.mp4", "transcript.txt", "context.json"):
            path = clip_dir / name
            try:
                if path.is_file():
                    path.unlink()
            except OSError:
                logger.warning(f"{clip_dir.name}: 清理部分产物失败: {path}")

    def _process_one(self, segment: SegmentInfo, force: bool) -> dict[str, Any]:
        """处理单个片段：skip 判定 → mkdir → 切分 → 写契约文件 → 报告。

        返回 report dict：
        - {"status": "skipped"}（video.mp4+transcript.txt 已存在且非 force，B2-13/Q4）
        - {"status": "ok", "clip_id", "video", "transcript", ...}
        - {"status": "error", "clip_id", "error"}（异常不中断批量，B2-12/Q4 清理）

        Args:
            segment: 片段切割指令。
            force: 覆盖已存在的完整产物。
        """
        clip_dir = self._output_dir / segment.clip_id

        # B2-13/Q4: skip 基准 = video.mp4 + transcript.txt 都存在（契约完整性）
        if (
            (clip_dir / "video.mp4").is_file()
            and (clip_dir / "transcript.txt").is_file()
            and not force
        ):
            logger.info(f"{segment.clip_id}: 已存在完整产物，跳过（使用 --force 覆盖）")
            return {"status": "skipped", "clip_id": segment.clip_id}

        clip_dir.mkdir(parents=True, exist_ok=True)

        try:
            self._cut_stream_copy(segment, clip_dir / "video.mp4")
            transcript_path = self._write_transcript(clip_dir, segment)
            context_path = self._write_context(clip_dir, segment)

            report: dict[str, Any] = {
                "status": "ok",
                "clip_id": segment.clip_id,
                "video": str(clip_dir / "video.mp4"),
                "transcript": str(transcript_path),
            }
            if context_path is not None:
                report["context"] = str(context_path)
            logger.info(f"{segment.clip_id}: 切分完成")
            return report
        except Exception as e:
            logger.exception(f"{segment.clip_id}: 切分失败，清理部分产物")
            self._cleanup_partial(clip_dir)
            return {
                "status": "error",
                "clip_id": segment.clip_id,
                "error": str(e),
            }

    # ---- 主编排 -------------------------------------------------------------

    def run(
        self, manifest_path: str | Path, force: bool = False
    ) -> list[dict[str, Any]]:
        """主编排：加载 manifest → 逐片段切分，错误隔离（B2-12）。

        Args:
            manifest_path: segments.json 路径。
            force: 覆盖已存在的完整产物（B2-13）。

        Returns:
            片段报告列表（status ∈ ok/skipped/error），保持清单顺序。
        """
        segments = self.load_manifest(manifest_path)
        reports: list[dict[str, Any]] = []
        for segment in segments:
            reports.append(self._process_one(segment, force))
        return reports


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def split_video(
    manifest_path: str | Path,
    cfg: DictConfig | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """切分长源视频为片段目录（无状态便捷函数）。

    Args:
        manifest_path: segments.json 路径。
        cfg: 管线配置。None 时从 configs/pipeline/default.yaml 加载（B2-3）。
        force: 覆盖已存在的完整产物（B2-13）。

    Returns:
        片段报告列表。
    """
    if cfg is None:
        cfg = cast(DictConfig, OmegaConf.load("configs/pipeline/default.yaml"))
    return VideoSplitter(cfg.video_splitter).run(manifest_path, force=force)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI 入口（argparse，G9: CLI 参数覆盖 YAML 默认值）。"""
    parser = argparse.ArgumentParser(
        description="按 segments.json 清单切分长源视频为 {clip_id}/ 片段目录",
    )
    parser.add_argument("manifest", help="segments.json 清单路径")
    parser.add_argument(
        "-o", "--output_dir", default=None, help="输出根目录（默认: data/raw）"
    )
    parser.add_argument(
        "--clip_id_template", default=None, help="缺省 clip_id 生成模板"
    )
    parser.add_argument(
        "--cfg",
        default="configs/pipeline/default.yaml",
        help="管线配置文件路径",
    )
    parser.add_argument(
        "--force", action="store_true", help="覆盖已存在的完整产物（B2-13）"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # G9: 加载 YAML，CLI 参数覆盖（None 不覆盖）
    cfg_path = args.cfg
    if not os.path.isfile(cfg_path):
        print(f"错误: 配置文件不存在: {cfg_path}", file=sys.stderr)
        sys.exit(1)

    cfg = OmegaConf.load(cfg_path)
    cfg_dict: dict[str, object] = OmegaConf.to_container(  # type: ignore[assignment]
        cfg.video_splitter, resolve=True
    )

    cli_overrides = {
        "output_dir": args.output_dir,
        "clip_id_template": args.clip_id_template,
    }
    cfg_dict.update({k: v for k, v in cli_overrides.items() if v is not None})
    final_cfg = cast(DictConfig, OmegaConf.create(cfg_dict))

    try:
        reports = VideoSplitter(final_cfg).run(args.manifest, force=args.force)
    except VideoSplitError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)

    ok = sum(1 for r in reports if r["status"] == "ok")
    err = sum(1 for r in reports if r["status"] == "error")
    skip = sum(1 for r in reports if r["status"] == "skipped")
    print(f"完成: {ok} 成功, {err} 失败, {skip} 跳过")


if __name__ == "__main__":
    main()
