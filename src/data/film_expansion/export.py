"""精确媒体编码、实际解码核验与可恢复的本地发布。"""

from __future__ import annotations

import fcntl
import math
import os
import shutil
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import av
from omegaconf import DictConfig

from src.data.contracts import CONTRACT_VERSION, validate_raw_clip

from .audio import probe
from .records import digest, file_digest, read_json, safe_id, write_json


def encode(
    source: Path,
    target: Path,
    spec: dict[str, Any],
    cfg: DictConfig,
    *,
    crop: bool = True,
) -> None:
    """重编码原片音轨与指定画面，不使用分离音轨。"""
    start, end = float(spec["start"]), float(spec["end"])
    if not math.isfinite(start + end) or start < 0 or end <= start:
        raise ValueError("无效切片范围")
    target.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-ss",
        str(start),
        "-i",
        str(source),
        "-t",
        str(end - start),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
    ]
    if crop:
        box = spec["crop_box"]
        if (
            len(box) != 4
            or not all(math.isfinite(float(v)) for v in box)
            or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
        ):
            raise ValueError("无效裁剪框")
        x, y, right, bottom = box
        args += [
            "-vf",
            f"crop=w=trunc(iw*{right - x}/2)*2:h=trunc(ih*{bottom - y}/2)*2:x=trunc(iw*{x}/2)*2:y=trunc(ih*{y}/2)*2",
        ]
    args += [
        "-threads",
        str(cfg.cpu_workers),
        "-c:v",
        "libx264",
        "-crf",
        str(cfg.crf),
        "-preset",
        str(cfg.preset),
        "-pix_fmt",
        "yuv420p",
        "-fps_mode",
        "passthrough",
        "-c:a",
        "aac",
        "-b:a",
        str(cfg.audio_bitrate),
        "-movflags",
        "+faststart",
        str(target),
    ]
    subprocess.run(args, check=True, timeout=float(cfg.media_timeout))


def review_preview(
    source: Path,
    target: Path,
    spec: dict[str, Any],
    cfg: DictConfig,
    cache: Path,
    source_sha: str,
    *,
    crop: bool = False,
) -> None:
    """按原片、范围、裁剪框及编码配置缓存并原子发布复核媒体。"""
    encoding = [
        "original-preview-v1",
        source_sha,
        spec["start"],
        spec["end"],
        cfg.cpu_workers,
        cfg.crf,
        cfg.preset,
        cfg.audio_bitrate,
    ]
    if crop:
        encoding[0] = "crop-preview-v1"
        encoding.append(spec["crop_box"])
    key = digest(encoding)
    cache.mkdir(parents=True, exist_ok=True)
    master = cache / f"{key}.mp4"
    checksum = cache / f"{key}.json"
    if (
        not master.is_file()
        or not checksum.is_file()
        or read_json(checksum) != file_digest(master)
    ):
        temporary = cache / f".{uuid.uuid4().hex}.mp4"
        try:
            encode(source, temporary, spec, cfg, crop=crop)
            os.replace(temporary, master)
            write_json(checksum, file_digest(master))
        finally:
            temporary.unlink(missing_ok=True)
    if target.is_file() and target.samefile(master):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(f".{uuid.uuid4().hex}.mp4")
    try:
        try:
            os.link(master, staged)
        except OSError:
            shutil.copyfile(master, staged)
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def validate_media(path: Path, spec: dict[str, Any], cfg: DictConfig) -> dict[str, Any]:
    """完整解码确认流、实际时间范围与同步，不仅看进程成功。"""
    info = probe(path, float(cfg.probe_timeout))
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio = next(s for s in info["streams"] if s["codec_type"] == "audio")
    if video["codec_name"] != "h264" or audio["codec_name"] != "aac":
        raise ValueError("媒体编码不符合交付要求")
    bounds: dict[str, list[float]] = {}
    counts = {}
    for kind in ("video", "audio"):
        times = []
        with av.open(str(path)) as container:
            stream = next(s for s in container.streams if s.type == kind)
            for decoded in container.decode(stream):
                if not isinstance(decoded, (av.VideoFrame, av.AudioFrame)):
                    raise ValueError("未知解码帧类型")
                frame = decoded
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("解码帧缺少时间坐标")
                time = float(frame.pts * frame.time_base)
                duration = (
                    frame.samples / frame.sample_rate
                    if isinstance(frame, av.AudioFrame)
                    else float(frame.duration * frame.time_base)
                    if frame.duration
                    else 1
                    / float(video["avg_frame_rate"].split("/")[0])
                    * float(video["avg_frame_rate"].split("/")[1])
                )
                times.append((time, time + duration))
        if not times:
            raise ValueError(f"媒体没有可解码的 {kind}")
        bounds[kind] = [min(t[0] for t in times), max(t[1] for t in times)]
        counts[kind] = len(times)
    actual = bounds["audio"][1] - bounds["audio"][0]
    expected = spec["end"] - spec["start"]
    tolerance = float(cfg.sync_tolerance)
    if not float(cfg.min_duration) <= actual <= float(cfg.max_duration):
        raise ValueError(f"实际音频长度越界: {actual}")
    if abs(actual - expected) > tolerance or any(
        abs(bounds["audio"][side] - bounds["video"][side]) > tolerance
        for side in (0, 1)
    ):
        raise ValueError(f"实际边界/音画同步不符: {bounds}")
    return {
        "bounds": bounds,
        "frames": counts,
        "audio_duration": actual,
        "sha256": file_digest(path),
        "width": video["width"],
        "height": video["height"],
    }


class Publisher:
    """raw 与有效清单一起推进，日志使多次重命名可恢复。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal = root / ".publishing.json"

    def recover(self) -> None:
        """完成已准备且验证的事务，不把中断当成已发布。"""
        if not self.journal.exists():
            return
        transaction = read_json(self.journal)
        for key in ("prepared", "history"):
            location = (self.root / transaction[key]).resolve()
            if (
                not location.is_relative_to(self.root.resolve())
                or location == self.root.resolve()
            ):
                raise ValueError("无效发布事务路径")
        prepared = self.root / transaction["prepared"]
        history = self.root / transaction["history"]
        raw = self.root / "raw"
        if (prepared / "raw").exists():
            if raw.exists():
                history.parent.mkdir(parents=True, exist_ok=True)
                if history.exists():
                    raise RuntimeError("发布历史目录冲突，需要检查事务记录")
                os.replace(raw, history)
            os.replace(prepared / "raw", raw)
        if (prepared / "manifest.json").exists():
            os.replace(prepared / "manifest.json", self.root / "manifest.json")
        if not (self.root / "manifest.json").exists() or not raw.exists():
            raise RuntimeError("发布事务缺少准备结果")
        self.journal.unlink()

    def publish(
        self,
        source: Path,
        specs: list[dict[str, Any]],
        contexts: dict[str, Any],
        source_record: dict[str, Any],
        cfg: DictConfig,
    ) -> dict[str, Any]:
        """先生成/验证全部有效片段，随后替换当前 raw 并保留历史。"""
        with (self.root / ".publish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.recover()
            previous = (
                read_json(self.root / "manifest.json")
                if (self.root / "manifest.json").exists()
                else {"clips": []}
            )
            if previous.get("contract_version", CONTRACT_VERSION) != CONTRACT_VERSION:
                raise ValueError("不支持的交付契约版本")
            old = {r["clip_id"]: r for r in previous["clips"]}
            transaction_id = uuid.uuid4().hex
            prepared = self.root / ".staging" / transaction_id
            (prepared / "raw").mkdir(parents=True)
            rows = []
            failures = []
            if len({row["id"] for row in specs}) != len(specs):
                raise ValueError("交付片段编号重复")

            def render(
                spec: dict[str, Any],
            ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
                rows: list[dict[str, Any]] = []
                failures: list[dict[str, Any]] = []
                clip_id = safe_id(f"{source_record['film_id']}_{spec['id']}")
                if spec.get("status") != "approved":
                    return [], []
                content = digest(
                    {
                        "spec": {
                            k: spec[k]
                            for k in (
                                "id",
                                "start",
                                "end",
                                "crop_box",
                                "text",
                                "speaker",
                                "scene_id",
                                "utterance_ids",
                            )
                        },
                        "context": contexts[spec["id"]],
                        "source": {
                            k: source_record[k]
                            for k in ("film_id", "source_version", "video_sha256")
                        },
                        "encoding": {
                            k: cfg[k] for k in ("crf", "preset", "audio_bitrate")
                        },
                    }
                )
                prior = old.get(clip_id)
                revision = (
                    prior["revision"]
                    if prior and prior["content"] == content
                    else (prior["revision"] + 1 if prior else 1)
                )
                name = f"{clip_id}_r{revision}"
                target = prepared / "raw" / name
                target.mkdir()
                try:
                    reusable = bool(prior and prior["content"] == content)
                    if reusable:
                        assert prior is not None
                        expected_path = f"raw/{clip_id}_r{prior['revision']}"
                        if prior["path"] != expected_path:
                            raise ValueError("交付清单路径不符")
                        checksums = prior.get("files", {})
                        reusable = bool(checksums) and all(
                            (self.root / expected_path / name).is_file()
                            and file_digest(self.root / expected_path / name)
                            == checksum
                            for name, checksum in checksums.items()
                        )
                    if reusable:
                        assert prior is not None
                        previous_path = self.root / prior["path"]
                        for p in previous_path.iterdir():
                            if p.is_file():
                                shutil.copy2(p, target / p.name)
                        audit = validate_media(target / "video.mp4", spec, cfg)
                    else:
                        encode(source, target / "video.mp4", spec, cfg)
                        audit = validate_media(target / "video.mp4", spec, cfg)
                        (target / "transcript.txt").write_text(
                            spec["text"] + "\n", encoding="utf-8"
                        )
                        write_json(target / "context.json", contexts[spec["id"]])
                        write_json(
                            target / "provenance.json",
                            {"source": source_record, "spec": spec, "audit": audit},
                        )
                    issues = validate_raw_clip(
                        target, mode="film", version=CONTRACT_VERSION
                    )
                    if issues:
                        raise ValueError("; ".join(i.message for i in issues))
                    rows.append(
                        {
                            "clip_id": clip_id,
                            "revision": revision,
                            "path": f"raw/{name}",
                            "content": content,
                            "media_sha256": audit["sha256"],
                            "files": {
                                p.name: file_digest(p)
                                for p in target.iterdir()
                                if p.is_file()
                            },
                            "replaces": prior["path"]
                            if prior and prior["revision"] != revision
                            else prior.get("replaces")
                            if prior
                            else None,
                        }
                    )
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    failures.append({"clip_id": clip_id, "error": str(exc)})
                    shutil.rmtree(target)
                return rows, failures

            with ThreadPoolExecutor(max_workers=int(cfg.cpu_workers)) as pool:
                for successful, failed in pool.map(render, specs):
                    rows.extend(successful)
                    failures.extend(failed)
            manifest = {
                "contract_version": CONTRACT_VERSION,
                "source": source_record,
                "clips": rows,
                "failures": failures,
            }
            write_json(prepared / "manifest.json", manifest)
            if not rows and failures:
                return {**manifest, "waiting": "全部片段交付失败，未改动已有交付"}
            write_json(
                self.journal,
                {
                    "prepared": str(prepared.relative_to(self.root)),
                    "history": f"history/{transaction_id}/raw",
                },
            )
            self.recover()
            return manifest
