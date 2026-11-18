"""预生成本地复核模板、版本关联与人工覆盖。"""

from __future__ import annotations

import json
import math
import wave
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from urllib.parse import quote

from omegaconf import DictConfig

from .audio import extract_audio
from .records import digest, read_json, safe_id, write_json


class ReviewPending(Exception):
    """必要人工决定尚未取得。"""


class ReviewStore:
    """自动证据与人工决定分别保存。"""

    def __init__(self, root: Path) -> None:
        self.root = root / "review"
        self.decisions_path = self.root / "decisions.json"
        self.decisions: dict[str, Any] = (
            read_json(self.decisions_path) if self.decisions_path.exists() else {}
        )

    def alignment_page(
        self, rows: list[dict[str, Any]], source: Path, source_sha: str, cfg: DictConfig
    ) -> list[Path]:
        """按时间对齐信号导出原声摘录，宽窗和成片继续使用各自的预览。"""
        index = self.root / "text.index.json"
        text_index = read_json(index) if index.exists() else {}
        page = self.root / "alignment.md"
        page.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# 台词发音范围复核",
            "",
            "音频取自每条台词首个对齐项的开始到末项的结束。宽窗视频可核对前后对白和换镜。实际成片以切点复核为准。",
            "",
        ]
        artifacts = [page]
        full_audio = self.root.parent / "audio/source.wav"
        with (
            wave.open(str(full_audio), "rb")
            if full_audio.is_file()
            else nullcontext() as pcm
        ):
            for row in rows:
                key = safe_id(row["id"])
                lines.extend([f"## {key}", "", row["text"], ""])
                wide = text_index.get(key, {}).get("record", {}).get("preview")
                if wide and Path(wide).is_file():
                    url = quote(str(Path(wide).resolve()), safe="/")
                    lines.append(f"[原画宽窗]({url})")
                intervals = row.get("alignment", [])
                if row.get("status") != "ready" or not intervals:
                    lines.extend(["尚无可复听的发音定位。", ""])
                    continue
                start, end = intervals[0]["start"], intervals[-1]["end"]
                if end <= start:
                    lines.extend(["整句对齐时长为零，待复核。", ""])
                    continue
                signature = digest([source_sha, start, end, int(cfg.sample_rate)])
                wav = self.root / "alignment" / signature / f"{key}.wav"
                wav.parent.mkdir(parents=True, exist_ok=True)
                staged = wav.with_suffix(".partial.wav")
                try:
                    if pcm is not None:
                        rate = pcm.getframerate()
                        low = round(start * rate)
                        high = round(end * rate)
                        pcm.setpos(low)
                        block = pcm.readframes(high - low)
                        if (
                            len(block)
                            != (high - low) * pcm.getsampwidth() * pcm.getnchannels()
                        ):
                            raise ValueError(f"{key} 发音摘录超出源音轨")
                        with wave.open(str(staged), "wb") as out:
                            out.setparams(pcm.getparams())
                            out.writeframes(block)
                    else:
                        extract_audio(
                            source,
                            staged,
                            start=start,
                            end=end,
                            sample_rate=int(cfg.sample_rate),
                            timeout=float(cfg.media_timeout),
                            tolerance=float(cfg.audio_extract_tolerance),
                        )
                    staged.replace(wav)
                finally:
                    staged.unlink(missing_ok=True)
                artifacts.append(wav)
                lines.extend(
                    [
                        f"[对齐原声 {start:.3f}–{end:.3f} 秒]({wav.relative_to(self.root).as_posix()})",
                        "",
                    ]
                )
        page.write_text("\n".join(lines), encoding="utf-8")
        return artifacts

    def export(
        self, kind: str, records: dict[str, Any], fields: dict[str, Any]
    ) -> Path:
        """保留同证据版本的已有填写；内容变化时产生新模板。"""
        safe_id(kind)
        index = {
            key: {
                "signature": digest(record),
                "record": record,
                "fields": {"status": "", **fields, **record.get("prefill", {})},
            }
            for key, record in records.items()
        }
        version = digest(index)
        path = self.root / f"{kind}_{version}.json"
        # 文件名的签名包含本版的全部 record、字段与预填值。切换到其他版本再
        # 切回时，已有的人工模板仍是这版证据的权威意见，包括尚未导入的填写。
        write_json(self.root / f"{kind}.index.json", index)
        write_json(path.with_suffix(".index.json"), index)
        if not path.exists():
            write_json(path, {key: row["fields"] for key, row in index.items()})
        lines = [
            f"# {kind} 本地复核",
            "",
            f"填写模板：[JSON]({path.name})。只修改字段值，索引文件由程序维护。",
            "",
        ]
        for key, row in index.items():
            record = row["record"]
            lines.extend(
                [
                    f"## {key}",
                    "",
                    "预填内容：",
                    "",
                    "```json",
                    json.dumps(record.get("prefill", {}), ensure_ascii=False, indent=2),
                    "```",
                    "",
                ]
            )
            if record.get("reasons"):
                lines.extend([f"待核对原因：{record['reasons']}", ""])
            if record.get("source", {}).get("time_scope") == "recognition_window":
                lines.extend(
                    [
                        "start/end 为 ASR 计算窗口，尚未逐句定位，不能作为当前台词或训练片段边界。",
                        "",
                    ]
                )
            if (
                record.get("source", {}).get("time_scope")
                == "subtitle_display_search_window"
            ):
                lines.extend(
                    [
                        "此视频展示字幕附近的音频搜索窗口，可能含邻句或多人；start/end 不是最终切点。align 完成后可在 review/alignment.md 逐句复听对齐原声。",
                        "",
                    ]
                )
            if record.get("preview_scope") == "proposed_clip":
                lines.extend(
                    [
                        f"待定预览严格使用推荐范围 {record['proposed']['start']:.3f}～{record['proposed']['end']:.3f} 秒；不代表已批准。",
                        "",
                    ]
                )
            preview = record.get("preview")
            if preview:
                location = Path(preview)
                files = (
                    sorted(location.glob("*.mp4")) if location.is_dir() else [location]
                )
                available = [media for media in files if media.is_file()]
                for media in available:
                    lines.append(f"- [{media.name}]({media.resolve()})")
                if not available:
                    lines.append("预览尚未生成，请查看阶段错误记录。")
                lines.append("")
            if record.get("audio_preview"):
                media = Path(record["audio_preview"])
                lines.extend([f"独立 PCM 音频：[{media.name}]({media.resolve()})", ""])
            if record.get("candidates"):
                for candidate in record["candidates"]:
                    media = self.root / "faces" / f"{candidate}.jpg"
                    if media.is_file():
                        lines.append(f"- [{candidate}]({media.resolve()})")
                lines.append("")
            if record.get("sample"):
                lines.extend([f"本批抽查条目：{record['sample']}", ""])
        path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
        return path

    def import_file(self, kind: str, path: Path) -> int:
        """整体验证后导入；不接受未知键、无效字段或过期签名。"""
        safe_id(kind)
        index = read_json(self.root / f"{kind}.index.json")
        submitted_index = read_json(path.with_suffix(".index.json"))
        if digest(submitted_index) != digest(index):
            raise ValueError("复核模板版本过期，请导出当前模板")
        template = {key: row["fields"] for key, row in index.items()}
        incoming = read_json(path)
        if not isinstance(incoming, dict):
            raise ValueError("复核文件必须为 JSON 对象")
        updates = {}
        for key, values in incoming.items():
            if key not in index or not isinstance(values, dict):
                raise ValueError(f"未知条目或无效对象: {key}")
            if set(values) != set(template[key]):
                raise ValueError(f"请只填写模板中的字段值: {key}")
            if values.get("status") not in ("", "pending", "approved", "rejected"):
                raise ValueError(f"无效复核状态: {key}")
            for field, value in values.items():
                expected = template[key][field]
                numeric = (
                    isinstance(expected, float)
                    and isinstance(value, (float, int))
                    and not isinstance(value, bool)
                )
                if type(value) is not type(expected) and not numeric:
                    raise ValueError(f"字段类型不符: {key}.{field}")
            if (
                values.get("status") == "approved"
                and "character_name" in values
                and not values["character_name"].strip()
            ):
                raise ValueError(f"确认角色名不能为空: {key}")
            if values.get("status") == "approved":
                for field in ("current_line", "current_emotion"):
                    if field in values and not values[field].strip():
                        raise ValueError(f"确认字段不能为空: {key}.{field}")
                if "traits" in values and (
                    not values["traits"]
                    or not all(
                        isinstance(v, str) and v.strip() for v in values["traits"]
                    )
                ):
                    raise ValueError(f"traits 必须为非空字符串列表: {key}")
                if "start" in values:
                    start, end = values["start"], values["end"]
                    if not math.isfinite(start + end) or not 0 <= start < end:
                        raise ValueError(f"无效复核范围: {key}")
                    record = index[key]["record"]
                    scope = record.get("clip", record)
                    low, high = scope.get("visual_start", 0), scope.get("visual_end")
                    source_path = self.root.parent / "source.json"
                    if high is None and source_path.exists():
                        high = read_json(source_path)["duration"]
                    if start < low or (high is not None and end > high):
                        raise ValueError(f"复核范围越界: {key}")
                if "scene_id" in values and not values["scene_id"].isdigit():
                    raise ValueError(f"scene_id 应填写场次整数: {key}")
            updates[f"{kind}:{key}"] = {
                "signature": index[key]["signature"],
                "values": values,
            }
        self.decisions.update(updates)
        write_json(self.decisions_path, self.decisions)
        return len(updates)

    def decision(self, kind: str, key: str, record: Any) -> dict[str, Any]:
        """过期决定不适用；原决定仍保留作追溯。"""
        row = self.decisions.get(f"{kind}:{key}", {})
        return row.get("values", {}) if row.get("signature") == digest(record) else {}

    def relevant(self, *kinds: str) -> dict[str, Any]:
        """用于局部缓存签名，角色复核不使音频文本阶段失效。"""
        return {
            key: value
            for key, value in self.decisions.items()
            if key.split(":", 1)[0] in kinds
        }
