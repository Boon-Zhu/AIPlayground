"""预生成本地复核模板、版本关联与人工覆盖。"""

from __future__ import annotations

from pathlib import Path
import math
import json
from typing import Any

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
        old_index_path = self.root / f"{kind}.index.json"
        old_index = read_json(old_index_path) if old_index_path.exists() else {}
        old = read_json(path) if path.exists() else {}
        template = {}
        for key, row in index.items():
            prior = old.get(key, {})
            if (
                key in old
                and old_index.get(key, {}).get("signature") == row["signature"]
            ):
                template[key] = prior
            else:
                template[key] = {
                    "status": "",
                    **fields,
                    **row["record"].get("prefill", {}),
                }
        write_json(old_index_path, index)
        write_json(path.with_suffix(".index.json"), index)
        write_json(path, template)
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
                        "此视频展示字幕附近的音频搜索窗口，可能含邻句或多人；start/end 不是最终切点。发音范围见 alignment/timeline.json。",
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
                for media in files:
                    lines.append(f"- [{media.name}]({media.resolve()})")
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
