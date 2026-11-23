"""只读审阅快照的全量原子发布；不拥有生产模块的处理状态。"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class ReviewUnavailable(RuntimeError):
    """快照不存在、损坏或不支持，不能解释为空清单。"""


def atomic_json(path: Path, payload: Any) -> None:
    """完整写入同目录临时文件后替换，并同步目录项。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """非阻塞单写者锁；进程退出由操作系统释放，不删除锁 inode。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"已有写入者持有锁: {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _validate(payload: Any) -> dict[str, Any]:
    if (
        not isinstance(payload, dict)
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
    ):
        raise ReviewUnavailable("不支持的问题快照版本")
    for name in (
        "module",
        "batch_id",
        "batch_label",
        "source_root",
        "state_root",
        "published_at",
        "revision",
    ):
        if not isinstance(payload.get(name), str) or not payload[name]:
            raise ReviewUnavailable(f"问题快照缺少 {name}")
    if (
        not isinstance(payload.get("complete"), bool)
        or type(payload.get("unfinished_count")) is not int
    ):
        raise ReviewUnavailable("问题快照完成状态无效")
    if payload["unfinished_count"] < 0 or payload["complete"] != (
        payload["unfinished_count"] == 0
    ):
        raise ReviewUnavailable("问题快照完成状态矛盾")
    if not isinstance(payload.get("issues"), list):
        raise ReviewUnavailable("问题快照缺少 issues")
    seen: set[tuple[str, str]] = set()
    for item in payload["issues"]:
        if not isinstance(item, dict):
            raise ReviewUnavailable("无效问题记录")
        for name in ("item_id", "stage", "kind", "category", "message", "history_path"):
            if not isinstance(item.get(name), str) or not item[name]:
                raise ReviewUnavailable(f"问题记录缺少 {name}")
        if item["kind"] not in ("processing_failure", "unconfirmed_state"):
            raise ReviewUnavailable("未知问题种类")
        if not isinstance(item.get("evidence_paths"), list) or not all(
            isinstance(p, str) for p in item["evidence_paths"]
        ):
            raise ReviewUnavailable("问题证据路径无效")
        key = item["item_id"], item["stage"]
        if key in seen:
            raise ReviewUnavailable("问题定位键重复")
        seen.add(key)
    return payload


def read_snapshot(path: str | Path) -> dict[str, Any]:
    """读取完整快照；失败显式报错，不刷新生产状态。"""
    path = Path(path)
    try:
        return _validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise ReviewUnavailable(f"无法读取问题快照: {path}: {exc}") from exc


def list_snapshots(root: str | Path) -> list[Path]:
    """枚举已发布入口；调用方逐个 read_snapshot 并呈现不可用项。"""
    root = Path(root)
    if not root.is_dir():
        raise ReviewUnavailable(f"集中审阅目录不存在: {root}")
    return sorted(root.glob("*/*/current.json"))


def publish_snapshot(root: str | Path, payload: dict[str, Any]) -> Path:
    """原子替换一个完整快照；拒绝两个仍存在的批次副本争用身份。"""
    payload = _validate(payload)
    for name in ("module", "batch_id"):
        value = payload[name]
        if (
            value in (".", "..")
            or Path(value).name != value
            or "/" in value
            or "\\" in value
        ):
            raise ValueError(f"非法 {name}: {value}")
    path = Path(root) / payload["module"] / payload["batch_id"] / "current.json"
    with exclusive_lock(path.parent / ".publish.lock"):
        if path.exists():
            previous = read_snapshot(path)
            old_root = Path(previous["source_root"])
            new_root = Path(payload["source_root"])
            if old_root.resolve() != new_root.resolve() and old_root.exists():
                identity = Path(previous["state_root"]) / "batch.json"
                if identity.exists():
                    try:
                        old_identity = json.loads(identity.read_text(encoding="utf-8"))
                    except (OSError, ValueError) as exc:
                        raise RuntimeError(f"旧来源身份无法核查: {old_root}") from exc
                    if (
                        not isinstance(old_identity, dict)
                        or old_identity.get("batch_id") == payload["batch_id"]
                    ):
                        raise RuntimeError(f"批次身份冲突，旧来源仍存在: {old_root}")
        atomic_json(path, payload)
    return path
