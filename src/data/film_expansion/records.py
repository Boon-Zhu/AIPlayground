"""稳定编号、内容签名与原子 JSON 写入。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    """读取 UTF-8 JSON。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    """同目录临时写入，完成后原子替换单个文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def digest(value: Any) -> str:
    """规范 JSON 内容标识。"""
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    """流式计算来源或产物的内容标识。"""
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def model_digest(path: str) -> str:
    """本地权重全内容标识；非本地模型保留显式标识供来源登记。"""
    source = Path(path)
    if source.is_file():
        return file_digest(source)
    if source.is_dir():
        return digest(
            {
                str(p.relative_to(source)): file_digest(p)
                for p in sorted(source.rglob("*"))
                if p.is_file()
            }
        )
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

    try:
        cached = snapshot_download(path, local_files_only=True)
    except (HFValidationError, LocalEntryNotFoundError):
        return f"unresolved:{path}"
    return model_digest(cached)


def safe_id(value: str) -> str:
    """拒绝目录穿越及不稳定的影片编号。"""
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", value):
        raise ValueError(f"编号只能包含 ASCII 字母、数字、下划线和横线: {value}")
    return value


class IdRegistry:
    """按来源关联持久登记编号，不随排序重排。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[str, dict[str, str]] = read_json(path) if path.exists() else {}

    def get(self, kind: str, source: Any) -> str:
        """相同来源返回相同编号，新来源增加编号。"""
        safe_id(kind)
        entries = self.rows.setdefault(kind, {})
        key = digest(source)
        if key not in entries:
            entries[key] = f"{kind}_{len(entries) + 1:06d}"
            write_json(self.path, self.rows)
        return entries[key]
