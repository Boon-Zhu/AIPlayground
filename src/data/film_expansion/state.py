"""阶段缓存与失败恢复，不把半成品视为成功。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .records import digest, file_digest, read_json, write_json


class StageState:
    """记录阶段输入签名和实际产物内容。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "state.json"
        self.rows: dict[str, Any] = read_json(self.path) if self.path.exists() else {}

    def valid(self, stage: str, inputs: Any) -> bool:
        """文件丢失、内容变化、状态非完成时均不命中。"""
        row = self.rows.get(stage, {})
        if row.get("status") != "complete" or row.get("signature") != digest(inputs):
            return False
        return bool(row.get("artifacts")) and all(
            (self.root / name).is_file() and file_digest(self.root / name) == checksum
            for name, checksum in row["artifacts"].items()
        )

    def record(
        self,
        stage: str,
        inputs: Any,
        artifacts: list[Path],
        *,
        status: str,
        error: str = "",
        seconds: float = 0.0,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        """只有完整成功产物登记为完成；错误及等待独立记录。"""
        self.rows[stage] = {
            "signature": digest(inputs),
            "status": status,
            "error": error,
            "seconds": seconds,
            "updated_at": time.time(),
            "metrics": metrics or {},
            "artifacts": {
                str(p.relative_to(self.root)): file_digest(p) for p in artifacts
            }
            if status == "complete"
            else {},
        }
        write_json(self.path, self.rows)
