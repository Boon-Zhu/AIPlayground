"""只读采样 Windows WDDM 专用/共享 GPU 内存，供本地实验使用。"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from src.data.film_expansion.records import write_json


class WindowsGpuMemory:
    """按适配器保留原始计数，不把 NVML 显存当作共享内存。"""

    def __init__(self, output: Path, interval: float, timeout: float) -> None:
        self.output, self.interval, self.timeout = output, interval, timeout
        self.phase = "before_model"
        self.rows: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def sample(self, phase: str | None = None) -> None:
        """每次调用只读取一组计数器，结果和查询耗时一起落盘。"""
        started = time.time()
        phase = phase or self.phase
        command = (
            "Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory "
            "| Select-Object Name,DedicatedUsage,SharedUsage,TotalCommitted "
            "| ConvertTo-Json -Compress"
        )
        try:
            result = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    command,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            adapters = json.loads(result.stdout.strip().lstrip("\ufeff"))
            row = {
                "time": time.time(),
                "phase": phase,
                "query_seconds": time.time() - started,
                "adapters": adapters if isinstance(adapters, list) else [adapters],
            }
        except Exception as exc:
            row = {"time": time.time(), "phase": phase, "error": str(exc)}
        with self._lock:
            self.rows.append(row)
            with (self.output / "windows_gpu_memory.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")

    def start(self) -> None:
        """先采一份基线，再后台读取。"""
        self.sample()
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample()

    def close(self) -> None:
        """停止采样，汇总每个适配器相对基线的增量。"""
        self._stop.set()
        self._thread.join(timeout=self.timeout + self.interval)
        self.sample("after_run")
        with self._lock:
            rows = list(self.rows)
        names = sorted({a["Name"] for r in rows for a in r.get("adapters", [])})
        summary = []
        for name in names:
            points = [
                {**a, "phase": r["phase"], "time": r["time"]}
                for r in rows
                for a in r.get("adapters", [])
                if a["Name"] == name
            ]
            baseline = [p for p in points if p["phase"] == "baseline_after_warmup"]
            active = [p for p in points if p["phase"] in ("asr", "generation_end")]
            if not baseline or not active:
                continue
            base = baseline[-1]
            summary.append(
                {
                    "adapter": name,
                    "before_model_dedicated_mib": points[0]["DedicatedUsage"] / 2**20,
                    "before_model_shared_mib": points[0]["SharedUsage"] / 2**20,
                    "baseline_dedicated_mib": base["DedicatedUsage"] / 2**20,
                    "baseline_shared_mib": base["SharedUsage"] / 2**20,
                    "peak_dedicated_mib": max(p["DedicatedUsage"] for p in active)
                    / 2**20,
                    "peak_shared_mib": max(p["SharedUsage"] for p in active) / 2**20,
                    "shared_increase_mib": max(
                        0, max(p["SharedUsage"] for p in active) - base["SharedUsage"]
                    )
                    / 2**20,
                    "active_samples": len(active),
                }
            )
        selected = max(
            summary,
            key=lambda p: p["peak_dedicated_mib"] - p["before_model_dedicated_mib"],
            default=None,
        )
        write_json(
            self.output / "windows_gpu_summary.json",
            {
                "adapters": summary,
                "cuda_adapter_inferred_by_dedicated_growth": selected,
                "sample_count": len(rows),
                "errors": [r for r in rows if r.get("error")],
                "max_query_seconds": max(
                    (r.get("query_seconds", 0) for r in rows), default=0
                ),
            },
        )
