"""隔离候选的源片段窗口计划，不修改生产 Dataset 或拼接独立预测。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EventSupport:
    """事件在源片段上的半开支持范围，已包含必要前后证据。"""

    event_id: str
    start_frame: int
    end_frame: int
    complete: bool = True


@dataclass(frozen=True)
class PlannedWindow:
    """独立训练窗口；end 和所有权重仅包含真实源帧，不含 padding。"""

    start_frame: int
    end_frame: int
    supplemental: bool
    event_weights: tuple[tuple[str, float], ...]
    partial_event_ids: tuple[str, ...]
    frame_weights: tuple[float, ...]
    pair_weights: tuple[float, ...]


@dataclass(frozen=True)
class IsolatedWindow:
    """与超长真实事件证据范围相交、不得训练的原规则窗口。"""

    start_frame: int
    end_frame: int
    event_ids: tuple[str, ...]


@dataclass(frozen=True)
class UncoveredEvent:
    """非超长完整事件仍未获得完整覆盖，调用方不得忽略此缺口。"""

    event_id: str
    reason: str


@dataclass(frozen=True)
class BlinkWindowPlan:
    """单个源片段的窗口与重复监督权重；不是候选通过凭证。"""

    frame_count: int
    window_length: int
    alignment: int
    windows: tuple[PlannedWindow, ...]
    isolated_events: tuple[EventSupport, ...]
    isolated_windows: tuple[IsolatedWindow, ...]
    uncovered_events: tuple[UncoveredEvent, ...]

    @property
    def coverage_complete(self) -> bool:
        """所有未隔离完整事件是否得到完整覆盖；空训练集另行检查。"""
        return not self.uncovered_events

    def to_dict(self) -> dict[str, Any]:
        """返回包含隔离原因与覆盖状态的可序列化记录。"""
        result = asdict(self)
        result["coverage_complete"] = self.coverage_complete
        result["isolation_reason"] = "support_exceeds_window_length"
        return result
