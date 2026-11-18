"""方案 B 的独立反例；数值是显式测试输入，不是生产参数。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.blendshape import BLENDSHAPE_NAMES, N_BLENDSHAPE


@dataclass(frozen=True)
class Probe:
    """同一固定真值上的前后预测及预声明检查。"""

    name: str
    ground_truth: np.ndarray
    before: np.ndarray
    after: np.ndarray
    statuses: tuple[str, ...]
    expectation: str


def _sequence(values: list[float] | np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    result = np.zeros((len(values), N_BLENDSHAPE), dtype=np.float64)
    for eye in ("eyeBlinkLeft", "eyeBlinkRight"):
        result[:, BLENDSHAPE_NAMES.index(eye)] = values
    return result


def _rectangle(length: int, start: int, end: int) -> np.ndarray:
    values = np.full(length, 0.1)
    values[start:end] = 0.8
    return _sequence(values)


def probes() -> tuple[Probe, ...]:
    """无需旧检测器生成 expected labels 的数值与结构反例。"""
    result: list[Probe] = []

    def add(
        name: str,
        truth: np.ndarray,
        before: np.ndarray,
        after: np.ndarray,
        expectation: str,
        statuses: tuple[str, ...] | None = None,
    ) -> None:
        result.append(
            Probe(
                name,
                truth,
                before,
                after,
                statuses or ("reliable",) * len(truth),
                expectation,
            )
        )

    truth = _rectangle(24, 5, 11)
    slight = truth.copy()
    slight[
        5, [BLENDSHAPE_NAMES.index(x) for x in ("eyeBlinkLeft", "eyeBlinkRight")]
    ] += 1e-6
    add("plateau_microperturbation", truth, truth.copy(), slight, "small_quality")
    add(
        "missing_to_closed",
        truth,
        _sequence(np.full(24, 0.1)),
        truth.copy(),
        "strict_improvement",
    )
    add(
        "extra_removed",
        _sequence(np.full(24, 0.1)),
        truth.copy(),
        _sequence(np.full(24, 0.1)),
        "strict_improvement",
    )
    add(
        "all_closed_repaired",
        truth,
        _sequence(np.full(24, 0.8)),
        truth.copy(),
        "strict_improvement",
    )
    add(
        "duration_boundary", truth, truth.copy(), _rectangle(24, 5, 13), "duration_pass"
    )
    add("duration_over", truth, truth.copy(), _rectangle(24, 5, 14), "duration_fail")
    add("duration_short", truth, truth.copy(), _rectangle(24, 5, 8), "duration_fail")
    long_truth = _rectangle(60, 5, 35)
    add("long_gt_exact", long_truth, long_truth.copy(), long_truth.copy(), "exact")
    add(
        "long_duration_over",
        long_truth,
        long_truth.copy(),
        _rectangle(60, 5, 50),
        "duration_fail",
    )
    # 两点均在同一 GT 闭合段内，修正第二点使位置更准但变化残差变大。
    qtruth = _sequence([0.1, 0.5, 0.5, 0.1])
    add(
        "amplitude_change_conflict",
        qtruth,
        _sequence([0.1, 0.7, 0.52, 0.1]),
        _sequence([0.1, 0.7, 0.5, 0.1]),
        "opposite_change",
    )
    threshold_truth = _sequence([0.1] * 5 + [0.35] * 6 + [0.1] * 5)
    below = threshold_truth.copy()
    below[
        5:11, [BLENDSHAPE_NAMES.index(x) for x in ("eyeBlinkLeft", "eyeBlinkRight")]
    ] -= 1e-7
    add(
        "threshold_count_pending",
        threshold_truth,
        threshold_truth.copy(),
        below,
        "count_pending",
    )
    # GT 尾段严格低于阈值；微小幅度偏差延长闭合，质量近零但时长超差。
    tail_truth = _sequence([0.1] * 4 + [0.8] * 3 + [0.349] * 12 + [0.1] * 4)
    tail_pred = _sequence([0.1] * 4 + [0.8] * 3 + [0.351] * 12 + [0.1] * 4)
    add(
        "threshold_tail_duration",
        tail_truth,
        tail_truth.copy(),
        tail_pred,
        "duration_fail_small_quality",
    )
    gap: list[str] = list(("reliable",) * len(truth))
    gap[8] = "unknown"
    add(
        "evidence_gap",
        truth,
        truth.copy(),
        truth.copy(),
        "unknown_structure",
        tuple(gap),
    )
    add(
        "all_unknown",
        truth,
        truth.copy(),
        truth.copy(),
        "unknown_quality",
        ("unknown",) * len(truth),
    )
    one_eye = truth.copy()
    one_eye[:, BLENDSHAPE_NAMES.index("eyeBlinkRight")] = 0.1
    add("missing_one_eye", truth, truth.copy(), one_eye, "structure_fail")
    return tuple(result)
