"""Blendshape 通道元数据与直接动作评价范围。

当前 MediaPipe 输出保留 52 维契约，其中 ``_neutral`` 不参与直接表情动作
loss、动态变化或动作质量指标。训练与推理共用本模块的通道顺序和动作索引。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

#: 当前 52 项 MediaPipe 顺序通道名（无 tongueOut）
BLENDSHAPE_NAMES: tuple[str, ...] = (
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
)

N_BLENDSHAPE: int = len(BLENDSHAPE_NAMES)
IGNORED_ACTION_CHANNELS: frozenset[str] = frozenset({"_neutral"})
ACTION_CHANNEL_NAMES: tuple[str, ...] = tuple(
    name for name in BLENDSHAPE_NAMES if name not in IGNORED_ACTION_CHANNELS
)
ACTION_CHANNEL_INDICES: tuple[int, ...] = tuple(
    index
    for index, name in enumerate(BLENDSHAPE_NAMES)
    if name not in IGNORED_ACTION_CHANNELS
)
N_ACTION_CHANNELS: int = len(ACTION_CHANNEL_NAMES)


def action_channel_indices(
    channel_names: Sequence[str] | None = None,
    *,
    expected_dimension: int | None = None,
) -> tuple[int, ...]:
    """校验通道元数据并返回直接动作指标使用的有序下标。

    Args:
        channel_names: 与 Blendshape 最后一维对应的通道名。``None`` 使用当前
            52 维输出契约。
        expected_dimension: 待索引张量的最后一维大小。提供时同时校验通道元数据
            数量，避免用位置猜测替代缺失元数据。
    Returns:
        排除 ``_neutral`` 后的通道下标。传入完整 52 维时固定返回 51 项；
        显式传入经规范排序的动作通道子集时返回该子集内的下标。
    Raises:
        ValueError: 通道数量、顺序、重复或名称不符合输出契约。
    """
    if channel_names is None:
        if expected_dimension is not None and expected_dimension != N_BLENDSHAPE:
            raise ValueError(
                f"Blendshape 维度 {expected_dimension} 缺少对应的通道元数据"
            )
        return ACTION_CHANNEL_INDICES

    names = tuple(channel_names)
    counts = Counter(names)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Blendshape 通道元数据存在重复通道: {', '.join(duplicates)}")

    unknown = sorted(set(names).difference(BLENDSHAPE_NAMES))
    if unknown:
        raise ValueError(f"Blendshape 通道元数据存在无法识别通道: {', '.join(unknown)}")

    if expected_dimension == N_BLENDSHAPE:
        missing = sorted(set(BLENDSHAPE_NAMES).difference(names))
        if missing:
            raise ValueError(f"Blendshape 通道元数据缺少通道: {', '.join(missing)}")

    if expected_dimension is not None and len(names) != expected_dimension:
        raise ValueError(
            f"Blendshape 通道元数据数量 {len(names)} 与维度 {expected_dimension} 不一致"
        )

    canonical_index = {name: index for index, name in enumerate(BLENDSHAPE_NAMES)}
    positions = tuple(canonical_index[name] for name in names)
    if positions != tuple(sorted(positions)):
        raise ValueError("Blendshape 通道元数据顺序与当前输出契约不一致")

    action_indices = tuple(
        index for index, name in enumerate(names) if name not in IGNORED_ACTION_CHANNELS
    )
    if not action_indices:
        raise ValueError("Blendshape 通道元数据未包含任何有效动作通道")
    return action_indices
