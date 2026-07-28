"""数据管线工具函数。

提供 dtype 和设备解析，供 asr_align.py 等模块使用。
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

# dtype 降级链: bfloat16 → float16 → float32 (G16)
_DTYPE_FALLBACK: dict[torch.dtype, torch.dtype | None] = {
    torch.bfloat16: torch.float16,
    torch.float16: torch.float32,
    torch.float32: None,  # 终点，无法再降
}

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_dtype(requested: str) -> torch.dtype:
    """将配置的 dtype 字符串解析为 torch.dtype，必要时自动降级。

    G16: 降级链 bfloat16 → float16 → float32。
    N10: 降级时发 WARNING(原因) + INFO(最终值)，成功时不发日志。

    Args:
        requested: 配置值，"bfloat16" / "float16" / "float32"。

    Returns:
        解析后（可能已降级）的 torch.dtype。
    """
    if requested not in _DTYPE_MAP:
        raise ValueError(
            f"不支持的 dtype: {requested}，可选: {list(_DTYPE_MAP.keys())}"
        )

    target = _DTYPE_MAP[requested]

    # 检查是否支持 bfloat16
    if target == torch.bfloat16:
        if not torch.cuda.is_available():
            fallback = torch.float32
            logger.warning("bfloat16 不可用（无 CUDA），降级为 float32")
            logger.info(f"使用 dtype: {fallback}")
            return fallback
        if not torch.cuda.get_device_capability()[0] >= 8:
            fallback = torch.float16
            logger.warning("GPU 不支持 bfloat16（SM < 80），降级为 float16")
            logger.info(f"使用 dtype: {fallback}")
            return fallback

    # 检查 float16
    if target == torch.float16:
        if not torch.cuda.is_available():
            fallback = torch.float32
            logger.warning("float16 不可用（无 CUDA），降级为 float32")
            logger.info(f"使用 dtype: {fallback}")
            return fallback

    # 成功匹配，不发日志 (N10)
    return target


def resolve_device(requested: str) -> torch.device:
    """将配置的 device 字符串解析为 torch.device。

    G17: CUDA 不可用直接 RuntimeError，不降级 CPU。
    N13: 区分 MPS/CUDA 两种错误消息。

    Args:
        requested: 配置值，"cuda" / "mps" / "cpu"。

    Returns:
        解析后的 torch.device。

    Raises:
        RuntimeError: 请求 CUDA 但无 NVIDIA GPU。
    """
    if requested == "cuda" and not torch.cuda.is_available():
        if torch.backends.mps.is_available():
            raise RuntimeError(
                "CUDA 不可用。检测到 Apple MPS（Metal Performance Shaders），"
                "但本项目当前不支持 MPS（部分算子兼容性问题），"
                "请在配备 NVIDIA GPU 的机器上运行。"
            )
        raise RuntimeError(
            "CUDA 不可用。本项目需要 NVIDIA GPU（CUDA ≥ 11.8, 显存 ≥ 8GB）。"
        )
    return torch.device(requested)
