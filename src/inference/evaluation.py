"""推理验收指标与基线阶梯（第六批，docs/plans/inference-visualization-plan.md）。

本模块只做纯计算（numpy / torch），不碰文件系统、不构建模型，便于单测：

- 指标：MSE / MAE / velocity_MAE（帧间差分误差）+ 逐通道 MAE 排名
- 契约：形状 (T, 52)、值域 [0, 1]、无 NaN/Inf、帧数偏差 ≤ ``max_frame_delta``
- 基线阶梯：全零 / 逐通道均值 / copy-last / VQ-VAE 往返（解码器天花板）

验收口径（V-4）：帧数偏差超容差即契约违规；未违规时只比较两个序列的
重叠前 ``min(T_gt, T_pred)`` 帧——不再沿用「静默截断」的旧做法。

术语见 GLOSSARY.md（Blendshape / 离散码 / 推理结果）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from src.inference.api import FPS, FRAMES_PER_CODE

#: Blendshape 维度（ARKit 52）
N_BLENDSHAPE: int = 52
#: 形状 / 值域容差
ATOL: float = 1e-6


class _VQVAELike(Protocol):
    """VQ-VAE 往返所需的最小接口（``VQVAE`` 满足，测试可用桩替换）。"""

    def encode(self, x: Any) -> Any: ...

    def decode_from_codes(self, indices: Any) -> Any: ...


@dataclass(frozen=True)
class SequenceMetrics:
    """单个片段的指标（全部在重叠帧上计算）。

    Attributes:
        frames: 参与比较的帧数（``min(T_gt, T_pred)``）。
        mse: 逐元素均方误差。
        mae: 逐元素平均绝对误差。
        velocity_mae: 帧间差分（velocity）的 MAE；帧数 < 2 时为 0。
    """

    frames: int
    mse: float
    mae: float
    velocity_mae: float

    def to_dict(self) -> dict[str, float | int]:
        """转成可 JSON 序列化的字典。"""
        return {
            "frames": self.frames,
            "mse": self.mse,
            "mae": self.mae,
            "velocity_mae": self.velocity_mae,
        }


def _as_2d(array: np.ndarray, label: str) -> np.ndarray:
    """校验 ``(T, 52)`` 形状并返回 float32 视图。"""
    arr = np.asarray(array)
    if arr.ndim != 2 or arr.shape[1] != N_BLENDSHAPE:
        raise ValueError(f"{label} 形状 {arr.shape}，期望 (T, {N_BLENDSHAPE})")
    return arr.astype(np.float32, copy=False)


def overlap_pair(
    ground_truth: np.ndarray, prediction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """取两条序列的重叠前缀（帧数不等时的唯一合法比较口径）。"""
    gt = _as_2d(ground_truth, "ground_truth")
    pred = _as_2d(prediction, "prediction")
    n = int(min(gt.shape[0], pred.shape[0]))
    if n < 1:
        raise ValueError("两条序列至少需要 1 帧才能比较")
    return gt[:n], pred[:n]


def compute_metrics(
    ground_truth: np.ndarray, prediction: np.ndarray, *, fps: int = FPS
) -> SequenceMetrics:
    """计算 MSE / MAE / velocity_MAE（在重叠帧上）。

    Args:
        ground_truth: 真值 Blendshape ``(T, 52)``。
        prediction: 预测 Blendshape ``(T, 52)``。
        fps: 帧率（保留参数，供未来把 velocity 换算成每秒量级）。
    Returns:
        SequenceMetrics。
    """
    del fps  # velocity 用帧间差分，与帧率无关
    gt, pred = overlap_pair(ground_truth, prediction)
    diff = pred - gt
    mse = float(np.mean(diff**2))
    mae = float(np.mean(np.abs(diff)))
    if gt.shape[0] < 2:
        velocity_mae = 0.0
    else:
        gt_velocity = np.diff(gt, axis=0)
        pred_velocity = np.diff(pred, axis=0)
        velocity_mae = float(np.mean(np.abs(pred_velocity - gt_velocity)))
    return SequenceMetrics(
        frames=int(gt.shape[0]), mse=mse, mae=mae, velocity_mae=velocity_mae
    )


def per_channel_mae(
    ground_truth: np.ndarray, prediction: np.ndarray, names: tuple[str, ...]
) -> list[tuple[str, float]]:
    """逐通道 MAE 排名（降序，最差在前）。

    Args:
        ground_truth: 真值 ``(T, 52)``。
        prediction: 预测 ``(T, 52)``。
        names: 52 个通道名（顺序与数组一致）。
    Returns:
        ``[(通道名, MAE), ...]``，按 MAE 降序。
    """
    gt, pred = overlap_pair(ground_truth, prediction)
    errors = np.mean(np.abs(pred - gt), axis=0)
    if len(names) != errors.shape[0]:
        raise ValueError(f"通道名数量 {len(names)} 与维度 {errors.shape[0]} 不一致")
    ranked = sorted(zip(names, errors.tolist()), key=lambda item: item[1], reverse=True)
    return ranked


def check_contract(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    *,
    max_frame_delta: int = 2,
) -> list[str]:
    """检查验收契约，返回违规说明列表（空列表 = 通过）。

    违规项：形状非 ``(T, 52)``、值域越出 ``[0, 1]``、含 NaN/Inf、
    帧数偏差超过 ``max_frame_delta``。
    """
    violations: list[str] = []
    for label, array in (("真值", ground_truth), ("预测", prediction)):
        arr = np.asarray(array)
        if arr.ndim != 2 or arr.shape[1] != N_BLENDSHAPE:
            violations.append(f"{label}形状 {arr.shape} 非 (T, {N_BLENDSHAPE})")
            continue
        if arr.shape[0] < 1:
            violations.append(f"{label}帧数为 0")
        if not np.isfinite(arr).all():
            violations.append(f"{label}含 NaN/Inf")
        elif float(arr.min()) < -ATOL or float(arr.max()) > 1.0 + ATOL:
            violations.append(
                f"{label}值域 [{arr.min():.4f}, {arr.max():.4f}] 越出 [0, 1]"
            )
    if not violations:
        delta = abs(
            int(np.asarray(ground_truth).shape[0])
            - int(np.asarray(prediction).shape[0])
        )
        if delta > max_frame_delta:
            violations.append(f"帧数偏差 {delta} 帧超过容差 {max_frame_delta} 帧")
    return violations


def constant_baseline(ground_truth: np.ndarray, *, mode: str = "mean") -> np.ndarray:
    """常数基线（不依赖任何输入信息的下界）。

    Args:
        ground_truth: 真值 ``(T, 52)``（``mean`` 模式取它的逐通道均值）。
        mode: ``"zero"``（全零）或 ``"mean"``（本片段逐通道均值，广播到各帧）。
    Returns:
        与真值同形状的基线序列。
    """
    gt = _as_2d(ground_truth, "ground_truth")
    if mode == "zero":
        return np.zeros_like(gt)
    if mode == "mean":
        return np.broadcast_to(gt.mean(axis=0, keepdims=True), gt.shape).copy()
    raise ValueError(f"不支持的常数基线 mode: {mode}（可选 zero / mean）")


def copy_last_baseline(ground_truth: np.ndarray) -> np.ndarray:
    """copy-last 基线：整段持第一帧不变（「只输出上一帧」的极端形式）。"""
    gt = _as_2d(ground_truth, "ground_truth")
    return np.broadcast_to(gt[:1], gt.shape).copy()


def vqvae_roundtrip(
    ground_truth: np.ndarray,
    vqvae: _VQVAELike,
    *,
    device: str = "cpu",
) -> np.ndarray:
    """VQ-VAE 往返重建（真值 → 离散码 → 解码），即「解码器天花板」。

    尾部不足 3 帧的部分按 B3-30 截尾；输出帧数是 3 的整数倍。
    """
    import torch

    gt = _as_2d(ground_truth, "ground_truth")
    usable = gt.shape[0] - gt.shape[0] % FRAMES_PER_CODE
    if usable < FRAMES_PER_CODE:
        raise ValueError(f"真值帧数 {gt.shape[0]} 不足 {FRAMES_PER_CODE} 帧，无法编码")
    tensor = torch.from_numpy(np.ascontiguousarray(gt[:usable]))[None].float()
    tensor = tensor.to(device)
    with torch.no_grad():
        codes = vqvae.encode(tensor)
        reconstructed = vqvae.decode_from_codes(codes)
    assert isinstance(reconstructed, torch.Tensor)
    return reconstructed[0].detach().cpu().numpy().astype(np.float32)
