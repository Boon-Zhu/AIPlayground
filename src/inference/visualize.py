"""推理验收可视化内核（第六批，docs/plans/inference-visualization-plan.md）。

提供三类能力：

- :data:`BLENDSHAPE_NAMES`：52 项 ARKit 顺序通道名常量（与 ``.task`` 模型内的
  ``category_name`` 顺序一致，V-1），供图表、报告与逐通道指标共用。
- :func:`plot_comparison`：真值 vs 预测的分组曲线 + 双热力图 PNG。
- :func:`render_comparison_video`：复核视频（原视频 + 双热力图 + 关键通道曲线 +
  波形/时间对齐信号/当前台词），PyAV 一路写 H.264 + AAC 的 1920×1080@30fps MP4。
- :func:`plot_metric_distribution` / :func:`plot_error_vs_duration` /
  :func:`plot_channel_ranking`：验收报告的聚合图。

设计要点：
  - 源视频按**时间戳**取样（源帧率 25/30fps 混合），不按帧下标对齐（V-5）。
  - 右侧面板的静态层（热力图/曲线/波形）只渲染一次，逐帧仅叠加游标与读数，
    避免逐帧 matplotlib 重绘。
  - 中文文案经 PIL + Noto Sans CJK 渲染（matplotlib 默认字体无中文字形）。

术语见 GLOSSARY.md（Blendshape / 时间对齐信号 / 当前台词）。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.inference.api import FPS
from src.inference.evaluation import N_BLENDSHAPE

logger = logging.getLogger(__name__)

#: 52 项 ARKit 顺序通道名（实测自 ``face_landmarker_v2_with_blendshapes.task``，无 tongueOut）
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

#: 复核视频重点展示的通道（口型/表情可读性最高的一组）
KEY_CHANNELS: tuple[str, ...] = (
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthPucker",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "browInnerUp",
    "noseSneerLeft",
)

#: 分组（用于对比图的曲线区）
CHANNEL_GROUPS: dict[str, tuple[str, ...]] = {
    "眉 brow": (
        "browDownLeft",
        "browDownRight",
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
    ),
    "眼 eye": (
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
    ),
    "口 mouth": (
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
    ),
    "颔 jaw": ("jawForward", "jawLeft", "jawOpen", "jawRight"),
    "鼻 nose": ("noseSneerLeft", "noseSneerRight"),
    "颊 cheek": ("cheekPuff", "cheekSquintLeft", "cheekSquintRight"),
}

#: 画布与面板尺寸（复核视频 1920×1080，左右各半）
CANVAS_W: int = 1920
CANVAS_H: int = 1080
PANEL_W: int = CANVAS_W // 2
PANEL_H: int = CANVAS_H
#: 右侧面板的静态层渲染 DPI（与像素尺寸一一对应）
PANEL_DPI: int = 100

#: 右侧面板各区块的 figure 坐标 ``(left, bottom, width, height)``
_AX_HEAT_GT = (0.055, 0.650, 0.400, 0.250)
_AX_HEAT_PRED = (0.545, 0.650, 0.400, 0.250)
_AX_CURVES_ORIGIN = (0.055, 0.290, 0.900, 0.300)
_AX_WAVE = (0.055, 0.130, 0.900, 0.140)
#: 顶部读数条与底部台词条（PIL 像素口径，自上而下）
_READOUT_TOP_PX = 8
_CAPTION_STRIP_PX = 56

#: 中文字形候选字体（缺失时降级为不画中文文案）
_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
)

_cjk_font_cache: Any = None
_cjk_font_loaded = False


def _apply_matplotlib_font() -> None:
    """让 matplotlib 能渲染中文分组标签（缺字体时退回 DejaVu）。"""
    import matplotlib
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    families = [
        name
        for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK TC")
        if name in available
    ]
    families.append("DejaVu Sans")
    matplotlib.rcParams["font.sans-serif"] = families
    matplotlib.rcParams["axes.unicode_minus"] = False


def _load_cjk_font(size: int) -> Any:
    """加载中文字体（找不到时返回 None 并只告警一次）。"""
    global _cjk_font_cache, _cjk_font_loaded
    if not _cjk_font_loaded:
        _cjk_font_loaded = True
        for candidate in _CJK_FONT_CANDIDATES:
            if Path(candidate).is_file():
                _cjk_font_cache = candidate
                break
        if _cjk_font_cache is None:
            logger.warning("未找到中文字体，复核视频将省略中文台词文案")
    if _cjk_font_cache is None:
        return None
    from PIL import ImageFont

    return ImageFont.truetype(_cjk_font_cache, size)


def _require_2d(array: np.ndarray, label: str) -> np.ndarray:
    """校验 ``(T, 52)`` 并返回 float32。"""
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != N_BLENDSHAPE:
        raise ValueError(f"{label} 形状 {arr.shape}，期望 (T, {N_BLENDSHAPE})")
    return arr


def _channel_index(names: Sequence[str]) -> dict[str, int]:
    """通道名 → 下标。"""
    return {name: i for i, name in enumerate(names)}


def _figure_axes_position(
    origin: tuple[float, float, float, float],
    row: int,
    col: int,
    rows: int,
    cols: int,
    *,
    gap_x: float = 0.06,
    gap_y: float = 0.10,
) -> tuple[float, float, float, float]:
    """把 ``origin`` 区域切成 ``rows × cols`` 网格中的第 ``(row, col)`` 格（含留白）。"""
    left, bottom, width, height = origin
    cell_w = width / cols
    cell_h = height / rows
    return (
        left + col * cell_w + cell_w * gap_x / 2,
        bottom + (rows - 1 - row) * cell_h + cell_h * gap_y / 2,
        cell_w * (1 - gap_x),
        cell_h * (1 - gap_y),
    )


def _axis_px_x(position: tuple[float, float, float, float], ratio: float) -> float:
    """figure 坐标 → 面板像素横坐标（``ratio`` ∈ [0, 1] 为轴内相对位置）。"""
    left, _bottom, width, _height = position
    return (left + width * ratio) * PANEL_W


def _axis_px_y_bounds(
    position: tuple[float, float, float, float],
) -> tuple[float, float]:
    """figure 坐标 → 面板像素纵坐标上下界（PIL 口径，自上而下）。"""
    _left, bottom, _width, height = position
    top_px = PANEL_H - (bottom + height) * PANEL_H
    bottom_px = PANEL_H - bottom * PANEL_H
    return top_px, bottom_px


# ---------------------------------------------------------------------------
# 静态对比图
# ---------------------------------------------------------------------------


def plot_comparison(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    output_path: str | Path,
    *,
    fps: int = FPS,
    names: Sequence[str] = BLENDSHAPE_NAMES,
    dpi: int = 120,
    title: str = "",
) -> Path:
    """导出「真值 vs 预测」对比 PNG：分组曲线 + 双热力图 + 差值热力图。

    Args:
        ground_truth: 真值 ``(T, 52)``。
        prediction: 预测 ``(T, 52)``。
        output_path: 输出 PNG 路径（自动建父目录）。
        fps: 帧率，用于时间轴换算。
        names: 52 个通道名。
        dpi: 输出分辨率。
        title: 图标题（ASCII，避免字体缺字）。
    Returns:
        实际写入路径。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _apply_matplotlib_font()
    gt = _require_2d(ground_truth, "ground_truth")
    pred = _require_2d(prediction, "prediction")
    n = int(min(gt.shape[0], pred.shape[0]))
    gt, pred = gt[:n], pred[:n]
    seconds = np.arange(n, dtype=np.float32) / float(fps)
    index = _channel_index(names)

    fig = plt.figure(figsize=(18, 10), constrained_layout=True)
    grid = fig.add_gridspec(2, 6, height_ratios=(1.0, 1.2), hspace=0.25, wspace=0.9)

    for col, (group_name, channels) in enumerate(CHANNEL_GROUPS.items()):
        ax = fig.add_subplot(grid[0, col])
        for channel in channels:
            ax.plot(
                seconds,
                gt[:, index[channel]],
                color="0.55",
                linewidth=0.8,
                linestyle="--",
            )
            ax.plot(seconds, pred[:, index[channel]], linewidth=1.0)
        ax.set_title(group_name, fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2, linewidth=0.4)
        if col == 0:
            ax.set_ylabel("weight", fontsize=8)
        ax.set_xlabel("time (s)", fontsize=8)

    for offset, (label, matrix) in enumerate(
        (("truth", gt), ("prediction", pred), ("|diff|", np.abs(pred - gt)))
    ):
        ax = fig.add_subplot(grid[1, offset * 2 : offset * 2 + 2])
        image = ax.imshow(
            matrix.T,
            aspect="auto",
            origin="lower",
            vmin=0.0,
            vmax=1.0 if offset < 2 else max(float(np.abs(pred - gt).max()), 1e-3),
            extent=(0.0, float(seconds[-1]) if n > 1 else 1.0, 0, N_BLENDSHAPE),
            cmap="viridis" if offset < 2 else "magma",
        )
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel("channel (ARKit order)", fontsize=8)
        ax.tick_params(labelsize=7)
        fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01)

    if title:
        fig.suptitle(title, fontsize=11)
    path = Path(output_path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 聚合图（验收报告用）
# ---------------------------------------------------------------------------


def plot_metric_distribution(
    series: Mapping[str, Sequence[float]], output_path: str | Path, *, dpi: int = 120
) -> Path:
    """各基线/主模型的 MAE 分布箱线图（``series``：名称 → 逐片段 MAE 列表）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _apply_matplotlib_font()
    labels = [name for name, values in series.items() if len(values) > 0]
    data = [list(series[name]) for name in labels]
    fig, ax = plt.subplots(figsize=(9, 5))
    if data:
        ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.set_ylabel("MAE (blendshape weight)")
    ax.set_title("per-clip MAE by baseline")
    ax.grid(alpha=0.25, axis="y", linewidth=0.5)
    fig.tight_layout()
    path = Path(output_path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)
    return path


def plot_error_vs_duration(
    points: Sequence[tuple[float, float, str]],
    output_path: str | Path,
    *,
    dpi: int = 120,
) -> Path:
    """误差-时长散点图（``points``：``(时长秒, MAE, 来源)``）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _apply_matplotlib_font()
    fig, ax = plt.subplots(figsize=(9, 5))
    sources = sorted({source for _d, _e, source in points})
    for source in sources:
        xs = [duration for duration, _error, src in points if src == source]
        ys = [error for _duration, error, src in points if src == source]
        ax.scatter(xs, ys, s=22, alpha=0.8, label=source)
    ax.set_xlabel("audio duration (s)")
    ax.set_ylabel("MAE (blendshape weight)")
    ax.set_title("MAE vs clip duration (main model)")
    ax.grid(alpha=0.25, linewidth=0.5)
    if sources:
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(output_path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)
    return path


def plot_channel_ranking(
    ranking: Sequence[tuple[str, float]],
    output_path: str | Path,
    *,
    top: int = 20,
    dpi: int = 120,
) -> Path:
    """逐通道 MAE 排名条形图（``ranking`` 已按降序给出）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _apply_matplotlib_font()
    items = list(ranking)[:top]
    labels = [name for name, _value in items][::-1]
    values = [value for _name, value in items][::-1]
    fig, ax = plt.subplots(figsize=(9, max(3.0, 0.32 * len(labels))))
    ax.barh(labels, values, color="#c44e52")
    ax.set_xlabel("mean per-channel MAE")
    ax.set_title("worst channels (mean over clips)")
    ax.grid(alpha=0.25, axis="x", linewidth=0.5)
    fig.tight_layout()
    path = Path(output_path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 复核视频
# ---------------------------------------------------------------------------


class _SourceVideoReader:
    """按时间戳顺序取源视频帧（源帧率 25/30fps 混合，不按帧下标对齐）。"""

    def __init__(self, path: str | Path) -> None:
        import cv2

        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise ValueError(f"源视频无法打开: {path}")
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or float(FPS)
        self._next_index = 0
        self._held: np.ndarray | None = None

    @property
    def fps(self) -> float:
        """源视频帧率。"""
        return self._fps

    def frame_at(self, second: float) -> np.ndarray | None:
        """取 ``second`` 时刻对应的帧（返回最近一个不晚于该时刻的帧）。"""
        target = int(round(second * self._fps))
        while self._next_index <= target:
            ok, frame = self._cap.read()
            self._next_index += 1
            if not ok:
                break
            self._held = frame
        return self._held

    def close(self) -> None:
        """释放句柄。"""
        self._cap.release()


def _letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """等比缩放并居中填充到 ``width × height`` 的黑底画布。"""
    import cv2

    src_h, src_w = frame.shape[:2]
    if src_h == 0 or src_w == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(width / src_w, height / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    y0 = (height - new_h) // 2
    x0 = (width - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _render_right_panel(
    gt: np.ndarray,
    pred: np.ndarray,
    waveform: np.ndarray | None,
    sample_rate: int,
    words: Sequence[Mapping[str, Any]] | None,
    fps: int,
    names: Sequence[str],
) -> np.ndarray:
    """渲染右侧静态层（双热力图 + 关键通道曲线 + 波形），返回 BGR 数组。"""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    _apply_matplotlib_font()
    n = int(min(gt.shape[0], pred.shape[0]))
    seconds = np.arange(n, dtype=np.float32) / float(fps)
    total = float(seconds[-1]) if n > 1 else 1.0 / float(fps)
    index = _channel_index(names)

    fig = plt.figure(figsize=(PANEL_W / PANEL_DPI, PANEL_H / PANEL_DPI), dpi=PANEL_DPI)

    for position, (label, matrix) in zip(
        (_AX_HEAT_GT, _AX_HEAT_PRED), (("truth", gt[:n]), ("prediction", pred[:n]))
    ):
        ax = fig.add_axes(position)
        ax.imshow(
            matrix.T,
            aspect="auto",
            origin="lower",
            vmin=0.0,
            vmax=1.0,
            extent=(0.0, total, 0, N_BLENDSHAPE),
            cmap="viridis",
        )
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("time (s)", fontsize=8)
        ax.tick_params(labelsize=7)

    for slot, channel in enumerate(KEY_CHANNELS):
        position = _figure_axes_position(_AX_CURVES_ORIGIN, slot // 2, slot % 2, 4, 2)
        ax = fig.add_axes(position)
        ax.plot(
            seconds, gt[:n, index[channel]], color="0.55", linewidth=0.9, linestyle="--"
        )
        ax.plot(seconds, pred[:n, index[channel]], color="#1f77b4", linewidth=1.2)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(0.0, total)
        ax.set_title(channel, fontsize=9)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.2, linewidth=0.4)

    ax = fig.add_axes(_AX_WAVE)
    if waveform is not None and waveform.size:
        step = max(1, waveform.size // PANEL_W)
        envelope = (
            np.abs(waveform[: (waveform.size // step) * step])
            .reshape(-1, step)
            .max(axis=1)
        )
        times = np.arange(envelope.size, dtype=np.float32) * step / float(sample_rate)
        ax.plot(times, envelope, color="#444444", linewidth=0.7)
    for word in words or ():
        start = float(word.get("start", 0.0))
        ax.axvline(start, color="#d62728", linewidth=0.4, alpha=0.35)
    ax.set_xlim(0.0, total)
    ax.set_ylim(
        0.0,
        max(
            float(np.max(waveform)) if waveform is not None and waveform.size else 0.1,
            0.05,
        ),
    )
    ax.set_title("audio waveform + word starts", fontsize=9)
    ax.tick_params(labelsize=7)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    buffer.seek(0)
    panel = np.asarray(Image.open(buffer).convert("RGB"))
    return np.ascontiguousarray(panel[:, :, ::-1])


def _active_word_index(
    words: Sequence[Mapping[str, Any]] | None, second: float
) -> int | None:
    """当前时刻所处的时间对齐信号词下标（不落在任何词内则 None）。"""
    if not words:
        return None
    for i, word in enumerate(words):
        start = float(word.get("start", 0.0))
        end = float(word.get("end", start))
        if start <= second <= max(end, start):
            return i
    return None


def _compose_caption(text: str, active: int | None, max_chars: int = 34) -> str:
    """截取当前台词的可显示窗口（围绕当前词），并返回待高亮的字符区间。"""
    if len(text) <= max_chars:
        return text
    if active is None:
        return text[: max_chars - 1] + "…"
    half = max(4, (max_chars - 1) // 2)
    start = max(0, active - half)
    return text[start : start + max_chars - 1] + "…"


def _draw_overlay(
    panel_bgr: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    *,
    frame_index: int,
    total_frames: int,
    fps: int,
    caption: str,
    words: Sequence[Mapping[str, Any]] | None,
    names: Sequence[str],
) -> np.ndarray:
    """在静态层上叠加游标、读数与当前台词（逐帧）。"""
    from PIL import Image, ImageDraw

    ratio = (frame_index + 0.5) / max(total_frames, 1)
    image = Image.fromarray(panel_bgr[:, :, ::-1])
    draw = ImageDraw.Draw(image)
    font = _load_cjk_font(20)
    small = _load_cjk_font(15)

    cursor_axes = [_AX_HEAT_GT, _AX_HEAT_PRED, _AX_WAVE]
    for slot in range(len(KEY_CHANNELS)):
        cursor_axes.append(
            _figure_axes_position(_AX_CURVES_ORIGIN, slot // 2, slot % 2, 4, 2)
        )
    for position in cursor_axes:
        x_px = _axis_px_x(position, ratio)
        top, bottom = _axis_px_y_bounds(position)
        draw.line([(x_px, top), (x_px, bottom)], fill=(255, 120, 0), width=1)

    index = _channel_index(names)
    seconds = frame_index / float(fps)
    readout = [
        f"{channel} {pred[frame_index, index[channel]]:.2f}/{gt[frame_index, index[channel]]:.2f}"
        for channel in KEY_CHANNELS
    ]
    if small is not None:
        # 顶部读数条：白底 + 深色字，避免压在热力图上不可读
        draw.rectangle(
            [(0, 0), (PANEL_W, _READOUT_TOP_PX + 62)],
            fill=(255, 255, 255),
        )
        draw.text(
            (10, _READOUT_TOP_PX + 2),
            f"t={seconds:5.2f}s   pred/truth",
            fill=(120, 60, 0),
            font=small,
        )
        for slot, text in enumerate(readout):
            draw.text(
                (10 + (slot % 4) * 238, _READOUT_TOP_PX + 22 + (slot // 4) * 20),
                text,
                fill=(20, 20, 20),
                font=small,
            )

    active = _active_word_index(words, seconds)
    if font is not None and caption:
        window = _compose_caption(caption, active)
        draw.rectangle(
            [(0, PANEL_H - _CAPTION_STRIP_PX), (PANEL_W, PANEL_H)],
            fill=(24, 24, 24),
        )
        draw.text(
            (16, PANEL_H - _CAPTION_STRIP_PX + 12),
            window,
            fill=(255, 255, 255),
            font=font,
        )

    array = np.asarray(image)
    return np.ascontiguousarray(array[:, :, ::-1])


def render_comparison_video(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    *,
    output_path: str | Path,
    audio_path: str | Path,
    source_video: str | Path | None = None,
    caption: str = "",
    words: Sequence[Mapping[str, Any]] | None = None,
    fps: int = FPS,
    names: Sequence[str] = BLENDSHAPE_NAMES,
) -> Path:
    """合成复核视频：左侧原视频、右侧双热力图 + 关键通道曲线 + 波形台词。

    Args:
        ground_truth: 真值 Blendshape ``(T, 52)``。
        prediction: 预测 Blendshape ``(T, 52)``（与真值等长时最清晰）。
        output_path: 输出 MP4 路径（自动建父目录）。
        audio_path: 人声音轨（16kHz 单声道；内部重采样后编码 AAC）。
        source_video: 原视频路径；None 时左半屏留黑并提示。
        caption: 当前台词（中文，经 PIL + Noto Sans CJK 渲染）。
        words: 时间对齐信号 ``[{start, end, text}, ...]``，用于标注词边界。
        fps: 输出帧率，恒与 Blendshape 契约一致。
        names: 52 个通道名。
    Returns:
        实际写入路径。
    """
    import av
    import soundfile as sf

    gt = _require_2d(ground_truth, "ground_truth")
    pred = _require_2d(prediction, "prediction")
    total_frames = int(min(gt.shape[0], pred.shape[0]))
    if total_frames < 1:
        raise ValueError("至少需要 1 帧才能合成复核视频")

    waveform, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    right_static = _render_right_panel(
        gt, pred, waveform, int(sample_rate), words, fps, names
    )

    reader = _SourceVideoReader(source_video) if source_video is not None else None
    path = Path(output_path).with_suffix(".mp4")
    path.parent.mkdir(parents=True, exist_ok=True)

    container = av.open(str(path), mode="w")
    video_stream = container.add_stream("libx264", rate=fps)
    video_stream.width = CANVAS_W
    video_stream.height = CANVAS_H
    video_stream.pix_fmt = "yuv420p"
    video_stream.options = {"crf": "23", "preset": "veryfast"}
    audio_stream = container.add_stream("aac", rate=16000)
    audio_stream.layout = "mono"
    audio_stream.bit_rate = 96000

    left_blank = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    try:
        for frame_index in range(total_frames):
            second = frame_index / float(fps)
            if reader is not None:
                frame = reader.frame_at(second)
                left = (
                    _letterbox(frame, PANEL_W, PANEL_H)
                    if frame is not None
                    else left_blank
                )
            else:
                left = left_blank
            right = _draw_overlay(
                right_static,
                gt,
                pred,
                frame_index=frame_index,
                total_frames=total_frames,
                fps=fps,
                caption=caption,
                words=words,
                names=names,
            )
            canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
            canvas[:, :PANEL_W] = left
            canvas[:, PANEL_W:] = right
            video_frame = av.VideoFrame.from_ndarray(canvas, format="bgr24")
            video_frame.pts = frame_index
            for packet in video_stream.encode(video_frame):
                container.mux(packet)
        for packet in video_stream.encode():
            container.mux(packet)

        with av.open(str(audio_path)) as source:
            in_stream = source.streams.audio[0]
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            for audio_frame in source.decode(in_stream):
                for resampled in resampler.resample(audio_frame):
                    for packet in audio_stream.encode(resampled):
                        container.mux(packet)
            for resampled in resampler.resample(None):
                for packet in audio_stream.encode(resampled):
                    container.mux(packet)
        for packet in audio_stream.encode():
            container.mux(packet)
    finally:
        if reader is not None:
            reader.close()
        container.close()
    return path
