"""推理 API 核心：请求/结果契约 + Blendshape 生成管线（第五批 I-1…I-13）。

设计为「一个核心库 + 三种入口」（I-1）：本模块只提供纯库能力（无 argparse、
无导入副作用），CLI 与常驻服务在 :mod:`src.inference.cli` 中复用同一套
请求/响应 schema。

管线（I-2/I-3/I-4/I-5/I-6）：
    可选 demucs 人声分离 → ASRAligner（或预计算时间对齐信号）
    → Whisper 音频特征（按真实时长裁剪）→ 确定性文本摘要 → summary_to_text
    → BlendshapeGenerator.generate_codes → VQ-VAE 解码
    → Savitzky-Golay 平滑 → clip 到 [0, 1] → 落盘

领域术语见 GLOSSARY.md（推理 API / 推理请求 / 推理结果 / Blendshape 平滑）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf
import torch
from omegaconf import DictConfig, OmegaConf

from src.data.asr_align import ASRAligner
from src.data.text_summarize import build_summarizer
from src.data.utils import resolve_device
from src.models.model import BlendshapeGenerator
from src.models.text_encoder import summary_to_text
from src.models.vq_vae import VQVAE

logger = logging.getLogger(__name__)

#: Blendshape 帧率（与训练契约一致）
FPS: int = 30
#: Whisper 音频特征帧率（B3-5）
AUDIO_FEATURE_FPS: float = 50.0
#: 音频与特征采样率的 16kHz 契约
SAMPLE_RATE: int = 16000
#: 每个离散码覆盖的帧数（B3-16）
FRAMES_PER_CODE: int = 3


@dataclass(frozen=True)
class InferenceRequest:
    """单条推理请求（I-2）。

    Attributes:
        audio: 输入音频路径（wav，任意采样率，内部重采样到 16kHz 单声道）。
        current_line: 当前台词（必填，GLOSSARY.md 标准术语）。
        dialogue_context: 对话上下文（前后各 2~3 句相邻对白）。
        character_overview: 角色概述（dict 或 JSON 字符串）。
        summary: 预装配文本摘要（``{emotion, traits, context}``）；提供时优先于
            由三字段确定性装配。
        alignment: 预计算时间对齐信号 ``[{start, end, text}, ...]``；提供时跳过
            ASRAligner。
    """

    audio: str | Path
    current_line: str
    dialogue_context: str = ""
    character_overview: Mapping[str, Any] | str = ""
    summary: Mapping[str, Any] | None = None
    alignment: Sequence[Mapping[str, Any]] | None = None


@dataclass
class InferenceResult:
    """单条推理结果（I-3）。

    Attributes:
        blendshape: (round(duration×30) 向下取 3 的倍数, 52) float32，值域 [0, 1]。
        fps: 输出帧率，恒为 30。
        duration_s: 输入音频时长（秒，重采样后实测）。
        codes: 生成的离散码 (n_codes,)，诊断与复现用。
        output_path: 结果数组落盘路径；未落盘时为 None。
        timings_ms: 各阶段耗时（毫秒）。
        warnings: 非致命提示（如时间对齐信号为空、音频短于平滑窗口）。
    """

    blendshape: np.ndarray
    fps: int
    duration_s: float
    codes: np.ndarray
    output_path: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


def load_config(config_path: str | Path = "configs/config.yaml") -> DictConfig:
    """按 Hydra 入口组合完整配置（model / data / pipeline / training）。

    推理 CLI 不启动 ``@hydra.main``（子命令与 Hydra 的参数重写语义冲突），
    因此用 Hydra 组合 API 走同一份 ``defaults`` 列表，保证与训练侧一致。

    Args:
        config_path: Hydra 入口配置路径（默认 ``configs/config.yaml``）。
    Returns:
        组合后的完整配置。
    Raises:
        FileNotFoundError: 配置文件不存在。
    """
    from hydra import compose, initialize_config_dir

    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with initialize_config_dir(config_dir=str(path.parent), version_base=None):
        return cast(DictConfig, compose(config_name=path.stem))


def _with_device_dtype(cfg: DictConfig, device: str, dtype: str) -> DictConfig:
    """复制配置节并覆盖 device / dtype（不改动入参）。"""
    data = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    data["device"] = device
    data["dtype"] = dtype
    return cast(DictConfig, OmegaConf.create(data))


def _model_cfg_with_device(
    model_cfg: DictConfig, device: str, dtype: str
) -> DictConfig:
    """覆盖 model 配置里两个懒加载编码器的 device / dtype（不改动入参）。"""
    data = cast(dict[str, Any], OmegaConf.to_container(model_cfg, resolve=True))
    for key in ("audio_encoder", "text_encoder"):
        section = data.get(key)
        if isinstance(section, dict):
            section["device"] = device
            section["dtype"] = dtype
    return cast(DictConfig, OmegaConf.create(data))


# ---------------------------------------------------------------------------
# 时长 / 帧数换算（I-4）
# ---------------------------------------------------------------------------


def audio_feature_count(duration_s: float) -> int:
    """真实时长对应的 Whisper 特征帧数（50Hz，用于裁剪 30s 补零）。"""
    return int(round(duration_s * AUDIO_FEATURE_FPS))


def target_frame_count(duration_s: float) -> int:
    """输出 Blendshape 帧数：``round(duration×30)`` 向下取到 3 的倍数。"""
    frames = int(round(duration_s * FPS))
    return frames - frames % FRAMES_PER_CODE


def codes_for_duration(duration_s: float) -> int:
    """输出离散码数量 = 输出帧数 / 3（每个码覆盖 3 帧）。"""
    return target_frame_count(duration_s) // FRAMES_PER_CODE


def check_audio_duration(duration_s: float, max_duration: float) -> None:
    """校验音频时长（I-4：超过上限直接报错，不截断不分块）。

    Raises:
        ValueError: 时长为非正数或超过上限。
    """
    if duration_s <= 0:
        raise ValueError("音频时长必须大于 0")
    if duration_s > max_duration:
        raise ValueError(
            f"音频时长 {duration_s:.2f}s 超过上限 {max_duration:.1f}s（I-4）："
            f"请先把音频切分为 ≤{max_duration:.0f}s 的片段再调用推理 API"
        )


# ---------------------------------------------------------------------------
# 音频读取
# ---------------------------------------------------------------------------


def load_waveform_16k_mono(audio_path: str | Path) -> tuple[np.ndarray, float]:
    """读取音频为 16kHz 单声道 float32 波形。

    Args:
        audio_path: 音频文件路径。
    Returns:
        (waveform (T,), duration_s)。
    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 音频为空或无法解码。
    """
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")
    try:
        waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as e:  # soundfile 抛出的解码异常类型较杂
        raise ValueError(f"无法解码音频文件: {audio_path}（{e}）") from e

    mono = waveform.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        import torchaudio

        resampled = torchaudio.functional.resample(
            torch.from_numpy(mono), orig_freq=int(sample_rate), new_freq=SAMPLE_RATE
        )
        mono = resampled.numpy()
        logger.info(f"音频重采样: {sample_rate}Hz → {SAMPLE_RATE}Hz")

    if mono.size == 0:
        raise ValueError(f"音频为空: {audio_path}")
    return mono.astype(np.float32, copy=False), float(mono.shape[0]) / SAMPLE_RATE


# ---------------------------------------------------------------------------
# 后处理（I-6/I-7）
# ---------------------------------------------------------------------------


def smooth_blendshape(
    blendshape: np.ndarray,
    *,
    enabled: bool = True,
    window_length: int = 9,
    polyorder: int = 2,
) -> np.ndarray:
    """Savitzky-Golay 逐通道平滑并 clip 到 [0, 1]（I-6）。

    帧数不足一个窗口时不平滑（原样返回副本），避免 scipy 抛错。

    Args:
        blendshape: (T, 52) 数组。
        enabled: False 时原样返回副本（仍做 clip）。
        window_length: 窗口长度，必须为奇数且 > polyorder。
        polyorder: 多项式阶数。
    Returns:
        (T, 52) float32，值域 [0, 1]。
    Raises:
        ValueError: 窗口长度/阶数非法。
    """
    arr = np.asarray(blendshape, dtype=np.float32).copy()
    if not enabled:
        return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)

    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length 必须为 ≥3 的奇数，当前: {window_length}")
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError(
            f"polyorder 必须满足 0 ≤ polyorder < window_length，"
            f"当前: {polyorder} / {window_length}"
        )
    if arr.shape[0] < window_length:
        logger.warning(f"帧数 {arr.shape[0]} 少于平滑窗口 {window_length}，跳过平滑")
        return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)

    from scipy.signal import savgol_filter

    smoothed = savgol_filter(
        arr, window_length=window_length, polyorder=polyorder, axis=0
    )
    return np.clip(np.asarray(smoothed, dtype=np.float32), 0.0, 1.0).astype(
        np.float32, copy=False
    )


def plot_blendshape(
    blendshape: np.ndarray,
    output_path: str | Path,
    *,
    fps: int = FPS,
    dpi: int = 120,
) -> Path:
    """导出 52 维 Blendshape 曲线 PNG（I-7，Agg 后端，无显示依赖）。

    Args:
        blendshape: (T, 52) 数组。
        output_path: 输出 PNG 路径（自动建父目录）。
        fps: 横轴帧率，用于秒刻度。
        dpi: 输出分辨率。
    Returns:
        实际写入路径。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.asarray(blendshape, dtype=np.float32)
    path = Path(output_path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)

    seconds = np.arange(arr.shape[0], dtype=np.float32) / float(fps)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i in range(arr.shape[1]):
        ax.plot(seconds, arr[:, i], linewidth=0.7, alpha=0.6)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("blendshape weight")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(0.0, max(float(seconds[-1]) if seconds.size else 0.0, 1e-3))
    fig.tight_layout()
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 结果落盘（I-3）
# ---------------------------------------------------------------------------


def write_blendshape(
    blendshape: np.ndarray,
    output_path: str | Path,
    output_format: str = "npy",
) -> Path:
    """按格式写出 Blendshape 数组，返回实际路径（I-3）。

    - ``npy``：``np.save``（Python 生态默认）
    - ``bin``：裸 float32（小端），shape 由响应 JSON 给出，便于 UE/C#/C++ 读取
    - ``json``：嵌套数组，仅建议短片段/调试使用

    Raises:
        ValueError: 输出格式不受支持。
    """
    ext = {"npy": ".npy", "bin": ".bin", "json": ".json"}
    if output_format not in ext:
        raise ValueError(f"不支持的输出格式: {output_format}，可选: {list(ext.keys())}")
    arr = np.asarray(blendshape, dtype=np.float32)
    path = Path(output_path)
    if path.suffix != ext[output_format]:
        path = path.with_suffix(ext[output_format])
    path.parent.mkdir(parents=True, exist_ok=True)

    if output_format == "npy":
        np.save(path, arr)
    elif output_format == "bin":
        arr.astype("<f4", copy=False).tofile(path)
    else:
        with path.open("w", encoding="utf-8") as f:
            json.dump(np.round(arr, 6).tolist(), f, ensure_ascii=False)
    return path


# ---------------------------------------------------------------------------
# 请求 / 响应 schema（三种入口共用，I-1/I-3/I-10/I-11）
# ---------------------------------------------------------------------------


def request_from_dict(data: Mapping[str, Any]) -> InferenceRequest:
    """JSON 对象 → InferenceRequest（字段校验，I-2）。

    Raises:
        ValueError: 必填字段缺失或类型错误。
    """
    if not isinstance(data, Mapping):
        raise ValueError("推理请求必须是 JSON 对象")

    audio = data.get("audio")
    if not isinstance(audio, str) or not audio.strip():
        raise ValueError("字段 audio 必填，且为音频文件路径字符串")

    current_line = data.get("current_line")
    if not isinstance(current_line, str) or not current_line.strip():
        raise ValueError("字段 current_line 必填，且不能为空")

    dialogue_context = data.get("dialogue_context") or ""
    if not isinstance(dialogue_context, str):
        raise ValueError("字段 dialogue_context 必须是字符串")

    character_overview = data.get("character_overview") or ""
    if not isinstance(character_overview, (str, Mapping)):
        raise ValueError("字段 character_overview 必须是 JSON 对象或字符串")

    summary = data.get("summary")
    if summary is not None and not isinstance(summary, Mapping):
        raise ValueError("字段 summary 必须是 JSON 对象")

    alignment = data.get("alignment")
    if alignment is not None and not isinstance(alignment, (list, tuple)):
        raise ValueError("字段 alignment 必须是数组")

    return InferenceRequest(
        audio=audio,
        current_line=current_line,
        dialogue_context=dialogue_context,
        character_overview=character_overview,
        summary=summary,
        alignment=alignment,
    )


def request_to_dict(request: InferenceRequest) -> dict[str, Any]:
    """InferenceRequest → JSON 可序列化字典。"""
    return {
        "audio": str(request.audio),
        "current_line": request.current_line,
        "dialogue_context": request.dialogue_context,
        "character_overview": request.character_overview,
        "summary": request.summary,
        "alignment": list(request.alignment) if request.alignment is not None else None,
    }


def codes_sha1(codes: np.ndarray) -> str:
    """离散码序列的 SHA1（诊断/复现，I-3）。"""
    return hashlib.sha1(np.asarray(codes, dtype=np.int64).tobytes()).hexdigest()


def result_to_response(
    result: InferenceResult, *, inline: bool = False
) -> dict[str, Any]:
    """InferenceResult → 响应 JSON（I-3）。"""
    response: dict[str, Any] = {
        "status": "ok",
        "fps": int(result.fps),
        "duration_s": round(float(result.duration_s), 4),
        "shape": [int(result.blendshape.shape[0]), int(result.blendshape.shape[1])],
        "output": result.output_path,
        "diagnostics": {
            "n_codes": int(result.codes.shape[0]),
            "codes_sha1": codes_sha1(result.codes),
            "timings_ms": {k: round(float(v), 2) for k, v in result.timings_ms.items()},
            "warnings": list(result.warnings),
        },
    }
    if inline:
        response["blendshape"] = np.round(
            result.blendshape.astype(np.float64), 6
        ).tolist()
    return response


def error_response(message: str, error_code: str = "internal_error") -> dict[str, Any]:
    """错误响应（I-10：单条请求失败不得终止常驻服务）。"""
    return {"status": "error", "error_code": error_code, "message": message}


def error_response_from_exception(exc: BaseException) -> dict[str, Any]:
    """按异常类型映射错误码。"""
    if isinstance(exc, FileNotFoundError):
        code = "audio_not_found"
    elif isinstance(exc, ValueError):
        code = "invalid_request"
    elif isinstance(exc, RuntimeError):
        code = "runtime_error"
    else:
        code = "internal_error"
    return error_response(str(exc), code)


# ---------------------------------------------------------------------------
# 模型构建（可被测试替换，I-9）
# ---------------------------------------------------------------------------


def resolve_weights_path(
    explicit: str | None, weights_dir: str | Path, default_relative: str
) -> Path:
    """解析权重路径：显式路径优先，否则 ``{weights_dir}/{default_relative}``。"""
    if explicit:
        return Path(str(explicit))
    return Path(weights_dir) / default_relative


def build_inference_models(
    model_cfg: DictConfig,
    vqvae_checkpoint: str | Path,
    generator_checkpoint: str | Path,
    device: torch.device,
) -> BlendshapeGenerator:
    """构建并加载推理用主模型（VQ-VAE 冻结 + BERT 物化后严格加载，I-9）。

    Raises:
        ValueError: 任一 checkpoint 不存在。
    """
    if not Path(vqvae_checkpoint).is_file():
        raise ValueError(f"vqvae_checkpoint 不存在: {vqvae_checkpoint}")
    vqvae = VQVAE(model_cfg)
    vqvae.load_state_dict(
        torch.load(vqvae_checkpoint, weights_only=True, map_location="cpu"), strict=True
    )
    generator = BlendshapeGenerator(model_cfg, vqvae)
    generator.load_generator_checkpoint(str(generator_checkpoint))
    generator = generator.to(device)
    generator.eval()
    return generator


# ---------------------------------------------------------------------------
# 核心引擎
# ---------------------------------------------------------------------------


class BlendshapeInference:
    """推理引擎：一次构建、多次 infer（I-1）。

    构造时加载全部模型（Whisper 与 BERT 懒加载，首次 infer 时物化），
    之后每條请求只付推理时间——这是「常驻服务」相对「每次起进程」的核心收益。
    """

    def __init__(
        self,
        cfg: DictConfig,
        *,
        device: str | None = None,
        dtype: str | None = None,
        weights_dir: str | None = None,
    ) -> None:
        """构建引擎。

        Args:
            cfg: 完整项目配置（``load_config`` 的产物，含 model/data/pipeline）。
            device: 覆盖 ``pipeline.inference.device``。
            dtype: 覆盖 ``pipeline.inference.dtype``。
            weights_dir: 覆盖 ``pipeline.inference.weights_dir``。
        """
        inf_cfg = cfg.pipeline.inference
        self._inf_cfg = inf_cfg
        self._device_str = str(device or inf_cfg.get("device", "cuda"))
        self._dtype_str = str(dtype or inf_cfg.get("dtype", "bfloat16"))
        resolved_weights_dir = str(
            weights_dir or inf_cfg.get("weights_dir", "checkpoints/full")
        )
        self._weights_dir = Path(resolved_weights_dir)
        self._max_audio_duration = float(inf_cfg.get("max_audio_duration", 30.0))
        self._max_words = int(cfg.data.max_words)
        self._output_dir = Path(str(inf_cfg.get("output_dir", "outputs/inference")))
        self._default_output_format = str(inf_cfg.get("output_format", "npy"))

        smoothing = inf_cfg.get("smoothing", {})
        self._smoothing_enabled = bool(smoothing.get("enabled", True))
        self._window_length = int(smoothing.get("window_length", 9))
        self._polyorder = int(smoothing.get("polyorder", 2))
        # 构造期即校验平滑参数，避免每次 infer 才失败
        if self._smoothing_enabled and (
            self._window_length < 3
            or self._window_length % 2 == 0
            or self._polyorder >= self._window_length
            or self._polyorder < 0
        ):
            raise ValueError(
                f"平滑参数非法: window_length={self._window_length}, "
                f"polyorder={self._polyorder}（须为奇数且 > polyorder）"
            )

        self._device = resolve_device(self._device_str)
        model_cfg = _model_cfg_with_device(cfg.model, self._device_str, self._dtype_str)
        align_cfg = _with_device_dtype(
            cfg.pipeline.asr_align, self._device_str, self._dtype_str
        )
        self._model_cfg = model_cfg
        self._align_cfg = align_cfg
        self._summarizer = build_summarizer(cfg.pipeline.text_summarize)
        self._aligner = ASRAligner(align_cfg)
        self._separator: Any = None

        vqvae_ckpt = resolve_weights_path(
            inf_cfg.get("vqvae_checkpoint"),
            resolved_weights_dir,
            "vqvae/vqvae_final.pt",
        )
        generator_ckpt = resolve_weights_path(
            inf_cfg.get("generator_checkpoint"),
            resolved_weights_dir,
            "transformer/generator_final.pt",
        )
        self._vqvae_checkpoint = vqvae_ckpt
        self._generator_checkpoint = generator_ckpt
        self._generator = build_inference_models(
            model_cfg, vqvae_ckpt, generator_ckpt, self._device
        )

    # ---- 公开 API ---------------------------------------------------------

    def infer(
        self,
        request: InferenceRequest,
        *,
        output: str | Path | None = None,
        output_format: str | None = None,
        plot: str | Path | None = None,
    ) -> InferenceResult:
        """执行一次完整推理（I-2…I-6）。

        Args:
            request: 推理请求。
            output: 结果数组落盘路径；None 则不落盘。
            output_format: ``npy`` / ``bin`` / ``json``，默认取配置。
            plot: 可视化 PNG 路径；None 则跳过。
        Returns:
            InferenceResult。
        """
        timings: dict[str, float] = {}
        warnings: list[str] = []
        started = time.perf_counter()

        if (
            not isinstance(request.current_line, str)
            or not request.current_line.strip()
        ):
            raise ValueError("current_line 必填，且不能为空")

        # 1) 可选人声分离（I-5）
        t0 = time.perf_counter()
        audio_path = Path(request.audio)
        if bool(self._inf_cfg.get("separate_vocals", {}).get("enabled", False)):
            audio_path = self._separate_vocals(audio_path)
        timings["separate_vocals_ms"] = (time.perf_counter() - t0) * 1000.0

        # 2) 读取音频 + 时长校验（I-4）
        waveform, duration_s = load_waveform_16k_mono(audio_path)
        check_audio_duration(duration_s, self._max_audio_duration)

        # 3) 时间对齐信号（I-2：预计算优先）
        t0 = time.perf_counter()
        words = self._time_alignment(request, audio_path)
        if not words:
            warnings.append("时间对齐信号为空：Cross-Attention 仅使用文本嵌入")
        timings["align_ms"] = (time.perf_counter() - t0) * 1000.0

        # 4) 文本摘要 → BERT 输入文本
        t0 = time.perf_counter()
        text = self._build_text(request)
        timings["text_ms"] = (time.perf_counter() - t0) * 1000.0

        # 5) 音频特征（按真实时长裁剪）→ 自回归生成离散码
        t0 = time.perf_counter()
        audio_features = self._audio_features(waveform)
        timings["audio_features_ms"] = (time.perf_counter() - t0) * 1000.0

        n_codes = min(
            codes_for_duration(duration_s), self._available_codes(audio_features)
        )
        if n_codes < 1:
            raise ValueError(f"音频过短（{duration_s:.3f}s），无法生成至少 1 个离散码")

        t0 = time.perf_counter()
        codes_tensor = self._generator.generate_codes(
            audio_features,
            [text],
            self._timestamps_tensor(words),
            max_codes=n_codes,
        )
        blendshape_tensor = self._generator.decode_codes(codes_tensor)
        blendshape = blendshape_tensor[0].detach().cpu().numpy().astype(np.float32)
        codes = codes_tensor[0].detach().cpu().numpy().astype(np.int64)
        timings["generate_ms"] = (time.perf_counter() - t0) * 1000.0

        # 6) 平滑 + clip（I-6）
        t0 = time.perf_counter()
        if blendshape.shape[0] < self._window_length and self._smoothing_enabled:
            warnings.append(
                f"帧数 {blendshape.shape[0]} 少于平滑窗口 {self._window_length}，已跳过平滑"
            )
        blendshape = smooth_blendshape(
            blendshape,
            enabled=self._smoothing_enabled,
            window_length=self._window_length,
            polyorder=self._polyorder,
        )
        timings["smooth_ms"] = (time.perf_counter() - t0) * 1000.0

        result = InferenceResult(
            blendshape=blendshape,
            fps=FPS,
            duration_s=duration_s,
            codes=codes,
            output_path=None,
            timings_ms=timings,
            warnings=warnings,
        )

        # 7) 落盘（I-3）
        if output is not None:
            fmt = output_format or self._default_output_format
            written = write_blendshape(blendshape, output, fmt)
            result.output_path = str(written)
        if plot is not None:
            plot_blendshape(blendshape, plot)

        timings["total_ms"] = (time.perf_counter() - started) * 1000.0
        return result

    def infer_batch(
        self,
        requests: Iterable[InferenceRequest],
        *,
        output_dir: str | Path | None = None,
        output_format: str | None = None,
    ) -> Iterator[InferenceResult]:
        """顺序执行多条请求（I-11：批量入口）。"""
        for index, request in enumerate(requests):
            out: Path | None = None
            if output_dir is not None:
                stem = Path(request.audio).stem
                out = Path(output_dir) / f"{index:04d}_{stem}"
            yield self.infer(request, output=out, output_format=output_format)

    def default_output_path(self, request: InferenceRequest) -> Path:
        """单条请求的默认落盘路径（``{output_dir}/{audio_stem}.npy``）。"""
        fmt = self._default_output_format
        return self._output_dir / f"{Path(request.audio).stem}.{fmt}"

    @property
    def output_dir(self) -> Path:
        """产物目录（结果数组 / 分离人声 / 可视化，I-3/I-5/I-7）。"""
        return self._output_dir

    # ---- 内部步骤 ---------------------------------------------------------

    def _separate_vocals(self, audio_path: Path) -> Path:
        """demucs 人声分离（I-5，复用 preprocess 的 Separator 用法）。"""
        import torchaudio
        from demucs.api import (  # pyright: ignore[reportMissingImports]
            Separator,
        )

        if not audio_path.is_file():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")
        if self._separator is None:
            model_name = str(
                self._inf_cfg.get("separate_vocals", {}).get("model", "htdemucs")
            )
            logger.info(f"加载 demucs 模型: {model_name}")
            self._separator = Separator(model=model_name)
        separator = self._separator
        _, separated = separator.separate_audio_file(str(audio_path))
        out_path = self._output_dir / "separated" / f"{audio_path.stem}_vocals.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(out_path), separated["vocals"].cpu(), separator.samplerate)
        return out_path

    def _time_alignment(
        self, request: InferenceRequest, audio_path: Path
    ) -> list[dict[str, Any]]:
        """取时间对齐信号：预计算优先，否则调用 ASRAligner（I-2）。"""
        if request.alignment is not None:
            return [dict(item) for item in request.alignment]
        aligned = self._aligner.align(str(audio_path), request.current_line)
        return [dict(item) for item in aligned]

    def _build_text(self, request: InferenceRequest) -> str:
        """预装配文本摘要优先，否则由三字段确定性装配（I-2）。"""
        if request.summary is not None:
            if not isinstance(request.summary, Mapping):
                raise ValueError("summary 必须是 JSON 对象")
            summary: Mapping[str, Any] = request.summary
        else:
            overview = request.character_overview
            if not isinstance(overview, str):
                overview = json.dumps(overview, ensure_ascii=False)
            summary = self._summarizer.summarize(
                request.current_line,
                request.dialogue_context,
                overview,
            )
        return summary_to_text(dict(summary))

    def _audio_features(self, waveform: np.ndarray) -> torch.Tensor:
        """Whisper 特征 + 按真实时长裁剪掉 30s 补零（I-4）。"""
        with torch.no_grad():
            audio = torch.from_numpy(waveform)[None].to(self._device)
            features = self._generator.audio_encoder.extract(audio)
        n_feat = min(
            audio_feature_count(len(waveform) / SAMPLE_RATE), features.shape[1]
        )
        return features[:, :n_feat]

    def _available_codes(self, audio_features: torch.Tensor) -> int:
        """裁剪后音频特征可支撑的离散码数（与 generate 的 T30//3 一致）。"""
        t30 = int(round(audio_features.shape[1] * FPS / AUDIO_FEATURE_FPS))
        return (t30 - t30 % FRAMES_PER_CODE) // FRAMES_PER_CODE

    def _timestamps_tensor(self, words: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        """词级时间戳 → (1, N, 2) float32（截到训练期 max_words 上界）。"""
        rows = [
            [float(word["start"]), float(word["end"])]
            for word in words[: self._max_words]
        ]
        if len(words) > self._max_words:
            logger.warning(
                f"时间对齐信号 {len(words)} 词超过 max_words={self._max_words}，已截尾"
            )
        return torch.tensor([rows], dtype=torch.float32, device=self._device)
