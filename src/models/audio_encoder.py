"""Whisper 音频编码器：离线提取 1280 维音频特征，训练时投影到 d_model。

双入口（B3-10）：
  - extract(audio)：离线路径，Whisper frozen → (B, T_feat, 1280) 原始特征，
    对应 ADR 0001 的 .pt 缓存（B3-11：缓存 1280 维原始特征而非投影后 512）。
  - forward(features_1280)：训练路径，可训练投影 + 线性插值到 30 FPS（B3-5）。
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn

from src.data.utils import resolve_device, resolve_dtype

logger = logging.getLogger(__name__)


class WhisperAudioEncoder(nn.Module):
    """Whisper large-v3 encoder 封装：离线提取 + 训练投影。

    device/dtype 仅 extract() 加载 Whisper 时使用（B3-10）；
    forward() 只吃 .pt 里的 1280 维原始特征，不加载 Whisper。
    """

    #: Whisper large-v3 encoder 输出维度（固定 1280）
    FEATURE_DIM = 1280
    #: Whisper encoder 特征帧率（约 50Hz，B3-5）
    FEATURE_FPS = 50.0
    #: 目标帧率（30 FPS，B3-5）
    TARGET_FPS = 30.0

    def __init__(self, cfg: DictConfig) -> None:
        """读取配置，不触发模型下载（懒加载）。

        Args:
            cfg: model.audio_encoder 配置节，需包含 model_name / sample_rate /
                 d_model / freeze / device / dtype / max_audio_duration。
        """
        super().__init__()
        self._model_name: str = cfg.model_name
        self._sample_rate: int = cfg.sample_rate
        self.d_model: int = cfg.d_model
        self._freeze: bool = cfg.freeze
        self._device_str: str = cfg.device
        self._dtype_str: str = cfg.dtype
        # B3-8: 仅 extract 阶段的时长校验上限，不参与插值
        self._max_audio_duration: float = cfg.max_audio_duration

        self._whisper: Any | None = None
        self._feature_extractor: Any | None = None
        self.proj = nn.Linear(self.FEATURE_DIM, self.d_model)

    def _ensure_model_loaded(self) -> None:
        """懒加载 Whisper + FeatureExtractor 并冻结 encoder（仅 extract 使用）。"""
        if self._whisper is not None:
            return

        from transformers import WhisperFeatureExtractor, WhisperModel

        device = resolve_device(self._device_str)
        dtype = resolve_dtype(self._dtype_str)

        logger.info(f"加载 Whisper encoder: {self._model_name}")
        logger.info(f"  device={device}, dtype={dtype}")

        try:
            self._whisper = WhisperModel.from_pretrained(
                self._model_name,
                dtype=dtype,
                device_map=str(device),
            )
            self._feature_extractor = WhisperFeatureExtractor.from_pretrained(
                self._model_name
            )
        except Exception as e:
            raise RuntimeError(
                f"无法加载 Whisper 模型: {self._model_name}\n"
                f"请检查网络连接或模型名称。错误: {e}"
            ) from e

        if self._freeze:
            for p in self._whisper.encoder.parameters():
                p.requires_grad = False

    def extract(self, audio: torch.Tensor) -> torch.Tensor:
        """离线提取：16kHz 原始波形 → (B, T_feat, 1280)。

        Args:
            audio: 16kHz 原始波形 (B, T_audio)。
        Returns:
            1280 维原始音频特征 (B, T_feat, 1280)，无梯度（ADR 0001）。

        Raises:
            ValueError: 音频时长超过 max_audio_duration（B3-8）。
        """
        self._ensure_model_loaded()
        if self._whisper is None or self._feature_extractor is None:
            raise RuntimeError("Whisper 模型未加载")

        duration = audio.shape[-1] / self._sample_rate
        if duration > self._max_audio_duration:
            raise ValueError(
                f"音频时长 {duration:.1f}s 超过上限 {self._max_audio_duration}s"
            )

        device = resolve_device(self._device_str)
        dtype = resolve_dtype(self._dtype_str)
        # WhisperFeatureExtractor 不接受 torch (B, T) 批量形状（np.pad 维度不匹配，
        # 集成冒烟发现）：逐条转 1-D numpy；单条传数组，多条传 list。
        audio_list = (
            [a.cpu().numpy() for a in audio]
            if audio.ndim > 1
            else [audio.cpu().numpy()]
        )
        audio_arg = audio_list if len(audio_list) > 1 else audio_list[0]
        input_features = self._feature_extractor(
            audio_arg,
            sampling_rate=self._sample_rate,
            return_tensors="pt",
        ).input_features
        input_features = input_features.to(device=device, dtype=dtype)

        with torch.no_grad():
            outputs = self._whisper.encoder(input_features)
        return outputs.last_hidden_state  # (B, T_feat, 1280)

    def forward(self, features_1280: torch.Tensor) -> torch.Tensor:
        """训练路径：1280 维特征 → 投影 → 插值到 30 FPS。

        Args:
            features_1280: .pt 里的原始音频特征 (B, T_feat, 1280)。
        Returns:
            投影并插值后的音频特征 (B, T_30fps, d_model)。

        Raises:
            ValueError: 特征维度不是 1280。
        """
        B, T_feat, D = features_1280.shape
        if D != self.FEATURE_DIM:
            raise ValueError(
                f"输入特征维度 {D} ≠ {self.FEATURE_DIM}（Whisper large-v3 输出）"
            )

        # 先投影再插值：Linear 逐帧作用、与线性插值可交换，先降到 512 维更省算力（B3-5）
        # 离线 .pt 特征 dtype 跟随配置（B3-28，GPU 下为 bfloat16），
        # 投影层参数为模型训练 dtype（默认 float32）：入参统一转换（集成冒烟发现）。
        x = self.proj(
            features_1280.to(dtype=self.proj.weight.dtype)
        )  # (B, T_feat, d_model)
        target_len = int(round(T_feat * self.TARGET_FPS / self.FEATURE_FPS))

        x = x.transpose(1, 2)  # (B, C, T)
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        x = x.transpose(1, 2)  # (B, T_30fps, C)
        return x
