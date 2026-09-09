"""Fusion Transformer：跨模态融合表示层。

将 30 FPS 音频特征与右移离散码嵌入拼接为输入序列，经多层 Transformer
Decoder（每层 Self-Attention + Cross-Attention + FFN，ADR 0003）融合，
返回与输入等长的隐状态序列。Cross-Attention 的 Key/Value 为
[文本嵌入; 时间对齐信号]（B3-2）。

架构决议：B3-15…B3-24（docs/plans/fusion-model-plan.md）：
  - B3-15：音频块双向、码块因果的自回归逐码预测
  - B3-16：入口平均池化 30→10Hz（avg_pool1d k=3/s=3），契约 T30 % 3 == 0
  - B3-17：整条输入统一固定 Sinusoidal 位置编码；K/V 不加；max_input_len 超限报错
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn


class FusionTransformer(nn.Module):
    """Fusion Transformer：跨模态融合表示层（纯 torch，无预训练模型）。

    Input:  audio_30fps (B, T30, d_model) + code_input (B, T_code, d_model)
            + memory (B, 1+N, d_model)
    Output: (B, T + T_code, d_model)，码块半段由调用方按 [:, T:] 切片。
    """

    def __init__(self, cfg: DictConfig) -> None:
        """读取配置，无预训练模型、无 device/dtype 懒加载。

        Args:
            cfg: model.fusion 配置节，需包含 d_model / n_layers / n_heads /
                 dim_ff / dropout / activation / max_input_len。
        """
        super().__init__()
        self.d_model: int = cfg.d_model
        self.max_input_len: int = cfg.max_input_len

        # B3-17：固定 Sinusoidal 位置编码，无学习参数
        self.pos_enc: torch.Tensor  # 显式标注，帮助 Pyright 识别 register_buffer 类型
        self.register_buffer(
            "pos_enc", self._build_position_encoding(self.max_input_len, self.d_model)
        )

        # ADR 0003：6 层 Decoder，每层 Self-Attn + Cross-Attn + FFN
        layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.dim_ff,
            dropout=cfg.dropout,
            activation=cfg.activation,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.n_layers)

    @staticmethod
    def _build_position_encoding(max_len: int, d_model: int) -> torch.Tensor:
        """Vaswani 固定 Sinusoidal 位置编码（B3-17）。

        Args:
            max_len: 位置编码最大长度（= max_input_len）。
            d_model: 隐维度，需为偶数。
        Returns:
            (max_len, d_model) float32 位置编码张量。
        """
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    @staticmethod
    def _build_block_mask(t_audio: int, t_code: int) -> torch.Tensor:
        """构造块掩码：音频块双向、码块因果、码可看全部音频（B3-15）。

        Args:
            t_audio: 音频块长度（10Hz 码率下）。
            t_code: 码块长度。
        Returns:
            (t_audio+t_code, t_audio+t_code) bool 掩码，True = 禁止 attend。
        """
        total = t_audio + t_code
        mask = torch.triu(torch.ones(total, total, dtype=torch.bool), diagonal=1)
        mask[:t_audio, :t_audio] = False  # 音频块双向
        mask[t_audio:, :t_audio] = False  # 码可看全部音频
        return mask

    def _downsample_audio(self, audio_30fps: torch.Tensor) -> torch.Tensor:
        """无参数平均池化 30→10Hz，与码率对齐（B3-16）。

        Args:
            audio_30fps: 30 FPS 音频特征 (B, T30, d_model)，T30 已校验可被 3 整除。
        Returns:
            10Hz 音频特征 (B, T, d_model)。
        """
        return F.avg_pool1d(
            audio_30fps.transpose(1, 2), kernel_size=3, stride=3
        ).transpose(1, 2)

    def forward(
        self,
        audio_30fps: torch.Tensor,
        code_input: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """融合前向：音频 + 码嵌入 → 融合隐状态。

        Args:
            audio_30fps: 30 FPS 音频特征 (B, T30, d_model)，T30 必须能被 3 整除（B3-16）。
            code_input: 右移后的码嵌入（含 start，B3-20）(B, T_code, d_model)。
            memory: Cross-Attention K/V = [文本嵌入; 时间对齐信号] (B, 1+N, d_model)。
            memory_key_padding_mask: memory 的 padding 掩码 (B, 1+N)，True = 忽略。
        Returns:
            融合隐状态 (B, T + T_code, d_model)。
        Raises:
            ValueError: T30 非 3 整数倍 / 码长度超过音频码长度 / 拼接长度超 max_input_len。
        """
        T30 = audio_30fps.shape[1]
        if T30 % 3 != 0:
            raise ValueError(
                f"音频帧数 T30={T30} 必须能被 3 整除（每个离散码覆盖 3 帧，B3-16）"
            )

        # B3-16：无参数平均池化 30→10Hz，与码率对齐
        audio_10 = self._downsample_audio(audio_30fps)  # (B, T, d_model)
        T = audio_10.shape[1]
        T_code = code_input.shape[1]
        if T_code > T:
            raise ValueError(
                f"码长度 T_code={T_code} 超过音频码长度 T={T}"
                f"（训练等长契约在 BlendshapeGenerator.forward 断言，B3-16/B3-24）"
            )

        seq_len = T + T_code
        if seq_len > self.max_input_len:
            raise ValueError(
                f"拼接输入长度 {seq_len} 超过 max_input_len={self.max_input_len}（B3-17）"
            )

        # B3-17：整条输入统一位置编码，buffer 随输入 dtype
        seq = torch.cat([audio_10, code_input], dim=1)  # (B, seq_len, d_model)
        seq = seq + self.pos_enc[:seq_len].to(dtype=seq.dtype)

        attn_mask = self._build_block_mask(T, T_code).to(device=seq.device)
        return self.decoder(
            seq,
            memory,
            tgt_mask=attn_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
