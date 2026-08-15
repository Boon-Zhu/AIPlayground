"""时间对齐信号嵌入层：词级时间戳 → 逐词时间序列。

将 ASR 对齐器输出的词级时间戳 (start, end) 编码为 d_model 维嵌入序列，
供后半 Fusion Transformer 与文本嵌入在序列维度拼接为 Key/Value（B3-2）。
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn


class AlignmentEmbedding(nn.Module):
    """时间对齐信号嵌入层：词级时间戳 (start,end) → 逐词时间序列 (N_words, d_model)。

    编码方式（B3-1 / B3-12）：
      对 start/end 各计算固定正弦频率基编码
        enc(t) = [sin(t·f_0), cos(t·f_0), …, sin(t·f_63), cos(t·f_63)]
      拼接 start/end 得 4·n_freq = 256 维，经可训练投影 Linear(256, d_model)。
      频率基按 Fourier 几何间隔覆盖 [~0.1 Hz, ~50 Hz]，固定不训练
      （30~50h 数据量不足以训练可学习时间嵌入，固定基提供结构先验）。

    JSON→tensor 转换（[{text,start,end,score}] 解析、max_words 截断/补齐）
    属后半 Dataset 职责，本层只收数值张量（B3-9）。
    """

    #: 正弦频率数量（B3-12）
    N_FREQ = 64
    #: 频率基下界（Hz），覆盖约 10s 级时间定位
    F_MIN = 0.1
    #: 频率基上界（Hz），覆盖约 20ms 级时间定位
    F_MAX = 50.0

    def __init__(self, cfg: DictConfig) -> None:
        """读取配置，无预训练模型、无 device/dtype 懒加载。

        Args:
            cfg: model.alignment 配置节，需包含 d_model。
        """
        super().__init__()
        self.d_model: int = cfg.d_model
        self.n_freq: int = self.N_FREQ

        self._freqs: torch.Tensor  # 显式标注，帮助 Pyright 识别 register_buffer 类型
        self.register_buffer("_freqs", self._build_frequencies(self.n_freq))
        self.proj = nn.Linear(4 * self.n_freq, self.d_model)

    @staticmethod
    def _build_frequencies(n_freq: int) -> torch.Tensor:
        """按几何间隔生成正弦频率基（Fourier 频率基，B3-12）。

        Args:
            n_freq: 频率数量。
        Returns:
            (n_freq,) float32 频率张量，f_0=F_MIN、f_{n_freq-1}=F_MAX。
        """
        if n_freq <= 1:
            return torch.tensor([AlignmentEmbedding.F_MIN], dtype=torch.float32)
        scale = (AlignmentEmbedding.F_MAX / AlignmentEmbedding.F_MIN) ** (
            1.0 / (n_freq - 1)
        )
        indices = torch.arange(n_freq, dtype=torch.float32)
        return AlignmentEmbedding.F_MIN * (scale**indices)

    def _encode(self, t: torch.Tensor) -> torch.Tensor:
        """对时间值计算正弦频率编码。

        Args:
            t: 时间值 (B, N_words)。
        Returns:
            编码 (B, N_words, 2·n_freq)。
        """
        angles = t.unsqueeze(-1) * self._freqs  # (B, N, n_freq)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        """将词级时间戳编码为逐词时间对齐嵌入序列。

        Args:
            timestamps: 词级时间戳 (B, N_words, 2)，[..., 0]=start、[..., 1]=end（秒）。
        Returns:
            时间对齐嵌入 (B, N_words, d_model)。
        """
        start = timestamps[..., 0]
        end = timestamps[..., 1]
        start_enc = self._encode(start)  # (B, N, 2·n_freq)
        end_enc = self._encode(end)  # (B, N, 2·n_freq)
        emb = torch.cat([start_enc, end_enc], dim=-1)  # (B, N, 4·n_freq)
        return self.proj(emb)  # (B, N_words, d_model)
