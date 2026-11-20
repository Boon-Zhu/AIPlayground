"""VQ-VAE 模型：Encoder / Quantizer (Codebook) / Decoder / VQVAE 组装。

编码器将 Blendshape 序列压缩为潜变量，量化器通过最近邻查找将潜变量映射到
离散码，解码器从量化后的潜变量重建 Blendshape 序列。码本使用 EMA 更新。

架构参数硬编码，如需调整在此修改：
  - Encoder: Conv1d(52→128, k=7) → 3× ResBlock(stride=3/s=1/s=1) → Conv1d(→256)
  - Decoder: Conv1d(256→256) → 2× ResBlock(s=1) → ResBlock(s=3, transpose) → Conv1d(→52)
  - ResBlock: k=3, GELU, 无 Norm, 无 Dropout
"""

from collections.abc import Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig


def _resolve_activation(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """将配置中的激活函数名解析为 PyTorch 函数。"""
    activations: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "gelu": F.gelu,
        "relu": F.relu,
        "silu": F.silu,
        "tanh": torch.tanh,
    }
    if name not in activations:
        raise ValueError(f"不支持的激活函数: {name}，可选: {list(activations.keys())}")
    return activations[name]


class _ResBlock(nn.Module):
    """一维残差块：Conv1d → GELU → Conv1d + skip。

    支持三种模式：
      - stride=1:           普通残差（保持长度和通道，skip = Identity）
      - stride>1, transpose=False:  下采样残差（T → T//stride, in_ch → out_ch）
      - stride>1, transpose=True:   上采样残差（T → T*stride, in_ch → out_ch）

    无 Normalization，无 Dropout（决议 #3, #15）。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        transpose: bool = False,
    ) -> None:
        super().__init__()

        if transpose:
            # 上采样：ConvTranspose1d(k=3,s=stride) → GELU → Conv1d(k=3,p=1)
            self.conv1: nn.Module = nn.ConvTranspose1d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=0
            )
            self.conv2: nn.Module = nn.Conv1d(
                out_channels, out_channels, kernel_size=3, padding=1
            )
            # skip 同样使用 k=3 确保精确 stride 倍上采样
            self.skip: nn.Module = nn.ConvTranspose1d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=0
            )
        elif stride > 1:
            # 下采样：Conv1d(k=3,s=stride) → GELU → Conv1d(k=3,p=1)
            self.conv1 = nn.Conv1d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=0
            )
            self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
            # 1×1 Conv1d(stride=stride) 匹配维度和时间分辨率
            self.skip = nn.Conv1d(
                in_channels, out_channels, kernel_size=1, stride=stride
            )
        else:
            # 普通残差：Conv1d(k=3,p=1) → GELU → Conv1d(k=3,p=1)
            self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x (B, C_in, T_in). Returns: (B, C_out, T_out)."""
        residual = self.skip(x)
        out = self.conv1(x)
        out = F.gelu(out)
        out = self.conv2(out)
        return out + residual


class _VQVAEEncoder(nn.Module):
    """VQ-VAE 编码器：5 层残差结构，3× 时间压缩。

    Input:  (B, T, 52)
    Output: (B, T//3, 256)

    架构（硬编码）：
      Conv1d(52→128, k=7, p=3) → GELU
      ResBlock(128→256, stride=3)   [3× downsample]
      ResBlock(256→256, stride=1)
      ResBlock(256→256, stride=1)
      Conv1d(256→256, k=3, p=1)     [no activation]
    """

    def __init__(self, n_blendshape: int, latent_dim: int, activation: str) -> None:
        super().__init__()
        self.activation = _resolve_activation(activation)

        self.stem_conv = nn.Conv1d(n_blendshape, 128, kernel_size=7, padding=3)
        self.block1 = _ResBlock(128, 256, stride=3, transpose=False)  # 3× downsample
        self.block2 = _ResBlock(256, 256, stride=1)
        self.block3 = _ResBlock(256, 256, stride=1)
        self.tail = nn.Conv1d(256, latent_dim, kernel_size=3, padding=1)  # 无激活函数

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Blendshape 序列 (B, T, 52)，T 必须能被 3 整除。
        Returns:
            潜变量 (B, T//3, latent_dim)。
        """
        T_in = x.shape[1]
        if T_in % 3 != 0:
            raise ValueError(f"输入时间步数 T={T_in} 必须能被 3 整除")

        x = x.transpose(1, 2)  # (B, T, C) → (B, C, T)
        x = self.activation(self.stem_conv(x))  # (B, 128, T)
        x = self.block1(x)  # (B, 256, T//3)
        x = self.block2(x)  # (B, 256, T//3)
        x = self.block3(x)  # (B, 256, T//3)
        x = self.tail(x)  # (B, 256, T//3)
        x = x.transpose(1, 2)  # (B, C, T) → (B, T, C)
        return x


class _VQVAEQuantizer(nn.Module):
    """VQ-VAE 量化器：码本（最近邻查找）+ EMA 更新 + 直通估计器。

    Input:  z (B, T_latent, latent_dim)
    Output: z_q (B, T_latent, latent_dim), code_indices (B, T_latent), commitment_loss (scalar)

    码本初始化：Uniform(-1/K, 1/K)（决议 #8）。
    EMA 更新流程（决议 #4）：
      1. L2 距离 → argmin → 分配索引
      2. one-hot → cluster_size
      3. ema_cluster_size = γ · old + (1-γ) · new
      4. embed_sum = one_hot.T @ z_flat
      5. ema_embed_avg = γ · old + (1-γ) · new
      6. Laplace 平滑: smoothed = ema_cluster_size + ε·K
      7. codebook = ema_embed_avg / smoothed
    Commitment loss 在 Quantizer 内部计算（决议 #18）。
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.K: int = cfg.codebook_size
        self.D: int = cfg.latent_dim
        self.ema_decay: float = cfg.ema_decay
        self.ema_epsilon: float = cfg.ema_epsilon

        # 码本：Uniform(-1/K, 1/K) 初始化（决议 #8）
        init_bound = 1.0 / self.K
        codebook = torch.empty(self.K, self.D).uniform_(-init_bound, init_bound)
        self.codebook: torch.Tensor  # 显式标注，帮助 Pyright 识别 register_buffer 类型
        self.register_buffer("codebook", codebook)

        # EMA 缓冲区（register_buffer 确保在 state_dict() 中，随 checkpoint 保存）
        self._ema_cluster_size: torch.Tensor
        self.register_buffer("_ema_cluster_size", torch.zeros(self.K))
        self._ema_embed_avg: torch.Tensor
        self.register_buffer("_ema_embed_avg", self.codebook.clone())

    def forward(
        self, z: torch.Tensor, valid_codes: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            z: 潜变量 (B, T_latent, D)。
            valid_codes: 可选有效码数 (B,)，无效位置不计 commitment 或 EMA。
        Returns:
            dict: {
                "latent_q": 量化后潜变量 (B, T_latent, D),
                "code_indices": 离散码索引 (B, T_latent),
                "commitment_loss": 标量 commitment loss,
            }
        """
        B, T, D = z.shape
        z_flat = z.reshape(-1, D)  # (B*T, D)

        # L2 距离: ||z - e||^2 = ||z||^2 + ||e||^2 - 2·z·e^T
        z_sq = (z_flat**2).sum(dim=1, keepdim=True)  # (B*T, 1)
        e_sq = (self.codebook**2).sum(dim=1).unsqueeze(0)  # (1, K)
        dist = z_sq + e_sq - 2 * (z_flat @ self.codebook.T)  # (B*T, K)

        # 最近邻查找
        indices_flat = dist.argmin(dim=1)  # (B*T,)
        z_q_flat = self.codebook[indices_flat]  # (B*T, D)

        # Commitment loss: MSE(z, z_q.detach())（决议 #18）
        valid = torch.ones(B * T, device=z.device, dtype=torch.bool)
        if valid_codes is not None:
            if valid_codes.shape != (B,) or bool(
                ((valid_codes < 0) | (valid_codes > T)).any()
            ):
                raise ValueError("valid_codes 必须为 (B,) 且位于 [0,T_latent]")
            valid = (
                torch.arange(T, device=z.device)[None, :]
                < valid_codes.to(z.device)[:, None]
            ).reshape(-1)
        errors = (z_flat - z_q_flat.detach()).square().mean(dim=-1)
        commitment_loss = (errors * valid).sum() / valid.sum().clamp(min=1)

        # 直通估计器（Straight-through estimator）
        z_q_st_flat = z_flat + (z_q_flat - z_flat).detach()

        # EMA 更新（仅训练时）
        if self.training and bool(valid.any()):
            one_hot = F.one_hot(indices_flat[valid], num_classes=self.K).float()
            self._ema_update(z_flat[valid], one_hot)

        # 恢复形状
        z_q_st = z_q_st_flat.reshape(B, T, D)
        indices = indices_flat.reshape(B, T)

        return {
            "latent_q": z_q_st,
            "code_indices": indices,
            "commitment_loss": commitment_loss,
        }

    def decode_from_codes(self, indices: torch.Tensor) -> torch.Tensor:
        """将离散码索引解码为量化潜变量。

        Args:
            indices: 离散码索引 (B, T_latent)，值域 [0, K-1]。
        Returns:
            量化潜变量 (B, T_latent, D)。
        """
        return self.codebook[indices]

    def _ema_update(self, z_flat: torch.Tensor, one_hot: torch.Tensor) -> None:
        """EMA 更新码本权重（仅训练时调用）。

        整个更新必须在 ``torch.no_grad()`` 下执行：EMA 只写缓冲区、不参与反向传播，
        而 ``_ema_cluster_size`` / ``_ema_embed_avg`` 是**持久 buffer**。若在其上做
        涉及 ``z_flat``（需要梯度）的 in-place 运算，buffer 会被挂上 grad_fn，autograd
        图随训练步数累积——实测每步泄漏一张 (B*T, K) 的 one-hot（batch 32 / T_latent 30 /
        K 512 ≈ 2 MiB/step），约 1 万步即撑爆 24GB 显存。
        """
        with torch.no_grad():
            # cluster_size: 每个码被分配的样本数
            cluster_size = one_hot.sum(dim=0)  # (K,)
            self._ema_cluster_size.mul_(self.ema_decay).add_(
                cluster_size, alpha=1 - self.ema_decay
            )

            # embed_sum: 分配到每个码的潜变量之和
            embed_sum = one_hot.T @ z_flat  # (K, D)
            self._ema_embed_avg.mul_(self.ema_decay).add_(
                embed_sum, alpha=1 - self.ema_decay
            )

            # Laplace 平滑
            n = cluster_size.sum()
            smoothed_size = self._ema_cluster_size + self.ema_epsilon * n

            # 就地更新码本 buffer（保持同一张量对象，避免 .data 替换写法）
            self.codebook.copy_(self._ema_embed_avg / smoothed_size.unsqueeze(1))


class _VQVAEDecoder(nn.Module):
    """VQ-VAE 解码器：5 层残差结构，3× 时间上采样，Encoder 镜像。

    Input:  (B, T_latent, 256)
    Output: (B, T, 52)，值域 [0, 1]

    架构（硬编码）：
      Conv1d(256→256, k=3, p=1) → GELU
      ResBlock(256→256, stride=1)
      ResBlock(256→256, stride=1)
      ResBlock(256→128, stride=3, transpose=True)  [3× upsample]
      Conv1d(128→52, k=7, p=3) → Sigmoid
    """

    def __init__(self, n_blendshape: int, latent_dim: int, activation: str) -> None:
        super().__init__()
        self.activation = _resolve_activation(activation)

        self.stem_conv = nn.Conv1d(latent_dim, 256, kernel_size=3, padding=1)
        self.block1 = _ResBlock(256, 256, stride=1)
        self.block2 = _ResBlock(256, 256, stride=1)
        self.block3 = _ResBlock(256, 128, stride=3, transpose=True)  # 3× upsample
        self.tail = nn.Sequential(
            nn.Conv1d(128, n_blendshape, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_q: 量化后潜变量 (B, T_latent, latent_dim)。
        Returns:
            重建 Blendshape 序列 (B, T, 52)，值域 [0, 1]。
        """
        T_latent = z_q.shape[1]

        z_q = z_q.transpose(1, 2)  # (B, C, T)
        x = self.activation(self.stem_conv(z_q))  # (B, 256, T_latent)
        x = self.block1(x)  # (B, 256, T_latent)
        x = self.block2(x)  # (B, 256, T_latent)
        x = self.block3(x)  # (B, 128, 3*T_latent)

        T_out = x.shape[2]
        expected = 3 * T_latent
        if T_out != expected:
            raise AssertionError(
                f"解码器上采样输出 {T_out} ≠ 期望 {expected}（3 × {T_latent}）。"
                f" 输入 T_latent 可能不被 3 整除。"
            )

        x = self.tail(x)  # (B, 52, T)
        x = x.transpose(1, 2)  # (B, T, C)
        return x


class VQVAE(nn.Module):
    """VQ-VAE 顶层组装：Encoder + Quantizer + Decoder。

    构造函数接受 OmegaConf DictConfig（决议 #10），不从 Hydra 文件系统加载。
    支持三条路径：
      - forward:      完整自编码（潜变量 → 离散码 → 重建）
      - encode:       仅编码 + 量化（返回离散码索引，为 Phase 2 Transformer 预留）
      - decode_from_codes: 推理路径（离散码索引 → Blendshape 序列）
    """

    def __init__(self, cfg: DictConfig) -> None:
        """从 Hydra DictConfig 读取所有参数，无默认值（配置集中管理）。

        Args:
            cfg: OmegaConf DictConfig，需包含 n_blendshape, latent_dim, codebook_size,
                 commitment_cost, ema_decay, ema_epsilon, activation。
        """
        super().__init__()

        self.n_blendshape: int = cfg.n_blendshape
        self.latent_dim: int = cfg.latent_dim
        self.commitment_cost: float = cfg.commitment_cost

        self.encoder = _VQVAEEncoder(
            n_blendshape=self.n_blendshape,
            latent_dim=self.latent_dim,
            activation=cfg.activation,
        )
        self.quantizer = _VQVAEQuantizer(cfg)
        self.decoder = _VQVAEDecoder(
            n_blendshape=self.n_blendshape,
            latent_dim=self.latent_dim,
            activation=cfg.activation,
        )

    def forward(
        self, x: torch.Tensor, valid_frames: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """完整自编码前向传播。

        Args:
            x: Blendshape 序列 (B, T, 52)，T 必须能被 3 整除。
            valid_frames: 可选有效帧数 (B,)，向下取整到 3 的倍数后，
                仅在有效区间编码、量化和解码；监督须使用同一有效范围。
        Returns:
            dict: {
                "reconstructed":   重建 Blendshape (B, T, 52),
                "code_indices":    离散码索引 (B, T//3),
                "commitment_loss": 标量 commitment loss（未加权）,
                "latent":          潜变量 (B, T//3, latent_dim),
                "latent_q":        量化后潜变量 (B, T//3, latent_dim),
            }
        """
        if x.shape[1] % 3 != 0:
            raise ValueError("输入时间步数必须能被 3 整除")
        if valid_frames is not None and (
            valid_frames.shape != (x.shape[0],)
            or bool(((valid_frames < 0) | (valid_frames > x.shape[1])).any())
        ):
            raise ValueError("valid_frames 必须为 (B,) 且位于 [0,T]")
        if valid_frames is not None:
            lengths = valid_frames.to(device=x.device, dtype=torch.long) // 3 * 3
            if bool((lengths < 3).any()):
                raise ValueError("有效长度向下取整后必须至少包含 3 帧")
            if bool((lengths != x.shape[1]).any()):
                return self._forward_valid_lengths(x, lengths)
        z = self.encoder(x)
        valid_codes = None if valid_frames is None else valid_frames // 3
        quant_result = self.quantizer(z, valid_codes=valid_codes)
        reconstructed = self.decoder(quant_result["latent_q"])

        return {
            "reconstructed": reconstructed,
            "code_indices": quant_result["code_indices"],
            "commitment_loss": quant_result["commitment_loss"],
            "latent": z,
            "latent_q": quant_result["latent_q"],
        }

    def _forward_valid_lengths(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """按有效长度编码/解码；整批有效潜变量仅进行一次量化与 EMA 更新。

        输出补齐仅用于批次形状，不再进入卷积。末尾不足 3 帧的真实数据
        不参与此路径；调用方的监督与指标必须使用同一取整后的有效长度。
        """
        batch_size, frames, _ = x.shape
        groups: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        for length in lengths.unique(sorted=True).tolist():
            n = int(length)
            rows = (lengths == n).nonzero(as_tuple=True)[0]
            latent = self.encoder(x.index_select(0, rows)[:, :n])
            groups.append((rows, n, latent))
        packed = torch.cat([z.reshape(-1, self.latent_dim) for _, _, z in groups])
        quantized = self.quantizer(packed.unsqueeze(0))
        reconstructed = x.new_zeros(batch_size, frames, self.n_blendshape)
        latent_out = x.new_zeros(batch_size, frames // 3, self.latent_dim)
        latent_q_out = torch.zeros_like(latent_out)
        indices = torch.zeros(
            batch_size, frames // 3, dtype=torch.long, device=x.device
        )
        offset = 0
        for rows, n, latent in groups:
            codes = n // 3
            count = rows.numel() * codes
            z_q = quantized["latent_q"][:, offset : offset + count].reshape(
                rows.numel(), codes, self.latent_dim
            )
            group_indices = quantized["code_indices"][:, offset : offset + count]
            reconstructed = reconstructed.index_copy(
                0, rows, F.pad(self.decoder(z_q), (0, 0, 0, frames - n))
            )
            latent_out = latent_out.index_copy(
                0, rows, F.pad(latent, (0, 0, 0, frames // 3 - codes))
            )
            latent_q_out = latent_q_out.index_copy(
                0, rows, F.pad(z_q, (0, 0, 0, frames // 3 - codes))
            )
            indices = indices.index_copy(
                0,
                rows,
                F.pad(
                    group_indices.reshape(rows.numel(), codes), (0, frames // 3 - codes)
                ),
            )
            offset += count
        return {
            "reconstructed": reconstructed,
            "code_indices": indices,
            "commitment_loss": quantized["commitment_loss"],
            "latent": latent_out,
            "latent_q": latent_q_out,
        }

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """仅返回离散码索引，用于生成 Phase 2 Transformer 训练目标（决议 #9）。

        Args:
            x: Blendshape 序列 (B, T, 52)。
        Returns:
            离散码索引 (B, T//3)，值域 [0, K-1]。
        """
        z = self.encoder(x)
        return self.quantizer(z)["code_indices"]

    def decode_from_codes(self, indices: torch.Tensor) -> torch.Tensor:
        """推理路径：离散码索引 → Blendshape 序列。

        Args:
            indices: 离散码索引 (B, T_latent)，值域 [0, K-1]。
        Returns:
            Blendshape 序列 (B, T, 52)，值域 [0, 1]。
        """
        z_q = self.quantizer.decode_from_codes(indices)
        return self.decoder(z_q)
