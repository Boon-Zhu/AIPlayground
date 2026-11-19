"""主模型 BlendshapeGenerator：编码器组装 + 离散码预测 + VQ-VAE 冻结解码。

训练路径（forward）：Whisper 音频特征 + LLM 摘要文本 + 词级时间戳 →
教师强制预测离散码 logits（B3-20）。
推理路径（generate）：逐码 argmax 自回归 → VQ-VAE 解码 → 连续 Blendshape
（B, 3*max_codes, 52），Savitzky-Golay 平滑属第五批后处理。

架构决议：B3-15…B3-24（docs/plans/fusion-model-plan.md）。
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from omegaconf import DictConfig
from torch import nn

from src.models.alignment import AlignmentEmbedding
from src.models.audio_encoder import WhisperAudioEncoder
from src.models.fusion import FusionTransformer
from src.models.text_encoder import BertTextEncoder
from src.models.vq_vae import VQVAE

logger = logging.getLogger(__name__)


class BlendshapeGenerator(nn.Module):
    """主模型：四件套组装 + 离散码预测 + VQ-VAE 冻结解码（B3-20/B3-21/B3-23）。"""

    def __init__(self, cfg: DictConfig, vqvae: VQVAE) -> None:
        """组装主模型并冻结 VQ-VAE。

        Args:
            cfg: 完整 model 配置（cfg.model），需包含 d_model 及 audio_encoder /
                 text_encoder / alignment / fusion 子节。
            vqvae: 已构造的 VQVAE 实例；阶段 1 checkpoint 由 load_vqvae_checkpoint
                   加载（B3-21）。
        """
        super().__init__()
        self.d_model: int = cfg.d_model
        self.audio_encoder = WhisperAudioEncoder(cfg.audio_encoder)
        self.text_encoder = BertTextEncoder(cfg.text_encoder)
        self.alignment = AlignmentEmbedding(cfg.alignment)
        self.fusion = FusionTransformer(cfg.fusion)
        # B3-18：码嵌入 = 冻结码本向量 + 可训练投影 Linear(256→512)
        self.code_proj = nn.Linear(vqvae.latent_dim, self.d_model)
        # B3-19：独立码预测头 Linear(512→512)
        self.code_head = nn.Linear(self.d_model, vqvae.quantizer.K)
        # B3-20：可学习 start 嵌入（右移输入的首位置）
        self.start = nn.Parameter(torch.zeros(self.d_model))

        # B3-21：VQ-VAE 全冻结并保持 eval（防止量化器 EMA 缓冲在阶段 2 漂移）
        self.vqvae = vqvae
        for p in self.vqvae.parameters():
            p.requires_grad_(False)
        self.vqvae.eval()

    def forward(
        self,
        audio_features_1280: torch.Tensor,
        text: str | list[str],
        timestamps: torch.Tensor,
        codes: torch.Tensor,
        memory_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """训练/评估路径：教师强制预测离散码。

        Args:
            audio_features_1280: 离线 .pt 里的 Whisper 原始特征 (B, T_feat, 1280)
                                 （ADR 0001）。
            text: LLM 摘要文本（单条或批量）。
            timestamps: 词级时间戳 (B, N_words, 2)，[..., 0]=start、[..., 1]=end（秒）。
            codes: 目标离散码 (B, T)，来自 VQVAE.encode（值域 [0, K-1]）。
            memory_mask: Cross-Attention K/V 的 padding 掩码 (B, 1+N_words)，
                         True = 忽略（多模态 Dataset collate 产出，B3-32）。
        Returns:
            {"logits": (B, T, K)}。
        Raises:
            ValueError: 码长度与音频码长度不一致（B3-16 训练等长契约）。
        """
        audio = self.audio_encoder.forward(audio_features_1280)  # (B, T30, d_model)
        text_emb = self.text_encoder.forward(text).to(
            dtype=audio.dtype
        )  # (B, 1, d_model)
        align_emb = self.alignment.forward(timestamps).to(
            dtype=audio.dtype
        )  # (B, N, d_model)
        memory = torch.cat([text_emb, align_emb], dim=1)  # (B, 1+N, d_model)

        T_code = codes.shape[1]
        if T_code != audio.shape[1] // 3:
            raise ValueError(
                f"码长度 T_code={T_code} 与音频码长度 {audio.shape[1] // 3} 不一致"
                f"（每个离散码覆盖 3 帧 @30FPS，B3-16）"
            )

        code_emb = self.code_proj(
            self.vqvae.quantizer.decode_from_codes(codes)
        )  # (B, T, d_model)，码本冻结（B3-18）
        start_emb = self.start[None, None].expand(codes.shape[0], 1, self.d_model)
        code_input = torch.cat([start_emb, code_emb[:, :-1]], dim=1)  # (B, T, d_model)

        hidden = self.fusion(
            audio, code_input, memory, memory_key_padding_mask=memory_mask
        )  # (B, 2T, d_model)
        logits = self.code_head(hidden[:, T_code:, :])  # (B, T, K)
        return {"logits": logits}

    def generate(
        self,
        audio_features_1280: torch.Tensor,
        text: str | list[str],
        timestamps: torch.Tensor,
        max_codes: int,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """推理路径：逐码 argmax 自回归生成 → VQ-VAE 解码 → Blendshape。

        Args:
            audio_features_1280: 离线 Whisper 原始特征 (B, T_feat, 1280)。
            text: LLM 摘要文本。
            timestamps: 词级时间戳 (B, N_words, 2)。
            max_codes: 生成离散码数量，须 ≤ 音频码长度 T（B3-24）。
            memory_mask: Cross-Attention K/V 的 padding 掩码 (B, 1+N_words)，
                         True = 忽略（与 forward 对称，B3-32）。
        Returns:
            Blendshape 序列 (B, 3*max_codes, 52)，值域 [0, 1]（平滑属第五批）。
        Raises:
            ValueError: max_codes 超过音频码长度。
        """
        return self.decode_codes(
            self.generate_codes(
                audio_features_1280, text, timestamps, max_codes, memory_mask
            )
        )

    def generate_codes(
        self,
        audio_features_1280: torch.Tensor,
        text: str | list[str],
        timestamps: torch.Tensor,
        max_codes: int,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """推理路径（仅离散码）：逐码 argmax 自回归生成。

        与 ``generate`` 同参数、同校验；返回生成的离散码序列而非解码后的
        Blendshape。推理 API 需要码序列做诊断与复现（第五批 I-3），
        因此把自回归循环与解码拆开，``generate`` 复用本方法。

        Args:
            audio_features_1280: 离线 Whisper 原始特征 (B, T_feat, 1280)。
            text: LLM 摘要文本。
            timestamps: 词级时间戳 (B, N_words, 2)。
            max_codes: 生成离散码数量，须 ≤ 音频码长度 T（B3-24）。
            memory_mask: Cross-Attention K/V 的 padding 掩码 (B, 1+N_words)，
                         True = 忽略（与 forward 对称，B3-32）。
        Returns:
            离散码 (B, max_codes)，值域 [0, K-1]。
        Raises:
            ValueError: max_codes 超过音频码长度。
        """
        with torch.inference_mode():
            audio = self.audio_encoder.forward(audio_features_1280)  # (B, T30, d_model)
            text_emb = self.text_encoder.forward(text).to(dtype=audio.dtype)
            align_emb = self.alignment.forward(timestamps).to(dtype=audio.dtype)
            memory = torch.cat([text_emb, align_emb], dim=1)

            T30 = audio.shape[1]
            # B3-24：非 3 整数倍余帧截断 + WARNING（推理路径兜底，≤2 帧）
            remainder = T30 % 3
            if remainder:
                audio = audio[:, : T30 - remainder, :]
                logger.warning(
                    f"generate: 音频帧数 T30={T30} 非 3 整数倍，"
                    f"截断尾部 {remainder} 帧（B3-24）"
                )
            T = (T30 - remainder) // 3
            if max_codes > T:
                raise ValueError(f"max_codes={max_codes} 超过音频码长度 T={T}（B3-24）")

            B = audio.shape[0]
            device = audio.device
            dtype = audio.dtype
            code_embs = torch.empty(B, 0, self.d_model, device=device, dtype=dtype)
            codes_list: list[torch.Tensor] = []
            for _ in range(max_codes):
                start_emb = self.start[None, None].expand(B, 1, self.d_model)
                code_input = torch.cat([start_emb, code_embs], dim=1)  # (B, k+1, d)
                hidden = self.fusion(
                    audio, code_input, memory, memory_key_padding_mask=memory_mask
                )
                # 码块恒在拼接序列尾部，最后位置即最新码位置
                logits = self.code_head(hidden[:, -1])  # (B, K)
                next_code = logits.argmax(dim=-1)  # (B,)
                codes_list.append(next_code)
                next_emb = self.code_proj(
                    self.vqvae.quantizer.decode_from_codes(next_code.unsqueeze(1))
                )  # (B, 1, d_model)
                code_embs = torch.cat([code_embs, next_emb], dim=1)

            codes = torch.stack(codes_list, dim=1)  # (B, max_codes)
            return codes

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """离散码 → Blendshape 序列（供损失/评估复用，B3-20）。

        Args:
            codes: 离散码 (B, T_latent)，值域 [0, K-1]。
        Returns:
            Blendshape (B, 3*T_latent, 52)，值域 [0, 1]。
        """
        return self.vqvae.decode_from_codes(codes)

    def load_vqvae_checkpoint(self, path: str) -> None:
        """加载 VQ-VAE checkpoint（裸 state_dict），加载后保持冻结 + eval（B3-21）。

        Args:
            path: VQVAE 裸 state_dict 的 .pt 文件路径。
        """
        state = torch.load(path, weights_only=True)
        self.vqvae.load_state_dict(state)
        for p in self.vqvae.parameters():
            p.requires_grad_(False)
        self.vqvae.eval()

    def load_generator_checkpoint(self, path: str) -> None:
        """加载主模型裸 state_dict（第五批 I-9）。

        BERT-zh 是懒加载的冻结子模块：未物化时它的权重不在 ``state_dict()`` 里，
        直接 ``load_state_dict(strict=True)`` 会报 199 个 unexpected（云端实测）。
        因此先物化冻结编码器再严格加载，保证 missing = 0 / unexpected = 0。

        Args:
            path: 主模型裸 state_dict（``generator_final.pt``）路径。
        Raises:
            ValueError: checkpoint 文件不存在。
        """
        ckpt = Path(path)
        if not ckpt.is_file():
            raise ValueError(f"generator_checkpoint 不存在: {path}")
        self._materialize_frozen_encoders()
        state = torch.load(ckpt, weights_only=True, map_location="cpu")
        self.load_state_dict(state, strict=True)
        for p in self.vqvae.parameters():
            p.requires_grad_(False)
        self.vqvae.eval()

    def _materialize_frozen_encoders(self) -> None:
        """物化懒加载的 BERT-zh（未物化时其权重不在 state_dict 中）。"""
        self.text_encoder._ensure_model_loaded()  # pyright: ignore[reportPrivateUsage]

    def train(self, mode: bool = True) -> BlendshapeGenerator:
        """覆写：VQ-VAE 恒为 eval()，防止量化器 EMA 在阶段 2 训练时漂移（B3-21）。"""
        super().train(mode)
        self.vqvae.eval()
        return self
