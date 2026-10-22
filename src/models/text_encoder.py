"""BERT-zh 文本编码器：LLM 摘要文本 → [CLS] 文本嵌入。

bert-base-chinese（frozen）对序列化后的 LLM 摘要文本取 [CLS] token 得到
单个语义向量 (768)，经投影到 d_model（B3-4），保留序列维 = 1，供后半
Fusion 与对齐序列 cat(..., dim=1) 拼接（B3-2 / ADR 0002）。
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from omegaconf import DictConfig
from torch import nn

from src.data.utils import resolve_device, resolve_dtype

logger = logging.getLogger(__name__)


def summary_to_text(summary: dict[str, object]) -> str:
    """将 LLM 摘要 JSON 序列化为 BERT 输入文本（B3-13）。

    Args:
        summary: {emotion, traits, context}，traits 为字符串列表。
    Returns:
        按固定模板序列化的文本：
        "情感：{emotion}。性格：{'、'.join(traits)}。语境：{context}"
    """
    emotion = str(summary.get("emotion", ""))
    traits = summary.get("traits", [])
    if isinstance(traits, str):
        traits_list = [traits]
    elif isinstance(traits, list):
        traits_list = [str(t) for t in traits]
    else:
        traits_list = []
    context = str(summary.get("context", ""))
    return f"情感：{emotion}。性格：{'、'.join(traits_list)}。语境：{context}"


class BertTextEncoder(nn.Module):
    """bert-base-chinese 文本编码器：LLM 摘要文本 → [CLS] 文本嵌入 (B, 1, d_model)。

    与音频编码器的不对称（B3-10/B3-13）：文本无离线预提取 ADR，BERT（~110M，
    frozen）在 forward 内在线运行，device/dtype 于 forward 加载 BERT 时使用。
    """

    def __init__(self, cfg: DictConfig) -> None:
        """读取配置，不触发模型下载（懒加载）。

        Args:
            cfg: model.text_encoder 配置节，需包含 model_name / d_model /
                 max_length / freeze / device / dtype。
        """
        super().__init__()
        self._model_name: str = cfg.model_name
        self.d_model: int = cfg.d_model
        self._max_length: int = cfg.max_length
        self._freeze: bool = cfg.freeze
        self._device_str: str = cfg.device
        self._dtype_str: str = cfg.dtype

        self._bert: Any | None = None
        self._tokenizer: Any | None = None
        # B3-4: bert-base-chinese hidden_size=768 → d_model
        self.proj = nn.Linear(768, self.d_model)

    def _ensure_model_loaded(self) -> None:
        """懒加载 BERT + tokenizer 并冻结全部参数（沿用 asr_align 模式）。"""
        if self._bert is not None:
            return

        from transformers import AutoModel, AutoTokenizer

        device = resolve_device(self._device_str)
        dtype = resolve_dtype(self._dtype_str)

        logger.info(f"加载 BERT-zh: {self._model_name}")
        logger.info(f"  device={device}, dtype={dtype}")

        try:
            bert = AutoModel.from_pretrained(
                self._model_name,
                dtype=dtype,
                device_map=str(device),
            )
            tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        except Exception as e:
            raise RuntimeError(
                f"无法加载 BERT-zh 模型: {self._model_name}\n"
                f"请检查网络连接或模型名称。错误: {e}"
            ) from e

        self._bert = bert
        self._tokenizer = tokenizer

        if self._freeze:
            for p in bert.parameters():
                p.requires_grad = False
        # from_pretrained 默认返回 eval；懒加载发生在父模型 train/eval 初始化之后，
        # 必须把加载时遗漏的模式传播补齐。requires_grad 策略保持不变。
        bert.train(self.training)

    def forward(self, text: str | list[str]) -> torch.Tensor:
        """将 LLM 摘要文本编码为 [CLS] 文本嵌入。

        Args:
            text: 单条或批量 LLM 摘要文本。
        Returns:
            文本嵌入 (B, 1, d_model)，序列维固定为 1（B3-2 拼接契约）。
        """
        self._ensure_model_loaded()
        if self._bert is None or self._tokenizer is None:
            raise RuntimeError("BERT-zh 模型未加载")

        device = resolve_device(self._device_str)
        inputs = self._tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        outputs = self._bert(**inputs)
        cls_vec = outputs.last_hidden_state[:, 0]  # (B, 768) [CLS]
        # BERT 按配置加载在 cuda（bf16），投影层随模型主体所在 device/dtype：
        # 输出统一转到投影层参数（集成冒烟发现设备不一致）。
        cls_vec = cls_vec.to(
            device=self.proj.weight.device, dtype=self.proj.weight.dtype
        )
        return self.proj(cls_vec).unsqueeze(1)  # (B, 1, d_model)
