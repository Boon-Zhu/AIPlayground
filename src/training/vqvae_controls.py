"""冻结权重对照：复用真实 Fusion Transformer，只干预位置编码和音频掩码。"""

from __future__ import annotations

import torch
from torch import nn

from src.models.model import BlendshapeGenerator


def controlled_logits(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    memory: torch.Tensor,
    history: torch.Tensor,
    memory_mask: torch.Tensor | None,
    *,
    position_anchor: int | None = None,
    valid_audio_codes: int | None = None,
) -> torch.Tensor:
    """给定历史的下一码及各历史位置 logits；audio 是投影后的 30 FPS 特征。

    默认直接调用生产 Fusion Transformer。干预通过临时 decoder hook 完成，
    不复制注意力实现，不修改模型参数；退出（含异常）时移除 hook。
    position_anchor 只替换码块位置编码；valid_audio_codes 只遮蔽音频尾部。
    """
    code_emb = model.code_proj(model.vqvae.quantizer.decode_from_codes(history))
    start = model.start[None, None].expand(audio.shape[0], 1, model.d_model)
    code_input = torch.cat([start, code_emb], dim=1)
    t_audio = audio.shape[1] // 3
    t_code = code_input.shape[1]

    def intervene(
        module: nn.Module,
        args: tuple[torch.Tensor, ...],
        kwargs: dict[str, torch.Tensor | None],
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor | None]]:
        seq = args[0]
        if position_anchor is not None:
            replacement = model.fusion.pos_enc[
                position_anchor : position_anchor + t_code
            ].to(dtype=seq.dtype)
            original = model.fusion.pos_enc[t_audio : t_audio + t_code].to(
                dtype=seq.dtype
            )
            seq = torch.cat(
                [seq[:, :t_audio], seq[:, t_audio:] - original + replacement], dim=1
            )
        if valid_audio_codes is not None:
            mask = torch.zeros(seq.shape[:2], device=seq.device, dtype=torch.bool)
            mask[:, valid_audio_codes:t_audio] = True
            kwargs = {**kwargs, "tgt_key_padding_mask": mask}
        return (seq, *args[1:]), kwargs

    handle = None
    if position_anchor is not None or valid_audio_codes is not None:
        handle = model.fusion.decoder.register_forward_pre_hook(
            intervene, with_kwargs=True
        )
    try:
        hidden = model.fusion(audio, code_input, memory, memory_mask)
        return model.code_head(hidden[:, t_audio:])
    finally:
        if handle is not None:
            handle.remove()


def controlled_generate(
    model: BlendshapeGenerator,
    audio: torch.Tensor,
    memory: torch.Tensor,
    count: int,
    memory_mask: torch.Tensor | None,
    *,
    position_anchor: int | None = None,
    valid_audio_codes: int | None = None,
) -> torch.Tensor:
    """与生产逐码 argmax 相同，编码器输出缓存一次，保留每步离散码。"""
    history = torch.empty(audio.shape[0], 0, device=audio.device, dtype=torch.long)
    for _ in range(count):
        logits = controlled_logits(
            model,
            audio,
            memory,
            history,
            memory_mask,
            position_anchor=position_anchor,
            valid_audio_codes=valid_audio_codes,
        )
        history = torch.cat([history, logits[:, -1].argmax(-1)[:, None]], dim=1)
    return history
