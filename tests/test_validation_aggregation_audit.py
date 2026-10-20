"""阶段 2 验证聚合诊断：固定预测，仅改变批次划分，不执行训练。"""

from __future__ import annotations

import math
from typing import cast

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import Dataset, Subset

from src.data.dataset import MultimodalSample
from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE
from src.training.train_transformer import evaluate


class _Samples(Dataset[MultimodalSample]):
    def __init__(self, equal_length: bool = False) -> None:
        self.equal_length = equal_length

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> MultimodalSample:
        valid_codes = 30 if self.equal_length or index < 2 else 3
        return {
            "audio_features": torch.zeros(150, 1280),
            "text": "long" if index < 2 else "short",
            "timestamps": torch.zeros(0, 2),
            "codes": torch.zeros(30, dtype=torch.long),
            "blendshape": torch.zeros(90, 52),
            "valid_frames": 3 * valid_codes,
            "valid_codes": valid_codes,
            "clip_id": f"audit_{index}",
            "start_frame": 0,
        }


class _FixedPrediction(nn.Module):
    """替换昂贵预测器，保留真实 collate、CE、辅助损失、指标及 evaluate。"""

    def __init__(self, constant: bool = False) -> None:
        super().__init__()
        self.constant = constant
        self.vqvae = VQVAE(
            OmegaConf.create(
                {
                    "n_blendshape": 52,
                    "latent_dim": 8,
                    "codebook_size": 2,
                    "commitment_cost": 0.25,
                    "ema_decay": 0.99,
                    "ema_epsilon": 1e-5,
                    "activation": "gelu",
                }
            )
        )
        # 常量解码使 velocity 为零，隔离 CE 聚合；不更改生产函数。
        with torch.no_grad():
            for parameter in self.vqvae.parameters():
                parameter.zero_()
                parameter.requires_grad_(False)
            self.vqvae.quantizer.codebook.zero_()
        self.vqvae.eval()

    def forward(
        self,
        audio_features_1280: torch.Tensor,
        text: str | list[str],
        timestamps: torch.Tensor,
        codes: torch.Tensor,
        memory_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        assert isinstance(text, list)
        logits = torch.zeros(len(text), codes.shape[1], 2)
        for index, label in enumerate(text):
            ce = 0.8 if self.constant else (0.1 if label == "long" else 2.0)
            logits[index, :, 1] = math.log(math.expm1(ce))
        return {"logits": logits}

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return self.vqvae.decode_from_codes(codes)


def aggregation_probe() -> dict[str, object]:
    """实际调用验证入口，返回固定预测在不同批次中的统计。"""
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result: dict[str, object] = {}
        for name, equal_length, order in [
            ("grouped", False, [0, 1, 2, 3]),
            ("mixed", False, [0, 2, 1, 3]),
            ("equal_length", True, [0, 1, 2, 3]),
        ]:
            dataset = Subset(_Samples(equal_length), order)
            for variant in ["A", "B"]:
                model = _FixedPrediction(constant=variant == "B")
                for batch_size in [1, 2, 4]:
                    cfg = OmegaConf.create(
                        {
                            "training": {
                                "transformer": {
                                    "batch_size": batch_size,
                                    "softmax_temperature": 1.0,
                                    "loss_weights": {
                                        "ce": 1.0,
                                        "velocity_consistency": 1.0,
                                    },
                                }
                            }
                        }
                    )
                    result[f"{name}_{variant}_batch{batch_size}"] = evaluate(
                        cast(BlendshapeGenerator, model),
                        dataset,
                        torch.device("cpu"),
                        cfg,
                    )
        return result
    finally:
        torch.set_num_threads(old_threads)


@pytest.fixture(scope="module")
def records() -> dict[str, object]:
    return aggregation_probe()


def _loss(records: dict[str, object], key: str) -> float:
    metrics = cast(dict[str, float], records[key])
    return metrics["loss"]


def test_reproduces_batch_dependent_checkpoint_ranking(
    records: dict[str, object],
) -> None:
    """当前反例：固定预测、固定样本，仅批次大小/顺序令候选优劣翻转。"""
    assert _loss(records, "grouped_A_batch1") == pytest.approx(1.05)
    assert _loss(records, "grouped_A_batch4") == pytest.approx(18 / 66)
    assert _loss(records, "grouped_A_batch1") > _loss(records, "grouped_B_batch1")
    assert _loss(records, "grouped_A_batch4") < _loss(records, "grouped_B_batch4")
    assert _loss(records, "grouped_A_batch2") == pytest.approx(1.05)
    assert _loss(records, "mixed_A_batch2") == pytest.approx(18 / 66)


def test_equal_valid_lengths_remove_aggregation_difference(
    records: dict[str, object],
) -> None:
    """对照：有效长度相同，三种批次大小的验证 loss 一致。"""
    for batch_size in [1, 2, 4]:
        assert _loss(records, f"equal_length_A_batch{batch_size}") == pytest.approx(
            1.05
        )


@pytest.mark.xfail(
    strict=True,
    reason="已复现：evaluate 将有效位置均值按批次样本数聚合，诊断轮未修复",
)
def test_validation_loss_should_not_depend_on_batch_partition(
    records: dict[str, object],
) -> None:
    """期望契约；--runxfail 可直接得到当前实现的失败信号。"""
    assert _loss(records, "grouped_A_batch1") == pytest.approx(
        _loss(records, "grouped_A_batch4")
    )
