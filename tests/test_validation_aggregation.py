"""阶段 2 验证聚合：实际 evaluate 与独立解析 oracle。"""

from __future__ import annotations

import math
from typing import cast

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import Dataset, Subset

from src.data.dataset import MultimodalSample
from src.models.model import BlendshapeGenerator
from src.training.train_transformer import TransformerSource, evaluate


_N_CHANNELS = 52
_N_CODES = 4
_N_FRAMES = 3 * _N_CODES
_VALID_CODES = (3, 1, 2, 1, 3)
_MARGINS = (0.4, 1.2, 0.7, 1.8, 1.0)
_TARGET_SLOPES = (0.05, 0.09, 0.13, 0.17, 0.21)
_CODE_VALUES = (-0.5, 0.75)


class _MixedLengthSamples(Dataset[MultimodalSample]):
    def __len__(self) -> int:
        return len(_VALID_CODES)

    def __getitem__(self, index: int) -> MultimodalSample:
        valid_codes = _VALID_CODES[index]
        valid_frames = 3 * valid_codes
        codes = torch.zeros(_N_CODES, dtype=torch.long)
        for position in range(valid_codes):
            predicted = (index + position) % 2
            wrong = (index + position) % 3 == 0
            codes[position] = 1 - predicted if wrong else predicted

        blendshape = torch.zeros(_N_FRAMES, _N_CHANNELS)
        slope = _TARGET_SLOPES[index]
        for frame in range(valid_frames):
            blendshape[frame] = slope * (frame + 1)

        return {
            "audio_features": torch.zeros(1, 1280),
            "text": f"row{index}",
            "timestamps": torch.zeros(0, 2),
            "codes": codes,
            "blendshape": blendshape,
            "valid_frames": valid_frames,
            "valid_codes": valid_codes,
            "clip_id": f"row_{index}",
            "start_frame": 0,
        }


class _ZeroValidSamples(Dataset[MultimodalSample]):
    def __len__(self) -> int:
        return len(_VALID_CODES) + 1

    def __getitem__(self, index: int) -> MultimodalSample:
        if index < len(_VALID_CODES):
            return _MixedLengthSamples()[index]
        return {
            "audio_features": torch.zeros(1, 1280),
            "text": "zero",
            "timestamps": torch.zeros(0, 2),
            "codes": torch.zeros(_N_CODES, dtype=torch.long),
            "blendshape": torch.zeros(_N_FRAMES, _N_CHANNELS),
            "valid_frames": 0,
            "valid_codes": 0,
            "clip_id": "zero",
            "start_frame": 0,
        }


class _DivergentValidLengths(Dataset[MultimodalSample]):
    """有效码与帧数不满足固定 1:3 关系的单样本回归。"""

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> MultimodalSample:
        assert index == 0
        n_codes = 20
        valid_codes = 16
        valid_frames = 49
        codes = torch.zeros(n_codes, dtype=torch.long)
        for position in range(valid_codes):
            predicted = position % 2
            wrong = position % 3 == 0
            codes[position] = 1 - predicted if wrong else predicted

        blendshape = torch.zeros(3 * n_codes, _N_CHANNELS)
        for frame in range(valid_frames):
            blendshape[frame] = _TARGET_SLOPES[0] * (frame + 1)

        return {
            "audio_features": torch.zeros(1, 1280),
            "text": "row0",
            "timestamps": torch.zeros(0, 2),
            "codes": codes,
            "blendshape": blendshape,
            "valid_frames": valid_frames,
            "valid_codes": valid_codes,
            "clip_id": "divergent",
            "start_frame": 0,
        }


class _AnalyticQuantizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.codebook = nn.Parameter(torch.tensor(_CODE_VALUES).reshape(2, 1))

    def decode_from_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return self.codebook[codes]


class _AnalyticDecoder(nn.Module):
    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        n_codes = latent.shape[1]
        block_base = latent[..., 0]
        frame_index = torch.arange(
            3 * n_codes, device=latent.device, dtype=torch.float32
        )
        values = block_base.repeat_interleave(3, dim=1) + 0.1 * frame_index
        return values.unsqueeze(-1).expand(-1, -1, _N_CHANNELS)


class _AnalyticVQVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.quantizer = _AnalyticQuantizer()
        self.decoder = _AnalyticDecoder()


class _AnalyticModel(nn.Module):
    """固定预测器；保留真实 evaluate、CE、velocity 与物理指标调用链。"""

    def __init__(self) -> None:
        super().__init__()
        self.vqvae = _AnalyticVQVAE()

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
        for batch_index, row_label in enumerate(text):
            if row_label == "zero":
                continue
            row = int(row_label.removeprefix("row"))
            for position in range(codes.shape[1]):
                predicted = (row + position) % 2
                logits[batch_index, position, predicted] = _MARGINS[row]
        return {"logits": logits}

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return self.vqvae.decoder(self.vqvae.quantizer.decode_from_codes(codes))


def _config(batch_size: int) -> DictConfig:
    return OmegaConf.create(
        {
            "training": {
                "transformer": {
                    "batch_size": batch_size,
                    "softmax_temperature": 1.0,
                    "loss_weights": {
                        "ce": 1.3,
                        "velocity_consistency": 0.7,
                    },
                }
            }
        }
    )


def _run_evaluate(dataset: TransformerSource, batch_size: int) -> dict[str, float]:
    return evaluate(
        cast(BlendshapeGenerator, _AnalyticModel()),
        dataset,
        torch.device("cpu"),
        _config(batch_size),
    )


def _predicted_frame(row: int, frame: int) -> float:
    position = frame // 3
    code = (row + position) % 2
    return _CODE_VALUES[code] + 0.1 * frame


def _analytic_oracle() -> dict[str, float]:
    ce_terms: list[float] = []
    correct = 0
    mse_terms: list[float] = []
    mae_terms: list[float] = []
    velocity_terms: list[float] = []
    n_frames = 0
    n_pairs = 0

    for row, valid_codes in enumerate(_VALID_CODES):
        margin = _MARGINS[row]
        for position in range(valid_codes):
            wrong = (row + position) % 3 == 0
            correct += int(not wrong)
            signed_margin = margin if wrong else -margin
            ce_terms.append(math.log1p(math.exp(signed_margin)))

        valid_frames = 3 * valid_codes
        n_frames += valid_frames
        for frame in range(valid_frames):
            target = _TARGET_SLOPES[row] * (frame + 1)
            error = _predicted_frame(row, frame) - target
            mse_terms.append(error * error)
            mae_terms.append(abs(error))

        n_pairs += valid_frames - 1
        for frame in range(valid_frames - 1):
            pred_delta = _predicted_frame(row, frame + 1) - _predicted_frame(row, frame)
            velocity_terms.append(abs(pred_delta - _TARGET_SLOPES[row]))

    n_codes = sum(_VALID_CODES)
    ce = math.fsum(ce_terms) / n_codes
    mse = math.fsum(mse_terms) / n_frames
    mae = math.fsum(mae_terms) / n_frames
    velocity = math.fsum(velocity_terms) / n_pairs
    return {
        "loss": 1.3 * ce + 0.7 * velocity,
        "mse": mse,
        "mae": mae,
        "velocity_mae": velocity,
        "code_acc": correct / n_codes,
    }


def _divergent_length_oracle() -> dict[str, float]:
    valid_codes = 16
    valid_frames = 49
    margin = _MARGINS[0]
    ce_terms: list[float] = []
    correct = 0
    for position in range(valid_codes):
        wrong = position % 3 == 0
        correct += int(not wrong)
        signed_margin = margin if wrong else -margin
        ce_terms.append(math.log1p(math.exp(signed_margin)))

    errors = [
        _predicted_frame(0, frame) - _TARGET_SLOPES[0] * (frame + 1)
        for frame in range(valid_frames)
    ]
    velocity_errors = []
    for frame in range(valid_frames - 1):
        pred_delta = _predicted_frame(0, frame + 1) - _predicted_frame(0, frame)
        velocity_errors.append(abs(pred_delta - _TARGET_SLOPES[0]))

    ce = math.fsum(ce_terms) / valid_codes
    velocity = math.fsum(velocity_errors) / (valid_frames - 1)
    return {
        "loss": 1.3 * ce + 0.7 * velocity,
        "mse": math.fsum(error * error for error in errors) / valid_frames,
        "mae": math.fsum(abs(error) for error in errors) / valid_frames,
        "velocity_mae": velocity,
        "code_acc": correct / valid_codes,
    }


def test_analytic_fixture_has_nonzero_ce_velocity_and_physical_errors() -> None:
    expected = _analytic_oracle()
    assert expected["loss"] > 0
    assert expected["mse"] > 0
    assert expected["mae"] > 0
    assert expected["velocity_mae"] > 0
    assert 0 < expected["code_acc"] < 1


def test_valid_frames_and_codes_use_independent_denominators() -> None:
    result = _run_evaluate(Subset(_DivergentValidLengths(), [0]), batch_size=1)
    expected = _divergent_length_oracle()

    for key, value in expected.items():
        assert result[key] == pytest.approx(value, rel=1e-6, abs=1e-7), key


@pytest.mark.parametrize(
    ("order", "batch_size"),
    [
        ([0, 1, 2, 3, 4], 1),
        ([0, 1, 2, 3, 4], 2),
        ([0, 1, 2, 3, 4], 4),
        ([4, 1, 3, 0, 2], 2),
        ([2, 4, 0, 3, 1], 3),
    ],
)
def test_actual_evaluate_matches_mixed_length_analytic_oracle(
    order: list[int], batch_size: int
) -> None:
    result = _run_evaluate(Subset(_MixedLengthSamples(), order), batch_size)
    expected = _analytic_oracle()

    assert result.keys() == expected.keys()
    for key, value in expected.items():
        assert result[key] == pytest.approx(value, rel=1e-6, abs=1e-7), key


def test_zero_valid_batches_receive_no_weight() -> None:
    valid_only = _run_evaluate(Subset(_MixedLengthSamples(), [1]), batch_size=1)
    with_zero = _run_evaluate(Subset(_ZeroValidSamples(), [1, 5]), batch_size=1)

    for key in valid_only:
        assert with_zero[key] == pytest.approx(valid_only[key]), key


def test_empty_and_all_zero_validation_sets_are_finite() -> None:
    assert _run_evaluate(Subset(_MixedLengthSamples(), []), batch_size=2) == {}

    all_zero = _run_evaluate(Subset(_ZeroValidSamples(), [5]), batch_size=2)
    assert all_zero == {key: 0.0 for key in all_zero}
    assert all(math.isfinite(value) for value in all_zero.values())
