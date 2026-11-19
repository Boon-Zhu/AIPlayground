"""诊断信号的方向和有效性，防止消融 NaN 或时钟符号被误读。"""

import numpy as np
import pytest
import torch

from scripts.investigate_vqvae import classification, envelope, lag_scan


def test_lag_scan_positive_means_signal_delayed() -> None:
    rng = np.random.default_rng(42)
    reference = rng.normal(size=100)
    delayed = np.r_[np.zeros(4), reference[:-4]]
    result = lag_scan(reference, delayed, 8)
    assert result["best_lag_frames"] == 4
    assert result["best_correlation"] == pytest.approx(1.0)
    assert lag_scan(reference, reference, 8)["best_lag_frames"] == 0


def test_constant_signal_has_no_meaningful_lag() -> None:
    result = lag_scan(np.ones(60), np.ones(60), 8)
    assert result["best_lag_frames"] is None


def test_envelope_preserves_duration_and_stereo() -> None:
    wave = np.ones((16000, 2), dtype=np.float32)
    rms = envelope(wave, 16000, 30)
    assert len(rms) == 30
    np.testing.assert_allclose(rms, 1.0)


def test_invalid_ablation_is_rejected() -> None:
    with pytest.raises(ValueError, match="非有限"):
        classification(
            torch.full((2, 3), float("nan")), torch.zeros(2, dtype=torch.long)
        )
