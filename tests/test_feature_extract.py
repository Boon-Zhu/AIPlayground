"""离线特征提取器测试（Mock Whisper/VQ-VAE，仿 test_preprocess 模式）。

测试策略：patch WhisperAudioEncoder / VQVAE / torch.load，无外部依赖；
配置用 OmegaConf.create() 手写。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator
from unittest import mock

import numpy as np
import pytest
import soundfile as sf
import torch
from omegaconf import OmegaConf

from src.data.feature_extract import FeatureExtractor, main


MODEL_CFG = OmegaConf.create(
    {
        "n_blendshape": 52,
        "latent_dim": 256,
        "codebook_size": 512,
        "commitment_cost": 0.25,
        "ema_decay": 0.99,
        "ema_epsilon": 1e-5,
        "activation": "gelu",
        "audio_encoder": {
            "model_name": "openai/whisper-large-v3",
            "sample_rate": 16000,
            "d_model": 512,
            "freeze": True,
            "device": "cpu",
            "dtype": "float32",
            "max_audio_duration": 30.0,
        },
    }
)


class _FakeWhisperEncoder:
    """假 Whisper 编码器：extract 返回 (1, 1500, 1280)，并记录调用次数。"""

    calls: int = 0

    def __init__(self, cfg: object) -> None:
        pass

    def extract(self, audio: torch.Tensor) -> torch.Tensor:
        type(self).calls += 1
        return torch.zeros(1, 1500, 1280)


class _FakeVQVAE:
    """假 VQVAE：encode 返回 arange(T//3)，并记录调用次数。"""

    calls: int = 0

    def __init__(self, cfg: object) -> None:
        pass

    def load_state_dict(self, state: object) -> None:
        pass

    def eval(self) -> "_FakeVQVAE":
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        type(self).calls += 1
        B, T, _ = x.shape
        return torch.arange(T // 3, dtype=torch.long).unsqueeze(0).expand(B, -1)


@pytest.fixture
def extractor(tmp_path: Path) -> Iterator[FeatureExtractor]:
    """构造 FeatureExtractor（mock Whisper/VQVAE/checkpoint 加载）。"""
    checkpoint = tmp_path / "vqvae.pt"
    torch.save({}, checkpoint)
    _FakeWhisperEncoder.calls = 0
    _FakeVQVAE.calls = 0
    with (
        mock.patch("src.data.feature_extract.WhisperAudioEncoder", _FakeWhisperEncoder),
        mock.patch("src.data.feature_extract.VQVAE", _FakeVQVAE),
    ):
        yield FeatureExtractor(MODEL_CFG, str(checkpoint))


def _make_clip_dir(base: Path, clip_id: str, t_frames: int = 95) -> Path:
    """创建 {clip_id}/ 片段目录：vocals.wav + blendshape.npy。"""
    clip_dir = base / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)
    waveform = np.zeros((16000 * 3, 1), dtype=np.float32)  # 3s @16kHz 单声道
    sf.write(str(clip_dir / f"{clip_id}_vocals.wav"), waveform, 16000)
    rng = np.random.RandomState(0)
    np.save(
        clip_dir / f"{clip_id}_blendshape.npy",
        rng.uniform(0, 1, (t_frames, 52)).astype(np.float32),
    )
    return clip_dir


class TestProcessClip:
    def test_outputs_shapes(self, extractor: FeatureExtractor, tmp_path: Path) -> None:
        """.pt 恒 (1500, 1280)；.npy = (T - T%3)//3（B3-28/B3-30）。"""
        clip_dir = _make_clip_dir(tmp_path, "clip_001", t_frames=95)
        report = extractor.process_clip(clip_dir, clip_dir, force=False)
        assert report["skipped"] is False

        features = torch.load(
            clip_dir / "clip_001_audio_features.pt", weights_only=True
        )
        assert features.shape == (1500, 1280)
        codes = np.load(clip_dir / "clip_001_codes.npy")
        assert codes.shape == (31,)  # (95 - 2) // 3
        assert codes.dtype == np.int64

    def test_t_truncation(self, extractor: FeatureExtractor, tmp_path: Path) -> None:
        """T=100 非 3 整数倍 → 截尾到 99 → 33 个码（B3-30）。"""
        clip_dir = _make_clip_dir(tmp_path, "clip_002", t_frames=100)
        extractor.process_clip(clip_dir, clip_dir, force=False)
        codes = np.load(clip_dir / "clip_002_codes.npy")
        assert codes.shape == (33,)

    def test_atomic_write_no_tmp_leftover(
        self, extractor: FeatureExtractor, tmp_path: Path
    ) -> None:
        """原子写入：产物落盘后无 *.tmp 残留（B3-36）。"""
        clip_dir = _make_clip_dir(tmp_path, "clip_003")
        extractor.process_clip(clip_dir, clip_dir, force=False)
        leftovers = list(clip_dir.glob("*.tmp"))
        assert leftovers == []

    def test_resume_keeps_pt_recomputes_codes(
        self, extractor: FeatureExtractor, tmp_path: Path
    ) -> None:
        """最长完整前缀续跑：.pt 存在、.npy 缺失 → 保留 .pt、覆盖重算 .npy（B3-36）。"""
        clip_dir = _make_clip_dir(tmp_path, "clip_004")
        extractor.process_clip(clip_dir, clip_dir, force=False)
        (clip_dir / "clip_004_codes.npy").unlink()

        _FakeWhisperEncoder.calls = 0
        _FakeVQVAE.calls = 0
        extractor.process_clip(clip_dir, clip_dir, force=False)

        assert _FakeWhisperEncoder.calls == 0  # .pt 未重算
        assert _FakeVQVAE.calls == 1  # .npy 重算
        assert (clip_dir / "clip_004_codes.npy").is_file()

    def test_resume_overwrites_later_when_prefix_missing(
        self, extractor: FeatureExtractor, tmp_path: Path
    ) -> None:
        """前缀缺失（.pt 被删）→ 首个缺失产物起全部重算，覆盖陈旧 .npy（B3-36）。"""
        clip_dir = _make_clip_dir(tmp_path, "clip_005")
        extractor.process_clip(clip_dir, clip_dir, force=False)
        (clip_dir / "clip_005_audio_features.pt").unlink()
        # 模拟陈旧残留：写入一个长度错误的 .npy
        np.save(clip_dir / "clip_005_codes.npy", np.array([1, 2, 3], dtype=np.int64))

        _FakeWhisperEncoder.calls = 0
        _FakeVQVAE.calls = 0
        extractor.process_clip(clip_dir, clip_dir, force=False)

        codes = np.load(clip_dir / "clip_005_codes.npy")
        assert codes.shape == (31,)
        assert _FakeWhisperEncoder.calls == 1
        assert _FakeVQVAE.calls == 1

    def test_complete_clip_skipped(
        self, extractor: FeatureExtractor, tmp_path: Path
    ) -> None:
        """两产物齐全 → 跳过，不触发任何重算（B3-36 存在 = 完整）。"""
        clip_dir = _make_clip_dir(tmp_path, "clip_009")
        extractor.process_clip(clip_dir, clip_dir, force=False)
        _FakeWhisperEncoder.calls = 0
        _FakeVQVAE.calls = 0
        report = extractor.process_clip(clip_dir, clip_dir, force=False)
        assert report["skipped"] is True
        assert _FakeWhisperEncoder.calls == 0
        assert _FakeVQVAE.calls == 0

    def test_force_recomputes_both(
        self, extractor: FeatureExtractor, tmp_path: Path
    ) -> None:
        """--force 整片段两个产物全部重算（B3-36）。"""
        clip_dir = _make_clip_dir(tmp_path, "clip_006")
        extractor.process_clip(clip_dir, clip_dir, force=False)
        _FakeWhisperEncoder.calls = 0
        _FakeVQVAE.calls = 0
        extractor.process_clip(clip_dir, clip_dir, force=True)
        assert _FakeWhisperEncoder.calls == 1
        assert _FakeVQVAE.calls == 1

    def test_missing_input_raises(
        self, extractor: FeatureExtractor, tmp_path: Path
    ) -> None:
        """缺 vocals 或 blendshape → FileNotFoundError。"""
        clip_dir = tmp_path / "clip_007"
        clip_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="vocals"):
            extractor.process_clip(clip_dir, clip_dir, force=False)

        good = _make_clip_dir(tmp_path, "clip_008")
        (good / "clip_008_blendshape.npy").unlink()
        with pytest.raises(FileNotFoundError, match="blendshape"):
            extractor.process_clip(good, good, force=False)


class TestProcess:
    def test_error_isolation(self, extractor: FeatureExtractor, tmp_path: Path) -> None:
        """单片段失败 → 报告 error，其余继续（B2-12）。"""
        bad = tmp_path / "clip_bad"
        bad.mkdir()
        good = _make_clip_dir(tmp_path, "clip_good", t_frames=90)
        reports = extractor.process(tmp_path, tmp_path, force=False)
        by_id = {r["clip_id"]: r for r in reports}
        assert "error" in by_id["clip_bad"]
        assert "error" not in by_id["clip_good"]
        assert (good / "clip_good_audio_features.pt").is_file()

    def test_input_dir_missing_raises(
        self, extractor: FeatureExtractor, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError):
            extractor.process(tmp_path / "nope", tmp_path / "nope", force=False)


class TestCLI:
    def test_requires_checkpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """--vqvae-checkpoint 必填（argparse 直接退出，不触网）。"""
        monkeypatch.setattr(sys, "argv", ["feature_extract", "data/processed"])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
