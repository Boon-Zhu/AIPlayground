"""推理 API 核心测试（第五批 I-1…I-13）。

策略：重模型（Whisper / BERT / 主模型）全部以桩替换（monkeypatch
``build_inference_models``），只测契约、换算、后处理、落盘与编排顺序。
真实权重端到端见 test_inference_integration.py（默认 skip）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from omegaconf import DictConfig, OmegaConf

from src.inference import api
from src.inference.api import (
    BlendshapeInference,
    InferenceRequest,
    InferenceResult,
    audio_feature_count,
    check_audio_duration,
    codes_for_duration,
    codes_sha1,
    error_response_from_exception,
    load_config,
    load_waveform_16k_mono,
    plot_blendshape,
    request_from_dict,
    request_to_dict,
    result_to_response,
    smooth_blendshape,
    target_frame_count,
    write_blendshape,
)


# ---------------------------------------------------------------------------
# 测试装置
# ---------------------------------------------------------------------------


class _StubAudioEncoder:
    """桩音频编码器：记录入参，返回 (1, 1500, 1280)（模拟 Whisper 30s 补零）。"""

    def __init__(self) -> None:
        self.calls: list[tuple[int, ...]] = []

    def extract(self, audio: torch.Tensor) -> torch.Tensor:
        self.calls.append(tuple(audio.shape))
        return torch.zeros(1, 1500, 1280, dtype=torch.float32)


class _StubGenerator:
    """桩主模型：generate_codes 返回全 0 码，decode_codes 返回全 0 Blendshape。"""

    def __init__(self) -> None:
        self.audio_encoder = _StubAudioEncoder()
        self.calls: list[dict[str, object]] = []

    def generate_codes(
        self,
        audio_features: torch.Tensor,
        text: list[str],
        timestamps: torch.Tensor,
        max_codes: int,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.calls.append(
            {
                "n_feat": int(audio_features.shape[1]),
                "text": text[0],
                "n_words": int(timestamps.shape[1]),
                "max_codes": int(max_codes),
            }
        )
        return torch.zeros(1, max_codes, dtype=torch.long)

    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return torch.zeros(codes.shape[0], codes.shape[1] * 3, 52, dtype=torch.float32)


def _make_cfg(**inference_overrides: object) -> DictConfig:
    """构造测试用完整配置（结构对齐 configs/）。"""
    inference: dict[str, object] = {
        "weights_dir": "checkpoints/full",
        "vqvae_checkpoint": None,
        "generator_checkpoint": None,
        "device": "cpu",
        "dtype": "float32",
        "max_audio_duration": 30.0,
        "output_dir": "outputs/inference",
        "output_format": "npy",
        "smoothing": {"enabled": True, "window_length": 9, "polyorder": 2},
        "separate_vocals": {"enabled": False, "model": "htdemucs"},
        "visualization": {"enabled": False, "dpi": 120},
    }
    inference.update(inference_overrides)
    return OmegaConf.create(
        {
            "model": {
                "d_model": 512,
                "audio_encoder": {"device": "cpu", "dtype": "float32"},
                "text_encoder": {"device": "cpu", "dtype": "float32"},
            },
            "data": {"max_words": 200},
            "pipeline": {
                "inference": inference,
                "asr_align": {
                    "model_name": "Qwen/Qwen3-ForcedAligner-0.6B",
                    "device": "cpu",
                    "sample_rate": 16000,
                    "language": "Chinese",
                    "dtype": "float32",
                    "max_audio_duration": 30.0,
                },
                "text_summarize": {
                    "summary_mode": "deterministic",
                    "unknown_placeholder": "未知",
                    "max_summary_chars": 512,
                    "current_line_max_chars": 60,
                    "scene_summary_max_chars": 150,
                },
            },
        }
    )


def _write_wav(path: Path, duration_s: float, sample_rate: int = 16000) -> Path:
    t = np.arange(int(duration_s * sample_rate), dtype=np.float32) / sample_rate
    tone = 0.1 * np.sin(2 * np.pi * 220.0 * t)
    sf.write(str(path), tone, sample_rate)
    return path


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> BlendshapeInference:
    """构造带桩模型的引擎（不加载真实权重）。"""
    stub = _StubGenerator()
    monkeypatch.setattr(api, "build_inference_models", lambda *a, **k: stub)
    built = BlendshapeInference(_make_cfg(), device="cpu", dtype="float32")
    built._stub = stub  # type: ignore[attr-defined]
    return built


# ---------------------------------------------------------------------------
# 请求 / 响应 schema
# ---------------------------------------------------------------------------


def test_request_roundtrip() -> None:
    data = {
        "audio": "a.wav",
        "current_line": "你好",
        "dialogue_context": "上下文",
        "character_overview": {"name": "甲"},
        "summary": {"emotion": "平静", "traits": ["稳重"], "context": "问候"},
        "alignment": [{"start": 0.0, "end": 0.5, "text": "你"}],
    }
    request = request_from_dict(data)
    assert request.audio == "a.wav"
    assert request_to_dict(request)["current_line"] == "你好"
    assert request_to_dict(request)["alignment"] == data["alignment"]


@pytest.mark.parametrize(
    "payload",
    [
        {"current_line": "你好"},
        {"audio": "a.wav"},
        {"audio": " ", "current_line": "你好"},
        {"audio": "a.wav", "current_line": ""},
        {"audio": "a.wav", "current_line": "你好", "summary": [1]},
        {"audio": "a.wav", "current_line": "你好", "alignment": "x"},
        {"audio": "a.wav", "current_line": "你好", "dialogue_context": 1},
        {"audio": "a.wav", "current_line": "你好", "character_overview": 1},
    ],
)
def test_request_validation_rejects_bad_payload(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        request_from_dict(payload)


def test_result_to_response_shape_and_inline() -> None:
    result = InferenceResult(
        blendshape=np.zeros((30, 52), dtype=np.float32),
        fps=30,
        duration_s=1.0,
        codes=np.arange(10, dtype=np.int64),
        output_path="out.npy",
        timings_ms={"total_ms": 1.234},
        warnings=["w"],
    )
    response = result_to_response(result)
    assert response["status"] == "ok"
    assert response["shape"] == [30, 52]
    assert response["output"] == "out.npy"
    assert response["diagnostics"]["n_codes"] == 10
    assert response["diagnostics"]["codes_sha1"] == codes_sha1(result.codes)
    assert "blendshape" not in response

    inline = result_to_response(result, inline=True)
    assert len(inline["blendshape"]) == 30
    assert len(inline["blendshape"][0]) == 52


def test_error_response_classification() -> None:
    assert error_response_from_exception(FileNotFoundError("x"))["error_code"] == (
        "audio_not_found"
    )
    assert error_response_from_exception(ValueError("x"))["error_code"] == (
        "invalid_request"
    )
    assert error_response_from_exception(RuntimeError("x"))["error_code"] == (
        "runtime_error"
    )
    assert (
        error_response_from_exception(KeyError("x"))["error_code"] == "internal_error"
    )


def test_codes_sha1_is_stable() -> None:
    codes = np.array([1, 2, 3], dtype=np.int64)
    assert codes_sha1(codes) == codes_sha1(codes.copy())
    assert codes_sha1(codes) != codes_sha1(np.array([1, 2, 4], dtype=np.int64))


# ---------------------------------------------------------------------------
# 时长 / 帧数换算
# ---------------------------------------------------------------------------


def test_frame_and_code_count() -> None:
    assert target_frame_count(3.16) == 93  # round(94.8)=95 → 向下取到 3 的倍数
    assert codes_for_duration(3.16) == 31
    assert target_frame_count(1.0) == 30
    assert codes_for_duration(1.0) == 10
    assert target_frame_count(0.01) == 0
    assert audio_feature_count(3.16) == 158
    assert audio_feature_count(1.0) == 50


def test_check_audio_duration() -> None:
    check_audio_duration(30.0, 30.0)
    with pytest.raises(ValueError, match="超过上限"):
        check_audio_duration(30.01, 30.0)
    with pytest.raises(ValueError, match="大于 0"):
        check_audio_duration(0.0, 30.0)


# ---------------------------------------------------------------------------
# 音频读取
# ---------------------------------------------------------------------------


def test_load_waveform_passthrough_16k(tmp_path: Path) -> None:
    path = _write_wav(tmp_path / "a.wav", 1.0)
    waveform, duration = load_waveform_16k_mono(path)
    assert waveform.dtype == np.float32
    assert waveform.ndim == 1
    assert abs(duration - 1.0) < 0.01


def test_load_waveform_resamples_to_16k(tmp_path: Path) -> None:
    path = _write_wav(tmp_path / "b.wav", 1.0, sample_rate=8000)
    waveform, duration = load_waveform_16k_mono(path)
    assert waveform.shape[0] == 16000
    assert abs(duration - 1.0) < 0.01


def test_load_waveform_downsamples_stereo(tmp_path: Path) -> None:
    path = tmp_path / "c.wav"
    t = np.arange(16000, dtype=np.float32) / 16000
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 100 * t)] * 2, axis=1)
    sf.write(str(path), stereo, 16000)
    waveform, _ = load_waveform_16k_mono(path)
    assert waveform.ndim == 1
    assert waveform.shape[0] == 16000


def test_load_waveform_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_waveform_16k_mono(tmp_path / "nope.wav")


def test_load_waveform_undecodable(tmp_path: Path) -> None:
    path = tmp_path / "bad.wav"
    path.write_bytes(b"not a wav")
    with pytest.raises(ValueError, match="无法解码"):
        load_waveform_16k_mono(path)


# ---------------------------------------------------------------------------
# 平滑
# ---------------------------------------------------------------------------


def test_smooth_is_deterministic_and_bounded() -> None:
    rng = np.random.default_rng(0)
    raw = np.clip(rng.normal(0.5, 0.3, (60, 52)), -0.5, 1.5).astype(np.float32)
    a = smooth_blendshape(raw, enabled=True, window_length=9, polyorder=2)
    b = smooth_blendshape(raw, enabled=True, window_length=9, polyorder=2)
    assert a.shape == raw.shape and a.dtype == np.float32
    assert np.array_equal(a, b)
    assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0


def test_smooth_disabled_only_clips() -> None:
    raw = np.array([[-1.0, 0.5], [2.0, 0.0]], dtype=np.float32)
    out = smooth_blendshape(raw, enabled=False)
    assert np.allclose(out, [[0.0, 0.5], [1.0, 0.0]])


def test_smooth_rejects_even_window_and_bad_polyorder() -> None:
    raw = np.zeros((30, 52), dtype=np.float32)
    with pytest.raises(ValueError, match="奇数"):
        smooth_blendshape(raw, window_length=8, polyorder=2)
    with pytest.raises(ValueError, match="polyorder"):
        smooth_blendshape(raw, window_length=9, polyorder=9)


def test_smooth_short_sequence_skips() -> None:
    raw = np.full((5, 52), 0.4, dtype=np.float32)
    out = smooth_blendshape(raw, window_length=9, polyorder=2)
    assert np.allclose(out, raw)


# ---------------------------------------------------------------------------
# 落盘 / 可视化
# ---------------------------------------------------------------------------


def test_write_blendshape_npy_bin_json(tmp_path: Path) -> None:
    arr = np.linspace(0.0, 1.0, 30 * 52, dtype=np.float32).reshape(30, 52)

    npy_path = write_blendshape(arr, tmp_path / "out.npy", "npy")
    assert npy_path.suffix == ".npy"
    assert np.allclose(np.load(npy_path), arr)

    bin_path = write_blendshape(arr, tmp_path / "out.npy", "bin")
    assert bin_path.suffix == ".bin"
    assert np.allclose(np.fromfile(bin_path, dtype="<f4").reshape(30, 52), arr)

    json_path = write_blendshape(arr, tmp_path / "out.json", "json")
    assert np.allclose(np.array(json.loads(json_path.read_text())), arr, atol=1e-6)


def test_write_blendshape_rejects_unknown_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="不支持的输出格式"):
        write_blendshape(np.zeros((3, 52)), tmp_path / "x", "parquet")


def test_plot_blendshape_creates_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    arr = np.clip(np.random.default_rng(1).normal(0.5, 0.2, (90, 52)), 0, 1)
    path = plot_blendshape(arr.astype(np.float32), tmp_path / "plot.png", dpi=60)
    assert path.is_file()
    assert path.stat().st_size > 0


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


def test_load_config_composes_inference_section() -> None:
    cfg = load_config()
    assert cfg.pipeline.inference.max_audio_duration == 30.0
    assert cfg.pipeline.inference.smoothing.window_length == 9
    assert cfg.model.d_model == 512


def test_load_config_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("configs/does-not-exist.yaml")


# ---------------------------------------------------------------------------
# 引擎编排（桩模型）
# ---------------------------------------------------------------------------


def test_engine_init_rejects_invalid_smoothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "build_inference_models", lambda *a, **k: _StubGenerator())
    with pytest.raises(ValueError, match="平滑参数非法"):
        BlendshapeInference(
            _make_cfg(smoothing={"enabled": True, "window_length": 8, "polyorder": 2}),
            device="cpu",
            dtype="float32",
        )


def test_infer_end_to_end_with_stub(
    engine: BlendshapeInference, tmp_path: Path
) -> None:
    wav = _write_wav(tmp_path / "line.wav", 1.0)
    request = InferenceRequest(
        audio=wav,
        current_line="你好",
        dialogue_context="前后文",
        character_overview={"name": "甲"},
        alignment=[
            {"start": 0.0, "end": 0.2, "text": "你"},
            {"start": 0.2, "end": 0.5, "text": "好"},
        ],
    )
    out = tmp_path / "result.npy"
    result = engine.infer(request, output=out)

    assert result.blendshape.shape == (30, 52)
    assert result.codes.shape == (10,)
    assert result.fps == 30
    assert result.output_path is not None and Path(result.output_path).is_file()
    assert result.timings_ms["total_ms"] > 0

    stub = engine._stub  # type: ignore[attr-defined]
    assert stub.calls[0]["n_feat"] == 50  # 1.0s × 50Hz，已裁掉 30s 补零
    assert stub.calls[0]["n_words"] == 2
    assert stub.calls[0]["max_codes"] == 10
    assert str(stub.calls[0]["text"]).startswith("情感：")


def test_infer_without_output_does_not_write(
    engine: BlendshapeInference, tmp_path: Path
) -> None:
    wav = _write_wav(tmp_path / "line.wav", 1.0)
    result = engine.infer(
        InferenceRequest(
            audio=wav,
            current_line="你好",
            alignment=[{"start": 0.0, "end": 0.3, "text": "你"}],
        )
    )
    assert result.output_path is None


def test_infer_rejects_over_30s(engine: BlendshapeInference, tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "long.wav", 30.5)
    with pytest.raises(ValueError, match="超过上限"):
        engine.infer(
            InferenceRequest(
                audio=wav,
                current_line="你好",
                alignment=[{"start": 0.0, "end": 0.3, "text": "你"}],
            )
        )


def test_infer_precomputed_summary_takes_precedence(
    engine: BlendshapeInference, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = _write_wav(tmp_path / "line.wav", 1.0)

    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("预装配摘要时不应调用确定性装配")

    monkeypatch.setattr(engine._summarizer, "summarize", _boom)
    result = engine.infer(
        InferenceRequest(
            audio=wav,
            current_line="你好",
            summary={"emotion": "平静", "traits": ["稳重"], "context": "问候"},
            alignment=[{"start": 0.0, "end": 0.3, "text": "你"}],
        )
    )
    assert result.blendshape.shape == (30, 52)
    stub = engine._stub  # type: ignore[attr-defined]
    assert stub.calls[0]["text"] == "情感：平静。性格：稳重。语境：问候"


def test_infer_precomputed_alignment_skips_aligner(
    engine: BlendshapeInference, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = _write_wav(tmp_path / "line.wav", 1.0)

    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("提供 alignment 时不应调用 ASRAligner")

    monkeypatch.setattr(engine._aligner, "align", _boom)
    engine.infer(
        InferenceRequest(
            audio=wav,
            current_line="你好",
            alignment=[{"start": 0.0, "end": 0.3, "text": "你"}],
        )
    )


def test_infer_rejects_empty_current_line(
    engine: BlendshapeInference, tmp_path: Path
) -> None:
    wav = _write_wav(tmp_path / "line.wav", 1.0)
    with pytest.raises(ValueError, match="current_line"):
        engine.infer(InferenceRequest(audio=wav, current_line="  "))


def test_infer_rejects_too_short_audio(
    engine: BlendshapeInference, tmp_path: Path
) -> None:
    wav = _write_wav(tmp_path / "tiny.wav", 0.05)
    with pytest.raises(ValueError, match="过短"):
        engine.infer(
            InferenceRequest(
                audio=wav,
                current_line="你好",
                alignment=[{"start": 0.0, "end": 0.02, "text": "你"}],
            )
        )


def test_timestamps_tensor_caps_max_words(
    engine: BlendshapeInference, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine, "_max_words", 2)
    words = [{"start": float(i), "end": float(i) + 0.1} for i in range(5)]
    tensor = engine._timestamps_tensor(words)
    assert tensor.shape == (1, 2, 2)
