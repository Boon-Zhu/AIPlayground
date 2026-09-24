"""ASR 时间对齐器测试（Mock Qwen3ForcedAligner）。

测试策略（B2-9）：Mock 外部依赖 + OmegaConf.create()。
"""

from __future__ import annotations

import json
import os
from unittest import mock

import pytest
from omegaconf import DictConfig, OmegaConf

from src.data.asr_align import ASRAligner


# ---------------------------------------------------------------------------
# Mock 工厂
# ---------------------------------------------------------------------------


class _MockWord:
    """模拟 qwen-asr 返回的词对象。"""

    def __init__(
        self, text: str, start_time: float, end_time: float, score: float = 0.95
    ) -> None:
        self.text = text
        self.start_time = start_time
        self.end_time = end_time
        self.score = score


def _make_mock_aligner():
    """创建 Mock Qwen3ForcedAligner。"""
    mock_model = mock.MagicMock()
    mock_words = [
        _MockWord("甚至", 0.32, 0.48, 0.98),
        _MockWord("出现", 0.48, 0.64, 0.95),
        _MockWord("交易", 0.64, 0.80, 0.92),
    ]
    mock_model.align.return_value = [mock_words]
    return mock_model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "model_name": "Qwen/Qwen3-ForcedAligner-0.6B",
            "device": "cuda",
            "sample_rate": 16000,
            "language": "Chinese",
            "dtype": "bfloat16",
            "max_audio_duration": 30.0,
        }
    )


@pytest.fixture
def aligner(default_cfg) -> ASRAligner:
    return ASRAligner(default_cfg)


# ---------------------------------------------------------------------------
# TestConfig
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_config(self, aligner) -> None:
        assert aligner._model_name == "Qwen/Qwen3-ForcedAligner-0.6B"
        assert aligner._language == "Chinese"

    def test_invalid_dtype_raises(self) -> None:
        from src.data.utils import resolve_dtype

        with pytest.raises(ValueError, match="不支持的 dtype"):
            resolve_dtype("int8")


# ---------------------------------------------------------------------------
# TestMocked
# ---------------------------------------------------------------------------


class TestMocked:
    @staticmethod
    def _patch_with_model(aligner, mock_model):
        """Mock 文件存在 + 模型加载。"""
        return (
            mock.patch.object(aligner, "_ensure_model_loaded"),
            mock.patch.object(aligner, "_model", mock_model),
        )

    # ---- 输出格式 -------------------------------------------------------

    def test_align_returns_list_of_dicts(self, aligner) -> None:
        mock_model = _make_mock_aligner()
        with mock.patch("os.path.isfile", return_value=True):
            with mock.patch(
                "soundfile.info",
                return_value=mock.MagicMock(samplerate=16000, duration=2.0),
            ):
                p1, p2 = self._patch_with_model(aligner, mock_model)
                with p1, p2:
                    result = aligner.align("test.wav", "甚至出现交易")
        assert isinstance(result, list)
        assert len(result) == 3
        assert all(isinstance(w, dict) for w in result)

    def test_output_keys_use_standard_names(self, aligner) -> None:
        """N12: 输出应使用 start/end/text（非 start_time/end_time）。"""
        mock_model = _make_mock_aligner()
        with mock.patch("os.path.isfile", return_value=True):
            with mock.patch(
                "soundfile.info",
                return_value=mock.MagicMock(samplerate=16000, duration=2.0),
            ):
                p1, p2 = self._patch_with_model(aligner, mock_model)
                with p1, p2:
                    result = aligner.align("test.wav", "测试")

        for word in result:
            assert "start" in word
            assert "end" in word
            assert "text" in word
            assert "start_time" not in word
            assert "end_time" not in word

    def test_output_includes_score_field(self, aligner) -> None:
        """N7+N12: score 字段存在且值域 [0, 1]。"""
        mock_model = _make_mock_aligner()
        with mock.patch("os.path.isfile", return_value=True):
            with mock.patch(
                "soundfile.info",
                return_value=mock.MagicMock(samplerate=16000, duration=2.0),
            ):
                p1, p2 = self._patch_with_model(aligner, mock_model)
                with p1, p2:
                    result = aligner.align("test.wav", "测试")

        for word in result:
            assert "score" in word
            assert 0.0 <= word["score"] <= 1.0

    def test_align_handles_forced_align_result(self, aligner) -> None:
        """真实 qwen-asr 返回 ForcedAlignResult(items=...) 也能映射（集成冒烟发现）。"""

        class _Item:
            """模拟 ForcedAlignItem：无 score 属性。"""

            def __init__(self, text: str, start_time: float, end_time: float) -> None:
                self.text = text
                self.start_time = start_time
                self.end_time = end_time

        class _Result:
            """模拟 ForcedAlignResult：iterable 容器 + .items。"""

            def __init__(self, items: list[_Item]) -> None:
                self.items = items

            def __iter__(self):
                return iter(self.items)

        mock_model = mock.MagicMock()
        mock_model.align.return_value = [
            _Result([_Item("我", 0.0, 0.1), _Item("不", 0.1, 0.3)])
        ]
        with mock.patch("os.path.isfile", return_value=True):
            with mock.patch(
                "soundfile.info",
                return_value=mock.MagicMock(samplerate=16000, duration=2.0),
            ):
                p1, p2 = self._patch_with_model(aligner, mock_model)
                with p1, p2:
                    result = aligner.align("test.wav", "测试")

        assert result == [
            {"text": "我", "start": 0.0, "end": 0.1, "score": 1.0},
            {"text": "不", "start": 0.1, "end": 0.3, "score": 1.0},
        ]

    def test_start_less_than_end(self, aligner) -> None:
        mock_model = _make_mock_aligner()
        with mock.patch("os.path.isfile", return_value=True):
            with mock.patch(
                "soundfile.info",
                return_value=mock.MagicMock(samplerate=16000, duration=2.0),
            ):
                p1, p2 = self._patch_with_model(aligner, mock_model)
                with p1, p2:
                    result = aligner.align("test.wav", "测试")
        for word in result:
            assert word["start"] < word["end"]

    def test_timestamps_monotonic(self, aligner) -> None:
        """时间戳应单调递增。"""
        mock_model = _make_mock_aligner()
        with mock.patch("os.path.isfile", return_value=True):
            with mock.patch(
                "soundfile.info",
                return_value=mock.MagicMock(samplerate=16000, duration=2.0),
            ):
                p1, p2 = self._patch_with_model(aligner, mock_model)
                with p1, p2:
                    result = aligner.align("test.wav", "测试")
        for i in range(len(result) - 1):
            assert result[i]["end"] <= result[i + 1]["start"] + 0.01  # 允许微小重叠

    # ---- 文件 I/O -------------------------------------------------------

    def test_align_to_file_writes_json(self, aligner, tmp_path) -> None:
        mock_model = _make_mock_aligner()
        output = tmp_path / "align.json"
        with mock.patch("os.path.isfile", side_effect=lambda p: p == "test.wav"):
            with mock.patch(
                "soundfile.info",
                return_value=mock.MagicMock(samplerate=16000, duration=2.0),
            ):
                p1, p2 = self._patch_with_model(aligner, mock_model)
                with p1, p2:
                    result = aligner.align_to_file("test.wav", "测试", str(output))

        assert os.path.isfile(str(output))
        with open(str(output), encoding="utf-8") as f:
            loaded = json.load(f)
        assert len(loaded) == len(result)

    def test_align_to_file_writes_atomically(self, aligner, tmp_path) -> None:
        """原子写（2026-09-24）：阶段级并行/续跑以「文件存在 = 完整」为前提。"""
        mock_model = _make_mock_aligner()
        output = tmp_path / "atomic.json"
        with mock.patch("os.path.isfile", side_effect=lambda p: p == "test.wav"):
            with mock.patch(
                "soundfile.info",
                return_value=mock.MagicMock(samplerate=16000, duration=2.0),
            ):
                p1, p2 = self._patch_with_model(aligner, mock_model)
                with p1, p2:
                    aligner.align_to_file("test.wav", "测试", str(output))

        assert output.is_file()
        assert list(tmp_path.glob("*.tmp")) == []
        assert json.loads(output.read_text(encoding="utf-8"))

    # ---- 错误处理 -------------------------------------------------------

    def test_empty_reference_text_raises(self, aligner) -> None:
        with pytest.raises(ValueError, match="参考文本不能为空"):
            aligner.align("test.wav", "")

    def test_audio_not_found_raises(self, aligner) -> None:
        with pytest.raises(FileNotFoundError, match="音频文件不存在"):
            aligner.align("nonexistent.wav", "测试")


# ---------------------------------------------------------------------------
# TestCLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_missing_text_arg_raises(self) -> None:
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "-m", "src.data.asr_align", "test.wav"],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0

    def test_help(self) -> None:
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "-m", "src.data.asr_align", "--help"],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0
        assert "audio_path" in r.stdout
