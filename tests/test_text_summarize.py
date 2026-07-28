"""LLM 文本摘要器测试（Mock httpx / openai）。

测试策略（B2-9）：Mock 外部依赖 + OmegaConf.create()。
"""

from __future__ import annotations

import json
from unittest import mock

import httpx
import pytest
from omegaconf import DictConfig, OmegaConf

from src.data.text_summarize import LLMTextSummarizer


# ---------------------------------------------------------------------------
# Mock 工厂
# ---------------------------------------------------------------------------


def _mock_openai_response(emotion="中性", traits=None, context="测试"):
    """创建 Mock OpenAI API 响应。"""
    if traits is None:
        traits = ["沉着", "冷静"]
    data = {"emotion": emotion, "traits": traits, "context": context}
    choice = mock.MagicMock()
    choice.message.content = json.dumps(data, ensure_ascii=False)
    mock_client = mock.MagicMock()
    mock_client.chat.completions.create.return_value = mock.MagicMock(
        choices=[choice],
    )
    return mock_client, data


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_cfg() -> DictConfig:
    return OmegaConf.create(
        {
            "api_base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "model": "deepseek-v4-flash",
            "max_input_chars": 4000,
            "max_tokens": 512,
            "temperature": 0.0,
            "timeout": 30.0,
            "max_retries": 3,
            "retry_delay": 1.0,
            "requests_per_second": None,
        }
    )


@pytest.fixture
def summarizer(default_cfg) -> LLMTextSummarizer:
    return LLMTextSummarizer(default_cfg)


# ---------------------------------------------------------------------------
# TestConfig
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_config(self, summarizer) -> None:
        assert summarizer._model == "deepseek-v4-flash"
        assert summarizer._max_input_chars == 4000
        assert summarizer._temperature == 0.0

    def test_missing_api_key_raises(self, summarizer) -> None:
        """API key 环境变量未设置应抛出 ValueError。"""
        with mock.patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
                summarizer._get_api_key("DEEPSEEK_API_KEY")


# ---------------------------------------------------------------------------
# TestMocked
# ---------------------------------------------------------------------------


class TestMocked:
    def test_summarize_returns_dict_with_required_keys(self, summarizer) -> None:
        """输出应包含 emotion/traits/context。"""
        mock_client, _ = _mock_openai_response()
        with mock.patch.dict("os.environ", {"DEEPSEEK_API_KEY": "sk-test"}):
            with mock.patch("openai.OpenAI", return_value=mock_client):
                result = summarizer.summarize("测试台词")

        assert isinstance(result, dict)
        assert "emotion" in result
        assert "traits" in result
        assert "context" in result

    def test_empty_current_line_raises(self, summarizer) -> None:
        """当前台词为空应抛出 ValueError。"""
        with pytest.raises(ValueError, match="当前台词不能为空"):
            summarizer.summarize("")

    def test_input_exceeds_max_input_chars_raises(self, summarizer) -> None:
        """G13(修正): 输入超过上限应抛出 ValueError。"""
        # 设置很低的阈值
        summarizer._max_input_chars = 10
        with pytest.raises(ValueError, match="字符超过上限"):
            summarizer.summarize("这句话超过十个字符限制")

    def test_api_401_raises(self, summarizer) -> None:
        """401 应抛出 HTTPStatusError（不重试）。"""
        with mock.patch.dict("os.environ", {"DEEPSEEK_API_KEY": "sk-test"}):
            with mock.patch("openai.OpenAI") as mock_openai_cls:
                mock_client = mock.MagicMock()
                mock_client.chat.completions.create.side_effect = httpx.HTTPStatusError(
                    "Unauthorized",
                    request=mock.MagicMock(),
                    response=mock.MagicMock(status_code=401),
                )
                mock_openai_cls.return_value = mock_client
                with pytest.raises(httpx.HTTPStatusError):
                    summarizer.summarize("测试")

    def test_api_retries_on_5xx(self, summarizer) -> None:
        """5xx 应自动重试并最终成功。"""
        with mock.patch.dict("os.environ", {"DEEPSEEK_API_KEY": "sk-test"}):
            with mock.patch("openai.OpenAI") as mock_openai_cls:
                mock_client = mock.MagicMock()
                _, expected = _mock_openai_response()

                # 最后一次成功的响应
                success_choice = mock.MagicMock()
                success_choice.message.content = json.dumps(
                    expected, ensure_ascii=False
                )
                success_response = mock.MagicMock(choices=[success_choice])

                mock_client.chat.completions.create.side_effect = [
                    httpx.HTTPStatusError(
                        "Server Error",
                        request=mock.MagicMock(),
                        response=mock.MagicMock(status_code=500),
                    ),
                    success_response,
                ]
                mock_openai_cls.return_value = mock_client
                result = summarizer.summarize("测试")
                assert result == expected

    def test_retries_exhausted_raises_runtime_error(self, summarizer) -> None:
        """重试耗尽应抛出 RuntimeError。"""
        with mock.patch.dict("os.environ", {"DEEPSEEK_API_KEY": "sk-test"}):
            with mock.patch("openai.OpenAI") as mock_openai_cls:
                mock_client = mock.MagicMock()
                mock_client.chat.completions.create.side_effect = httpx.HTTPStatusError(
                    "Server Error",
                    request=mock.MagicMock(),
                    response=mock.MagicMock(status_code=500),
                )
                mock_openai_cls.return_value = mock_client
                with pytest.raises(RuntimeError, match="API 调用失败"):
                    summarizer.summarize("测试")

    def test_response_malformed_json_raises(self, summarizer) -> None:
        """非 JSON 响应应抛出 JSONDecodeError。"""
        mock_client = mock.MagicMock()
        choice = mock.MagicMock()
        choice.message.content = "not json"
        mock_client.chat.completions.create.return_value = mock.MagicMock(
            choices=[choice],
        )
        with mock.patch.dict("os.environ", {"DEEPSEEK_API_KEY": "sk-test"}):
            with mock.patch("openai.OpenAI", return_value=mock_client):
                with pytest.raises(json.JSONDecodeError):
                    summarizer.summarize("测试")

    def test_summarize_sync_no_event_loop_issues(self, summarizer) -> None:
        """G18: 纯同步实现，不应有 asyncio 相关代码。"""
        import inspect

        source = inspect.getsource(summarizer.summarize)
        assert "asyncio" not in source
        assert "async " not in source
        assert "await " not in source

    def test_prompt_contains_all_three_inputs(self, summarizer) -> None:
        """构建的 user message 应包含所有三个输入。"""
        msg = summarizer._build_user_message("台词A", "上下文B", "角色C")
        assert "台词A" in msg
        assert "上下文B" in msg
        assert "角色C" in msg


# ---------------------------------------------------------------------------
# TestCLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_missing_line_arg_raises(self) -> None:
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "-m", "src.data.text_summarize"],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0

    def test_help(self) -> None:
        import subprocess
        import sys

        r = subprocess.run(
            [sys.executable, "-m", "src.data.text_summarize", "--help"],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0
        assert "current_line" in r.stdout or "--line" in r.stdout
