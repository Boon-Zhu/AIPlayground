"""文本摘要器：确定性装配 / DeepSeek API → 结构化 JSON。

v0.1（2026-09-23 起）默认使用**确定性装配**：现有数据源的上下文都在 512 token
以内，LLM 压缩的原始动机（长上下文压缩）不成立，故直接由现有字段拼装
GLOSSARY.md 标准格式 {emotion, traits, context}；`LLMTextSummarizer` 保留，
供未来长上下文数据源或对照实验使用。

Usage:
    # CLI
    python -m src.data.text_summarize -l "台词" -c "上下文" -r "角色概述"

    # Python API
    from src.data.text_summarize import summarize_text
    summary = summarize_text("台词", "上下文", "角色概述", cfg)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, cast

import httpx
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

#: 缺省占位符：表示「本次输入未提供」，而非「角色没有情感/性格」。
DEFAULT_UNKNOWN_PLACEHOLDER = "未知"
#: 摘要文本总长上限（中文 1 字≈1 token，与 text_encoder.max_length=512 对齐）。
DEFAULT_MAX_SUMMARY_CHARS = 512

# DeepSeek JSON 模式要求系统提示中包含 "json" 字样
SYSTEM_PROMPT = """你是一个影视剧台词情感分析助手。请以 JSON 格式输出分析结果。

输出格式（严格遵守）：
{
  "emotion": "一句完整的情感描述（包含情绪变化和语气特征）",
  "traits": ["性格标签1", "性格标签2", "性格标签3"],
  "context": "一句话总结当前对话的戏剧语境和人物动机"
}

要求：
- emotion: 描述角色的完整情感状态，可包含语气变化（如"愤怒转为无奈"）
- traits: 3个左右最能体现当前台词中角色性格的关键词
- context: 结合对话上下文，说明角色为什么这么说、想达成什么
- 所有字段必须填写，不得留空"""


class LLMTextSummarizer:
    """使用 DeepSeek API 进行文本情感/角色摘要。

    G18: 同步 httpx.Client，不依赖 asyncio。
    G19+N9: extra_body 容错，BadRequestError 时回退重试。
    G13(修正): max_input_chars 上限校验，超限 ValueError。
    """

    def __init__(self, cfg: DictConfig) -> None:
        self._api_base_url: str = cfg.api_base_url
        self._api_key_env: str = cfg.api_key_env
        self._model: str = cfg.model
        self._max_input_chars: int = cfg.max_input_chars
        self._max_tokens: int = cfg.max_tokens
        self._temperature: float = cfg.temperature
        self._timeout: float = cfg.timeout
        self._max_retries: int = cfg.max_retries
        self._retry_delay: float = cfg.retry_delay

    # ---- API 密钥 -----------------------------------------------------------

    @staticmethod
    def _get_api_key(env_var: str) -> str:
        key = os.getenv(env_var)
        if not key:
            raise ValueError(
                f"环境变量 {env_var} 未设置。请运行: export {env_var}=sk-..."
            )
        return key

    # ---- 输入校验 (G13) -----------------------------------------------------

    def _validate_input(
        self,
        current_line: str,
        dialogue_context: str,
        character_overview: str,
    ) -> None:
        """校验输入长度不超过 max_input_chars。"""
        total = len(current_line) + len(dialogue_context) + len(character_overview)
        if total > self._max_input_chars:
            raise ValueError(
                f"LLM 摘要输入 {total} 字符超过上限 {self._max_input_chars}，"
                f"请检查输入数据是否异常"
            )

    @staticmethod
    def _build_user_message(
        current_line: str,
        dialogue_context: str,
        character_overview: str,
    ) -> str:
        """构建 user message。"""
        return (
            f"角色概述:\n{character_overview}\n\n"
            f"对话上下文:\n{dialogue_context}\n\n"
            f"当前台词:\n{current_line}"
        )

    # ---- API 调用 -----------------------------------------------------------

    def _call_api(
        self,
        client: Any,
        user_message: str,
    ) -> dict[str, object]:
        """单次 API 调用，带 extra_body 容错（G19+N9）。

        Returns:
            解析后的 JSON dict。
        """
        import openai

        try:
            response = client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
            )
        except openai.BadRequestError as e:
            # N9: 仅当错误与 thinking/extra_body 相关时才回退
            err_msg = str(e).lower()
            if "thinking" in err_msg or "extra_body" in err_msg:
                logger.warning("DeepSeek API 不支持 thinking 参数，回退重试")
                response = client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    max_tokens=self._max_tokens,
                    temperature=self._temperature,
                    response_format={"type": "json_object"},
                )
            else:
                raise

        return json.loads(response.choices[0].message.content)

    # ---- 重试 ---------------------------------------------------------------

    def _call_api_with_retry(self, client: Any, user_message: str) -> dict[str, object]:
        """指数退避重试（G14）。"""
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                return self._call_api(client, user_message)
            except httpx.HTTPStatusError as e:
                last_error = e
                if e.response.status_code == 429:
                    delay = self._retry_delay * (2**attempt)
                    logger.warning(
                        f"API 限流 (429)，{delay:.0f}s 后重试 ({attempt + 1}/{self._max_retries})"
                    )
                    time.sleep(delay)
                elif e.response.status_code >= 500:
                    delay = self._retry_delay * (2**attempt)
                    logger.warning(
                        f"服务器错误 ({e.response.status_code})，{delay:.0f}s 后重试"
                    )
                    time.sleep(delay)
                else:
                    raise  # 4xx（非 429）不重试
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                last_error = e
                delay = self._retry_delay * (2**attempt)
                logger.warning(
                    f"网络错误: {e}，{delay:.0f}s 后重试 ({attempt + 1}/{self._max_retries})"
                )
                time.sleep(delay)

        raise RuntimeError(
            f"API 调用失败（已重试 {self._max_retries} 次）: {last_error}"
        )

    # ---- 响应校验 -----------------------------------------------------------

    @staticmethod
    def _validate_response(data: dict[str, object]) -> dict[str, object]:
        """校验 emotion/traits/context 三字段完整。"""
        if "emotion" not in data or "traits" not in data or "context" not in data:
            raise ValueError(
                f"API 响应缺少必要字段，期望 emotion/traits/context，"
                f"收到: {list(data.keys())}"
            )
        return data

    # ---- 主方法 -------------------------------------------------------------

    def summarize(
        self,
        current_line: str,
        dialogue_context: str = "",
        character_overview: str = "",
    ) -> dict[str, object]:
        """对当前台词进行情感/角色摘要。

        Args:
            current_line: 当前台词文本（必需）。
            dialogue_context: 对话上下文（前后各 2-3 句）。
            character_overview: 角色概述 JSON 字符串。

        Returns:
            {emotion, traits, context}

        Raises:
            ValueError: 输入为空 / 超长 / API 响应不完整。
            RuntimeError: API 调用重试耗尽。
        """
        if not current_line.strip():
            raise ValueError("当前台词不能为空")

        self._validate_input(current_line, dialogue_context, character_overview)

        api_key = self._get_api_key(self._api_key_env)
        user_message = self._build_user_message(
            current_line,
            dialogue_context,
            character_overview,
        )

        logger.info(
            f"LLM 摘要请求: model={self._model}, input_chars={len(user_message)}"
        )

        import openai

        client = openai.OpenAI(
            api_key=api_key,
            base_url=self._api_base_url,
            timeout=httpx.Timeout(self._timeout),
        )

        data = self._call_api_with_retry(client, user_message)
        return self._validate_response(data)


# ---------------------------------------------------------------------------
# 确定性摘要（v0.1 默认）
# ---------------------------------------------------------------------------


def _truncate_with_ellipsis(value: str, cap: int) -> str:
    """按字符数截断；发生截断时以「…」结尾（便于审计）。"""
    if cap <= 0:
        return ""
    if len(value) <= cap:
        return value
    if cap == 1:
        return "…"
    return value[: cap - 1] + "…"


class DeterministicSummarizer:
    """确定性文本摘要：不调用 API，按优先级装配 {emotion, traits, context}。

    - 情感 ← ``character_overview.current_emotion``（缺失 → 占位符）
    - 性格 ← ``character_overview.traits``（缺失 → 占位符）
    - 语境 ← 当前台词 + 场次情节概述 + 对话上下文，按优先级预算裁剪
      （优先级：当前台词 > 场次情节概述 > 对话上下文），总长 ≤ ``max_summary_chars``

    占位符含义为「本次输入未提供」；不使用「未人工标注」等来源性措辞，避免模型
    把措辞当作数据源指纹（训练/推理输入保持一致）。
    """

    def __init__(self, cfg: DictConfig) -> None:
        """读取占位符与各字段预算。"""
        self._unknown: str = str(
            cfg.get("unknown_placeholder", DEFAULT_UNKNOWN_PLACEHOLDER)
        )
        self._max_chars: int = int(
            cfg.get("max_summary_chars", DEFAULT_MAX_SUMMARY_CHARS)
        )
        self._line_cap: int = int(cfg.get("current_line_max_chars", 60))
        self._scene_cap: int = int(cfg.get("scene_summary_max_chars", 150))
        if self._max_chars <= 0:
            raise ValueError(f"max_summary_chars 必须 > 0，当前: {self._max_chars}")
        if self._line_cap <= 0 or self._scene_cap <= 0:
            raise ValueError(
                "current_line_max_chars / scene_summary_max_chars 必须 > 0"
            )

    # ---- 输入解析 -----------------------------------------------------------

    @staticmethod
    def _parse_overview(character_overview: object) -> dict[str, object]:
        """解析角色概述：兼容 dict 与 JSON 字符串（preprocess 传字符串）。"""
        if isinstance(character_overview, dict):
            return character_overview
        if isinstance(character_overview, str) and character_overview.strip():
            try:
                parsed = json.loads(character_overview)
            except json.JSONDecodeError:
                return {}
            if isinstance(parsed, dict):
                return parsed
        return {}

    def _compose_context(
        self,
        current_line: str,
        scene_summary: str,
        dialogue_context: str,
        emotion: str,
        traits: list[str],
    ) -> str:
        """按优先级装配语境字段，保证最终文本 ≤ max_summary_chars。"""
        from src.models.text_encoder import summary_to_text

        fixed = len(
            summary_to_text({"emotion": emotion, "traits": traits, "context": ""})
        )
        remaining = self._max_chars - fixed
        if remaining <= 0:
            return ""

        parts: list[str] = []
        for value, cap in (
            (current_line, self._line_cap),
            (scene_summary, self._scene_cap),
        ):
            if not value or remaining <= 0:
                continue
            separator = 1 if parts else 0
            room = remaining - separator
            if room <= 0:
                break
            piece = _truncate_with_ellipsis(value, min(cap, room))
            if not piece:
                continue
            parts.append(piece)
            remaining -= len(piece) + separator

        if dialogue_context and remaining > 1:
            separator = 1 if parts else 0
            room = remaining - separator
            piece = _truncate_with_ellipsis(dialogue_context, room)
            if piece:
                parts.append(piece)

        return "；".join(parts)

    # ---- 主方法 -------------------------------------------------------------

    def summarize(
        self,
        current_line: str,
        dialogue_context: str = "",
        character_overview: object = "",
    ) -> dict[str, object]:
        """确定性装配摘要（签名与 LLMTextSummarizer.summarize 对齐）。

        Args:
            current_line: 当前台词文本（必需）。
            dialogue_context: 对话上下文（前后各 2-3 句）。
            character_overview: 角色概述（dict 或 JSON 字符串），可含
                ``scene_summary`` / ``current_emotion`` / ``traits``。

        Returns:
            {emotion, traits, context}

        Raises:
            ValueError: 当前台词为空。
        """
        if not current_line.strip():
            raise ValueError("当前台词不能为空")

        overview = self._parse_overview(character_overview)
        emotion = str(overview.get("current_emotion") or "").strip() or self._unknown

        raw_traits = overview.get("traits") or []
        traits = (
            [str(item).strip() for item in raw_traits if str(item).strip()]
            if isinstance(raw_traits, list)
            else []
        )
        if not traits:
            traits = [self._unknown]

        scene_summary = str(overview.get("scene_summary") or "").strip()
        context = self._compose_context(
            current_line.strip(),
            scene_summary,
            (dialogue_context or "").strip(),
            emotion,
            traits,
        )
        return {"emotion": emotion, "traits": traits, "context": context}


def build_summarizer(cfg: DictConfig) -> LLMTextSummarizer | DeterministicSummarizer:
    """按 ``summary_mode`` 构造摘要器（默认 ``llm``，pipeline v0.1 配 deterministic）。

    Args:
        cfg: pipeline ``text_summarize`` 配置节。

    Returns:
        DeterministicSummarizer（deterministic）或 LLMTextSummarizer（llm）。

    Raises:
        ValueError: summary_mode 非 deterministic / llm。
    """
    mode = str(cfg.get("summary_mode", "llm"))
    if mode == "deterministic":
        return DeterministicSummarizer(cfg)
    if mode == "llm":
        return LLMTextSummarizer(cfg)
    raise ValueError(f"不支持的 summary_mode: {mode}，可选: deterministic, llm")


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def summarize_text(
    current_line: str,
    dialogue_context: str = "",
    character_overview: str = "",
    cfg: DictConfig | None = None,
) -> dict[str, object]:
    """无状态便捷函数（B2-3: cfg=None → 从 YAML 加载默认值）。"""
    if cfg is None:
        cfg = cast(DictConfig, OmegaConf.load("configs/pipeline/default.yaml"))
    return LLMTextSummarizer(cfg.text_summarize).summarize(
        current_line,
        dialogue_context,
        character_overview,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI 入口（argparse，G9: CLI 参数覆盖 YAML 默认值）。"""
    parser = argparse.ArgumentParser(
        description="DeepSeek API 文本情感/角色摘要",
    )
    parser.add_argument(
        "-l", "--line", dest="current_line", required=True, help="当前台词文本"
    )
    parser.add_argument(
        "-c", "--context", dest="dialogue_context", default="", help="对话上下文"
    )
    parser.add_argument(
        "-r",
        "--role",
        dest="character_overview",
        default="",
        help="角色概述（JSON 字符串）",
    )
    parser.add_argument(
        "-o", "--output", dest="output_path", default=None, help="输出 JSON 路径"
    )
    parser.add_argument(
        "--cfg", default="configs/pipeline/default.yaml", help="管线配置文件路径"
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--max_input_chars", type=int, default=None)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # G9: 加载 YAML，CLI 覆盖
    if not os.path.isfile(args.cfg):
        print(f"错误: 配置文件不存在: {args.cfg}", file=sys.stderr)
        sys.exit(1)

    cfg = OmegaConf.load(args.cfg)
    cfg_dict: dict[str, object] = OmegaConf.to_container(  # type: ignore[assignment]
        cfg.text_summarize, resolve=True
    )

    cli_overrides = {
        "model": args.model,
        "max_input_chars": args.max_input_chars,
    }
    cfg_dict.update({k: v for k, v in cli_overrides.items() if v is not None})
    final_cfg = cast(DictConfig, OmegaConf.create(cfg_dict))

    summarizer = LLMTextSummarizer(final_cfg)
    result = summarizer.summarize(
        args.current_line,
        args.dialogue_context,
        args.character_overview,
    )

    result_json = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_path:
        with open(args.output_path, "w", encoding="utf-8") as f:
            f.write(result_json)
        print(f"已保存: {args.output_path}")
    else:
        print(result_json)


if __name__ == "__main__":
    main()
