"""Tavily 联网检索（识别任务专用）。

被两处复用：
- ``scripts/web_search.py``：命令行形式，供人工/子 Agent 调用（配 .codex/execpolicy.rules 的窄 allow 规则）；
- ``src/data/context_generate.py`` 的检索验证步骤（``verify`` 子命令）。

背景：DeepSeek Responses 会**静默忽略**内置 ``web_search`` 工具（见 .codex/config.toml），
因此检索必须由外部搜索 API 承担。

密钥解析顺序：显式 ``key_file`` → 环境变量（默认 ``TAVILY_API_KEY``）。密钥不得写入仓库。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

TAVILY_ENDPOINT = "https://api.tavily.com/search"
DEFAULT_MAX_RESULTS = 5
SNIPPET_CHARS = 320


class WebSearchError(RuntimeError):
    """检索失败（密钥缺失、网络错误、返回格式异常）。"""


def resolve_api_key(
    key_file: str | None = None, env_var: str = "TAVILY_API_KEY"
) -> str:
    """解析检索 API key。

    Args:
        key_file: 可选密钥文件路径（取首个非空行）。
        env_var: 环境变量名。

    Raises:
        WebSearchError: 两处都取不到 key。
    """
    if key_file:
        path = Path(key_file)
        if not path.is_file():
            raise WebSearchError(f"密钥文件不存在: {key_file}")
        key = path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        if key:
            return key
        raise WebSearchError(f"密钥文件为空: {key_file}")

    key = os.getenv(env_var, "").strip()
    if not key:
        raise WebSearchError(
            f"未提供检索 API key：请设置环境变量 {env_var} 或指定密钥文件。"
        )
    return key


def tavily_search(
    query: str,
    *,
    api_key: str,
    max_results: int = DEFAULT_MAX_RESULTS,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """执行一次 Tavily 检索。

    Raises:
        WebSearchError: 网络错误或返回格式异常。
    """
    payload = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",
        "include_answer": True,
    }
    try:
        response = httpx.post(TAVILY_ENDPOINT, json=payload, timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise WebSearchError(
            f"检索 API 返回 {exc.response.status_code}: {exc.response.text[:200]}"
        ) from exc
    except httpx.HTTPError as exc:
        raise WebSearchError(f"检索请求失败: {exc}") from exc

    data = response.json()
    if not isinstance(data, dict):
        raise WebSearchError(f"检索返回格式异常: {type(data)}")
    return data


def render_text(query: str, data: dict[str, Any]) -> str:
    """渲染为紧凑、省 token 的纯文本。"""
    lines = [f"# 检索: {query}", ""]
    answer = data.get("answer")
    if answer:
        lines += [f"摘要: {str(answer)[:SNIPPET_CHARS]}", ""]

    results = data.get("results") or []
    if not results:
        lines.append("（无结果）")
    for index, item in enumerate(results, start=1):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "")).strip()
        url = str(item.get("url", "")).strip()
        content = str(item.get("content", "")).strip().replace("\n", " ")
        lines.append(f"{index}. {title}")
        lines.append(f"   {url}")
        if content:
            lines.append(f"   {content[:SNIPPET_CHARS]}")
    return "\n".join(lines)
