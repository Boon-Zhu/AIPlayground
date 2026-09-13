"""独立联网检索工具（Tavily API），供识别任务调用。

用途：cs2_video 家族来源识别时，用「演员名 + 年代 + 场景」等关键词做外部检索，
再把检索到的卡司表/剧照线索与画面人脸做双向比对。**不依赖模型 provider 的内置搜索**
（DeepSeek Responses 会静默忽略 web_search 工具，见 .codex/config.toml 注释）。

密钥解析顺序：
    1. ``--key-file`` 指定的文件（首行）
    2. 环境变量 ``TAVILY_API_KEY``
密钥**不得**写入仓库。

Usage:
    python scripts/web_search.py "张静初 陈瑾 唐山大地震 演员表"
    python scripts/web_search.py "东宫 2019 演员表" --max-results 3 --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

TAVILY_ENDPOINT = "https://api.tavily.com/search"
DEFAULT_MAX_RESULTS = 5
SNIPPET_CHARS = 320


def resolve_api_key(key_file: str | None) -> str:
    """按优先级解析 Tavily API key；缺失时报错退出。"""
    if key_file:
        path = Path(key_file)
        if not path.is_file():
            raise SystemExit(f"错误: 密钥文件不存在: {key_file}")
        key = path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        if key:
            return key
        raise SystemExit(f"错误: 密钥文件为空: {key_file}")

    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "错误: 未提供 Tavily API key。请设置环境变量 TAVILY_API_KEY，"
            "或使用 --key-file 指定密钥文件。"
        )
    return key


def search(
    query: str, *, api_key: str, max_results: int, timeout: float = 30.0
) -> dict[str, Any]:
    """调用 Tavily 搜索并返回原始响应。"""
    payload = {
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",
        "include_answer": True,
    }
    response = httpx.post(TAVILY_ENDPOINT, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise SystemExit(f"错误: Tavily 返回格式异常: {type(data)}")
    return data


def render_text(query: str, data: dict[str, Any]) -> str:
    """渲染为紧凑、省 token 的纯文本。"""
    lines = [f'# 检索: {query}', ""]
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


def main() -> None:
    """CLI 入口。"""
    parser = argparse.ArgumentParser(description="Tavily 联网检索（识别任务专用）")
    parser.add_argument("query", help="检索关键词")
    parser.add_argument("--max-results", type=int, default=DEFAULT_MAX_RESULTS)
    parser.add_argument("--key-file", default=None, help="包含 API key 的文件")
    parser.add_argument("--json", action="store_true", help="输出原始 JSON")
    args = parser.parse_args()

    api_key = resolve_api_key(args.key_file)
    try:
        data = search(
            args.query, api_key=api_key, max_results=args.max_results
        )
    except httpx.HTTPStatusError as exc:
        raise SystemExit(
            f"错误: Tavily 返回 {exc.response.status_code}: {exc.response.text[:200]}"
        ) from exc
    except httpx.HTTPError as exc:
        raise SystemExit(f"错误: 网络请求失败: {exc}") from exc

    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(render_text(args.query, data))


if __name__ == "__main__":
    sys.exit(main())
