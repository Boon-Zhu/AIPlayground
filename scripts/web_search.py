"""命令行联网检索（Tavily），供识别任务调用。

逻辑在 ``src/data/web_search.py``（与流水线的检索验证步骤共用）；
本脚本只是薄 CLI，便于子 Agent / 人工直接调用，并被 .codex/execpolicy.rules 的窄 allow 规则覆盖。

密钥解析顺序：``--key-file`` → 环境变量 ``TAVILY_API_KEY``。密钥**不得**写入仓库。

Usage:
    python scripts/web_search.py "张静初 陈瑾 唐山大地震 演员表"
    python scripts/web_search.py "东宫 2019 演员表" --max-results 3 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.web_search import (  # noqa: E402
    DEFAULT_MAX_RESULTS,
    WebSearchError,
    render_text,
    resolve_api_key,
    tavily_search,
)


def main() -> None:
    """CLI 入口。"""
    parser = argparse.ArgumentParser(description="Tavily 联网检索（识别任务专用）")
    parser.add_argument("query", help="检索关键词")
    parser.add_argument("--max-results", type=int, default=DEFAULT_MAX_RESULTS)
    parser.add_argument("--key-file", default=None, help="包含 API key 的文件")
    parser.add_argument("--json", action="store_true", help="输出原始 JSON")
    args = parser.parse_args()

    try:
        api_key = resolve_api_key(args.key_file)
        data = tavily_search(
            args.query, api_key=api_key, max_results=args.max_results
        )
    except WebSearchError as exc:
        raise SystemExit(f"错误: {exc}") from exc

    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(render_text(args.query, data))


if __name__ == "__main__":
    main()
