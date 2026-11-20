"""推理 CLI：infer / batch / serve 三个子命令（第五批 I-10/I-11）。

三种入口共用 :mod:`src.inference.api` 的请求/响应 schema：

    python -m src.inference.cli infer --audio line.wav --text "台词"
    python -m src.inference.cli batch --requests requests.jsonl --out-dir results/
    python -m src.inference.cli serve          # stdin/stdout 每行一个 JSON

常驻服务（serve）的约定：stdout 只输出响应 JSON，日志一律走 stderr；
单条请求失败返回 ``status=error`` 且进程继续存活（I-10）。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from src.inference.api import (
    BlendshapeInference,
    InferenceRequest,
    error_response_from_exception,
    load_config,
    request_from_dict,
    result_to_response,
)

logger = logging.getLogger(__name__)


class _EngineHolder:
    """引擎单例缓存：batch/serve 只构建一次模型（冷启动 ≈15s）。"""

    def __init__(self) -> None:
        self._engine: BlendshapeInference | None = None

    def get(self, args: argparse.Namespace) -> BlendshapeInference:
        if self._engine is None:
            self._engine = _build_engine(args)
        return self._engine

    def reset(self) -> None:
        self._engine = None


_HOLDER = _EngineHolder()


def _build_engine(args: argparse.Namespace) -> BlendshapeInference:
    """按 CLI 参数组合配置并构建引擎（测试可 monkeypatch 本函数）。"""
    cfg = load_config(args.config)
    inf_cfg = cfg.pipeline.inference
    if args.output_dir:
        inf_cfg.output_dir = args.output_dir
    if args.output_format:
        inf_cfg.output_format = args.output_format
    if args.no_smooth:
        inf_cfg.smoothing.enabled = False
    if args.window_length is not None:
        inf_cfg.smoothing.window_length = args.window_length
    if args.polyorder is not None:
        inf_cfg.smoothing.polyorder = args.polyorder
    if args.separate_vocals:
        inf_cfg.separate_vocals.enabled = True
    return BlendshapeInference(
        cfg,
        device=args.device,
        dtype=args.dtype,
        weights_dir=args.weights_dir,
    )


def _load_json_arg(value: str | None) -> Any:
    """CLI 参数取值：文件路径优先，否则按内联 JSON 解析。"""
    if value is None:
        return None
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


def _write_line(stream: TextIO, payload: dict[str, Any]) -> None:
    """写一行 JSON 并立即 flush（常驻服务必须即时响应）。"""
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------


def _run_infer(args: argparse.Namespace) -> int:
    """单次推理：结果数组 + 一行响应 JSON 到 stdout。"""
    request = InferenceRequest(
        audio=args.audio,
        current_line=args.text,
        dialogue_context=args.dialogue_context or "",
        character_overview=_load_json_arg(args.character_overview) or "",
        summary=_load_json_arg(args.summary),
        alignment=_load_json_arg(args.alignment),
    )
    engine = _HOLDER.get(args)
    output = args.out or engine.default_output_path(request)
    result = engine.infer(
        request,
        output=output,
        output_format=args.output_format,
        plot=args.plot,
    )
    _write_line(sys.stdout, result_to_response(result, inline=args.inline))
    return 0


def _run_batch(args: argparse.Namespace) -> int:
    """批量推理：逐行读请求 JSONL，逐行写响应 JSONL（I-11）。"""
    engine = _HOLDER.get(args)
    requests_path = Path(args.requests)
    if not requests_path.is_file():
        raise FileNotFoundError(f"请求清单不存在: {args.requests}")

    response_path = (
        Path(args.responses)
        if args.responses
        else engine.output_dir / "responses.jsonl"
    )
    response_path.parent.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    n_error = 0
    with (
        requests_path.open(encoding="utf-8") as fin,
        response_path.open("w", encoding="utf-8") as fout,
    ):
        for index, raw in enumerate(fin):
            if not raw.strip():
                continue
            try:
                request = request_from_dict(json.loads(raw))
                out_path = engine.output_dir / f"{index:04d}_{Path(request.audio).stem}"
                result = engine.infer(
                    request, output=out_path, output_format=args.output_format
                )
                response = result_to_response(result, inline=args.inline)
                n_ok += 1
            except Exception as exc:  # 单条失败不阻塞后续（I-11）
                logger.warning(f"第 {index + 1} 行请求失败: {exc}")
                response = error_response_from_exception(exc)
                n_error += 1
            _write_line(fout, response)

    logger.info(f"批量完成: 成功 {n_ok} / 失败 {n_error} → {response_path}")
    return 0 if n_error == 0 else 1


def _run_serve(args: argparse.Namespace) -> int:
    """常驻服务：stdin 每行一个请求 JSON，stdout 每行一个响应 JSON（I-10）。"""
    engine: BlendshapeInference | None = None
    for raw in sys.stdin:
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            request = request_from_dict(json.loads(stripped))
            if engine is None:
                engine = _HOLDER.get(args)  # 构建失败时下一行重试
            out_path = engine.default_output_path(request)
            result = engine.infer(
                request, output=out_path, output_format=args.output_format
            )
            response = result_to_response(result, inline=args.inline)
        except Exception as exc:
            logger.warning(f"请求失败（服务继续）: {exc}")
            response = error_response_from_exception(exc)
        _write_line(sys.stdout, response)
    return 0


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Hydra 入口配置路径"
    )
    parser.add_argument("--weights-dir", default=None, help="权重目录（覆盖配置）")
    parser.add_argument("--device", default=None, help="cuda / cpu / mps")
    parser.add_argument("--dtype", default=None, help="bfloat16 / float16 / float32")
    parser.add_argument("--output-dir", default=None, help="产物目录（覆盖配置）")
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=["npy", "bin", "json"],
        default=None,
        help="结果数组格式（默认 npy）",
    )
    parser.add_argument("--no-smooth", action="store_true", help="关闭 Savitzky-Golay")
    parser.add_argument(
        "--window-length", type=int, default=None, help="平滑窗口（奇数）"
    )
    parser.add_argument("--polyorder", type=int, default=None, help="平滑多项式阶数")
    parser.add_argument(
        "--separate-vocals", action="store_true", help="先用 demucs 分离人声（I-5）"
    )
    parser.add_argument(
        "--inline", action="store_true", help="响应内联 Blendshape 数组（调试用）"
    )
    parser.add_argument("--quiet", action="store_true", help="仅输出 WARNING 以上日志")


def build_parser() -> argparse.ArgumentParser:
    """构造 CLI 解析器（三个子命令共用一个 schema）。"""
    parser = argparse.ArgumentParser(
        prog="python -m src.inference.cli",
        description="Blendshape 推理 API（第五批）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="单次推理")
    infer.add_argument("--audio", required=True, help="输入音频路径")
    infer.add_argument("--text", required=True, help="当前台词")
    infer.add_argument("--dialogue-context", default="", help="对话上下文")
    infer.add_argument(
        "--character-overview", default=None, help="角色概述（JSON 或 JSON 文件路径）"
    )
    infer.add_argument(
        "--summary", default=None, help="预装配文本摘要（JSON 或文件路径，优先级最高）"
    )
    infer.add_argument(
        "--alignment", default=None, help="预计算时间对齐信号（JSON 或文件路径）"
    )
    infer.add_argument("--out", default=None, help="结果数组输出路径")
    infer.add_argument("--plot", default=None, help="可视化 PNG 输出路径")
    _add_common_args(infer)

    batch = subparsers.add_parser("batch", help="批量推理（JSONL 请求清单）")
    batch.add_argument("--requests", required=True, help="请求清单 JSONL 路径")
    batch.add_argument("--responses", default=None, help="响应 JSONL 输出路径")
    _add_common_args(batch)

    serve = subparsers.add_parser("serve", help="常驻服务（stdin/stdout JSONL）")
    _add_common_args(serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口；返回退出码（0 成功 / 1 失败 / 2 参数错误由 argparse 产生）。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.command == "serve":
        return _run_serve(args)

    try:
        if args.command == "infer":
            return _run_infer(args)
        return _run_batch(args)
    except Exception as exc:
        logger.error(f"{args.command} 失败: {exc}")
        _write_line(sys.stdout, error_response_from_exception(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
