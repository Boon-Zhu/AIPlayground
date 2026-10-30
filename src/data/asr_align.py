"""ASR 时间对齐器：Qwen3-ForcedAligner → 词级时间戳 JSON。

使用 Qwen3-ForcedAligner-0.6B 对已知参考文本进行词级时间对齐，
输出 GLOSSARY.md 标准格式 [{start, end, text, score}, ...]。

Usage:
    # CLI
    python -m src.data.asr_align audio.wav -t "台词文本" -o alignment.json

    # Python API
    from src.data.asr_align import align_audio
    words = align_audio("audio.wav", "台词文本", cfg)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import cast

from omegaconf import DictConfig, OmegaConf

from src.data.utils import resolve_device, resolve_dtype

logger = logging.getLogger(__name__)


class ASRAligner:
    """使用 Qwen3-ForcedAligner 进行词级时间对齐。

    输入: 16kHz 单声道 WAV + 参考文本
    输出: [{start, end, text, score}, ...]（G12: 映射自 start_time/end_time）
    """

    def __init__(self, cfg: DictConfig) -> None:
        """存储配置，不触发模型下载。

        Args:
            cfg: pipeline asr_align 配置节。
        """
        self._model_name: str = cfg.model_name
        self._device_str: str = cfg.device
        self._sample_rate: int = cfg.sample_rate
        self._language: str = cfg.language
        self._dtype_str: str = cfg.dtype
        self._max_audio_duration: float = cfg.max_audio_duration
        self._model: object | None = None

    # ---- 模型生命周期 -------------------------------------------------------

    def _ensure_model_loaded(self) -> None:
        """延迟加载 Qwen3-ForcedAligner 模型。"""
        if self._model is not None:
            return

        from qwen_asr import Qwen3ForcedAligner

        device = resolve_device(self._device_str)
        dtype = resolve_dtype(self._dtype_str)

        logger.info(f"加载 Qwen3-ForcedAligner: {self._model_name}")
        logger.info(f"  device={device}, dtype={dtype}")

        try:
            self._model = Qwen3ForcedAligner.from_pretrained(
                self._model_name,
                dtype=dtype,
                device_map=str(device),
            )
        except Exception as e:
            raise RuntimeError(
                f"无法加载 Qwen3-ForcedAligner 模型: {self._model_name}\n"
                f"请检查网络连接或模型名称。错误: {e}"
            ) from e

    # ---- 对齐 ---------------------------------------------------------------

    def align(
        self, audio_path: str | Path, reference_text: str
    ) -> list[dict[str, object]]:
        """对音频进行词级时间对齐。

        Args:
            audio_path: 16kHz WAV 音频文件路径。
            reference_text: 参考台词文本。

        Returns:
            [{text, start, end, score}, ...] (G12+N7: start/end 映射 + score 保留)

        Raises:
            FileNotFoundError: 音频文件不存在。
            ValueError: 参考文本为空。
        """
        audio_path = str(audio_path)

        if not reference_text.strip():
            raise ValueError("参考文本不能为空")

        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        self._ensure_model_loaded()

        # 验证采样率
        import soundfile as sf

        info = sf.info(audio_path)
        if info.samplerate != self._sample_rate:
            logger.warning(
                f"音频采样率 {info.samplerate}Hz ≠ 目标 {self._sample_rate}Hz，"
                f"将由 qwen-asr 内部处理"
            )

        # 检查时长
        duration = info.duration
        if duration > self._max_audio_duration:
            logger.warning(
                f"音频时长 {duration:.1f}s 超过上限 {self._max_audio_duration}s"
            )

        logger.info(f"对齐中: {audio_path} ({duration:.1f}s)")

        try:
            raw_results = self._model.align(  # type: ignore[union-attr]
                audio=audio_path,
                text=reference_text,
                language=self._language,
            )
        except Exception as e:
            logger.warning(f"对齐失败: {e}，返回空结果")
            return []

        # G12: 映射字段名 start_time/end_time → start/end，保留 score (N7)
        words: list[dict[str, object]] = []
        for segment in raw_results:
            if isinstance(segment, list):
                word_items = segment
            elif hasattr(segment, "items"):
                # qwen-asr 返回 ForcedAlignResult（iterable 容器 + .items）
                word_items = segment.items
            elif hasattr(segment, "text"):
                word_items = [segment]
            else:
                continue
            for word_info in word_items:
                words.append(
                    {
                        "text": word_info.text,
                        "start": round(word_info.start_time, 3),
                        "end": round(word_info.end_time, 3),
                        "score": round(getattr(word_info, "score", 1.0), 4),
                    }
                )

        return words

    def align_to_file(
        self,
        audio_path: str | Path,
        reference_text: str,
        output_path: str | Path,
        force: bool = False,
    ) -> list[dict[str, object]]:
        """对齐并保存为 JSON 文件。

        Args:
            audio_path: 音频文件路径。
            reference_text: 参考台词文本。
            output_path: 输出 JSON 路径。
            force: 覆盖已存在的文件（B2-13）。

        Returns:
            对齐结果列表。
        """
        output_path = str(output_path)

        if os.path.isfile(output_path) and not force:
            logger.info(f"输出文件已存在，跳过: {output_path}（使用 --force 覆盖）")
            with open(output_path, encoding="utf-8") as f:
                return json.load(f)

        result = self.align(audio_path, reference_text)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        # 原子写（2026-09-23）：阶段级并行/断点续跑以「文件存在 = 完整」为前提。
        tmp_path = f"{output_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, output_path)
        logger.info(f"已保存: {output_path}")
        return result


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------


def align_audio(
    audio_path: str | Path,
    reference_text: str,
    cfg: DictConfig | None = None,
) -> list[dict[str, object]]:
    """无状态便捷函数（B2-3: cfg=None → 从 YAML 加载默认值）。"""
    if cfg is None:
        cfg = cast(DictConfig, OmegaConf.load("configs/pipeline/default.yaml"))
    return ASRAligner(cfg.asr_align).align(audio_path, reference_text)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI 入口（argparse，G9: CLI 参数覆盖 YAML 默认值）。"""
    parser = argparse.ArgumentParser(
        description="Qwen3-ForcedAligner 词级时间对齐",
    )
    parser.add_argument("audio_path", help="输入音频路径 (.wav, 16kHz)")
    parser.add_argument(
        "-t", "--text", dest="reference_text", required=True, help="参考台词文本"
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        default=None,
        help="输出 JSON 路径（默认: {audio}_alignment.json）",
    )
    parser.add_argument(
        "--cfg", default="configs/pipeline/default.yaml", help="管线配置文件路径"
    )
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--language", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument(
        "--force", action="store_true", help="覆盖已存在的输出文件（B2-13）"
    )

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
        cfg.asr_align, resolve=True
    )

    cli_overrides = {
        "model_name": args.model_name,
        "device": args.device,
        "language": args.language,
        "dtype": args.dtype,
    }
    cfg_dict.update({k: v for k, v in cli_overrides.items() if v is not None})
    final_cfg = cast(DictConfig, OmegaConf.create(cfg_dict))

    # 输出路径
    if args.output_path:
        output_path = args.output_path
    else:
        audio_stem = Path(args.audio_path).stem
        output_path = f"{audio_stem}_alignment.json"

    aligner = ASRAligner(final_cfg)
    result = aligner.align_to_file(
        args.audio_path,
        args.reference_text,
        output_path,
        force=args.force,
    )
    print(f"完成: {len(result)} 个词")


if __name__ == "__main__":
    main()
