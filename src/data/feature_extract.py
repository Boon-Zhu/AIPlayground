"""离线特征提取器：Whisper 音频特征 + VQ-VAE 离散码（B3-14 收口，B3-25）。

对每个片段 {clip_id}/ 产出两个训练产物（B3-28/B3-30）：
  - {clip_id}_audio_features.pt  Whisper 原始特征 (1500, 1280)（提取器补零到 30s）
  - {clip_id}_codes.npy          VQ-VAE 离散码 (T//3,) int64（T 非 3 整数倍时截尾）

断点续跑（B3-36）：产物先写临时文件再 os.replace() 原子改名（存在 = 完整）；
不完整片段按最长完整前缀续跑（N=2 时保留 .pt、覆盖重算 .npy）；--force 整片段重算。

Usage:
    # CLI
    python -m src.data.feature_extract data/processed/ \\
        --vqvae-checkpoint models/vqvae.pt [--force] [--device cuda] [--dtype bfloat16]

    # Python API
    from omegaconf import OmegaConf
    from src.data.feature_extract import FeatureExtractor
    cfg = OmegaConf.load("configs/model/default.yaml")
    extractor = FeatureExtractor(cfg, "models/vqvae.pt")
    reports = extractor.process("data/processed/", "data/processed/", force=False)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from src.models.audio_encoder import WhisperAudioEncoder
from src.models.vq_vae import VQVAE

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """离线特征提取器：Whisper 音频特征 + VQ-VAE 离散码（B3-14 收口，B3-25）。"""

    def __init__(self, model_cfg: DictConfig, vqvae_checkpoint: str) -> None:
        """存储配置并加载 VQ-VAE checkpoint（Whisper 懒加载，extract 时才下载）。

        Args:
            model_cfg: 完整 model 配置（configs/model/default.yaml），需包含
                       audio_encoder 节与 VQ-VAE 根键。
            vqvae_checkpoint: VQVAE 裸 state_dict 的 .pt 路径（B3-21 同款）。
        """
        self._model_cfg = model_cfg
        self._sample_rate: int = model_cfg.audio_encoder.sample_rate
        # extract() 路径懒加载 Whisper + FeatureExtractor（B3-10）
        self._audio_encoder = WhisperAudioEncoder(model_cfg.audio_encoder)

        self._vqvae = VQVAE(model_cfg)
        try:
            state = torch.load(vqvae_checkpoint, weights_only=True)
            self._vqvae.load_state_dict(state)
        except Exception as e:
            raise RuntimeError(
                f"无法加载 VQ-VAE checkpoint: {vqvae_checkpoint}\n"
                f"请确认路径与 state_dict 匹配。错误: {e}"
            ) from e
        self._vqvae.eval()

    # ---- 单产物提取 ---------------------------------------------------------

    def _extract_audio_features(self, wav_path: Path) -> torch.Tensor:
        """人声 WAV → Whisper 原始音频特征 (1500, 1280)（B3-28）。

        Args:
            wav_path: {clip_id}_vocals.wav（16kHz 单声道）。
        Returns:
            (1500, 1280) CPU tensor；1500 帧来自 Whisper 特征提取器补零到 30s。
        Raises:
            ValueError: 采样率与配置不一致或声道数异常。
        """
        # soundfile 直读：TorchAudio 2.9+ 的 load/save 绑定 torchcodec（未安装），
        # 且后端参数被忽略；vocals 恒为管线产出的 16kHz 单声道 WAV。
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)  # (T, C)
        waveform = torch.from_numpy(data.T)  # (C, T)
        if sr != self._sample_rate:
            raise ValueError(
                f"音频采样率 {sr} ≠ 配置 {self._sample_rate}（管线应已重采样）: {wav_path}"
            )
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)  # 兜底转单声道

        features = self._audio_encoder.extract(waveform)  # (1, 1500, 1280)
        return features[0].cpu()  # (1500, 1280)

    def _encode_codes(self, blendshape_path: Path) -> np.ndarray:
        """Blendshape → 离散码 (T//3,) int64；T 非 3 整数倍时截尾（B3-30）。

        Args:
            blendshape_path: {clip_id}_blendshape.npy（(T, 52)）。
        Returns:
            离散码 int64 数组 (T_trunc//3,)。
        Raises:
            ValueError: 形状非 (T, 52) 或 T < 3。
        """
        data = np.load(blendshape_path)
        if data.ndim != 2 or data.shape[1] != 52:
            raise ValueError(
                f"Blendshape 文件 {blendshape_path} 形状为 {data.shape}，期望 (T, 52)"
            )
        T = data.shape[0]
        t_trunc = T - T % 3
        if t_trunc < 3:
            raise ValueError(
                f"片段帧数 T={T} 不足以编码离散码（需要至少 3 帧）: {blendshape_path}"
            )

        x = torch.from_numpy(data[:t_trunc]).float().unsqueeze(0)  # (1, T_trunc, 52)
        with torch.no_grad():
            indices = self._vqvae.encode(x)  # (1, T_trunc//3)
        return indices[0].cpu().numpy().astype(np.int64)

    # ---- 原子写入 -----------------------------------------------------------

    @staticmethod
    def _atomic_write_torch(path: Path, obj: Any) -> None:
        """临时文件 + os.replace() 原子写入 torch 对象（B3-36）。"""
        tmp = path.parent / f"{path.name}.tmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)

    @staticmethod
    def _atomic_write_npy(path: Path, arr: np.ndarray) -> None:
        """临时文件 + os.replace() 原子写入 .npy（B3-36）。"""
        tmp = path.parent / f"{path.name}.tmp"
        with open(tmp, "wb") as f:
            np.save(f, arr)
        os.replace(tmp, path)

    # ---- 片段处理 -----------------------------------------------------------

    def process_clip(
        self, clip_dir: Path, out_dir: Path, force: bool
    ) -> dict[str, Any]:
        """处理单个片段：产出音频特征 .pt 与离散码 .npy（B3-36 续跑规则）。

        Args:
            clip_dir: 输入片段目录（含 {clip_id}_vocals.wav / _blendshape.npy）。
            out_dir: 输出片段目录（产物写到这里，通常与输入相同）。
            force: True 时整片段两个产物全部重算。
        Returns:
            片段报告 dict。
        Raises:
            FileNotFoundError: 缺 vocals 或 blendshape。
        """
        clip_id = clip_dir.name
        vocals_path = clip_dir / f"{clip_id}_vocals.wav"
        blendshape_path = clip_dir / f"{clip_id}_blendshape.npy"
        if not vocals_path.is_file():
            raise FileNotFoundError(f"{clip_id}: 缺少 {vocals_path.name}")
        if not blendshape_path.is_file():
            raise FileNotFoundError(f"{clip_id}: 缺少 {blendshape_path.name}")

        out_dir.mkdir(parents=True, exist_ok=True)
        features_out = out_dir / f"{clip_id}_audio_features.pt"
        codes_out = out_dir / f"{clip_id}_codes.npy"

        if not force and features_out.is_file() and codes_out.is_file():
            logger.info(f"{clip_id}: 产物已存在，跳过（B3-36）")
            return {
                "clip_id": clip_id,
                "skipped": True,
                "steps": {
                    "audio_features": str(features_out),
                    "codes": str(codes_out),
                },
            }

        # 最长完整前缀续跑（B3-36）：从首个缺失产物起重算并覆盖其后所有产物。
        # N=2 时：.pt 存在 → 只重算 .npy；.pt 缺失 → .pt 与 .npy 全部重算。
        features_exists = features_out.is_file()
        codes_exists = codes_out.is_file()
        need_features = force or not features_exists
        need_codes = force or not features_exists or not codes_exists

        if need_features:
            features = self._extract_audio_features(vocals_path)
            self._atomic_write_torch(features_out, features)
            logger.info(f"{clip_id}: 音频特征已写入 {features_out.name}")

        if need_codes:
            codes = self._encode_codes(blendshape_path)
            self._atomic_write_npy(codes_out, codes)
            logger.info(f"{clip_id}: 离散码已写入 {codes_out.name}")

        return {
            "clip_id": clip_id,
            "skipped": False,
            "steps": {
                "audio_features": str(features_out),
                "codes": str(codes_out),
            },
        }

    def process(
        self, input_dir: Path, output_dir: Path, force: bool
    ) -> list[dict[str, Any]]:
        """批量处理：串行遍历片段目录（GPU 安全），单片段失败继续（B2-12）。

        Args:
            input_dir: 数据根目录（含 {clip_id}/ 子目录）。
            output_dir: 输出根目录（默认与输入相同）。
            force: 是否覆盖已存在的产物。
        Returns:
            片段报告列表。
        Raises:
            FileNotFoundError: 输入目录不存在。
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        if not input_dir.is_dir():
            raise FileNotFoundError(f"输入目录不存在: {input_dir}")

        clip_dirs = sorted(entry for entry in input_dir.iterdir() if entry.is_dir())
        if not clip_dirs:
            logger.warning(f"{input_dir} 中没有片段子目录")

        reports: list[dict[str, Any]] = []
        for clip_dir in tqdm(clip_dirs, desc="feature_extract", unit="clip"):
            try:
                report = self.process_clip(
                    clip_dir, output_dir / clip_dir.name, force=force
                )
                reports.append(report)
            except Exception as e:  # B2-12: 单片段失败隔离
                logger.error(f"{clip_dir.name}: 处理失败: {e}")
                reports.append({"clip_id": clip_dir.name, "error": str(e)})
        return reports


def main() -> None:
    """CLI 入口（G9: CLI 参数覆盖 YAML 默认值）。"""
    parser = argparse.ArgumentParser(
        description="离线特征提取器：Whisper 音频特征 + VQ-VAE 离散码"
    )
    parser.add_argument("input_dir", help="数据根目录（含 {clip_id}/ 子目录）")
    parser.add_argument(
        "-o",
        "--output_dir",
        default=None,
        help="输出根目录（默认 = 输入目录，原地写入产物）",
    )
    parser.add_argument(
        "--vqvae-checkpoint",
        required=True,
        help="VQVAE 裸 state_dict 的 .pt 路径（阶段 1 训练产物）",
    )
    parser.add_argument("--force", action="store_true", help="整片段重算两个产物")
    parser.add_argument("--device", default=None, help="覆盖 audio_encoder.device")
    parser.add_argument("--dtype", default=None, help="覆盖 audio_encoder.dtype")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    try:
        cfg = cast(DictConfig, OmegaConf.load("configs/model/default.yaml"))
    except FileNotFoundError:
        print("未找到 configs/model/default.yaml，请在仓库根目录运行", file=sys.stderr)
        sys.exit(1)

    if args.device:
        cfg.audio_encoder.device = args.device
    if args.dtype:
        cfg.audio_encoder.dtype = args.dtype

    output_dir = args.output_dir or args.input_dir
    extractor = FeatureExtractor(cfg, args.vqvae_checkpoint)
    reports = extractor.process(args.input_dir, output_dir, force=args.force)

    ok = sum(1 for r in reports if not r.get("error") and not r.get("skipped"))
    skipped = sum(1 for r in reports if r.get("skipped"))
    failed = sum(1 for r in reports if r.get("error"))
    print(f"完成: {ok} 处理 / {skipped} 跳过 / {failed} 失败 / 共 {len(reports)} 片段")


if __name__ == "__main__":
    main()
