"""真实样本端到端冒烟：data/processed -> MultimodalDataset -> BlendshapeGenerator。

验证 §10.5.1 次序 4 的管线->模型集成：preprocess + feature_extract 产物能否被
MultimodalDataset 正确加载，并喂入 BlendshapeGenerator 完成 forward/generate。
运行前需先执行：
    python -m src.data.preprocess data/raw -o data/processed --max_workers 1
    python -m src.data.feature_extract data/processed -o data/processed \
        --vqvae-checkpoint models/vqvae.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import MultimodalDataset, multimodal_collate
from src.models.model import BlendshapeGenerator
from src.models.vq_vae import VQVAE


CLIP_IDS = ["0001", "0005", "0007"]


def main() -> None:
    """加载真实样本并验证 forward/generate 形状契约。"""
    model_cfg = OmegaConf.load("configs/model/default.yaml")
    data_cfg = OmegaConf.load("configs/data/default.yaml")

    ds = MultimodalDataset(
        data_dir="data/processed",
        clip_ids=CLIP_IDS,
        seq_len=int(data_cfg.seq_len),
        stride=int(data_cfg.stride),
        fps=int(data_cfg.fps),
        max_words=int(data_cfg.max_words),
        audio_feature_dim=int(data_cfg.audio_feature_dim),
        audio_feature_fps=float(data_cfg.audio_feature_fps),
        max_cached_clips=int(data_cfg.max_cached_clips),
    )
    print(f"窗口总数: {len(ds)}")
    for i in range(len(ds)):
        s = ds[i]
        print(
            f"  idx {i}: clip={s['clip_id']} start={s['start_frame']} "
            f"audio={tuple(s['audio_features'].shape)} "
            f"codes={tuple(s['codes'].shape)} words={tuple(s['timestamps'].shape)} "
            f"valid_frames={s['valid_frames']} valid_codes={s['valid_codes']}"
        )

    batch = multimodal_collate([ds[i] for i in range(len(ds))])
    print("collate keys:", sorted(batch.keys()))
    print(
        "audio_features:",
        tuple(batch["audio_features"].shape),
        "| timestamps:",
        tuple(batch["timestamps"].shape),
        "| memory_mask:",
        tuple(batch["memory_mask"].shape),
        "| codes:",
        tuple(batch["codes"].shape),
    )

    vqvae = VQVAE(model_cfg)
    vqvae.load_state_dict(torch.load("models/vqvae.pt", weights_only=True))
    generator = BlendshapeGenerator(model_cfg, vqvae)

    out = generator.forward(
        audio_features_1280=batch["audio_features"],
        text=batch["text"],
        timestamps=batch["timestamps"],
        codes=batch["codes"],
        memory_mask=batch["memory_mask"],
    )
    print("forward logits:", tuple(out["logits"].shape))

    batch_size = batch["codes"].shape[0]
    max_codes = batch["codes"].shape[1]
    decoded = generator.generate(
        audio_features_1280=batch["audio_features"],
        text=batch["text"],
        timestamps=batch["timestamps"],
        max_codes=max_codes,
        memory_mask=batch["memory_mask"],
    )
    print("generate blendshape:", tuple(decoded.shape))

    # 契约校验（B3-16/B3-20）：码长 = 音频码长；解码 = 3×码长 × 52
    assert out["logits"].shape == (
        batch_size,
        max_codes,
        int(model_cfg.codebook_size),
    )
    assert decoded.shape == (
        batch_size,
        3 * max_codes,
        int(model_cfg.n_blendshape),
    )
    print("SMOKE OK")


if __name__ == "__main__":
    main()
