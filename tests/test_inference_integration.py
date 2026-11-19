"""真实权重端到端冒烟（opt-in，第五批）。

默认 skip：权重与样本数据都被 .gitignore 排除，CI 上不存在。本地执行：

    RUN_INFERENCE_INTEGRATION=1 pytest tests/test_inference_integration.py -v

可用 ``INFERENCE_TEST_DEVICE`` / ``INFERENCE_TEST_DTYPE`` 覆盖设备（默认 cpu/float32）。
样本为固定片段 data/processed/B5/cncvs_s00429_001_00021（3.16s），
实测 generate MSE ≈ 0.023（trim + 规范文本模板）。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from src.inference.api import BlendshapeInference, InferenceRequest, load_config

SAMPLE = Path("data/processed/B5/cncvs_s00429_001_00021/cncvs_s00429_001_00021")
VQVAE_CKPT = Path("checkpoints/full/vqvae/vqvae_final.pt")
GENERATOR_CKPT = Path("checkpoints/full/transformer/generator_final.pt")
SAMPLE_AUDIO = SAMPLE.parent / f"{SAMPLE.name}_vocals.wav"
SAMPLE_ALIGNMENT = SAMPLE.parent / f"{SAMPLE.name}_alignment.json"
SAMPLE_BLENDSHAPE = SAMPLE.parent / f"{SAMPLE.name}_blendshape.npy"

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_INFERENCE_INTEGRATION") != "1"
    or not (
        SAMPLE_AUDIO.is_file()
        and SAMPLE_ALIGNMENT.is_file()
        and SAMPLE_BLENDSHAPE.is_file()
        and VQVAE_CKPT.is_file()
        and GENERATOR_CKPT.is_file()
    ),
    reason="需 RUN_INFERENCE_INTEGRATION=1 且本地存在权重与样本",
)


def test_real_clip_end_to_end(tmp_path: Path) -> None:
    cfg = load_config()
    engine = BlendshapeInference(
        cfg,
        device=os.environ.get("INFERENCE_TEST_DEVICE", "cpu"),
        dtype=os.environ.get("INFERENCE_TEST_DTYPE", "float32"),
    )
    alignment = json.loads(SAMPLE_ALIGNMENT.read_text(encoding="utf-8"))
    ground_truth = np.load(SAMPLE_BLENDSHAPE)

    result = engine.infer(
        InferenceRequest(
            audio=SAMPLE_AUDIO,
            current_line="好多人管我们叫猫狗界的百合网",
            alignment=alignment,
        ),
        output=tmp_path / "result.npy",
    )

    assert result.blendshape.shape == (93, 52)
    assert result.codes.shape == (31,)
    assert result.fps == 30
    assert float(result.blendshape.min()) >= 0.0
    assert float(result.blendshape.max()) <= 1.0
    assert result.output_path is not None and Path(result.output_path).is_file()

    n = min(len(result.blendshape), len(ground_truth))
    mse = float(((result.blendshape[:n] - ground_truth[:n]) ** 2).mean())
    assert mse < 0.06, f"端到端 MSE={mse:.4f} 超出预期量级（≈0.023）"
