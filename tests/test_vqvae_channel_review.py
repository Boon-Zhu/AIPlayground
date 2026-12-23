"""整片通道统计的可靠帧与均值对照。"""

from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from scripts.experiments.vqvae.channel_review import metrics
from src.blendshape import ACTION_CHANNEL_NAMES
from src.training.dense_original_time import DenseOriginalTimeSettings


def test_reliable_channels():
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[1] / "configs/training"),
    ):
        rules = compose(config_name="vqvae_screen_v11").rules
        opt = compose(config_name="vqvae_channel_review")
    x = np.zeros((9, len(ACTION_CHANNEL_NAMES)))
    x[5:, 0:3] = 1
    x[4, :] = 0.4
    y = x.copy()
    y[4, :] = 1
    y[:, 1] = 0.5
    y[:, 2] = 1 - x[:, 2]
    rows = list(
        metrics(
            x,
            y,
            np.arange(9) != 4,
            DenseOriginalTimeSettings(0, 1, 1, 0.25, 0.25),
            opt,
            rules,
        )
    )
    assert len(rows) == 51 and rows[0]["cost"] == 0
    assert rows[0]["spread"] == 1 and rows[0]["delta_r"] is None
    assert rows[1]["flat"] == rows[1]["cost"] == 0.25
    assert rows[2]["centered"] > rows[2]["flat"]
    assert rows[-1]["tv_ratio"] is None and rows[-1]["mae"] == 0
