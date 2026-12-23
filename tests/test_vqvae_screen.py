"""探索性复核规则的边界和局部提醒。"""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from scripts.experiments.vqvae.screen import screen

CFG = OmegaConf.load(
    Path(__file__).resolve().parents[1] / "configs/training/vqvae_screen.yaml"
).rules


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (np.zeros(30), np.zeros(30), "常规"),
        (np.zeros(30), np.ones(30) * 0.3, "关注"),
        (np.zeros(30), np.linspace(0, 0.2, 30), "关注"),
        (np.linspace(0, 0.008, 30), np.linspace(0.008, 0, 30), "常规"),
        (np.linspace(0, 1, 30), np.linspace(0, 0.7, 30), "低优先"),
        (np.linspace(0, 1, 30), np.linspace(0.1, 0, 30), "优先"),
        (np.linspace(0, 0.2, 30), np.tile([0.0, 0.3], 15), "优先"),
    ],
)
def test_levels(x, y, expected):
    assert screen(x, y, 15, CFG)["level"] == expected


def test_local_alert_keeps_overall_trend():
    x = np.tile(np.linspace(0, 1, 15), 20)
    y = x.copy()
    y[-15:] = 1 - x[-15:]
    result = screen(x, y, 15, CFG, offset=10)
    assert result["local"] == "F295–309"
    assert result["level"] == "低优先"


@pytest.mark.parametrize("x", [np.zeros(14), np.full(15, np.nan)])
def test_insufficient(x):
    with pytest.raises(ValueError):
        screen(x, x, 15, CFG)
