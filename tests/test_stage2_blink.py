"""Ticket 13：已采用 v4 与运行时核逐例数值、梯度及窗口等价。"""

from __future__ import annotations

from typing import Any
from pathlib import Path
import json
from src.data.fingerprints import file_sha256

import pytest
import torch
from omegaconf import OmegaConf

from scripts.experiments.blink_candidate_v2.fixtures import fixture
from scripts.experiments.blink_candidate_v4.candidate import (
    BlinkDenseOriginalTimeCandidate as Reference,
)
from src.training.blink.candidate import BlinkDenseOriginalTimeCandidate
from src.training.blink.windows import plan_blink_windows
from src.training.stage2_supervision import load_blink_settings


def config() -> dict[str, Any]:
    raw = OmegaConf.to_container(
        OmegaConf.load("configs/training/blink_candidate_v4.yaml"), resolve=True
    )
    assert isinstance(raw, dict)
    return raw["blink_candidate_v4"]


@pytest.mark.parametrize("variant", config()["fixtures"]["variants"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_promoted_kernel_matches_adopted_candidate(
    variant: str, dtype: torch.dtype
) -> None:
    cfg = config()
    gt, initial, statuses = fixture(variant, cfg)
    value = torch.tensor(initial, dtype=dtype, requires_grad=True)
    reference = Reference(gt, statuses, cfg["candidate"])
    runtime = BlinkDenseOriginalTimeCandidate(gt, statuses, cfg["candidate"])
    expected, actual = reference(value), runtime(value)
    atol, rtol = (1e-12, 1e-10) if dtype == torch.float64 else (1e-6, 1e-5)
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], atol=atol, rtol=rtol)
    a = torch.autograd.grad(actual["total"], value)[0]
    e = torch.autograd.grad(expected["total"], value)[0]
    torch.testing.assert_close(a, e, atol=atol, rtol=rtol)


def test_runtime_window_sum_and_gradient_preserve_source() -> None:
    cfg = config()
    cfg["fixtures"].update(frame_count=180, centers=[60, 120])
    gt, initial, statuses = fixture("shifted", cfg)
    runtime = BlinkDenseOriginalTimeCandidate(gt, statuses, cfg["candidate"])
    plan = plan_blink_windows(len(gt), runtime.event_supports(), 90, 45, 3)
    value = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
    full = runtime(value)["total"]
    window_sum = torch.stack(
        [
            runtime.evaluate_window(
                value[w.start_frame : w.end_frame],
                w.start_frame,
                event_weights=dict(w.event_weights),
                frame_weights=w.frame_weights,
                pair_weights=w.pair_weights,
            )["total"]
            for w in plan.windows
        ]
    ).sum()
    torch.testing.assert_close(full, window_sum, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(
        torch.autograd.grad(full, value)[0],
        torch.autograd.grad(window_sum, value)[0],
        atol=1e-12,
        rtol=1e-10,
    )


def candidate_assets(tmp_path: Path) -> dict[str, Any]:
    """自包含 TEST ONLY 准入文件，不依赖被忽略的 outputs 历史。"""
    raw = OmegaConf.to_container(
        OmegaConf.load("configs/training/stage2_action.yaml"), resolve=True
    )
    assert isinstance(raw, dict)
    settings: dict[str, Any] = dict(raw["transformer"]["action_supervision"]["blink"])
    frozen = tmp_path / "candidate_frozen.json"
    frozen.write_text(json.dumps({"candidate_config": config(), "scope": "TEST ONLY"}))
    acceptance = tmp_path / "candidate_acceptance.json"
    acceptance.write_text(
        json.dumps(
            {
                "decision": "adoptable_candidate",
                "frozen_sha256": file_sha256(frozen),
                "scope": "TEST ONLY",
            }
        )
    )
    for key, path in (("frozen", frozen), ("acceptance", acceptance)):
        settings[key] = str(path)
        settings[key + "_sha256"] = file_sha256(path)
    return settings


def test_candidate_admission_binds_recipe_and_acceptance(tmp_path) -> None:
    settings = candidate_assets(tmp_path)
    assert load_blink_settings(settings) == config()["candidate"]
    settings["candidate_config_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="指纹"):
        load_blink_settings(settings)
