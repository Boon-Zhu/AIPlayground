"""全帧一般项的独立数学 oracle 与冻结消费边界。"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from scripts.experiments.blink_candidate_v2.fixtures import FIXTURE_SPECS, fixture
from scripts.experiments.blink_candidate_v3.candidate import BlinkOriginalTimeCandidate
from scripts.experiments.blink_candidate_v4 import runner
from scripts.experiments.blink_candidate_v4.candidate import (
    BlinkDenseOriginalTimeCandidate,
)
from src.blendshape import BLENDSHAPE_NAMES


def config(version: int = 4) -> dict[str, Any]:
    raw = OmegaConf.to_container(
        OmegaConf.load(f"configs/training/blink_candidate_v{version}.yaml"),
        resolve=True,
    )
    assert isinstance(raw, dict)
    return dict(raw[f"blink_candidate_v{version}"])


@pytest.mark.parametrize("name", [item.name for item in FIXTURE_SPECS])
def test_dense_oracle_and_unchanged_event_gradient(name: str) -> None:
    settings = config()
    gt, initial, statuses = fixture(name, settings)
    candidate = BlinkDenseOriginalTimeCandidate(gt, statuses, settings["candidate"])
    previous = BlinkOriginalTimeCandidate(gt, statuses, config(3)["candidate"])
    value = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
    result = candidate(value)
    old = previous(value)
    eyes = [BLENDSHAPE_NAMES.index(x) for x in ("eyeBlinkLeft", "eyeBlinkRight")]
    reliable = torch.tensor([status == "reliable" for status in statuses])
    residual = value[:, eyes] - torch.tensor(gt[:, eyes])
    epsilon = settings["candidate"]["residual_epsilon"]
    positions = (residual[reliable].abs() - epsilon).relu().square()
    pairs = reliable[1:] & reliable[:-1]
    changes = ((residual[1:] - residual[:-1])[pairs].abs() - epsilon).relu().square()
    oracle = positions.sum() / max(1, positions.numel())
    oracle += 0.25 * changes.sum() / max(1, changes.numel())
    torch.testing.assert_close(result["ordinary"], oracle, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(result["event"], old["event"], atol=0, rtol=0)
    expected = oracle + old["event"]
    actual_grad = torch.autograd.grad(result["total"], value, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, value)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)
    assert torch.isfinite(actual_grad).all()
    assert torch.count_nonzero(actual_grad[~reliable]) == 0
    if name in (
        "exact",
        "explicit_none",
        "wavy",
        "subthreshold_truth",
        "changed_baseline_exact",
        "all_unknown",
    ):
        assert float(result["total"].detach()) == 0
        assert torch.count_nonzero(actual_grad) == 0


def test_dense_background_has_position_gradient_between_old_anchors() -> None:
    gt = np.full((180, 52), 0.1, dtype=np.float64)
    statuses = ["reliable"] * 180
    old = BlinkOriginalTimeCandidate(gt, statuses, config(3)["candidate"])
    settings = config()["candidate"]
    settings["velocity_weight"] = 0.0
    candidate = BlinkDenseOriginalTimeCandidate(gt, statuses, settings)
    initial = gt.copy()
    initial[:, candidate.indices] += 0.1
    value = torch.tensor(initial, requires_grad=True)
    gradient = torch.autograd.grad(candidate(value)["total"], value)[0]
    assert (~old.anchor_mask).any()
    assert torch.all(gradient[:, candidate.indices][~old.anchor_mask] > 0)
    assert candidate.last_diagnostics["ordinary_dense_positions"] == 360


def test_configuration_changes_only_declared_design() -> None:
    current, previous = config(), config(3)
    for section in (
        "windows",
        "detection",
        "evaluation",
        "fixtures",
        "optimization",
        "acceptance",
    ):
        assert current[section] == previous[section]
    assert current["candidate"] == {
        key: value
        for key, value in previous["candidate"].items()
        if not key.startswith("anchor_")
    }


def test_freeze_refuses_parameter_change_and_partial_registry(tmp_path: Path) -> None:
    settings = config()
    settings.update(mode="frozen", output_dir=str(tmp_path / "run"))
    settings["candidate"]["event_weight"] = 2.0
    with pytest.raises(ValueError, match="canonical"):
        runner.run_experiment(settings)
    settings = config()
    settings.update(mode="frozen", output_dir=str(tmp_path / "run"))
    settings["fixtures"]["variants"] = ["exact"]
    with pytest.raises(ValueError, match="complete"):
        runner.run_experiment(settings)
    assert not (tmp_path / "run").exists()


def test_real_development_chain_binds_v4_and_never_adopts(tmp_path: Path) -> None:
    settings = config()
    settings["output_dir"] = str(tmp_path / "run")
    settings["fixtures"]["variants"] = ["exact", "missing_eye", "all_unknown"]
    settings["optimization"]["steps"] = 2
    result = runner.run_experiment(settings)
    assert result["fixture_count"] == 3
    assert not result["changed_files"]
    assert result["status"] in (
        "development_pass_not_adopted",
        "no_adoptable_candidate",
    )
    frozen = json.loads((tmp_path / "run/frozen.json").read_text())
    assert str(Path(runner.__file__).resolve()) in frozen["source_sha256"]
    assert (
        frozen["comparison_reference"]["frozen_sha256"]
        == config()["comparison"]["reference_frozen_sha256"]
    )
    with pytest.raises(FileExistsError):
        runner.run_experiment(settings)
