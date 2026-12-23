"""探索性训练的缓存与恢复边界。"""

from hashlib import sha256
import numpy as np
import pytest
from scripts.experiments import stage2_pilot as pilot


def test_cache_binds_code_content_and_trimmed_length(tmp_path):
    path = tmp_path / "codes.npy"
    x = np.array([1, 2], dtype="<i8")
    digest = sha256(x.tobytes()).hexdigest()
    np.save(path, x)
    assert pilot.read_codes(path, digest, 6).tolist() == [1, 2]
    with pytest.raises(ValueError):
        pilot.read_codes(path, digest, 9)
    np.save(path, x[::-1])
    with pytest.raises(ValueError):
        pilot.read_codes(path, digest, 6)


def test_guard_stops_before_another_update():
    from types import SimpleNamespace

    s = SimpleNamespace(
        consecutive_clips=10,
        wall_minutes_max=30,
        available_memory_gib_min=4,
        host_e_free_gib_min=20,
    )
    pilot.guard(s, 9, 20, 12, 90)
    for args in [(10, 20, 12, 90), (0, 1801, 12, 90), (0, 20, 3, 90), (0, 20, 12, 19)]:
        with pytest.raises(RuntimeError):
            pilot.guard(s, *args)


def test_sampler_reproducible_and_no_padding():
    a = pilot.schedule([9, 90, 9, 90, 12, 90], 2, 42)
    assert a == pilot.schedule([9, 90, 9, 90, 12, 90], 2, 42)
    assert sorted(i for b in a for i in b) == list(range(6))
    assert len(a) == 4
    assert all(len({[9, 90, 9, 90, 12, 90][i] for i in b}) == 1 for b in a)


def test_resume_reproduces_next_adamw_update(tmp_path):
    import torch

    model = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(3, 1))
    opt = torch.optim.AdamW(model.parameters())
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1)

    def step():
        opt.zero_grad()
        model(torch.ones(8, 3)).square().mean().backward()
        opt.step()
        sch.step()
        return model[1].weight.detach().clone()

    step()
    path = tmp_path / "resume.pt"
    pilot.snapshot(path, model, opt, sch, 1, "a")
    expected = step()
    with pytest.raises(ValueError):
        pilot.restore(path, model, opt, sch, "b")
    assert pilot.restore(path, model, opt, sch, "a") == 1
    assert torch.equal(step(), expected)


def test_aggregate_uses_separate_denominators():
    rows = [[2, 3, 5, 2, 3, 5, 4], [2, 2, 1, 6, 1, 1, 0]]
    result = pilot.aggregate(rows)
    assert result == dict(position=0.5, change=1.25, ce=1.0, accuracy=4 / 6)


def test_pilot_contract():
    from hydra import initialize_config_dir, compose
    from pathlib import Path

    with initialize_config_dir(
        config_dir=str(Path("configs").resolve()), version_base=None
    ):
        cfg = compose(config_name="training/stage2_pilot")
    assert cfg.mode == "prepare"
    pilot.validate(cfg)
    cfg.proposal.loss.independent_blink = True
    with pytest.raises(ValueError):
        pilot.validate(cfg)
