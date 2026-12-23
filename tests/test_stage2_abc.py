"""阶段 2 诊断实验的历史边界与概率口径。"""

from types import SimpleNamespace

import numpy as np
import torch

from scripts.experiments.stage2_abc import choose, onset, variants
from scripts.experiments.stage2_abc_review import distribution


def test_release_after_detection():
    c = SimpleNamespace(sustained=5, inject=3, prefixes=[1, 10], seeds=[17])
    x = np.array([2] + [1] * 5 + [2] * 4)
    assert onset(x, 5) == 1
    assert onset(x[:5], 5) == -1
    assert ("inject", 0, 6, 9) in variants(c, x)
    assert not any(m == "inject" for m, *_ in variants(c, x[:-1]))
    assert not any(m == "prefix_10" for m, *_ in variants(c, x))


def test_history_and_truth():
    scores = np.log([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]])
    p = distribution(scores, np.array([2, 0]), np.array([1, 0]))
    assert np.isnan(p["prev"][0])
    assert p["prev_rank"][1] == 3
    np.testing.assert_allclose(p["gap"], [0.2, 0.3])
    np.testing.assert_allclose(p["target"], [0.3, 0.6])


def test_nucleus_keeps_crossing_token():
    rng = torch.Generator().manual_seed(42)
    scores = torch.log(torch.tensor([[0.55, 0.35, 0.10]])).expand(256, -1)
    c = SimpleNamespace(top_p=0.8, top_k=1)
    history = torch.empty(256, 0, dtype=torch.long)
    assert choose(scores, history, "top_k", rng, c).sum() == 0
    assert set(choose(scores, history, "top_p", rng, c).flatten().tolist()) == {0, 1}
