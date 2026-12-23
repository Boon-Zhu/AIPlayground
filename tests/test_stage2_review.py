"""复核背离、局部补偿及时间偏移。"""

import numpy as np
from scripts.experiments.stage2_review import action, best_lag


def test_shifted_movement():
    x = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    y = np.roll(x, 1)
    assert best_lag(x, y, 2) == 1
    assert best_lag(x, x * 0, 2) is None
    assert action(x, x, 3, 0) == 0
    assert action(x, y, 3, 0) > 0
