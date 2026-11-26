"""The vectorised cost curve must agree with the plain cost formula and with decision theory."""

import numpy as np
import pytest

from credit.evaluate import total_cost
from credit.threshold import best_threshold, confusion, cost_curve


def _calibrated(n: int = 20000):
    rng = np.random.default_rng(0)
    p = rng.beta(1, 11, n)
    return rng.binomial(1, p), p


def test_cost_curve_matches_total_cost():
    y, p = _calibrated(500)
    t, cost = cost_curve(y, p, 1.0, 5.0)
    for i in range(0, len(t), 50):
        assert cost[i] == pytest.approx(total_cost(y, p, t[i], 1.0, 5.0))


def test_best_threshold_near_decision_theory_on_calibrated_scores():
    y, p = _calibrated()
    assert best_threshold(y, p, 1.0, 5.0) == pytest.approx(1 / 6, abs=0.03)


def test_confusion_counts_add_up():
    y, p = _calibrated(1000)
    c = confusion(y, p, 0.2)
    assert sum(c.values()) == 1000
    assert c["tp"] + c["fn"] == y.sum()
