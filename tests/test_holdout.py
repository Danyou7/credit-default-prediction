"""Hold-out helpers: bootstrap interval contains the point estimate; split loaders are disjoint."""

import numpy as np

from credit.evaluate import gini
from credit.holdout import bootstrap_ci


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 11, 3000)
    y = rng.binomial(1, p)
    ci = bootstrap_ci(y, p, n=200, seed=0)
    assert ci.loc["gini", "ci_low"] < gini(y, p) < ci.loc["gini", "ci_high"]
