"""Tests for the evaluation metrics, on examples small enough to check by hand."""

import numpy as np
import pytest
from scipy.stats import ks_2samp

from credit.evaluate import gini, ks_statistic, score_all, threshold_metrics, total_cost


def test_gini_perfect_and_inverted():
    y = np.array([0, 0, 1, 1])
    assert gini(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1
    assert gini(y, np.array([0.9, 0.8, 0.2, 0.1])) == -1


def test_ks_hand_example():
    # ROC points: (0,0) (0,.5) (.5,.5) (.5,1) (1,1) -> max TPR - FPR = 0.5
    y = np.array([0, 1, 0, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.3, 0.4])) == 0.5


def test_ks_matches_two_sample_ks_test():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    p = np.clip(rng.normal(0.3 + 0.2 * y, 0.15), 0, 1)
    assert ks_statistic(y, p) == pytest.approx(ks_2samp(p[y == 1], p[y == 0]).statistic)


def test_cost_and_threshold_metrics():
    # reject p >= 0.5 -> rows 0 (defaulter, TP) and 1 (good, FP); row 2 is a missed defaulter (FN)
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.2])
    assert total_cost(y, p, 0.5, cost_fp=1, cost_fn=5) == 1 * 1 + 1 * 5
    m = threshold_metrics(y, p, 0.5)
    assert m == {
        "recall": 0.5,
        "precision": 0.5,
        "approval_rate": 0.5,
        "default_rate_approved": 0.5,
    }


def test_score_all_perfect_probabilities():
    y = np.array([0, 0, 1, 1])
    s = score_all(y, np.array([0.0, 0.0, 1.0, 1.0]))
    assert s["auc"] == 1 and s["ks"] == 1 and s["pr_auc"] == 1 and s["brier"] == 0
