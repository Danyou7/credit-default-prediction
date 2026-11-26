"""Group fairness metrics on a hand-checkable example."""

import pandas as pd
import pytest

from credit.fairness import group_metrics


def test_group_metrics_by_hand():
    y = pd.Series([0, 0, 1, 1, 0, 0, 0, 1])
    p = pd.Series([0.1, 0.6, 0.7, 0.2, 0.1, 0.1, 0.2, 0.9])
    g = pd.Series(["a"] * 4 + ["b"] * 4)
    t = group_metrics(y, p, g, threshold=0.5)
    a, b = t.loc["a"], t.loc["b"]
    assert a["approval_rate"] == 0.5  # rejects 0.6 and 0.7
    assert a["fpr"] == 0.5 and a["tpr"] == 0.5  # 1 of 2 good rejected, 1 of 2 bad caught
    assert b["approval_rate"] == 0.75 and b["fpr"] == 0 and b["tpr"] == 1
    assert a["approval_ratio"] == pytest.approx(0.5 / 0.75)
    assert b["approval_ratio"] == 1
