"""Calibration must fix inflated scores without using a fold's own labels."""

import numpy as np
import pandas as pd
import pytest

from credit.calibrate import METHODS, cross_fit
from credit.evaluate import gini


def _inflated_oof(n: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    true_p = rng.beta(1, 11, n)  # ~8% default rate, like the real data
    y = rng.binomial(1, true_p)
    p = true_p**0.4  # monotone distortion: ranking kept, probabilities inflated
    return pd.DataFrame({"fold": np.arange(n) % 5, "TARGET": y, "p": p})


@pytest.mark.parametrize("method", METHODS)
def test_cross_fit_restores_default_rate(method):
    oof = _inflated_oof()
    cal = cross_fit(oof, "TARGET", method)
    assert oof["p"].mean() > 0.3
    assert abs(cal.mean() - oof["TARGET"].mean()) < 0.01
    assert cal.notna().all()


def test_platt_keeps_ranking():
    oof = _inflated_oof()
    cal = cross_fit(oof, "TARGET", "platt")
    for _, g in oof.groupby("fold"):
        assert gini(g["TARGET"], cal[g.index]) == pytest.approx(gini(g["TARGET"], g["p"]))


def test_fold_labels_are_not_used_for_its_own_calibration():
    oof = _inflated_oof()
    flipped = oof.assign(TARGET=np.where(oof["fold"] == 0, 1 - oof["TARGET"], oof["TARGET"]))
    a = cross_fit(oof, "TARGET", "isotonic")[oof["fold"] == 0]
    b = cross_fit(flipped, "TARGET", "isotonic")[oof["fold"] == 0]
    assert np.allclose(a, b)  # changing fold 0's labels does not change fold 0's calibrated p
