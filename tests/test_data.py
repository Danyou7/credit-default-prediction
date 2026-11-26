"""Tests for the hold-out / CV fold assignment."""

import numpy as np
import pandas as pd

from credit.data import TEST_FOLD, assign_folds


def _toy(n: int = 5000, rate: float = 0.08, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    ids = pd.Series(np.arange(100_000, 100_000 + n))
    y = pd.Series((rng.random(n) < rate).astype(int))
    return ids, y


def test_sizes_and_stratification():
    ids, y = _toy()
    fold = assign_folds(ids, y, test_size=0.2, n_folds=5, seed=42)
    assert (fold == TEST_FOLD).mean() == 0.2
    assert set(fold.unique()) == {TEST_FOLD, 0, 1, 2, 3, 4}
    rates = pd.Series(y.to_numpy(), index=ids.to_numpy()).groupby(fold).mean()
    assert (rates - y.mean()).abs().max() < 0.005  # every fold keeps the default rate


def test_independent_of_row_order():
    ids, y = _toy()
    a = assign_folds(ids, y, 0.2, 5, 42)
    shuffled = np.random.default_rng(1).permutation(len(ids))
    b = assign_folds(ids.iloc[shuffled], y.iloc[shuffled], 0.2, 5, 42)
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())
