"""Tests for the model registry: input columns and pipelines that survive NaN / unseen categories."""

import numpy as np
import pandas as pd
import pytest

from credit.models import REGISTRY, feature_columns

CFG = {
    "seed": 0,
    "data": {
        "id_col": "SK_ID_CURR",
        "target_col": "TARGET",
        "sensitive_cols": ["CODE_GENDER", "DAYS_BIRTH"],
    },
}


def _toy(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(n),
            "TARGET": (x + rng.normal(size=n) > 1).astype(int),
            "fold": np.arange(n) % 2,
            "CODE_GENDER": rng.choice(["F", "M"], n),
            "DAYS_BIRTH": -rng.integers(7000, 25000, n),
            "X_NUM": x,
            "X_CAT": rng.choice(["a", "b", None], n),
        }
    )
    df.loc[::7, "X_NUM"] = np.nan
    return df


def test_feature_columns_exclude_sensitive_and_bookkeeping():
    assert feature_columns(_toy(), CFG) == ["X_NUM", "X_CAT"]


@pytest.mark.parametrize("name", ["logistic_regression", "lightgbm", "random_forest"])
def test_pipelines_handle_nan_and_unseen_categories(name):
    df = _toy()
    X, y = df[feature_columns(df, CFG)], df["TARGET"]
    model = REGISTRY[name](0).fit(X, y)
    unseen = X.head(3).assign(X_CAT=["zzz", None, "a"])  # category never seen in training
    p = model.predict_proba(unseen)[:, 1]
    assert np.all((p >= 0) & (p <= 1))
