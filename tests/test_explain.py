"""Reason codes: every model feature is mapped, and only upward, customer-facing codes are given."""

import numpy as np
import pandas as pd
import pytest
import shap

from credit.explain import feature_groups, group_contributions, load_reason_codes, reasons
from credit.features import ROOT

RULES = load_reason_codes()


def test_every_model_feature_has_a_reason_code():
    path = ROOT / "data" / "processed" / "features.parquet"
    if not path.exists():
        pytest.skip("feature table not built")
    from test_models import CFG

    from credit.models import feature_columns

    cols = feature_columns(pd.read_parquet(path).head(1).assign(fold=0), CFG)
    assert len(feature_groups(cols, RULES)) == len(cols)  # raises KeyError on a gap


def test_unmapped_feature_fails_loudly():
    with pytest.raises(KeyError):
        feature_groups(["SOMETHING_NEW"], RULES)


def test_reasons_sum_groups_and_skip_hidden_or_negative_codes():
    exp = shap.Explanation(
        values=np.array([[0.3, 0.2, 0.9, -0.4, 0.1]]),
        base_values=np.array([-2.0]),
        data=np.zeros((1, 5)),
        feature_names=[
            "EXT_SOURCE_1",  # EXTERNAL_SCORE 0.3 + 0.2 = 0.5
            "EXT_SOURCE_2",
            "FLAG_DOCUMENT_3",  # OTHER: hidden even though it is the largest
            "AMT_CREDIT",  # LOAN_TERMS: negative, never a reason
            "DAYS_EMPLOYED",  # EMPLOYMENT 0.1
        ],
    )
    row = group_contributions(exp, RULES).iloc[0]
    assert row["EXTERNAL_SCORE"] == pytest.approx(0.5)
    got = [r["code"] for r in reasons(row, RULES, 3)]
    assert got == ["EXTERNAL_SCORE", "EMPLOYMENT"]
