"""Lightweight scoring: calibrated PD, SHAP in calibrated log-odds, reason codes.

Kept free of training-only dependencies (MLflow, LightGBM, CatBoost, DuckDB) so the scoring
API image stays small. Training modules import from here, so there is one implementation.
"""

import re

import numpy as np
import pandas as pd
import shap
import yaml
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from credit.features import ROOT


def _logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def fit_platt(p: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Platt scaling: a 1-feature logistic regression on the logit of the score."""
    return LogisticRegression().fit(_logit(p), y)


def apply_platt(platt: LogisticRegression, p: np.ndarray) -> np.ndarray:
    """Calibrated PD from raw scores."""
    return platt.predict_proba(_logit(p))[:, 1]


def predict_pd(artifact: dict, X: pd.DataFrame) -> np.ndarray:
    """Calibrated probability of default."""
    raw = artifact["pipeline"].predict_proba(X[artifact["columns"]])[:, 1]
    return apply_platt(artifact["platt"], raw)


def shap_explanation(
    artifact: dict, X: pd.DataFrame, explainer: shap.TreeExplainer | None = None
) -> shap.Explanation:
    """SHAP values in calibrated log-odds, with the original (untransformed) feature values.

    Pass a prebuilt `explainer` to skip rebuilding it on every call (the API does this).
    """
    prep, clf = artifact["pipeline"].named_steps["prep"], artifact["pipeline"].named_steps["clf"]
    Xt = prep.transform(X[artifact["columns"]])
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    raw = (explainer or shap.TreeExplainer(clf))(Xt)
    a, b = artifact["platt"].coef_[0, 0], artifact["platt"].intercept_[0]
    shown = X[names]  # same column order as the transformer output, but readable values
    return shap.Explanation(
        values=raw.values * a,
        base_values=raw.base_values * a + b,
        data=shown.to_numpy(),
        feature_names=names,
    )


def load_reason_codes() -> list[dict]:
    """Reason-code rules (code, show, text, pattern) from configs/reason_codes.yaml."""
    with open(ROOT / "configs" / "reason_codes.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def feature_groups(names: list[str], rules: list[dict]) -> list[str]:
    """Reason code of every feature (first matching rule); fails loudly on an unmapped feature."""
    groups = []
    for name in names:
        code = next((r["code"] for r in rules if re.fullmatch(r["pattern"], name)), None)
        if code is None:
            raise KeyError(f"feature {name} has no reason code in reason_codes.yaml")
        groups.append(code)
    return groups


def group_contributions(exp: shap.Explanation, rules: list[dict]) -> pd.DataFrame:
    """SHAP log-odds summed per reason code: one row per applicant, one column per code."""
    values = pd.DataFrame(exp.values, columns=exp.feature_names)
    return values.T.groupby(feature_groups(exp.feature_names, rules)).sum().T


def reasons(row: pd.Series, rules: list[dict], k: int) -> list[dict]:
    """Top-k customer-facing reasons that pushed this applicant's PD up (positive log-odds)."""
    shown = {r["code"]: r["text"] for r in rules if r["show"]}
    up = row[[c for c in row.index if c in shown]].sort_values(ascending=False)
    return [
        {"code": c, "text": shown[c], "log_odds": round(float(v), 3)}
        for c, v in up[up > 0][:k].items()
    ]
