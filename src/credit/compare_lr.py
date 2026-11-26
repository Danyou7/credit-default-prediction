"""Week 5: do the tuned logistic regression (scorecard-like) and XGBoost SHAP tell the same story?

For a linear model the exact SHAP value of a feature is coef * (x - mean(x)) in log-odds, so LR
"importance" is measured with the same yardstick as XGBoost: mean |contribution| on the same
sample. One-hot columns and missing-value flags are summed back to their original feature.
Importances are compared as shares of each model's total, because the two models' log-odds
scales differ (LR is uncalibrated).
"""

import ast
import sys

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from credit.data import load_dev
from credit.explain import feature_groups, load_reason_codes, shap_explanation
from credit.features import ROOT, load_config
from credit.models import build_model


def original_feature(name: str, categorical: list[str]) -> str:
    """Map a transformed column name ('num__missingindicator_X', 'cat__X_level') back to X."""
    block, col = name.split("__", 1)
    if block == "cat":
        return max((c for c in categorical if col.startswith(c + "_")), key=len)
    return col.removeprefix("missingindicator_")


def lr_contributions(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """Exact linear SHAP per original feature: coef * (x - mean), summed over derived columns."""
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = prep.transform(X)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    contrib = (Xt - Xt.mean(axis=0)) * clf.coef_[0]
    categorical = list(X.select_dtypes(object).columns)
    owners = [original_feature(n, categorical) for n in prep.get_feature_names_out()]
    return pd.DataFrame(contrib).T.groupby(owners).sum().T


def run_comparison(cfg: dict) -> pd.DataFrame:
    """Feature- and reason-level comparison of LR contributions vs XGBoost SHAP."""
    target, ex = cfg["data"]["target_col"], cfg["explain"]
    artifact = joblib.load(ROOT / cfg["final_model"]["path"])
    columns = artifact["columns"]
    df = load_dev(cfg)
    sample = df.sample(ex["shap_sample"], random_state=cfg["seed"])  # same rows as explain.py

    tuned = pd.read_csv(ROOT / cfg["paths"]["reports"] / "tuning_results.csv").set_index("model")
    params = ast.literal_eval(tuned.loc["logistic_regression", "best_params"])
    lr = build_model("logistic_regression", cfg, df[target], params)
    lr.fit(df[columns], df[target])
    lr_c = lr_contributions(lr, sample[columns])

    exp = shap_explanation(artifact, sample)
    xgb_c = pd.DataFrame(exp.values, columns=exp.feature_names)

    out = pd.DataFrame({"lr": lr_c.abs().mean(), "xgb": xgb_c.abs().mean()}).loc[columns]
    out = out / out.sum()  # share of each model's total importance
    # direction: does a higher value raise risk? (numeric features only)
    numeric = sample[columns].select_dtypes("number").columns
    for name, c in [("lr", lr_c), ("xgb", xgb_c)]:
        out[f"{name}_direction"] = pd.Series(
            {f: spearmanr(sample[f], c[f], nan_policy="omit")[0] for f in numeric}
        )
    rules = load_reason_codes()
    out["reason"] = feature_groups(list(out.index), rules)
    out["lr_rank"] = out["lr"].rank(ascending=False)
    out["xgb_rank"] = out["xgb"].rank(ascending=False)
    out = out.sort_values("xgb", ascending=False)
    out.to_csv(ROOT / cfg["paths"]["reports"] / "lr_vs_xgb_importance.csv", index_label="feature")

    # per reason: sum contributions first, then |.|, so correlated features that cancel
    # each other inside a linear model are not double-counted (same as the reason codes)
    by_reason = lambda c: c[columns].T.groupby(out.loc[columns, "reason"].to_numpy()).sum().T
    groups = pd.DataFrame(
        {"lr": by_reason(lr_c).abs().mean(), "xgb": by_reason(xgb_c).abs().mean()}
    )
    groups = (groups / groups.sum()).sort_values("xgb")
    ax = groups.plot.barh(figsize=(7, 4.5), color=["#999999", "#1f77b4"])
    ax.set(xlabel="share of total importance (mean |contribution|)", ylabel="")
    ax.set_title("Logistic regression vs XGBoost: what drives the score")
    ax.legend(["logistic regression", "XGBoost (SHAP)"])
    fig_dir = ROOT / cfg["paths"]["figures"] / "shap"
    ax.figure.savefig(fig_dir / "lr_vs_xgb_reasons.png", dpi=110, bbox_inches="tight")
    plt.close("all")

    rho = spearmanr(out["lr"], out["xgb"])[0]
    k = 10
    top_lr, top_xgb = set(out.nsmallest(k, "lr_rank").index), set(
        out.nsmallest(k, "xgb_rank").index
    )
    both = out.dropna(subset=["lr_direction", "xgb_direction"])
    strong = both[(both["xgb_rank"] <= 30) & (both["xgb_direction"].abs() > 0.3)]
    agree = (np.sign(strong["lr_direction"]) == np.sign(strong["xgb_direction"])).mean()
    print(f"    Spearman rank correlation of importance (196 features): {rho:.2f}")
    print(f"    top-{k} overlap: {len(top_lr & top_xgb)}/{k}: {sorted(top_lr & top_xgb)}")
    print(f"    only in LR top-{k}: {sorted(top_lr - top_xgb)}")
    print(f"    only in XGB top-{k}: {sorted(top_xgb - top_lr)}")
    print(f"    direction agreement, XGB top-30 monotone features: {agree:.0%} of {len(strong)}")
    disagree = strong[np.sign(strong["lr_direction"]) != np.sign(strong["xgb_direction"])]
    print(disagree[["lr_direction", "xgb_direction", "lr_rank", "xgb_rank"]].round(2).to_string())
    print(groups.sort_values("xgb", ascending=False).round(3).to_string())
    print(out.head(15)[["lr", "xgb", "lr_rank", "xgb_rank", "reason"]].round(3).to_string())
    return out


if __name__ == "__main__":
    run_comparison(load_config())
