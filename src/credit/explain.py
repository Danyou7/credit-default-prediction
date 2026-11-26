"""Week 5: refit the final model on the whole dev set and explain it with SHAP.

XGBoost's SHAP values are additive in log-odds. Platt calibration is linear in that same
log-odds (calibrated logit = a * raw logit + b), so multiplying SHAP values by `a` gives
contributions that add up exactly to the calibrated PD's log-odds: the reasons explain the
probability the business actually sees.
"""

import ast
import re
import sys
import time

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import yaml

from credit.calibrate import apply_platt, fit_platt
from credit.data import load_dev
from credit.features import ROOT, load_config
from credit.models import build_model, feature_columns
from credit.threshold import best_threshold


def fit_final(cfg: dict) -> dict:
    """Tuned pipeline refit on all dev rows + Platt fitted on its OOF scores + cost threshold."""
    final, target = cfg["final_model"], cfg["data"]["target_col"]
    df = load_dev(cfg)
    columns = feature_columns(df, cfg)
    tuned = pd.read_csv(ROOT / cfg["paths"]["reports"] / "tuning_results.csv")
    params = ast.literal_eval(tuned.set_index("model").loc[final["model"], "best_params"])

    pipe = build_model(final["model"], cfg, df[target], params)
    start = time.perf_counter()
    pipe.fit(df[columns], df[target])
    print(f"    refit {final['model']} on {len(df):,} rows in {time.perf_counter() - start:.0f}s")

    oof = pd.read_parquet(ROOT / cfg["paths"]["oof"] / f"tuned_{final['model']}.parquet")
    platt = fit_platt(oof["p"].to_numpy(), oof[target].to_numpy())
    # threshold from the cross-fitted calibrated OOF PDs (week 4), never from in-sample scores
    cal = pd.read_parquet(
        ROOT / cfg["paths"]["oof"] / f"calibrated_{final['model']}_{final['calibration']}.parquet"
    )
    costs = cfg["costs"]
    threshold = best_threshold(cal[target], cal["p"], costs["cost_fp"], costs["cost_fn"])
    artifact = {"pipeline": pipe, "platt": platt, "threshold": threshold, "columns": columns}
    path = ROOT / final["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return artifact


def predict_pd(artifact: dict, X: pd.DataFrame) -> np.ndarray:
    """Calibrated probability of default."""
    raw = artifact["pipeline"].predict_proba(X[artifact["columns"]])[:, 1]
    return apply_platt(artifact["platt"], raw)


def shap_explanation(artifact: dict, X: pd.DataFrame) -> shap.Explanation:
    """SHAP values in calibrated log-odds, with the original (untransformed) feature values."""
    prep, clf = artifact["pipeline"].named_steps["prep"], artifact["pipeline"].named_steps["clf"]
    Xt = prep.transform(X[artifact["columns"]])
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    raw = shap.TreeExplainer(clf)(Xt)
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


def run_explain(cfg: dict, refit: bool = True) -> None:
    """Fit + save the final model, then global (bar, beeswarm) and local (waterfall) SHAP plots,
    and the plain-language reason codes for rejected applicants."""
    ex, target = cfg["explain"], cfg["data"]["target_col"]
    artifact = fit_final(cfg) if refit else joblib.load(ROOT / cfg["final_model"]["path"])
    df = load_dev(cfg)
    sample = df.sample(ex["shap_sample"], random_state=cfg["seed"])
    start = time.perf_counter()
    exp = shap_explanation(artifact, sample)
    print(f"    SHAP for {len(sample):,} rows in {time.perf_counter() - start:.0f}s")

    # additivity check: base + contributions must reproduce the calibrated PD
    pd_hat = predict_pd(artifact, sample)
    pd_shap = 1 / (1 + np.exp(-(exp.base_values + exp.values.sum(axis=1))))
    assert np.allclose(pd_hat, pd_shap, atol=1e-4), "SHAP values do not add up to the PD"

    fig_dir = ROOT / cfg["paths"]["figures"] / "shap"
    fig_dir.mkdir(parents=True, exist_ok=True)
    importance = pd.Series(np.abs(exp.values).mean(axis=0), exp.feature_names)
    importance.sort_values(ascending=False).rename("mean_abs_shap").to_csv(
        ROOT / cfg["paths"]["reports"] / "shap_importance.csv", index_label="feature"
    )
    for kind, plot in [("bar", shap.plots.bar), ("beeswarm", shap.plots.beeswarm)]:
        plot(exp, max_display=ex["top_features"], show=False)
        plt.title(f"SHAP {kind}: calibrated log-odds of default")
        plt.savefig(fig_dir / f"global_{kind}.png", dpi=110, bbox_inches="tight")
        plt.close("all")

    # local: a typical rejected applicant (median PD among those above the threshold)
    rejected = np.flatnonzero(pd_hat >= artifact["threshold"])
    i = rejected[np.argsort(pd_hat[rejected])[len(rejected) // 2]]
    shap.plots.waterfall(exp[i], max_display=12, show=False)
    plt.title(f"Applicant {sample.iloc[i][cfg['data']['id_col']]}: PD {pd_hat[i]:.3f}")
    plt.savefig(fig_dir / "local_waterfall.png", dpi=110, bbox_inches="tight")
    plt.close("all")

    print(
        f"    threshold {artifact['threshold']:.4f}, rejected in sample {len(rejected) / len(sample):.1%}"
    )
    print("    top 15 features (mean |SHAP|):")
    print(importance.sort_values(ascending=False).head(15).round(4).to_string())

    # reason codes for every rejected applicant in the sample
    rules = load_reason_codes()
    all_groups = group_contributions(exp, rules)
    groups = all_groups.iloc[rejected]
    shown = [r["code"] for r in rules if r["show"]]
    up = groups.clip(lower=0)
    n_reasons = (groups[shown] > 0).sum(axis=1)
    # rank only codes that push PD up; a code with negative log-odds is never a reason
    rank = groups[shown].where(groups[shown] > 0).rank(axis=1, ascending=False)
    summary = pd.DataFrame(
        {
            "share_as_top_reason": (rank == 1).mean(),
            "share_in_top_k": (rank <= ex["top_reasons"]).mean(),
            "mean_log_odds_when_rejected": groups[shown].mean(),
        }
    ).sort_values("share_in_top_k", ascending=False)
    summary.to_csv(ROOT / cfg["paths"]["reports"] / "reason_code_summary.csv", index_label="code")
    print(summary.round(3).to_string())
    print(
        f"    rejected with >= {ex['top_reasons']} shown reasons: {(n_reasons >= ex['top_reasons']).mean():.1%}"
    )
    print(
        f"    share of upward push from hidden codes: {up.drop(columns=shown).sum().sum() / up.sum().sum():.1%}"
    )

    for j in [i, *rejected[:3]]:
        applicant = sample.iloc[j]
        print(
            f"\n    applicant {applicant[cfg['data']['id_col']]}: "
            f"PD {pd_hat[j]:.3f}, actual TARGET {applicant[target]}"
        )
        for r in reasons(all_groups.iloc[j], rules, ex["top_reasons"]):
            print(f"      [{r['code']}] {r['text']}  (+{r['log_odds']})")


if __name__ == "__main__":
    run_explain(load_config(), refit="--reuse" not in sys.argv)  # --reuse skips the 1-min refit
