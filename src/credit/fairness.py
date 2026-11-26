"""Week 5: is the final model's decision fair across gender and age bands?

Measured on out-of-fold calibrated PDs (honest, never in-sample) at the cost-optimal threshold.
Gender and age are NOT model inputs; they are joined back only for this audit.

Per group:
- approval_rate + approval_ratio vs the best group: demographic parity / four-fifths rule
- fpr: share of GOOD payers rejected (equal opportunity: the cost of an unfair model falls here)
- tpr: share of defaulters caught
- mean_pd vs default_rate: is the PD calibrated inside the group, or biased against it?
- gini: does the model rank equally well inside the group?
"""

import ast
import sys

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import brier_score_loss

from credit.calibrate import cross_fit
from credit.data import load_dev
from credit.evaluate import gini, threshold_metrics, total_cost
from credit.features import ROOT, load_config
from credit.models import feature_columns, log_cv_run, start_mlflow
from credit.threshold import best_threshold


def group_metrics(y: pd.Series, p: pd.Series, groups: pd.Series, threshold: float) -> pd.DataFrame:
    """Decision and calibration metrics per group (reject when p >= threshold)."""
    rows = []
    for g, idx in groups.groupby(groups, observed=True).groups.items():
        yg, pg = y[idx].to_numpy(), p[idx].to_numpy()
        reject = pg >= threshold
        rows.append(
            {
                "group": g,
                "n": len(yg),
                "default_rate": yg.mean(),
                "mean_pd": pg.mean(),
                "approval_rate": 1 - reject.mean(),
                "fpr": reject[yg == 0].mean(),
                "tpr": reject[yg == 1].mean(),
                "default_rate_approved": yg[~reject].mean(),
                "gini": gini(yg, pg),
            }
        )
    out = pd.DataFrame(rows).set_index("group")
    out["approval_ratio"] = out["approval_rate"] / out["approval_rate"].max()
    return out


def fairness_table(cfg: dict, oof: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """group_metrics for every sensitive attribute; `oof` has id, target and calibrated p."""
    id_col, target, fair = cfg["data"]["id_col"], cfg["data"]["target_col"], cfg["fairness"]
    sens = pd.read_parquet(
        ROOT / cfg["paths"]["feature_table"], columns=[id_col, *cfg["data"]["sensitive_cols"]]
    )
    df = oof.merge(sens, on=id_col, how="left", validate="one_to_one")
    age = -df["DAYS_BIRTH"] / 365.25
    bins = fair["age_bins"]
    labels = [f"{a}-{b - 1}" for a, b in zip(bins[:-1], bins[1:])]
    audits = {
        "gender": df["CODE_GENDER"],  # the 4 'XNA' rows are NULL and drop out
        "age": pd.cut(age, bins, right=False, labels=labels),
    }
    tables = []
    for attr, groups in audits.items():
        t = group_metrics(df[target], df["p"], groups, threshold)
        tables.append(t.assign(attribute=attr).reset_index().set_index(["attribute", "group"]))
    result = pd.concat(tables)
    result["passes_four_fifths"] = result["approval_ratio"] >= fair["min_ratio"]
    return result


def run_fairness(cfg: dict) -> pd.DataFrame:
    """Fairness table of the final model for gender and age bands; saved to reports/."""
    final = cfg["final_model"]
    oof = pd.read_parquet(
        ROOT / cfg["paths"]["oof"] / f"calibrated_{final['model']}_{final['calibration']}.parquet"
    )
    threshold = joblib.load(ROOT / final["path"])["threshold"]
    result = fairness_table(cfg, oof, threshold)
    result.to_csv(ROOT / cfg["paths"]["reports"] / "fairness_results.csv")
    return result


def run_proxy_comparison(cfg: dict) -> pd.DataFrame:
    """Final model vs the same model without proxy features: Gini, cost and fairness.

    Same tuned params, same folds, same calibration and threshold rule, so the only change is
    the inputs. Not re-tuned: the question is what the proxies themselves contribute.
    """
    target, final, costs = cfg["data"]["target_col"], cfg["final_model"], cfg["costs"]
    name = final["model"]
    df = load_dev(cfg)
    proxies = cfg["data"]["proxy_cols"]
    columns = [c for c in feature_columns(df, cfg) if c not in proxies]
    tuned = pd.read_csv(ROOT / cfg["paths"]["reports"] / "tuning_results.csv").set_index("model")
    params = ast.literal_eval(tuned.loc[name, "best_params"])
    start_mlflow(cfg)
    with mlflow.start_run(run_name=f"no_proxy_{name}"):
        log_cv_run(name, "no_proxy", df, cfg, columns, params, {"dropped": ",".join(proxies)})

    rows, fair = [], {}
    for label, stage in [("with_proxies", "tuned"), ("no_proxies", "no_proxy")]:
        oof = pd.read_parquet(ROOT / cfg["paths"]["oof"] / f"{stage}_{name}.parquet")
        raw_gini = oof.groupby("fold").apply(
            lambda g: gini(g[target], g["p"]), include_groups=False
        )
        oof = oof.assign(p=cross_fit(oof, target, final["calibration"]))
        t = best_threshold(oof[target], oof["p"], costs["cost_fp"], costs["cost_fn"])
        y, p = oof[target].to_numpy(), oof["p"].to_numpy()
        rows.append(
            {
                "model": label,
                "gini_mean": raw_gini.mean(),
                "gini_std": raw_gini.std(),
                "brier": brier_score_loss(y, p),
                "threshold": t,
                "cost_per_applicant": total_cost(y, p, t, costs["cost_fp"], costs["cost_fn"])
                / len(y),
                **threshold_metrics(y, p, t),
            }
        )
        fair[label] = fairness_table(cfg, oof, t)
        fair[label + "_gini_by_fold"] = raw_gini

    diff = fair["no_proxies_gini_by_fold"] - fair["with_proxies_gini_by_fold"]
    print(f"    Gini change per fold: {diff.round(4).tolist()}, mean {diff.mean():+.4f}")
    summary = pd.DataFrame(rows).set_index("model")
    cols = ["approval_rate", "approval_ratio", "fpr", "mean_pd", "default_rate", "gini"]
    side = pd.concat({k: fair[k][cols] for k in ("with_proxies", "no_proxies")}, axis=1)
    summary.to_csv(ROOT / cfg["paths"]["reports"] / "proxy_comparison.csv")
    side.to_csv(ROOT / cfg["paths"]["reports"] / "proxy_fairness.csv")
    print(summary.round(4).T.to_string())
    print(side.round(3).to_string())
    return side


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    if "--proxy" in sys.argv:
        run_proxy_comparison(load_config())
    else:
        print(run_fairness(load_config()).round(3).to_string())
