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

import joblib
import numpy as np
import pandas as pd

from credit.evaluate import gini
from credit.features import ROOT, load_config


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


def run_fairness(cfg: dict) -> pd.DataFrame:
    """Fairness table of the final model for gender and age bands; saved to reports/."""
    id_col, target = cfg["data"]["id_col"], cfg["data"]["target_col"]
    final, fair = cfg["final_model"], cfg["fairness"]
    oof = pd.read_parquet(
        ROOT / cfg["paths"]["oof"] / f"calibrated_{final['model']}_{final['calibration']}.parquet"
    )
    sens = pd.read_parquet(
        ROOT / cfg["paths"]["feature_table"], columns=[id_col, *cfg["data"]["sensitive_cols"]]
    )
    df = oof.merge(sens, on=id_col, how="left", validate="one_to_one")
    threshold = joblib.load(ROOT / final["path"])["threshold"]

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
    result.to_csv(ROOT / cfg["paths"]["reports"] / "fairness_results.csv")
    return result


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(run_fairness(load_config()).round(3).to_string())
