"""Week 6: the ONE evaluation of the frozen final model on the 20% hold-out test set.

Everything is frozen before this runs: model, hyperparameters, Platt calibration (fitted on dev
OOF scores) and the threshold (chosen on dev OOF PDs). Nothing here is fitted on hold-out rows.
The script refuses to run twice so the hold-out cannot be used for tuning by accident.
"""

import sys

import joblib
import mlflow
import numpy as np
import pandas as pd

from credit.data import load_holdout
from credit.evaluate import score_all, threshold_metrics, total_cost
from credit.explain import predict_pd
from credit.fairness import fairness_table
from credit.features import ROOT, load_config
from credit.models import diagnostic_plot, start_mlflow
from credit.threshold import confusion


def decision_metrics(y: np.ndarray, p: np.ndarray, threshold: float, costs: dict) -> dict:
    """Threshold-free metrics plus the business view at the frozen threshold."""
    return {
        **score_all(y, p),
        "mean_pd": float(p.mean()),
        "default_rate": float(y.mean()),
        "cost_per_applicant": total_cost(y, p, threshold, costs["cost_fp"], costs["cost_fn"])
        / len(y),
        "cost_approve_all": y.sum() * costs["cost_fn"] / len(y),
        **threshold_metrics(y, p, threshold),
        **confusion(y, p, threshold),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, n: int, seed: int) -> pd.DataFrame:
    """95% percentile intervals of the threshold-free metrics (resampling applicants)."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        draws.append(score_all(y[i], p[i]))
    return pd.DataFrame(draws).quantile([0.025, 0.975]).T.set_axis(["ci_low", "ci_high"], axis=1)


def run_holdout(cfg: dict) -> pd.DataFrame:
    """Score the hold-out once; compare with the dev out-of-fold numbers; save everything."""
    out_path = ROOT / cfg["paths"]["reports"] / "holdout_results.csv"
    if out_path.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{out_path.name} exists: the hold-out was already used. Not re-running.")

    target, final, costs = cfg["data"]["target_col"], cfg["final_model"], cfg["costs"]
    artifact = joblib.load(ROOT / final["path"])
    threshold = artifact["threshold"]
    test = load_holdout(cfg)
    y, p = test[target].to_numpy(), predict_pd(artifact, test)

    dev = pd.read_parquet(
        ROOT / cfg["paths"]["oof"] / f"calibrated_{final['model']}_{final['calibration']}.parquet"
    )
    result = pd.DataFrame(
        {
            "dev_oof": decision_metrics(
                dev[target].to_numpy(), dev["p"].to_numpy(), threshold, costs
            ),
            "holdout": decision_metrics(y, p, threshold, costs),
        }
    )
    ci = bootstrap_ci(y, p, cfg["holdout"]["n_bootstrap"], cfg["seed"])
    result = result.join(ci)
    result.to_csv(out_path, index_label="metric")

    id_col = cfg["data"]["id_col"]
    fair = fairness_table(cfg, pd.DataFrame({id_col: test[id_col], target: y, "p": p}), threshold)
    fair.to_csv(ROOT / cfg["paths"]["reports"] / "holdout_fairness.csv")

    fig_dir = ROOT / cfg["paths"]["figures"] / "holdout"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig = diagnostic_plot(pd.Series(y), pd.Series(p), "hold-out final model")
    fig.savefig(fig_dir / "roc_calibration.png", dpi=110)

    start_mlflow(cfg)
    with mlflow.start_run(run_name="holdout_final"):
        mlflow.log_params({"stage": "holdout", **final, "threshold": threshold, "n_rows": len(y)})
        mlflow.log_metrics({f"holdout_{k}": v for k, v in result["holdout"].items()})
        mlflow.log_artifact(str(fig_dir / "roc_calibration.png"))

    print(result.round(4).to_string())
    print(fair.round(3).to_string())
    return result


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    run_holdout(load_config())
