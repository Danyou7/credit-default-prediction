"""Week 4: choose the rejection threshold that minimises business cost on calibrated OOF PDs.

Rule: reject an applicant when PD >= threshold. With calibrated PDs, decision theory gives the
optimum directly: reject when PD * cost_fn > (1 - PD) * cost_fp, i.e. threshold =
cost_fp / (cost_fp + cost_fn). The empirical minimum of the cost curve is checked against it.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from credit.evaluate import threshold_metrics, total_cost
from credit.features import ROOT, load_config
from credit.models import start_mlflow


def cost_curve(
    y: np.ndarray, p: np.ndarray, cost_fp: float, cost_fn: float
) -> tuple[np.ndarray, np.ndarray]:
    """Total cost at every distinct PD used as threshold (reject when p >= t), fully vectorised."""
    y, p = np.asarray(y), np.asarray(p)
    t = np.unique(p)
    neg, pos = np.sort(p[y == 0]), np.sort(p[y == 1])
    fp = len(neg) - np.searchsorted(neg, t, side="left")  # good applicants with p >= t
    fn = np.searchsorted(pos, t, side="left")  # defaulters with p < t
    return t, fp * cost_fp + fn * cost_fn


def best_threshold(y: np.ndarray, p: np.ndarray, cost_fp: float, cost_fn: float) -> float:
    """Threshold with the lowest total cost."""
    t, cost = cost_curve(y, p, cost_fp, cost_fn)
    return float(t[np.argmin(cost)])


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, int]:
    """Confusion counts with 'reject' as the positive decision."""
    reject = np.asarray(p) >= threshold
    y = np.asarray(y)
    return {
        "tp": int(np.sum(reject & (y == 1))),  # defaulter rejected
        "fp": int(np.sum(reject & (y == 0))),  # good applicant rejected
        "fn": int(np.sum(~reject & (y == 1))),  # defaulter approved
        "tn": int(np.sum(~reject & (y == 0))),  # good applicant approved
    }


def analyse_ratio(oof: pd.DataFrame, target: str, cost_fp: float, cost_fn: float) -> dict:
    """Optimal threshold for one cost ratio on all OOF rows, plus its stability across folds."""
    y, p = oof[target].to_numpy(), oof["p"].to_numpy()
    t = best_threshold(y, p, cost_fp, cost_fn)
    per_fold = [best_threshold(g[target], g["p"], cost_fp, cost_fn) for _, g in oof.groupby("fold")]
    n = len(y)
    return {
        "cost_ratio": cost_fn / cost_fp,
        "threshold": t,
        "threshold_theory": cost_fp / (cost_fp + cost_fn),
        "threshold_fold_std": float(np.std(per_fold, ddof=1)),
        "cost_per_applicant": total_cost(y, p, t, cost_fp, cost_fn) / n,
        "cost_approve_all": y.sum() * cost_fn / n,  # baseline: no model, everyone approved
        **threshold_metrics(y, p, t),
        **confusion(y, p, t),
    }


def plot_curves(oof: pd.DataFrame, target: str, cfg: dict, result: pd.DataFrame) -> plt.Figure:
    """Left: cost per applicant vs threshold per ratio. Right: approval vs default-rate trade-off."""
    y, p = oof[target].to_numpy(), oof["p"].to_numpy()
    cost_fp = cfg["costs"]["cost_fp"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for _, r in result.iterrows():
        t, cost = cost_curve(y, p, cost_fp, cost_fp * r["cost_ratio"])
        line = left.plot(t, cost / len(y), label=f"FN:FP = {r['cost_ratio']:g}:1")[0]
        left.scatter(r["threshold"], r["cost_per_applicant"], color=line.get_color(), zorder=3)
    left.set(xlim=(0, 0.6), xlabel="threshold (reject if PD >= t)", ylabel="cost per applicant")
    left.set_title("Business cost vs threshold")
    left.legend()

    t = np.quantile(p, np.linspace(0, 1, 201))
    trade = pd.DataFrame([threshold_metrics(y, p, x) for x in t])
    right.plot(trade["approval_rate"], trade["default_rate_approved"], c="grey")
    for _, r in result.iterrows():
        right.scatter(r["approval_rate"], r["default_rate_approved"], zorder=3)
        right.annotate(f"{r['cost_ratio']:g}:1", (r["approval_rate"], r["default_rate_approved"]))
    right.set(xlabel="approval rate", ylabel="default rate among approved")
    right.set_title("Approval vs default rate (out-of-fold)")
    fig.tight_layout()
    return fig


def run_threshold(cfg: dict) -> pd.DataFrame:
    """Cost-optimal threshold of the final calibrated model for every ratio in config."""
    target = cfg["data"]["target_col"]
    final, costs = cfg["final_model"], cfg["costs"]
    name = f"calibrated_{final['model']}_{final['calibration']}"
    oof = pd.read_parquet(ROOT / cfg["paths"]["oof"] / f"{name}.parquet")

    rows = [
        analyse_ratio(oof, target, costs["cost_fp"], costs["cost_fp"] * r)
        for r in costs["sensitivity_ratios"]
    ]
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / cfg["paths"]["reports"] / "threshold_results.csv", index=False)

    fig_dir = ROOT / cfg["paths"]["figures"] / "threshold"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig = plot_curves(oof, target, cfg, result)
    fig.savefig(fig_dir / "cost_curves.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    start_mlflow(cfg)
    with mlflow.start_run(run_name=f"threshold_{name}"):
        mlflow.log_params({"stage": "threshold", "model": name, **costs})
        for _, r in result.iterrows():
            mlflow.log_metrics({f"ratio{r['cost_ratio']:g}_{k}": v for k, v in r.items()})
        mlflow.log_artifact(str(fig_dir / "cost_curves.png"))
    return result


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(run_threshold(load_config()).T.to_string())
