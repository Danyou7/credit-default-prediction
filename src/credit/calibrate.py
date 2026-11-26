"""Week 3b: calibrate the tuned models' out-of-fold scores into real default probabilities.

class_weight="balanced" makes models rank well but inflates probabilities (mean p ~0.38 vs a
default rate of ~0.08). A threshold or an expected-loss figure needs honest probabilities, so a
calibrator maps score -> PD. It is cross-fitted: the calibrator applied to fold k is fitted only
on the other folds' OOF scores, so no fold is calibrated with its own labels.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.calibration import CalibrationDisplay
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from credit.evaluate import score_all
from credit.features import ROOT, load_config
from credit.models import start_mlflow


def _logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def fit_platt(p: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Platt scaling: a 1-feature logistic regression on the logit of the score."""
    return LogisticRegression().fit(_logit(p), y)


def apply_platt(platt: LogisticRegression, p: np.ndarray) -> np.ndarray:
    """Calibrated PD from raw scores."""
    return platt.predict_proba(_logit(p))[:, 1]


def _platt(p_fit: np.ndarray, y_fit: np.ndarray, p_apply: np.ndarray) -> np.ndarray:
    return apply_platt(fit_platt(p_fit, y_fit), p_apply)


def _isotonic(p_fit: np.ndarray, y_fit: np.ndarray, p_apply: np.ndarray) -> np.ndarray:
    """Isotonic regression: a free-form monotone step function from score to PD."""
    return IsotonicRegression(out_of_bounds="clip").fit(p_fit, y_fit).predict(p_apply)


METHODS = {"platt": _platt, "isotonic": _isotonic}


def cross_fit(oof: pd.DataFrame, target: str, method: str) -> pd.Series:
    """Calibrate each fold with a calibrator fitted on the other folds' OOF scores."""
    out = pd.Series(np.nan, index=oof.index, name="p")
    for k in oof["fold"].unique():
        fit, apply = oof["fold"] != k, oof["fold"] == k
        out[apply] = METHODS[method](
            oof.loc[fit, "p"].to_numpy(),
            oof.loc[fit, target].to_numpy(),
            oof.loc[apply, "p"].to_numpy(),
        )
    return out


def fold_scores(oof: pd.DataFrame, target: str, p: pd.Series) -> pd.DataFrame:
    """Metrics per fold, plus mean predicted PD to compare with the actual default rate."""
    rows = []
    for k, g in oof.groupby("fold"):
        rows.append({"fold": k, **score_all(g[target], p[g.index]), "mean_p": p[g.index].mean()})
    return pd.DataFrame(rows)


def run_calibration(cfg: dict) -> pd.DataFrame:
    """Raw vs Platt vs isotonic for every tuned model; saves calibrated OOF, plots and a table."""
    target, oof_dir = cfg["data"]["target_col"], ROOT / cfg["paths"]["oof"]
    fig_dir = ROOT / cfg["paths"]["figures"] / "calibration"
    fig_dir.mkdir(parents=True, exist_ok=True)
    start_mlflow(cfg)

    summary = []
    for name in cfg["tuning"]["models"]:
        oof = pd.read_parquet(oof_dir / f"tuned_{name}.parquet")
        variants = {"raw": oof["p"], **{m: cross_fit(oof, target, m) for m in METHODS}}
        fig, ax = plt.subplots(figsize=(5.5, 5))
        with mlflow.start_run(run_name=f"calibration_{name}"):
            mlflow.log_params({"stage": "calibration", "model": name})
            for method, p in variants.items():
                folds = fold_scores(oof, target, p)
                stats = {
                    f"{m}_{s}": folds[m].agg(s) for m in folds.columns[1:] for s in ("mean", "std")
                }
                mlflow.log_metrics({f"{method}_{k}": v for k, v in stats.items()})
                summary.append({"model": name, "method": method, **stats})
                CalibrationDisplay.from_predictions(
                    oof[target], p, n_bins=10, strategy="quantile", ax=ax, name=method
                )
                if method != "raw":
                    oof.assign(p=p).to_parquet(oof_dir / f"calibrated_{name}_{method}.parquet")
            ax.set_title(f"Calibration, tuned {name} (out-of-fold)")
            path = fig_dir / f"{name}.png"
            fig.savefig(path, dpi=110, bbox_inches="tight")
            plt.close(fig)
            mlflow.log_artifact(str(path))

    result = pd.DataFrame(summary)
    result.to_csv(ROOT / cfg["paths"]["reports"] / "calibration_results.csv", index=False)
    return result


if __name__ == "__main__":
    cols = ["model", "method", "brier_mean", "brier_std", "gini_mean", "mean_p_mean"]
    print(run_calibration(load_config())[cols].to_string(index=False))
