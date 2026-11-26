"""Model registry and the shared cross-validation loop. Run as a script for stage-1 screening."""

import time
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")  # scripts only save figures, never show them

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, QuantileTransformer
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from credit.data import load_dev
from credit.evaluate import score_all
from credit.features import ROOT, load_config

CATEGORICAL = make_column_selector(dtype_include=object)
NUMERIC = make_column_selector(dtype_exclude=object)
METRICS = ["auc", "gini", "ks", "pr_auc", "brier"]


def _fill_categories() -> SimpleImputer:
    return SimpleImputer(strategy="constant", fill_value="missing")


def linear_preprocessor(seed: int) -> ColumnTransformer:
    """For linear models: median impute + missing flags, rank-gauss scaling, one-hot categories.

    QuantileTransformer maps each feature to a normal shape, which tames the extreme
    outliers found in EDA (income up to 117M) without hand-picked clipping limits.
    """
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        QuantileTransformer(output_distribution="normal", random_state=seed),
    )
    categorical = make_pipeline(_fill_categories(), OneHotEncoder(handle_unknown="ignore"))
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])


def tree_preprocessor() -> ColumnTransformer:
    """For tree models: numbers pass through with NaN (trees handle it), categories as integers."""
    categorical = make_pipeline(
        _fill_categories(),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    )
    return ColumnTransformer([("num", "passthrough", NUMERIC), ("cat", categorical, CATEGORICAL)])


# Stage 1 = library defaults; only imbalance handling, seed, threads and silence are set.
# XGBoost has no class_weight: its scale_pos_weight is set per fold in cross_validate().
REGISTRY: dict[str, Callable[[int], Pipeline]] = {
    "logistic_regression": lambda s: Pipeline(
        [
            ("prep", linear_preprocessor(s)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    ),
    "decision_tree": lambda s: Pipeline(
        [
            ("prep", tree_preprocessor()),
            ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=s)),
        ]
    ),
    "random_forest": lambda s: Pipeline(
        [
            ("prep", tree_preprocessor()),
            (
                "clf",
                RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=s),
            ),
        ]
    ),
    "xgboost": lambda s: Pipeline(
        [("prep", tree_preprocessor()), ("clf", XGBClassifier(n_jobs=-1, random_state=s))]
    ),
    "lightgbm": lambda s: Pipeline(
        [
            ("prep", tree_preprocessor()),
            ("clf", LGBMClassifier(class_weight="balanced", random_state=s, verbose=-1)),
        ]
    ),
    "catboost": lambda s: Pipeline(
        [
            ("prep", tree_preprocessor()),
            (
                "clf",
                CatBoostClassifier(auto_class_weights="Balanced", random_seed=s, verbose=0),
            ),
        ]
    ),
}


def feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Model inputs: everything except id, target, fold and the sensitive columns."""
    drop = {
        cfg["data"]["id_col"],
        cfg["data"]["target_col"],
        "fold",
        *cfg["data"]["sensitive_cols"],
    }
    return [c for c in df.columns if c not in drop]


def build_model(
    name: str,
    cfg: dict,
    y_train: pd.Series,
    params: dict | None = None,
    memory: str | None = None,
) -> Pipeline:
    """Registry pipeline with hyperparameters set; XGBoost gets scale_pos_weight from y_train."""
    model = REGISTRY[name](cfg["seed"])
    model.set_params(memory=memory, **{f"clf__{key}": v for key, v in (params or {}).items()})
    if name == "xgboost":
        model.set_params(clf__scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum())
    return model


def cross_validate(
    name: str,
    df: pd.DataFrame,
    cfg: dict,
    columns: list[str] | None = None,
    params: dict | None = None,
    on_fold: Callable[[int, float], None] | None = None,
    memory: str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Fit `name` on each saved fold; return per-fold metrics and out-of-fold predictions.

    params  : hyperparameters for the classifier step (None = library defaults)
    on_fold : called after each fold with (fold index, running mean Gini); tuning uses it to prune
    memory  : cache dir so the preprocessing fitted on a fold is reused across trials
    """
    target = cfg["data"]["target_col"]
    X, y = df[columns or feature_columns(df, cfg)], df[target]
    oof = pd.Series(np.nan, index=df.index, name="p")
    rows = []
    for step, k in enumerate(sorted(df["fold"].unique())):
        train, valid = df["fold"] != k, df["fold"] == k
        model = build_model(name, cfg, y[train], params, memory)
        start = time.perf_counter()
        model.fit(X[train], y[train])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        p = model.predict_proba(X[valid])[:, 1]
        predict_ms_per_1k = (time.perf_counter() - start) / valid.sum() * 1e6
        oof[valid] = p
        rows.append(
            {
                "fold": k,
                **score_all(y[valid], p),
                "fit_seconds": fit_seconds,
                "predict_ms_per_1k": predict_ms_per_1k,
            }
        )
        if on_fold:
            on_fold(step, float(np.mean([r["gini"] for r in rows])))
    return pd.DataFrame(rows), oof


def diagnostic_plot(y: pd.Series, p: pd.Series, title: str) -> plt.Figure:
    """ROC curve and calibration curve of out-of-fold predictions, side by side."""
    fig, (roc, cal) = plt.subplots(1, 2, figsize=(10, 4.2))
    RocCurveDisplay.from_predictions(y, p, ax=roc, name=title)
    roc.plot([0, 1], [0, 1], ls="--", c="grey")
    CalibrationDisplay.from_predictions(y, p, n_bins=10, strategy="quantile", ax=cal, name=title)
    roc.set_title("ROC (out-of-fold)")
    cal.set_title("Calibration (out-of-fold)")
    fig.tight_layout()
    return fig


def log_cv_run(
    name: str,
    stage: str,
    df: pd.DataFrame,
    cfg: dict,
    columns: list[str],
    params: dict | None = None,
    extra_params: dict | None = None,
) -> dict[str, float]:
    """Cross-validate one model, log everything to MLflow, save OOF predictions and plot.

    Must be called inside an active MLflow run. Returns mean/std of every metric.
    """
    id_col, target = cfg["data"]["id_col"], cfg["data"]["target_col"]
    oof_dir = ROOT / cfg["paths"]["oof"]
    fig_dir = ROOT / cfg["paths"]["figures"] / stage
    oof_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    mlflow.log_params(
        {
            "stage": stage,
            "model": name,
            "n_features": len(columns),
            "n_rows": len(df),
            "imbalance": cfg["models"]["imbalance_strategy"],
            **(params or {}),
            **(extra_params or {}),
        }
    )
    folds, oof = cross_validate(name, df, cfg, columns, params)
    for _, row in folds.iterrows():
        for m in METRICS + ["fit_seconds", "predict_ms_per_1k"]:
            mlflow.log_metric(m, row[m], step=int(row["fold"]))
    stats = {f"{m}_{s}": folds[m].agg(s) for m in folds.columns[1:] for s in ("mean", "std")}
    mlflow.log_metrics(stats)

    fig = diagnostic_plot(df[target], oof, f"{stage} {name}")
    fig_path = fig_dir / f"{name}.png"
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)
    mlflow.log_artifact(str(fig_path))
    pd.DataFrame({id_col: df[id_col], "fold": df["fold"], target: df[target], "p": oof}).to_parquet(
        oof_dir / f"{stage}_{name}.parquet", index=False
    )
    print(
        f"    {stage} {name}: gini {stats['gini_mean']:.4f} ± {stats['gini_std']:.4f}", flush=True
    )
    return stats


def start_mlflow(cfg: dict) -> None:
    """Point MLflow at the project's local tracking store and experiment."""
    mlflow.set_tracking_uri((ROOT / cfg["mlflow"]["tracking_uri"]).as_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])


def run_screening(cfg: dict) -> pd.DataFrame:
    """Stage 1: every model in config with default parameters, same folds, logged to MLflow."""
    df = load_dev(cfg)
    columns = feature_columns(df, cfg)
    start_mlflow(cfg)
    summary = []
    for name in cfg["models"]["screening"]:
        with mlflow.start_run(run_name=f"screening_{name}"):
            summary.append({"model": name, **log_cv_run(name, "screening", df, cfg, columns)})
    result = pd.DataFrame(summary).sort_values("gini_mean", ascending=False)
    result.to_csv(ROOT / cfg["paths"]["reports"] / "screening_results.csv", index=False)
    return result


if __name__ == "__main__":
    print(run_screening(load_config()).to_string(index=False))
