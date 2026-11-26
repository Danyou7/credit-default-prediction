"""Stage 2: Optuna tuning with the same budget and the same folds for every model."""

import tempfile
from collections.abc import Callable

import matplotlib.pyplot as plt
import mlflow
import optuna
import pandas as pd

from credit.data import load_dev
from credit.features import ROOT, load_config
from credit.models import cross_validate, feature_columns, log_cv_run, start_mlflow

# Search spaces. Ranges are wide but capped so one fit stays within ~1-2 minutes on a laptop.
SEARCH_SPACES: dict[str, Callable[[optuna.Trial], dict]] = {
    "lightgbm": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 2000, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": t.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": t.suggest_int("min_child_samples", 10, 500, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
    },
    "xgboost": lambda t: {
        "n_estimators": t.suggest_int("n_estimators", 100, 2000, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": t.suggest_int("max_depth", 3, 10),
        "min_child_weight": t.suggest_float("min_child_weight", 1, 100, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
    },
    "catboost": lambda t: {
        "iterations": t.suggest_int("iterations", 200, 1500, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "depth": t.suggest_int("depth", 4, 8),
        "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 30, log=True),
        "rsm": t.suggest_float("rsm", 0.3, 1.0),  # share of features tried per split
    },
    # Only the regularisation strength matters with lbfgs + L2; other penalties need slow solvers.
    "logistic_regression": lambda t: {"C": t.suggest_float("C", 1e-4, 10, log=True)},
}


def tune(
    name: str,
    df: pd.DataFrame,
    cfg: dict,
    columns: list[str],
    n_trials: int,
    storage: str | None = None,
    cache_dir: str | None = None,
) -> optuna.Study:
    """Maximise mean CV Gini over `n_trials` trials (resumes an existing study in `storage`)."""
    study = optuna.create_study(
        study_name=f"tune_{name}",
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=cfg["tuning"]["prune_after_folds"] - 1
        ),
    )

    def objective(trial: optuna.Trial) -> float:
        """Mean CV Gini of one sampled parameter set; reports each fold so it can be pruned."""

        def report(step: int, running_gini: float) -> None:
            """Send the running Gini to the pruner and stop the trial if it is clearly worse."""
            trial.report(running_gini, step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        params = SEARCH_SPACES[name](trial)
        folds, _ = cross_validate(name, df, cfg, columns, params, on_fold=report, memory=cache_dir)
        trial.set_user_attr("gini_std", float(folds["gini"].std()))
        trial.set_user_attr("fit_seconds_mean", float(folds["fit_seconds"].mean()))
        return float(folds["gini"].mean())

    done = len([t for t in study.trials if t.state.is_finished()])
    study.optimize(objective, n_trials=max(n_trials - done, 0))
    return study


def run_tuning(cfg: dict) -> pd.DataFrame:
    """Tune every model in config, then refit the best params on the 5 folds and log to MLflow."""
    df = load_dev(cfg)
    columns = feature_columns(df, cfg)
    storage = f"sqlite:///{(ROOT / cfg['tuning']['storage']).as_posix()}"
    fig_dir = ROOT / cfg["paths"]["figures"] / "tuned"
    fig_dir.mkdir(parents=True, exist_ok=True)
    start_mlflow(cfg)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    summary = []
    with tempfile.TemporaryDirectory() as cache_dir:
        for name in cfg["tuning"]["models"]:
            print(f"--- tuning {name}", flush=True)
            # only the linear pipeline has an expensive preprocessing step worth caching
            cache = cache_dir if name == "logistic_regression" else None
            study = tune(name, df, cfg, columns, cfg["tuning"]["n_trials"], storage, cache)
            states = pd.Series([t.state.name for t in study.trials]).value_counts().to_dict()
            print(f"    trials {states}, best CV gini {study.best_value:.4f}", flush=True)

            with mlflow.start_run(run_name=f"tuned_{name}"):
                fixed = {"subsample_freq": 1} if name == "lightgbm" else {}
                extra = {
                    "n_trials_complete": states.get("COMPLETE", 0),
                    "n_trials_pruned": states.get("PRUNED", 0),
                }
                stats = log_cv_run(
                    name, "tuned", df, cfg, columns, {**study.best_params, **fixed}, extra
                )
                ax = optuna.visualization.matplotlib.plot_optimization_history(study)
                path = fig_dir / f"{name}_optuna_history.png"
                ax.figure.savefig(path, dpi=110, bbox_inches="tight")
                plt.close(ax.figure)
                mlflow.log_artifact(str(path))
                trials_csv = fig_dir / f"{name}_trials.csv"
                study.trials_dataframe().to_csv(trials_csv, index=False)
                mlflow.log_artifact(str(trials_csv))
                trials_csv.unlink()
            summary.append({"model": name, "best_params": study.best_params, **extra, **stats})

    result = pd.DataFrame(summary).sort_values("gini_mean", ascending=False)
    result.to_csv(ROOT / cfg["paths"]["reports"] / "tuning_results.csv", index=False)
    return result


if __name__ == "__main__":
    print(run_tuning(load_config()).drop(columns="best_params").to_string(index=False))
