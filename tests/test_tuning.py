"""Tests for the Optuna tuning loop: budget is respected and an interrupted study resumes."""

from test_models import CFG, _toy

from credit.models import cross_validate, feature_columns
from credit.tuning import tune

TUNE_CFG = {**CFG, "tuning": {"prune_after_folds": 1}}


def test_tune_resumes_without_exceeding_budget(tmp_path):
    df = _toy()
    cols = feature_columns(df, TUNE_CFG)
    storage = f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}"
    tune("logistic_regression", df, TUNE_CFG, cols, n_trials=2, storage=storage)
    study = tune("logistic_regression", df, TUNE_CFG, cols, n_trials=3, storage=storage)
    assert len(study.trials) == 3  # 2 from the first run + 1 to reach the budget


def test_best_value_is_reproducible():
    df = _toy()
    cols = feature_columns(df, TUNE_CFG)
    study = tune("logistic_regression", df, TUNE_CFG, cols, n_trials=3)
    folds, _ = cross_validate("logistic_regression", df, TUNE_CFG, cols, study.best_params)
    assert folds["gini"].mean() == study.best_value
