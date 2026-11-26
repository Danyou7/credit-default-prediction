"""Hold-out split and CV fold assignment, fixed once and shared by every model."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from credit.features import ROOT, load_config

TEST_FOLD = -1  # fold id used for the hold-out test set


def assign_folds(
    ids: pd.Series, y: pd.Series, test_size: float, n_folds: int, seed: int
) -> pd.Series:
    """Return a fold id per applicant: -1 = hold-out test, 0..n_folds-1 = CV fold.

    Rows are sorted by id first, so the result does not depend on input row order.
    """
    order = ids.argsort().to_numpy()
    ids, y = ids.iloc[order].reset_index(drop=True), y.iloc[order].reset_index(drop=True)
    dev, _ = train_test_split(ids.index, test_size=test_size, stratify=y, random_state=seed)
    fold = pd.Series(TEST_FOLD, index=ids.index)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, valid) in enumerate(skf.split(dev, y[dev])):
        fold[dev[valid]] = k
    return pd.Series(fold.to_numpy(), index=ids.to_numpy(), name="fold")


def make_splits(cfg: dict) -> Path:
    """Assign folds from application_train ids/labels and save them to data/interim."""
    id_col, target = cfg["data"]["id_col"], cfg["data"]["target_col"]
    app = pd.read_csv(
        ROOT / cfg["paths"]["raw"] / "application_train.csv", usecols=[id_col, target]
    )
    fold = assign_folds(
        app[id_col], app[target], cfg["split"]["test_size"], cfg["split"]["n_folds"], cfg["seed"]
    )
    out = ROOT / cfg["paths"]["split_indices"]
    out.parent.mkdir(parents=True, exist_ok=True)
    fold.rename_axis(id_col).reset_index().to_parquet(out, index=False)
    return out


def _with_folds(cfg: dict) -> pd.DataFrame:
    id_col = cfg["data"]["id_col"]
    features = pd.read_parquet(ROOT / cfg["paths"]["feature_table"])
    split = pd.read_parquet(ROOT / cfg["paths"]["split_indices"])
    return features.merge(split, on=id_col, how="inner", validate="one_to_one")


def load_dev(cfg: dict) -> pd.DataFrame:
    """Feature table restricted to the development set (hold-out removed), with a `fold` column."""
    df = _with_folds(cfg)
    return df[df["fold"] != TEST_FOLD].reset_index(drop=True)


def load_holdout(cfg: dict) -> pd.DataFrame:
    """The 20% hold-out test set. Only credit.holdout may call this, exactly once."""
    df = _with_folds(cfg)
    return df[df["fold"] == TEST_FOLD].reset_index(drop=True)


if __name__ == "__main__":
    cfg = load_config()
    path = make_splits(cfg)
    split = pd.read_parquet(path)
    app = pd.read_csv(
        ROOT / cfg["paths"]["raw"] / "application_train.csv",
        usecols=[cfg["data"]["id_col"], cfg["data"]["target_col"]],
    ).merge(split)
    print(f"written: {path}")
    print(
        app.groupby("fold")[cfg["data"]["target_col"]]
        .agg(rows="size", default_rate="mean")
        .to_string()
    )
