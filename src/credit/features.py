"""Run the SQL feature files against the raw CSVs with DuckDB."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import yaml

if TYPE_CHECKING:  # duckdb is only needed to build features, not to score
    import duckdb

ROOT = Path(__file__).resolve().parents[2]
SOURCE_TABLES = [
    "application_train",
    "bureau",
    "bureau_balance",
    "previous_application",
    "POS_CASH_balance",
    "installments_payments",
    "credit_card_balance",
]


def load_config(path: Path = ROOT / "configs" / "config.yaml") -> dict:
    """Load the project config."""
    return yaml.safe_load(path.read_text())


def connect(cfg: dict) -> duckdb.DuckDBPyConnection:
    """Open DuckDB with one view per raw CSV, so SQL files can use plain table names."""
    import duckdb

    con = duckdb.connect()
    raw = ROOT / cfg["paths"]["raw"]
    for table in SOURCE_TABLES:
        path = (raw / f"{table}.csv").as_posix()
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_csv_auto('{path}')")
    return con


def run_sql(con: duckdb.DuckDBPyConnection, sql_path: str | Path) -> pd.DataFrame:
    """Execute one SQL file and return its result as a DataFrame."""
    return con.execute(Path(sql_path).read_text()).df()


def build_feature_table(cfg: dict) -> Path:
    """Run every SQL file and LEFT JOIN the results onto the application table.

    Output: one parquet row per application_train applicant. Customers missing from a
    source table get NULL features, except `*_COUNT*` columns which become 0
    ("no history" means zero loans, not unknown).
    """
    con = connect(cfg)
    id_col = cfg["data"]["id_col"]
    sql_dir = ROOT / cfg["paths"]["sql"]
    out = ROOT / cfg["paths"]["feature_table"]

    con.execute(f"CREATE TABLE app AS {(sql_dir / 'application_features.sql').read_text()}")
    selects, joins = ["app.*"], []
    for path in sorted(sql_dir.glob("*_features.sql")):
        if path.name == "application_features.sql":
            continue
        name = path.stem
        con.execute(f"CREATE TABLE {name} AS {path.read_text()}")
        cols = [r[0] for r in con.execute(f"DESCRIBE {name}").fetchall() if r[0] != id_col]
        selects += [
            f"COALESCE({name}.{c}, 0) AS {c}" if "_COUNT" in c else f"{name}.{c}" for c in cols
        ]
        joins.append(f"LEFT JOIN {name} USING ({id_col})")

    merged = f"SELECT {', '.join(selects)} FROM app {' '.join(joins)}"
    # cross-table ratio promised in bureau_features.sql: active bureau debt vs current income
    final = f"""SELECT *, BUREAU_ACTIVE_DEBT_SUM / NULLIF(AMT_INCOME_TOTAL, 0) AS BUREAU_ACTIVE_DEBT_TO_INCOME
                FROM ({merged})"""
    out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({final}) TO '{out.as_posix()}' (FORMAT parquet)")
    return out


if __name__ == "__main__":
    cfg = load_config()
    if len(sys.argv) == 1:
        # Build everything: python src/credit/features.py
        print(f"written: {build_feature_table(cfg)}")
    else:
        # Preview one SQL file: python src/credit/features.py sql/bureau_features.sql
        id_col = cfg["data"]["id_col"]
        df = run_sql(connect(cfg), sys.argv[1])
        print(f"{len(df):,} rows x {df.shape[1]} cols")
        assert df[id_col].is_unique, f"{id_col} is not unique: aggregate to one row per customer"
        print(df.describe().T.to_string())
