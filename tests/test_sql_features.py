"""Tests for the SQL feature files, run on tiny hand-made tables so every expected value is known."""

import re

import duckdb
import pandas as pd
import pytest

from credit.features import ROOT, load_config, run_sql

SQL = ROOT / "sql"
NULL = None


def run(sql_file: str, **tables: pd.DataFrame) -> pd.DataFrame:
    """Run one SQL file against in-memory tables named like the raw sources."""
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(f"tmp_{name}", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp_{name}")
    return run_sql(con, SQL / sql_file).set_index("SK_ID_CURR").sort_index()


def test_application_anomaly_flag_and_ratios():
    app = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2],
            "DAYS_EMPLOYED": [365243, -1000],
            "CODE_GENDER": ["XNA", "F"],
            "AMT_CREDIT": [300.0, 500.0],
            "AMT_INCOME_TOTAL": [100.0, 0.0],
            "AMT_ANNUITY": [30.0, 50.0],
            "AMT_GOODS_PRICE": [250.0, 500.0],
            "CNT_FAM_MEMBERS": [2.0, 1.0],
        }
    )
    out = run("application_features.sql", application_train=app)
    assert pd.isna(out.loc[1, "DAYS_EMPLOYED"]) and out.loc[1, "DAYS_EMPLOYED_ANOM"] == 1
    assert out.loc[2, "DAYS_EMPLOYED"] == -1000 and out.loc[2, "DAYS_EMPLOYED_ANOM"] == 0
    assert pd.isna(out.loc[1, "CODE_GENDER"])
    assert out.loc[1, "CREDIT_INCOME_RATIO"] == 3.0
    assert pd.isna(out.loc[2, "CREDIT_INCOME_RATIO"])  # income 0 -> NULL, not an error


def _bureau(**overrides) -> pd.DataFrame:
    base = {
        "SK_ID_CURR": [1, 1, 1, 1],
        "SK_ID_BUREAU": [10, 11, 12, 13],
        "CREDIT_ACTIVE": ["Active", "Active", "Sold", "Active"],
        "CREDIT_TYPE": ["Consumer credit", "Credit card", "Consumer credit", "Car loan"],
        "DAYS_CREDIT": [-100, -200, -300, -50],
        "CREDIT_DAY_OVERDUE": [0, 5, 0, 99],
        "DAYS_CREDIT_ENDDATE": [100.0, 200.0, -10.0, 50.0],
        "AMT_CREDIT_SUM": [1000.0, 1000.0, 500.0, 9999.0],
        "AMT_CREDIT_SUM_DEBT": [-50.0, NULL, 100.0, 9999.0],
        "AMT_CREDIT_SUM_OVERDUE": [0.0, 10.0, 0.0, 0.0],
        "AMT_CREDIT_MAX_OVERDUE": [NULL, 20.0, NULL, NULL],
        "CNT_CREDIT_PROLONG": [0, 1, 0, 0],
        "DAYS_CREDIT_UPDATE": [-1, -1, -1, 5],  # last row updated after application -> leakage
    }
    return pd.DataFrame({**base, **overrides})


def test_bureau_drops_leaky_rows_and_keeps_nulls():
    out = run("bureau_features.sql", bureau=_bureau()).loc[1]
    assert out["BUREAU_LOAN_COUNT"] == 3  # leaky row gone
    assert out["BUREAU_OVERDUE_DAYS_MAX"] == 5  # 99 came from the leaky row
    assert out["BUREAU_ACTIVE_COUNT"] == 2
    assert out["BUREAU_BAD_STATUS_COUNT"] == 1
    # active debt: -50 clipped to 0, NULL ignored -> 0 / 2000
    assert out["BUREAU_ACTIVE_DEBT_SUM"] == 0
    assert out["BUREAU_ACTIVE_DEBT_RATIO"] == 0


def test_bureau_unknown_debt_stays_null():
    # regression: GREATEST(NULL, 0) = 0 in DuckDB turned "unknown debt" into "no debt"
    b = _bureau(AMT_CREDIT_SUM_DEBT=[NULL, NULL, 100.0, NULL])
    out = run("bureau_features.sql", bureau=b).loc[1]
    assert pd.isna(out["BUREAU_ACTIVE_DEBT_SUM"])


def test_bureau_balance_share_ignores_closed_and_unknown_months():
    bureau = pd.DataFrame({"SK_ID_CURR": [1], "SK_ID_BUREAU": [10], "DAYS_CREDIT_UPDATE": [-1]})
    bb = pd.DataFrame(
        {
            "SK_ID_BUREAU": [10, 10, 10, 10, 10, 99],  # 99 has no owner in bureau -> dropped
            "MONTHS_BALANCE": [-1, -2, -3, -20, -30, -1],
            "STATUS": ["C", "X", "0", "2", "0", "5"],
        }
    )
    out = run("bureau_balance_features.sql", bureau=bureau, bureau_balance=bb).loc[1]
    assert out["BB_PAYMENT_MONTHS_SUM"] == 3  # C and X are not payment months
    assert out["BB_DPD_SHARE"] == pytest.approx(1 / 3)
    assert out["BB_DPD_MONTHS_12M_SUM"] == 0  # the late month is 20 months ago
    assert out["BB_MAX_DPD_LEVEL"] == 2


def test_previous_app_drops_duplicates_and_365243():
    prev = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1],
            "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Refused"],
            "NAME_YIELD_GROUP": ["high", "XNA", "XNA"],
            "DAYS_DECISION": [-100, -50, -50],
            "AMT_APPLICATION": [1000.0, 500.0, 500.0],
            "AMT_CREDIT": [900.0, 0.0, 0.0],
            "AMT_ANNUITY": [100.0, NULL, NULL],
            "CNT_PAYMENT": [12.0, NULL, NULL],
            "RATE_DOWN_PAYMENT": [-0.00001, NULL, NULL],
            "NFLAG_INSURED_ON_APPROVAL": [1.0, NULL, NULL],
            "DAYS_LAST_DUE_1ST_VERSION": [365243.0, NULL, NULL],
            "FLAG_LAST_APPL_PER_CONTRACT": ["Y", "Y", "N"],  # last row = resubmitted duplicate
        }
    )
    out = run("previous_app_features.sql", previous_application=prev).loc[1]
    assert out["PREV_APP_COUNT"] == 2
    assert out["PREV_REFUSED_SHARE"] == 0.5
    assert pd.isna(out["PREV_LAST_DUE_PLANNED_MAX"])
    assert out["PREV_APPROVED_CREDIT_TO_ASKED"] == 0.9
    assert out["PREV_DOWN_PAYMENT_RATE_MEAN"] == 0  # tiny negative clipped, not NULL
    assert out["PREV_HIGH_YIELD_SHARE"] == 1


def test_installments_partial_payments_are_one_installment():
    # due day -100 for 1000: paid 600 on day -102 and 400 on day -95 -> 1 installment, 5 days late
    # second installment never paid
    inst = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1],
            "SK_ID_PREV": [7, 7, 7],
            "NUM_INSTALMENT_VERSION": [1.0, 1.0, 1.0],
            "NUM_INSTALMENT_NUMBER": [1, 1, 2],
            "DAYS_INSTALMENT": [-100.0, -100.0, -70.0],
            "DAYS_ENTRY_PAYMENT": [-102.0, -95.0, NULL],
            "AMT_INSTALMENT": [1000.0, 1000.0, 1000.0],
            "AMT_PAYMENT": [600.0, 400.0, NULL],
        }
    )
    out = run("installments_features.sql", installments_payments=inst).loc[1]
    assert out["INST_COUNT"] == 2
    assert out["INST_DAYS_LATE_MAX"] == 5
    assert out["INST_LATE_SHARE"] == 1  # unpaid installment has no lateness, so 1 of 1
    assert out["INST_UNPAID_COUNT"] == 1
    assert out["INST_UNDERPAID_SHARE"] == 0.5
    assert out["INST_PAID_TO_DUE_RATIO"] == 0.5


def test_pos_cash_uses_latest_month_status():
    pos = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1],
            "SK_ID_PREV": [7, 7, 8],
            "MONTHS_BALANCE": [-2, -1, -5],
            "CNT_INSTALMENT_FUTURE": [3.0, 2.0, 0.0],
            "NAME_CONTRACT_STATUS": ["Completed", "Active", "Completed"],
            "SK_DPD": [4, 0, 0],
            "SK_DPD_DEF": [0, 0, 0],
        }
    )
    out = run("pos_cash_features.sql", POS_CASH_balance=pos).loc[1]
    assert out["POS_ACTIVE_LOAN_COUNT"] == 1  # loan 7 is Active in its latest month (-1)
    assert out["POS_ACTIVE_REMAINING_INST_SUM"] == 2
    assert out["POS_COMPLETED_SHARE"] == 0.5
    assert out["POS_DPD_MAX"] == 4 and out["POS_DPD_DEF_MAX"] == 0


def test_credit_card_utilization_edge_cases():
    cc = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1],
            "SK_ID_PREV": [7, 7, 7],
            "MONTHS_BALANCE": [-1, -2, -10],
            "AMT_BALANCE": [500.0, -20.0, 100.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [1000, 1000, 0],  # zero limit -> utilization NULL
            "AMT_INST_MIN_REGULARITY": [50.0, 0.0, 10.0],
            "AMT_PAYMENT_TOTAL_CURRENT": [20.0, 0.0, 10.0],
            "AMT_DRAWINGS_ATM_CURRENT": [100.0, 0.0, NULL],
            "AMT_DRAWINGS_CURRENT": [400.0, 0.0, 0.0],
            "CNT_DRAWINGS_CURRENT": [2, 0, 0],
            "SK_DPD_DEF": [0, 0, 3],
        }
    )
    out = run("credit_card_features.sql", credit_card_balance=cc).loc[1]
    assert out["CC_UTIL_MEAN"] == pytest.approx(0.25)  # (0.5 + 0) / 2, zero-limit month ignored
    assert out["CC_UTIL_MAX"] == 0.5
    assert out["CC_BELOW_MIN_PAY_SHARE"] == 0.5  # only months with a minimum due count
    assert out["CC_ATM_DRAWING_SHARE"] == 0.25
    assert out["CC_DPD_DEF_MONTHS_12M"] == 1


def test_every_new_feature_is_documented():
    cfg = load_config()
    table = ROOT / cfg["paths"]["feature_table"]
    raw_app = ROOT / cfg["paths"]["raw"] / "application_train.csv"
    if not (table.exists() and raw_app.exists()):
        pytest.skip("needs data/raw and `make features`")
    original = set(pd.read_csv(raw_app, nrows=0).columns)
    built = set(pd.read_parquet(table).columns)
    documented = set(
        re.findall(r"`([A-Z0-9_]+)`", (ROOT / "data" / "README.md").read_text("utf-8"))
    )
    assert sorted(built - original - documented) == []
