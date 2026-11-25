-- pos_cash_features.sql
-- Source : POS_CASH_balance (1 row = 1 month of 1 earlier POS / cash loan at Home Credit)
-- Output : 1 row per SK_ID_CURR, all columns prefixed POS_
-- Run    : python src/credit/features.py sql/pos_cash_features.sql
--
-- Checked before writing:
--   * MONTHS_BALANCE is always <= -1 -> only months before the application, no leakage.
--   * SK_DPD     = days past due that month.
--     SK_DPD_DEF = days past due ignoring tiny debts (tolerance), always <= SK_DPD.
--     SK_DPD_DEF is the more meaningful "real" delinquency, so most features use it.
--   * Lateness of individual installments is already in installments_features.sql;
--     this file adds what POS has on top: monthly DPD, contract status, and remaining term.
--   * Grouping goes straight to SK_ID_CURR (100% valid), not through previous_application.

-- Level 1: one row per loan (SK_ID_PREV)
WITH per_loan AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        COUNT(*)                                       AS n_months,
        COUNT(*) FILTER (WHERE SK_DPD_DEF > 0)         AS dpd_def_months,
        COUNT(*) FILTER (WHERE SK_DPD_DEF > 0 AND MONTHS_BALANCE >= -12) AS dpd_def_months_12m,
        MAX(SK_DPD)                                    AS dpd_max,
        MAX(SK_DPD_DEF)                                AS dpd_def_max,
        -- arg_max(value, key): the value on the row where key is largest = latest month
        arg_max(NAME_CONTRACT_STATUS, MONTHS_BALANCE)  AS last_status,
        arg_max(CNT_INSTALMENT_FUTURE, MONTHS_BALANCE) AS last_remaining_inst
    FROM POS_CASH_balance
    GROUP BY SK_ID_CURR, SK_ID_PREV
)

-- Level 2: one row per customer
SELECT
    SK_ID_CURR,
    COUNT(*)                                                AS POS_LOAN_COUNT,
    SUM(n_months)                                           AS POS_MONTHS_SUM,

    -- ===== Delinquency =====
    SUM(dpd_def_months) / SUM(n_months)                     AS POS_DPD_DEF_MONTHS_SHARE,
    SUM(dpd_def_months_12m)                                 AS POS_DPD_DEF_MONTHS_12M_SUM,
    MAX(dpd_max)                                            AS POS_DPD_MAX,
    MAX(dpd_def_max)                                        AS POS_DPD_DEF_MAX,
    COUNT(*) FILTER (WHERE dpd_def_months > 0)              AS POS_LOANS_EVER_DPD_DEF,

    -- ===== Status at the latest month =====
    COUNT(*) FILTER (WHERE last_status = 'Active')          AS POS_ACTIVE_LOAN_COUNT,
    AVG((last_status = 'Completed')::INT)                   AS POS_COMPLETED_SHARE,
    -- installments still to pay on loans that were active at their latest month
    SUM(last_remaining_inst) FILTER (WHERE last_status = 'Active') AS POS_ACTIVE_REMAINING_INST_SUM

FROM per_loan
GROUP BY SK_ID_CURR
