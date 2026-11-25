-- bureau_balance_features.sql
-- Source : bureau_balance (1 row = 1 month of 1 bureau credit), bureau only to map SK_ID_BUREAU -> SK_ID_CURR
-- Output : 1 row per SK_ID_CURR, all columns prefixed BB_
-- Run    : python src/credit/features.py sql/bureau_balance_features.sql
--
-- STATUS codes : '0' = no days past due (DPD) that month
--                '1'..'5' = DPD bucket: 1 = 1-30 days, 2 = 31-60, 3 = 61-90, 4 = 91-120, 5 = 120+ / written off
--                'C' = credit already closed, 'X' = status unknown
-- "Payment months" = months with STATUS '0'..'5' (the credit was open and its status known).
-- MONTHS_BALANCE is always <= 0 (checked), so no future months leak in.

-- Level 1: one row per bureau credit (SK_ID_BUREAU)
WITH per_loan AS (
    SELECT
        SK_ID_BUREAU,
        COUNT(*) FILTER (WHERE STATUS IN ('0', '1', '2', '3', '4', '5'))   AS payment_months,
        COUNT(*) FILTER (WHERE STATUS IN ('1', '2', '3', '4', '5'))        AS dpd_months,
        COUNT(*) FILTER (WHERE STATUS IN ('1', '2', '3', '4', '5')
                           AND MONTHS_BALANCE >= -12)                      AS dpd_months_12m,
        -- worst DPD bucket ever reached on this credit (0 = never late)
        MAX(CASE WHEN STATUS IN ('1', '2', '3', '4', '5') THEN STATUS::INT ELSE 0 END) AS max_dpd_level
    FROM bureau_balance
    GROUP BY SK_ID_BUREAU
),

-- Map each credit to its customer. INNER JOIN drops the 11% of balance rows whose credit
-- is missing from `bureau` (they cannot be linked to any customer anyway).
-- Same leakage filter as bureau_features.sql so both files use the same set of credits.
loan_owner AS (
    SELECT SK_ID_BUREAU, SK_ID_CURR
    FROM bureau
    WHERE DAYS_CREDIT_UPDATE <= 0
)

-- Level 2: one row per customer (SK_ID_CURR)
SELECT
    o.SK_ID_CURR,
    COUNT(*)                                       AS BB_LOAN_COUNT,
    SUM(l.payment_months)                          AS BB_PAYMENT_MONTHS_SUM,
    SUM(l.dpd_months)                              AS BB_DPD_MONTHS_SUM,
    SUM(l.dpd_months) / NULLIF(SUM(l.payment_months), 0) AS BB_DPD_SHARE,
    SUM(l.dpd_months_12m)                          AS BB_DPD_MONTHS_12M_SUM,
    MAX(l.max_dpd_level)                           AS BB_MAX_DPD_LEVEL,
    COUNT(*) FILTER (WHERE l.dpd_months > 0)       AS BB_LOANS_EVER_DPD
FROM per_loan AS l
INNER JOIN loan_owner AS o
    ON l.SK_ID_BUREAU = o.SK_ID_BUREAU
GROUP BY o.SK_ID_CURR
