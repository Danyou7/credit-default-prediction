-- credit_card_features.sql
-- Source : credit_card_balance (1 row = 1 month of 1 earlier Home Credit credit card)
-- Output : 1 row per SK_ID_CURR, all columns prefixed CC_
-- Run    : python src/credit/features.py sql/credit_card_features.sql
--
-- Checked before writing:
--   * MONTHS_BALANCE is always <= -1 -> only months before the application, no leakage.
--   * Customers almost always have 1 card (avg 1.007, max 4), so we aggregate the monthly
--     rows straight to SK_ID_CURR; no per-card level is needed.
--   * 754k months have AMT_CREDIT_LIMIT_ACTUAL = 0 -> utilization undefined there (NULL).
--   * 2.3k months have a negative balance (customer overpaid) -> utilization clipped to 0.
--   * Only 28% of customers have a Home Credit credit card -> these features are NULL for
--     the rest after the merge, which means "no card", not "zero usage".

WITH m AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        MONTHS_BALANCE,
        AMT_BALANCE,
        AMT_CREDIT_LIMIT_ACTUAL,
        -- utilization = how much of the limit is used; the classic credit card risk signal
        CASE WHEN AMT_BALANCE < 0 THEN 0
             ELSE AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0) END       AS utilization,
        -- paid less than the required minimum this month (only when a minimum was due)
        CASE WHEN AMT_INST_MIN_REGULARITY > 0
             THEN (AMT_PAYMENT_TOTAL_CURRENT < AMT_INST_MIN_REGULARITY)::INT END AS below_min_pay,
        AMT_DRAWINGS_ATM_CURRENT,
        AMT_DRAWINGS_CURRENT,
        CNT_DRAWINGS_CURRENT,
        SK_DPD_DEF
    FROM credit_card_balance
)

SELECT
    SK_ID_CURR,
    COUNT(DISTINCT SK_ID_PREV)                               AS CC_CARD_COUNT,
    COUNT(*)                                                 AS CC_MONTHS_COUNT,

    -- ===== Utilization =====
    AVG(utilization)                                         AS CC_UTIL_MEAN,
    MAX(utilization)                                         AS CC_UTIL_MAX,
    AVG(utilization) FILTER (WHERE MONTHS_BALANCE >= -6)     AS CC_UTIL_MEAN_6M,
    AVG(AMT_BALANCE)                                         AS CC_BALANCE_MEAN,
    MAX(AMT_CREDIT_LIMIT_ACTUAL)                             AS CC_LIMIT_MAX,

    -- ===== Payment behaviour =====
    AVG(below_min_pay)                                       AS CC_BELOW_MIN_PAY_SHARE,

    -- ===== Usage pattern =====
    -- cash withdrawals from ATM as share of all drawings; heavy cash use is a known risk sign
    SUM(AMT_DRAWINGS_ATM_CURRENT) / NULLIF(SUM(AMT_DRAWINGS_CURRENT), 0) AS CC_ATM_DRAWING_SHARE,
    AVG(CNT_DRAWINGS_CURRENT)                                AS CC_DRAWINGS_CNT_MEAN,

    -- ===== Delinquency =====
    AVG((SK_DPD_DEF > 0)::INT)                               AS CC_DPD_DEF_MONTHS_SHARE,
    COUNT(*) FILTER (WHERE SK_DPD_DEF > 0 AND MONTHS_BALANCE >= -12) AS CC_DPD_DEF_MONTHS_12M,
    MAX(SK_DPD_DEF)                                          AS CC_DPD_DEF_MAX

FROM m
GROUP BY SK_ID_CURR
