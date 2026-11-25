-- installments_features.sql
-- Source : installments_payments (1 row = 1 payment towards 1 installment of an earlier Home Credit loan)
-- Output : 1 row per SK_ID_CURR, all columns prefixed INST_
-- Run    : python src/credit/features.py sql/installments_features.sql
--
-- Checked before writing:
--   * DAYS_INSTALMENT and DAYS_ENTRY_PAYMENT are always < 0 -> all due dates and payments
--     happened before the current application, no leakage.
--   * One installment = (SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER).
--     641k installments were paid in several rows (partial payments); within an installment
--     DAYS_INSTALMENT and AMT_INSTALMENT never vary -> safe to take MAX of them.
--   * 0.02% rows have no payment (DAYS_ENTRY_PAYMENT / AMT_PAYMENT NULL) = never paid.
--   * Grouping goes straight to SK_ID_CURR (it is 100% valid here), not through
--     previous_application, which misses 9% of these SK_ID_PREV.

-- Level 1: one row per installment (sum the partial payments first)
WITH per_inst AS (
    SELECT
        SK_ID_CURR,
        MAX(DAYS_INSTALMENT)     AS due_day,
        MAX(AMT_INSTALMENT)      AS amt_due,
        SUM(AMT_PAYMENT)         AS amt_paid,        -- NULL if never paid
        MAX(DAYS_ENTRY_PAYMENT)  AS last_pay_day     -- day the installment was finally covered
    FROM installments_payments
    GROUP BY SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER
),

-- Per-installment behaviour
inst AS (
    SELECT
        SK_ID_CURR,
        due_day,
        amt_due,
        amt_paid,
        last_pay_day - due_day                         AS days_late,    -- > 0 late, < 0 early, NULL never paid
        (last_pay_day > due_day)::INT                  AS is_late,
        (COALESCE(amt_paid, 0) < amt_due)::INT         AS is_underpaid  -- unpaid counts as underpaid
    FROM per_inst
)

-- Level 2: one row per customer
SELECT
    SK_ID_CURR,
    COUNT(*)                                            AS INST_COUNT,

    -- ===== Lateness =====
    AVG(is_late)                                        AS INST_LATE_SHARE,
    COUNT(*) FILTER (WHERE days_late > 30)              AS INST_LATE_30D_COUNT,
    MAX(days_late)                                      AS INST_DAYS_LATE_MAX,
    -- average delay of late installments only (how bad it is when they are late)
    AVG(days_late) FILTER (WHERE days_late > 0)         AS INST_DAYS_LATE_MEAN_WHEN_LATE,
    AVG(is_late) FILTER (WHERE due_day >= -365)         AS INST_LATE_SHARE_1Y,

    -- ===== Amount paid =====
    AVG(is_underpaid)                                   AS INST_UNDERPAID_SHARE,
    COUNT(*) FILTER (WHERE amt_paid IS NULL)            AS INST_UNPAID_COUNT,
    -- total paid / total due, ratio of sums (> 1 possible with early repayment)
    SUM(amt_paid) / NULLIF(SUM(amt_due), 0)             AS INST_PAID_TO_DUE_RATIO,

    -- ===== Recency =====
    MAX(due_day)                                        AS INST_LAST_DUE_DAY

FROM inst
GROUP BY SK_ID_CURR
