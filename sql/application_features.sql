-- application_features.sql
-- Source : application_train (1 row = 1 current application, holds TARGET)
-- Output : all original columns (cleaned) + derived ratios, 1 row per SK_ID_CURR
-- Run    : python src/credit/features.py sql/application_features.sql
--
-- Sensitive columns (CODE_GENDER, DAYS_BIRTH) are KEPT here for the fairness analysis.
-- They are removed from the model input later (configs/config.yaml -> data.sensitive_cols).

SELECT
    -- * REPLACE (...) = keep every column but swap in a cleaned version of a few
    * REPLACE (
        NULLIF(DAYS_EMPLOYED, 365243) AS DAYS_EMPLOYED,   -- 365243 = "not employed" code (EDA: 99.96% pensioners)
        NULLIF(CODE_GENDER, 'XNA')    AS CODE_GENDER      -- 2-4 rows with unknown gender
    ),

    -- keep the information carried by the anomaly as its own flag
    (DAYS_EMPLOYED = 365243)::INT                         AS DAYS_EMPLOYED_ANOM,

    -- ===== Affordability ratios (EDA: credit/income is non-linear, so leave the shape to the model) =====
    AMT_CREDIT  / NULLIF(AMT_INCOME_TOTAL, 0)             AS CREDIT_INCOME_RATIO,
    AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0)             AS ANNUITY_INCOME_RATIO,
    -- yearly payment / loan size ~ 1 / loan term in years
    AMT_ANNUITY / NULLIF(AMT_CREDIT, 0)                   AS ANNUITY_CREDIT_RATIO,
    -- > 1 = borrowing more than the goods price (e.g. insurance or fees financed)
    AMT_CREDIT  / NULLIF(AMT_GOODS_PRICE, 0)              AS CREDIT_GOODS_RATIO,
    AMT_INCOME_TOTAL / NULLIF(CNT_FAM_MEMBERS, 0)         AS INCOME_PER_FAMILY_MEMBER

FROM application_train
