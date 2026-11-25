-- bureau_features.sql
-- Source : bureau (1 row = 1 credit at another lender, reported by the credit bureau)
-- Output : 1 row per SK_ID_CURR, all columns prefixed BUREAU_
-- Run    : python src/credit/features.py sql/bureau_features.sql
--
-- Rules for this file
--   * Only use table `bureau` here. Ratios against application data (e.g. debt / income)
--     are built later in the final merge, so each SQL file stays one source table.
--   * Customers with no bureau rows simply won't appear; the final LEFT JOIN turns them
--     into NULL and COUNT-type features get COALESCE(..., 0) there, not here.

-- A CTE (WITH ... AS) is a named temporary result: clean first, aggregate after.
WITH b AS (
    SELECT
        SK_ID_CURR,
        CREDIT_ACTIVE,
        CREDIT_TYPE,
        DAYS_CREDIT,
        CREDIT_DAY_OVERDUE,
        -- dates older than ~50 years are data errors -> NULL
        CASE WHEN DAYS_CREDIT_ENDDATE < -18262 THEN NULL ELSE DAYS_CREDIT_ENDDATE END AS DAYS_CREDIT_ENDDATE,
        AMT_CREDIT_SUM,
        -- negative debt is impossible -> clip to 0. Not GREATEST(x, 0): in DuckDB it turns NULL into 0.
        CASE WHEN AMT_CREDIT_SUM_DEBT < 0 THEN 0 ELSE AMT_CREDIT_SUM_DEBT END AS AMT_CREDIT_SUM_DEBT,
        AMT_CREDIT_SUM_OVERDUE,
        AMT_CREDIT_MAX_OVERDUE,
        CNT_CREDIT_PROLONG
    FROM bureau
    -- leakage: records updated after the application date carry future information
    WHERE DAYS_CREDIT_UPDATE <= 0
)

SELECT
    SK_ID_CURR,

    -- ===== Volume =====
    COUNT(*)                                              AS BUREAU_LOAN_COUNT,
    COUNT(*) FILTER (WHERE CREDIT_ACTIVE = 'Active')      AS BUREAU_ACTIVE_COUNT,
    AVG((CREDIT_ACTIVE = 'Active')::INT)                  AS BUREAU_ACTIVE_SHARE,
    COUNT(*) FILTER (WHERE CREDIT_ACTIVE IN ('Sold', 'Bad debt')) AS BUREAU_BAD_STATUS_COUNT,
    COUNT(DISTINCT CREDIT_TYPE)                           AS BUREAU_CREDIT_TYPE_NUNIQUE,

    -- ===== Time (days relative to application, negative = past) =====
    MIN(DAYS_CREDIT)                                      AS BUREAU_DAYS_CREDIT_MIN,
    MAX(DAYS_CREDIT)                                      AS BUREAU_DAYS_CREDIT_MAX,
    MAX(DAYS_CREDIT_ENDDATE) FILTER (WHERE CREDIT_ACTIVE = 'Active') AS BUREAU_ACTIVE_ENDDATE_MAX,

    -- ===== Amounts =====
    SUM(AMT_CREDIT_SUM)                                   AS BUREAU_CREDIT_SUM,
    SUM(AMT_CREDIT_SUM_DEBT) FILTER (WHERE CREDIT_ACTIVE = 'Active') AS BUREAU_ACTIVE_DEBT_SUM,
    -- ratio of sums (weighted by loan size), not average of per-loan ratios
    SUM(AMT_CREDIT_SUM_DEBT) FILTER (WHERE CREDIT_ACTIVE = 'Active')
        / NULLIF(SUM(AMT_CREDIT_SUM) FILTER (WHERE CREDIT_ACTIVE = 'Active'), 0)
                                                          AS BUREAU_ACTIVE_DEBT_RATIO,

    -- ===== Delinquency =====
    MAX(CREDIT_DAY_OVERDUE)                               AS BUREAU_OVERDUE_DAYS_MAX,
    COUNT(*) FILTER (WHERE CREDIT_DAY_OVERDUE > 0)        AS BUREAU_OVERDUE_COUNT,
    SUM(AMT_CREDIT_SUM_OVERDUE)                           AS BUREAU_OVERDUE_AMT_SUM,
    MAX(AMT_CREDIT_MAX_OVERDUE)                           AS BUREAU_MAX_OVERDUE_EVER,
    SUM(CNT_CREDIT_PROLONG)                               AS BUREAU_PROLONG_SUM

FROM b
GROUP BY SK_ID_CURR
