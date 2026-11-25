-- previous_app_features.sql
-- Source : previous_application (1 row = 1 earlier application at Home Credit)
-- Output : 1 row per SK_ID_CURR, all columns prefixed PREV_
-- Run    : python src/credit/features.py sql/previous_app_features.sql
--
-- Checked before writing:
--   * DAYS_DECISION is always < 0 -> every previous application happened before the current one.
--   * DAYS_FIRST_DRAWING / FIRST_DUE / LAST_DUE_1ST_VERSION / LAST_DUE / TERMINATION use 365243
--     as a "no date" code (same as DAYS_EMPLOYED) -> NULL.
--   * DAYS_LAST_DUE_1ST_VERSION > 0 is the *planned* end date from the contract, known at decision time.
--   * FLAG_LAST_APPL_PER_CONTRACT = 'N' marks re-submitted duplicates of the same contract
--     (8.5k rows, almost all Refused) -> dropped so one refusal is not counted twice.

WITH p AS (
    SELECT
        SK_ID_CURR,
        NAME_CONTRACT_STATUS,
        NAME_YIELD_GROUP,
        DAYS_DECISION,
        AMT_APPLICATION,
        AMT_CREDIT,
        AMT_ANNUITY,
        CNT_PAYMENT,
        -- tiny negative values -> 0, NULL stays NULL (GREATEST would turn NULL into 0)
        CASE WHEN RATE_DOWN_PAYMENT < 0 THEN 0 ELSE RATE_DOWN_PAYMENT END AS RATE_DOWN_PAYMENT,
        NFLAG_INSURED_ON_APPROVAL,
        NULLIF(DAYS_LAST_DUE_1ST_VERSION, 365243) AS DAYS_LAST_DUE_1ST_VERSION  -- NULLIF(x, v): x = v -> NULL
    FROM previous_application
    WHERE FLAG_LAST_APPL_PER_CONTRACT = 'Y'
)

SELECT
    SK_ID_CURR,

    -- ===== Volume & outcome of earlier applications =====
    COUNT(*)                                                    AS PREV_APP_COUNT,
    COUNT(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved')   AS PREV_APPROVED_COUNT,
    COUNT(*) FILTER (WHERE NAME_CONTRACT_STATUS = 'Refused')    AS PREV_REFUSED_COUNT,
    AVG((NAME_CONTRACT_STATUS = 'Refused')::INT)                AS PREV_REFUSED_SHARE,
    -- many applications in a short time = "credit hunger"
    COUNT(*) FILTER (WHERE DAYS_DECISION >= -365)               AS PREV_APP_COUNT_1Y,

    -- ===== Recency =====
    MAX(DAYS_DECISION)                                          AS PREV_DAYS_DECISION_MAX,
    MAX(DAYS_DECISION) FILTER (WHERE NAME_CONTRACT_STATUS = 'Refused') AS PREV_REFUSED_DAYS_MAX,
    -- furthest planned end date of an approved loan (> 0 = still running at application time)
    MAX(DAYS_LAST_DUE_1ST_VERSION) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved') AS PREV_LAST_DUE_PLANNED_MAX,

    -- ===== Approved loans: size and terms =====
    AVG(AMT_CREDIT)  FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved') AS PREV_APPROVED_CREDIT_MEAN,
    AVG(AMT_ANNUITY) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved') AS PREV_APPROVED_ANNUITY_MEAN,
    AVG(CNT_PAYMENT) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved') AS PREV_APPROVED_TERM_MEAN,
    -- < 1 = got less than requested, > 1 = got more (e.g. insurance added). Ratio of sums.
    SUM(AMT_CREDIT) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved')
        / NULLIF(SUM(AMT_APPLICATION) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved'), 0)
                                                                AS PREV_APPROVED_CREDIT_TO_ASKED,
    AVG(RATE_DOWN_PAYMENT)                                      AS PREV_DOWN_PAYMENT_RATE_MEAN,
    AVG(NFLAG_INSURED_ON_APPROVAL)                              AS PREV_INSURED_SHARE,

    -- ===== Pricing: Home Credit's own earlier risk view =====
    -- 'high' yield = higher interest = Home Credit judged the client riskier back then
    AVG((NAME_YIELD_GROUP = 'high')::INT) FILTER (WHERE NAME_CONTRACT_STATUS = 'Approved') AS PREV_HIGH_YIELD_SHARE

FROM p
GROUP BY SK_ID_CURR
