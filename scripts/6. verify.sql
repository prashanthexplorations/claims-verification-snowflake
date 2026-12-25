-- =====================================================================
-- 06_verify.sql  |  Governance checks. Run each block and compare to "expect".
-- =====================================================================
USE WAREHOUSE CLAIMS_WH;
USE DATABASE CLAIMS_AI;

-- ---- 1. Analyst: ALL regions, PII MASKED --------------------------------
USE ROLE CLAIMS_ANALYST;
SELECT region, COUNT(*) AS claims FROM CURATED.V_CLAIMS GROUP BY region ORDER BY region;
--   expect: 4 regions (EAST, NORTH, SOUTH, WEST)
SELECT claim_id, holder_name, flag_reason FROM CURATED.V_CLAIMS WHERE claim_id = 'C-10492';
--   expect: 1 row, holder_name = ***MASKED***

-- ---- 2. East adjuster: EAST only, PII VISIBLE ---------------------------
USE ROLE CLAIMS_ADJUSTER_EAST;
SELECT region, COUNT(*) AS claims FROM CURATED.V_CLAIMS GROUP BY region;
--   expect: EAST only
SELECT claim_id, holder_name, flag_reason FROM CURATED.V_CLAIMS WHERE claim_id = 'C-10492';
--   expect: 1 row, real holder name, flag_reason = Late reporting (>14 days after loss)

-- ---- 3. West adjuster: WEST only, cannot see the hero claim -------------
USE ROLE CLAIMS_ADJUSTER_WEST;
SELECT region, COUNT(*) AS claims FROM CURATED.V_CLAIMS GROUP BY region;
--   expect: WEST only
SELECT claim_id FROM CURATED.V_CLAIMS WHERE claim_id = 'C-10492';
--   expect: 0 rows

-- ---- 4. App roles must NOT reach the raw tables --------------------------
USE ROLE CLAIMS_ADJUSTER_EAST;
SELECT * FROM RAW.CLAIMS LIMIT 1;
--   expect: error "does not exist or not authorized"

-- ---- 5. RAG retrieval works for an app role ------------------------------
USE ROLE CLAIMS_ADJUSTER_EAST;
SELECT PARSE_JSON(
  SNOWFLAKE.CORTEX.SEARCH_PREVIEW(
    'CLAIMS_AI.DOCS.POLICY_SEARCH',
    '{"query": "when must a claim be escalated to SIU", "columns": ["doc_title","chunk_text"], "limit": 2}'
  )
)['results'] AS results;
--   expect: the Claims Escalation SOP chunk first
