-- =====================================================================
-- 99_teardown.sql  |  Run as ACCOUNTADMIN when you are done (or pausing the PoC)
-- Cortex Search services keep consuming credits while they exist,
-- so drop or suspend them when you are not working.
-- =====================================================================
USE ROLE ACCOUNTADMIN;

-- Pause only (keeps data): 
-- ALTER CORTEX SEARCH SERVICE CLAIMS_AI.DOCS.POLICY_SEARCH SUSPEND INDEXING;

-- Full cleanup
DROP CORTEX SEARCH SERVICE IF EXISTS CLAIMS_AI.DOCS.POLICY_SEARCH;
DROP DATABASE IF EXISTS CLAIMS_AI;
DROP WAREHOUSE IF EXISTS CLAIMS_WH;
DROP RESOURCE MONITOR IF EXISTS CLAIMS_POC_RM;
DROP ROLE IF EXISTS CLAIMS_ANALYST;
DROP ROLE IF EXISTS CLAIMS_ADJUSTER_WEST;
DROP ROLE IF EXISTS CLAIMS_ADJUSTER_EAST;
DROP ROLE IF EXISTS CLAIMS_OWNER;
