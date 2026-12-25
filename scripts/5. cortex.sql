USE ROLE SYSADMIN;

GRANT USAGE ON DATABASE CLAIMS_AI TO ROLE CLAIMS_OWNER;
GRANT USAGE ON SCHEMA CLAIMS_AI.DOCS TO ROLE CLAIMS_OWNER;

-- Required by 05_docs_and_cortex_search.sql in DOCS
-- default snowflake-arctic-embed-m-v1.5
GRANT CREATE TABLE ON SCHEMA CLAIMS_AI.DOCS TO ROLE CLAIMS_OWNER;
GRANT CREATE CORTEX SEARCH SERVICE ON SCHEMA CLAIMS_AI.DOCS TO ROLE CLAIMS_OWNER; 

-- =====================================================================
-- 05_docs_and_cortex_search.sql  |  Run as CLAIMS_OWNER
-- Seed document chunks and create the Cortex Search service (the RAG index).
-- In the full build, the ingestion runner writes DOC_CHUNKS from PDFs.
-- These chunks are original, fictional sample content.
-- =====================================================================
USE ROLE CLAIMS_OWNER;
USE WAREHOUSE CLAIMS_WH;
USE DATABASE CLAIMS_AI;
USE SCHEMA DOCS;

CREATE OR REPLACE TABLE DOC_CHUNKS (
  chunk_id        STRING,
  doc_id          STRING,
  doc_title       STRING,
  doc_type        STRING,   -- POLICY_WORDING | SOP | DATA_POLICY
  version         STRING,
  sensitivity_tag STRING,   -- PUBLIC | INTERNAL | CONFIDENTIAL
  chunk_index     NUMBER,
  chunk_text      STRING
);

ALTER TABLE DOC_CHUNKS SET CHANGE_TRACKING = TRUE;

INSERT INTO DOC_CHUNKS VALUES
('HO-3.2-001','HO-WORDING','Homeowners Policy Wording','POLICY_WORDING','3.2','PUBLIC',1,
 'Covered perils. We cover sudden and accidental physical loss or damage to the insured dwelling caused by fire, lightning, storm, theft, and the sudden and accidental discharge of water from plumbing, heating or air conditioning systems.'),
('HO-3.2-002','HO-WORDING','Homeowners Policy Wording','POLICY_WORDING','3.2','PUBLIC',2,
 'Water damage. Damage caused by a burst pipe is covered when the discharge of water is sudden and accidental. Damage resulting from gradual leakage, seepage, or repeated discharge over a period of 14 days or more, or from failure to maintain the plumbing system, is excluded. The cost of repairing the burst pipe itself is not covered, but resulting damage to the dwelling and its contents is covered.'),
('HO-3.2-003','HO-WORDING','Homeowners Policy Wording','POLICY_WORDING','3.2','PUBLIC',3,
 'Duties after a loss. You must report any loss within 72 hours where reasonably possible and take reasonable steps to protect the property from further damage. Late notice may reduce or defeat a claim where it prejudices our ability to investigate the loss.'),
('HO-3.2-004','HO-WORDING','Homeowners Policy Wording','POLICY_WORDING','3.2','PUBLIC',4,
 'Deductible and limits. A per-claim deductible applies as shown in the policy schedule. Our total liability for any one loss will not exceed the coverage limit shown in the policy schedule.'),
('SOP-ESC-001','SOP-CLAIMS-ESCALATION','Claims Escalation SOP','SOP','1.4','INTERNAL',1,
 'Escalate to the Special Investigations Unit (SIU) when the fraud score is 0.75 or higher, or when a claim is reported more than 14 days after the date of loss. The adjuster must record the escalation reason in the claim file within one business day.'),
('SOP-ESC-002','SOP-CLAIMS-ESCALATION','Claims Escalation SOP','SOP','1.4','INTERNAL',2,
 'Claims where the claimed amount is more than three times the regional average for the same loss type require senior adjuster approval before any payment is released.'),
('SOP-ESC-003','SOP-CLAIMS-ESCALATION','Claims Escalation SOP','SOP','1.4','INTERNAL',3,
 'Payments above INR 50,000 require two-person approval. An adjuster must never approve a payment on a claim they handled alone.'),
('SOP-FRD-001','SOP-FRAUD-INDICATORS','Fraud Indicators Guide','SOP','2.0','INTERNAL',1,
 'Common fraud indicators include late reporting, claimed amounts far above regional norms, recent increases in coverage limit, inconsistent descriptions of the loss, and repeated claims on the same policy within twelve months.'),
('SOP-FRD-002','SOP-FRAUD-INDICATORS','Fraud Indicators Guide','SOP','2.0','INTERNAL',2,
 'For water damage claims the adjuster must obtain a plumber report identifying the source and cause of the discharge, dated photographs of the damage, and moisture readings taken by a qualified assessor. Missing evidence must be requested in writing before a decision is made.'),
('DAT-PII-001','DATA-HANDLING','Claimant Data Handling Policy','DATA_POLICY','1.1','CONFIDENTIAL',1,
 'Claimant names, emails and phone numbers are personal data. They may be viewed only by adjusters assigned to the claimant region. Analysts must work with masked values and must not attempt to re-identify claimants.');

-- Cortex Search service: managed hybrid (vector + keyword) retrieval
CREATE OR REPLACE CORTEX SEARCH SERVICE POLICY_SEARCH
  ON chunk_text
  ATTRIBUTES doc_id, doc_title, doc_type, version, sensitivity_tag
  WAREHOUSE = CLAIMS_WH
  TARGET_LAG = '1 hour'
  AS (
    SELECT chunk_id, chunk_text, doc_id, doc_title, doc_type, version, sensitivity_tag
    FROM DOCS.DOC_CHUNKS
  );

GRANT USAGE ON CORTEX SEARCH SERVICE DOCS.POLICY_SEARCH TO ROLE CLAIMS_ADJUSTER_EAST;
GRANT USAGE ON CORTEX SEARCH SERVICE DOCS.POLICY_SEARCH TO ROLE CLAIMS_ADJUSTER_WEST;
GRANT USAGE ON CORTEX SEARCH SERVICE DOCS.POLICY_SEARCH TO ROLE CLAIMS_ANALYST;

-- Smoke test (may take a minute after creation while the index builds)
SHOW CORTEX SEARCH SERVICES IN SCHEMA DOCS;

SELECT PARSE_JSON(
  SNOWFLAKE.CORTEX.SEARCH_PREVIEW(
    'CLAIMS_AI.DOCS.POLICY_SEARCH',
    '{"query": "is a burst pipe covered", "columns": ["doc_title","chunk_text"], "limit": 3}'
  )
)['results'] AS results;
