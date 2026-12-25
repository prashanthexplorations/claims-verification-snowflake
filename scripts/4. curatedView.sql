USE ROLE SYSADMIN;

GRANT USAGE ON DATABASE CLAIMS_AI TO ROLE CLAIMS_OWNER;
GRANT USAGE ON SCHEMA CLAIMS_AI.CURATED TO ROLE CLAIMS_OWNER;
GRANT CREATE VIEW ON SCHEMA CLAIMS_AI.CURATED TO ROLE CLAIMS_OWNER;

-- =====================================================================
-- 04_curated_views.sql  |  Run as CLAIMS_OWNER
-- The semantic layer: the ONLY objects the LLM / MCP data server may query.
-- Column comments double as documentation for text-to-SQL prompts.
-- (Views use ALTER VIEW ... MODIFY COLUMN ... COMMENT; COMMENT ON COLUMN
--  only works for tables.)
-- =====================================================================
USE ROLE CLAIMS_OWNER;
USE WAREHOUSE CLAIMS_WH;
USE DATABASE CLAIMS_AI;
USE SCHEMA CURATED;

CREATE OR REPLACE VIEW V_POLICIES
  COMMENT = 'One row per insurance policy. PII columns are masked for roles without PII access.'
AS
SELECT
  p.policy_number,
  p.holder_name,
  p.holder_email,
  p.holder_phone,
  p.region,
  p.product,
  p.coverage_limit,
  p.deductible,
  p.start_date,
  p.end_date
FROM RAW.POLICIES p;

ALTER VIEW V_POLICIES MODIFY COLUMN policy_number  COMMENT 'Business key, format POL-00001';
ALTER VIEW V_POLICIES MODIFY COLUMN region         COMMENT 'EAST, WEST, NORTH or SOUTH';
ALTER VIEW V_POLICIES MODIFY COLUMN product        COMMENT 'HOMEOWNERS, RENTERS or COMMERCIAL_PROPERTY';
ALTER VIEW V_POLICIES MODIFY COLUMN coverage_limit COMMENT 'Maximum insured amount in INR';
ALTER VIEW V_POLICIES MODIFY COLUMN deductible     COMMENT 'Per-claim deductible in INR';

CREATE OR REPLACE VIEW V_CLAIMS
  COMMENT = 'One row per claim, joined to its policy. Use for claim status, flags, leakage and regional metrics.'
AS
SELECT
  c.claim_id,
  p.policy_number,
  c.region,
  p.product,
  p.holder_name,
  p.holder_email,
  p.holder_phone,
  c.loss_type,
  c.loss_date,
  c.reported_date,
  DATEDIFF(day, c.loss_date, c.reported_date) AS days_to_report,
  c.status,
  c.claimed_amount,
  c.approved_amount,
  c.claimed_amount - COALESCE(c.approved_amount, 0) AS gap_amount,
  c.adjuster,
  c.fraud_score,
  c.flag_reason,
  c.description
FROM RAW.CLAIMS c
JOIN RAW.POLICIES p ON p.policy_id = c.policy_id;

ALTER VIEW V_CLAIMS MODIFY COLUMN claim_id        COMMENT 'Business key, format C-10492';
ALTER VIEW V_CLAIMS MODIFY COLUMN region          COMMENT 'EAST, WEST, NORTH or SOUTH';
ALTER VIEW V_CLAIMS MODIFY COLUMN holder_email    COMMENT 'Policyholder email (masked by role policy)';
ALTER VIEW V_CLAIMS MODIFY COLUMN holder_phone    COMMENT 'Policyholder phone (masked by role policy)';
ALTER VIEW V_CLAIMS MODIFY COLUMN loss_type       COMMENT 'WATER_DAMAGE, FIRE, THEFT, WIND_STORM, LIABILITY or ELECTRICAL';
ALTER VIEW V_CLAIMS MODIFY COLUMN days_to_report  COMMENT 'Days between loss_date and reported_date';
ALTER VIEW V_CLAIMS MODIFY COLUMN status          COMMENT 'OPEN, UNDER_REVIEW, APPROVED, PAID, DENIED or CLOSED';
ALTER VIEW V_CLAIMS MODIFY COLUMN claimed_amount  COMMENT 'Amount requested by the claimant, INR';
ALTER VIEW V_CLAIMS MODIFY COLUMN approved_amount COMMENT 'Amount approved for settlement, INR. NULL until approved';
ALTER VIEW V_CLAIMS MODIFY COLUMN gap_amount      COMMENT 'claimed_amount minus approved_amount; proxy for claim leakage/savings';
ALTER VIEW V_CLAIMS MODIFY COLUMN fraud_score     COMMENT 'Model score 0.00-1.00. 0.75 or higher is auto-flagged';
ALTER VIEW V_CLAIMS MODIFY COLUMN flag_reason     COMMENT 'Why the claim was flagged. NULL when not flagged';

CREATE OR REPLACE VIEW V_PAYMENTS
  COMMENT = 'One row per payment made on a PAID claim.'
AS
SELECT
  pay.payment_id,
  pay.claim_id,
  pay.region,
  pay.amount,
  pay.paid_date,
  pay.payee_name,
  pay.method
FROM RAW.PAYMENTS pay;

ALTER VIEW V_PAYMENTS MODIFY COLUMN amount COMMENT 'Payment amount in INR';
ALTER VIEW V_PAYMENTS MODIFY COLUMN method COMMENT 'NEFT, CHEQUE or UPI';

-- Grants: app roles may read the curated views only
GRANT SELECT ON ALL VIEWS IN SCHEMA CURATED TO ROLE CLAIMS_ADJUSTER_EAST;
GRANT SELECT ON ALL VIEWS IN SCHEMA CURATED TO ROLE CLAIMS_ADJUSTER_WEST;
GRANT SELECT ON ALL VIEWS IN SCHEMA CURATED TO ROLE CLAIMS_ANALYST;
GRANT SELECT ON FUTURE VIEWS IN SCHEMA CURATED TO ROLE CLAIMS_ADJUSTER_EAST;
GRANT SELECT ON FUTURE VIEWS IN SCHEMA CURATED TO ROLE CLAIMS_ADJUSTER_WEST;
GRANT SELECT ON FUTURE VIEWS IN SCHEMA CURATED TO ROLE CLAIMS_ANALYST;
