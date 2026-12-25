USE ROLE SYSADMIN;

-- Ensure database and schema usage (if not already owned by CLAIMS_OWNER)
GRANT USAGE ON DATABASE CLAIMS_AI TO ROLE CLAIMS_OWNER;
GRANT USAGE ON SCHEMA CLAIMS_AI.RAW TO ROLE CLAIMS_OWNER;

-- Grant CREATE TABLE on RAW
GRANT CREATE TABLE ON SCHEMA CLAIMS_AI.RAW TO ROLE CLAIMS_OWNER;

-- Optional: ensure future tables created by another role/process are also accessible
GRANT OWNERSHIP ON ALL TABLES IN SCHEMA CLAIMS_AI.RAW TO ROLE CLAIMS_OWNER COPY CURRENT GRANTS;

-- =====================================================================
-- 02_tables_and_data.sql  |  Run as CLAIMS_OWNER
-- Base tables + deterministic synthetic data (200 policies, 600 claims)
-- Pseudo-random values come from ABS(HASH(n, k)) % m, so every row gets a
-- reproducible value (RANDOM(seed) cannot be seeded per row in Snowflake).
-- =====================================================================
USE ROLE CLAIMS_OWNER;
USE WAREHOUSE CLAIMS_WH;
USE DATABASE CLAIMS_AI;
USE SCHEMA RAW;

CREATE OR REPLACE TABLE POLICIES (
  policy_id       NUMBER,
  policy_number   STRING,
  holder_name     STRING,
  holder_email    STRING,
  holder_phone    STRING,
  region          STRING,
  product         STRING,
  coverage_limit  NUMBER(12,2),
  deductible      NUMBER(10,2),
  start_date      DATE,
  end_date        DATE
);

CREATE OR REPLACE TABLE CLAIMS (
  claim_id        STRING,
  policy_id       NUMBER,
  region          STRING,
  loss_type       STRING,
  loss_date       DATE,
  reported_date   DATE,
  status          STRING,
  claimed_amount  NUMBER(12,2),
  approved_amount NUMBER(12,2),
  adjuster        STRING,
  fraud_score     NUMBER(3,2),
  flag_reason     STRING,
  description     STRING
);

CREATE OR REPLACE TABLE PAYMENTS (
  payment_id  STRING,
  claim_id    STRING,
  region      STRING,
  amount      NUMBER(12,2),
  paid_date   DATE,
  payee_name  STRING,
  method      STRING
);

-- ---------------------------------------------------------------------
-- POLICIES: 200 rows
-- ---------------------------------------------------------------------
INSERT INTO POLICIES
WITH base AS (
  SELECT
    n,
    GET(ARRAY_CONSTRUCT('Asha','Rohan','Meera','Vikram','Neha','Arjun','Priya','Karan','Isha','Dev'),
        (ABS(HASH(n, 1)) % 10)::INT)::STRING AS first_name,
    GET(ARRAY_CONSTRUCT('Sharma','Patel','Iyer','Singh','Gupta','Nair','Reddy','Khan','Joshi','Mehta'),
        (ABS(HASH(n, 2)) % 10)::INT)::STRING AS last_name,
    GET(ARRAY_CONSTRUCT('EAST','WEST','NORTH','SOUTH'),
        (ABS(HASH(n, 3)) % 4)::INT)::STRING AS region,
    GET(ARRAY_CONSTRUCT('HOMEOWNERS','HOMEOWNERS','HOMEOWNERS','RENTERS','COMMERCIAL_PROPERTY'),
        (ABS(HASH(n, 4)) % 5)::INT)::STRING AS product,
    (10 + ABS(HASH(n, 5)) % 71) * 10000 AS coverage_limit,
    ABS(HASH(n, 6)) % 601 AS start_offset,
    ABS(HASH(n, 7)) % 1000000000 AS phone_num
  FROM (SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) AS n FROM TABLE(GENERATOR(ROWCOUNT => 200)))
)
SELECT
  n,
  'POL-' || LPAD(n::STRING, 5, '0'),
  first_name || ' ' || last_name,
  LOWER(first_name) || '.' || LOWER(last_name) || n || '@example.com',
  '+91-9' || LPAD(phone_num::STRING, 9, '0'),
  region,
  product,
  coverage_limit,
  ROUND(coverage_limit * 0.01, -2),
  DATEADD(day, -start_offset, CURRENT_DATE()),
  DATEADD(day, 365 - start_offset, CURRENT_DATE())
FROM base;

-- ---------------------------------------------------------------------
-- CLAIMS: 600 rows, region inherited from the policy
-- ---------------------------------------------------------------------
INSERT INTO CLAIMS
WITH g AS (
  SELECT
    n,
    1 + ABS(HASH(n, 101)) % 200 AS pid,
    (ABS(HASH(n, 102)) % 6)::INT   AS lt_idx,
    1 + ABS(HASH(n, 103)) % 365 AS days_ago,
    ABS(HASH(n, 104)) % 26      AS report_lag,
    ABS(HASH(n, 105)) % 100     AS amt_rand,
    (ABS(HASH(n, 106)) % 10)::INT  AS st_idx,
    ABS(HASH(n, 107)) % 100     AS fraud_rand,
    (ABS(HASH(n, 108)) % 4)::INT   AS adj_idx
  FROM (SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) AS n FROM TABLE(GENERATOR(ROWCOUNT => 600)))
),
c AS (
  SELECT
    g.*,
    p.region,
    GET(ARRAY_CONSTRUCT('WATER_DAMAGE','FIRE','THEFT','WIND_STORM','LIABILITY','ELECTRICAL'), g.lt_idx)::STRING AS loss_type,
    GET(ARRAY_CONSTRUCT('OPEN','UNDER_REVIEW','APPROVED','APPROVED','PAID','PAID','PAID','DENIED','CLOSED','CLOSED'), g.st_idx)::STRING AS status,
    (2000 + g.amt_rand * 1200) * IFF(g.fraud_rand > 94, 4, 1) AS claimed_amount,
    ROUND(g.fraud_rand / 100, 2) AS fraud_score,
    DATEADD(day, -g.days_ago, CURRENT_DATE()) AS loss_date
  FROM g
  JOIN POLICIES p ON p.policy_id = g.pid
)
SELECT
  'C-' || (10000 + n),
  pid,
  region,
  loss_type,
  loss_date,
  LEAST(DATEADD(day, report_lag, loss_date), CURRENT_DATE()),
  status,
  claimed_amount,
  IFF(status IN ('APPROVED','PAID'), ROUND(claimed_amount * 0.9, 2), NULL),
  GET(ARRAY_CONSTRUCT('R. Banerjee','S. Kulkarni','T. Fernandes','A. Menon'), adj_idx)::STRING,
  fraud_score,
  IFF(fraud_score >= 0.75,
      IFF(report_lag > 14,
          'Late reporting (>14 days after loss)',
          'Claimed amount exceeds 3x regional average for loss type'),
      NULL),
  loss_type || ' loss reported on policy ' || pid || '.'
FROM c;

-- ---------------------------------------------------------------------
-- PAYMENTS: one payment per PAID claim
-- ---------------------------------------------------------------------
INSERT INTO PAYMENTS
SELECT
  'PAY-' || LPAD(ROW_NUMBER() OVER (ORDER BY c.claim_id)::STRING, 5, '0'),
  c.claim_id,
  c.region,
  c.approved_amount,
  LEAST(DATEADD(day, 10, c.reported_date), CURRENT_DATE()),
  p.holder_name,
  GET(ARRAY_CONSTRUCT('NEFT','CHEQUE','UPI'), (ABS(HASH(c.claim_id)) % 3)::INT)::STRING
FROM CLAIMS c
JOIN POLICIES p ON p.policy_id = c.policy_id
WHERE c.status = 'PAID';

-- ---------------------------------------------------------------------
-- Demo "hero" claim C-10492: EAST, water damage (burst pipe), flagged.
-- Used in the demo question:
--   "Why was claim C-10492 flagged, and does the policy cover a burst pipe?"
-- ---------------------------------------------------------------------
UPDATE CLAIMS
SET policy_id       = (SELECT MIN(policy_id) FROM POLICIES WHERE region = 'EAST' AND product = 'HOMEOWNERS'),
    region          = 'EAST',
    loss_type       = 'WATER_DAMAGE',
    loss_date       = DATEADD(day, -40, CURRENT_DATE()),
    reported_date   = DATEADD(day, -21, CURRENT_DATE()),
    status          = 'UNDER_REVIEW',
    claimed_amount  = 185000.00,
    approved_amount = NULL,
    fraud_score     = 0.87,
    flag_reason     = 'Late reporting (>14 days after loss)',
    description     = 'Kitchen and living room flooding after a burst pipe behind the wall. Reported 19 days after loss.'
WHERE claim_id = 'C-10492';

-- The generated claim may have been PAID before we overwrote it; the hero claim
-- is UNDER_REVIEW, so it must not have a payment.
DELETE FROM PAYMENTS WHERE claim_id = 'C-10492';

-- Sanity checks
SELECT 'POLICIES' AS tbl, COUNT(*) AS n FROM POLICIES
UNION ALL SELECT 'CLAIMS',   COUNT(*) FROM CLAIMS
UNION ALL SELECT 'PAYMENTS', COUNT(*) FROM PAYMENTS;

SELECT region, COUNT(*) AS claims, SUM(IFF(flag_reason IS NOT NULL, 1, 0)) AS flagged
FROM CLAIMS GROUP BY region ORDER BY region;
