-- Load the cleaned parquet files into DuckDB tables.
-- Run with: python -m src.run_sql   (or: duckdb data/processed/inspections.duckdb < sql/01_schema.sql)

CREATE OR REPLACE TABLE inspections AS
SELECT * FROM read_parquet('data/interim/inspections.parquet');

CREATE OR REPLACE TABLE violations AS
SELECT * FROM read_parquet('data/interim/violations.parquet');

CREATE OR REPLACE TABLE complaints AS
SELECT * FROM read_parquet('data/interim/complaints.parquet')
WHERE NOT is_duplicate AND NOT is_canceled;

-- Routine restaurant inspections since 2019: the population the model scores.
CREATE OR REPLACE VIEW routine AS
SELECT *,
       (results = 'Fail')::INT AS failed
FROM inspections
WHERE facility_type_clean = 'restaurant'
  AND inspection_type_clean = 'canvass'
  AND results IN ('Pass', 'Pass w/ Conditions', 'Fail')
  AND inspection_date >= DATE '2019-01-01'
  AND license_no > 0;   -- license 0 is a placeholder used for many unrelated places
