-- Each query starts with a "-- name: <file>" line. src/run_sql.py runs them in order
-- and saves each result to dashboard/<file>.csv for Tableau / Power BI.

-- name: fail_rate_by_year
-- How often do routine inspections fail, and is it changing?
SELECT year(inspection_date) AS year,
       count(*)                       AS inspections,
       sum(failed)::INT               AS fails,
       round(avg(failed) * 100, 1)    AS fail_rate_pct
FROM routine
GROUP BY 1
ORDER BY 1;

-- name: fail_rate_by_month
-- Seasonality: summer heat makes cold holding harder.
SELECT month(inspection_date)        AS month,
       count(*)                      AS inspections,
       round(avg(failed) * 100, 1)   AS fail_rate_pct
FROM routine
GROUP BY 1
ORDER BY 1;

-- name: fail_rate_by_zip
-- Where do failures cluster? (zip codes with at least 100 inspections)
SELECT zip,
       count(*)                      AS inspections,
       sum(failed)::INT              AS fails,
       round(avg(failed) * 100, 1)   AS fail_rate_pct,
       round(avg(latitude), 5)       AS lat,
       round(avg(longitude), 5)      AS lon
FROM routine
WHERE zip <> ''
GROUP BY zip
HAVING count(*) >= 100
ORDER BY fail_rate_pct DESC;

-- name: violations_fail_vs_pass
-- Which violations show up far more often in failed inspections?
WITH cited AS (
    SELECT DISTINCT r.inspection_id, r.failed, v.violation_number
    FROM routine r
    JOIN violations v USING (inspection_id)
),
totals AS (
    SELECT failed, count(*) AS n FROM routine GROUP BY failed
)
SELECT c.violation_number,
       round(100.0 * count(*) FILTER (WHERE c.failed = 1) / max(t1.n), 1) AS pct_of_fails,
       round(100.0 * count(*) FILTER (WHERE c.failed = 0) / max(t0.n), 1) AS pct_of_passes
FROM cited c
CROSS JOIN (SELECT n FROM totals WHERE failed = 1) t1
CROSS JOIN (SELECT n FROM totals WHERE failed = 0) t0
GROUP BY c.violation_number
HAVING count(*) >= 200
ORDER BY pct_of_fails - pct_of_passes DESC;

-- name: repeat_offenders
-- Restaurants that failed 3 or more routine inspections since 2019.
SELECT license_no,
       any_value(dba_name)          AS name,
       any_value(address)           AS address,
       count(*)                     AS routine_inspections,
       sum(failed)::INT             AS fails,
       min(inspection_date)         AS first_inspection,
       max(inspection_date)         AS last_inspection
FROM routine
GROUP BY license_no
HAVING sum(failed) >= 3
ORDER BY fails DESC, routine_inspections;

-- name: days_to_fix
-- After a failed inspection, how long until the next passing visit? (window function)
WITH ordered AS (
    SELECT license_no, inspection_date, results,
           lead(inspection_date) OVER w AS next_date,
           lead(results)         OVER w AS next_result
    FROM inspections
    WHERE facility_type_clean = 'restaurant'
      AND results IN ('Pass', 'Pass w/ Conditions', 'Fail')
      AND inspection_date >= DATE '2019-01-01'
      AND license_no > 0
    WINDOW w AS (PARTITION BY license_no ORDER BY inspection_date, inspection_id)
)
SELECT year(inspection_date)                                   AS year,
       count(*)                                                AS fails_with_followup,
       median(date_diff('day', inspection_date, next_date))    AS median_days_to_next_visit,
       round(100.0 * avg((next_result <> 'Fail')::INT), 1)     AS pct_passed_next_visit
FROM ordered
WHERE results = 'Fail' AND next_date IS NOT NULL
GROUP BY 1
ORDER BY 1;

-- name: chain_vs_independent
-- Do chains fail less? A "chain" = same name on 5+ licenses.
WITH chain AS (
    SELECT dba_name, count(DISTINCT license_no) AS locations
    FROM inspections WHERE facility_type_clean = 'restaurant'
    GROUP BY dba_name
)
SELECT CASE WHEN c.locations >= 5 THEN 'chain (5+ locations)' ELSE 'independent' END AS type,
       count(*)                      AS inspections,
       round(avg(r.failed) * 100, 1) AS fail_rate_pct
FROM routine r
JOIN chain c USING (dba_name)
GROUP BY 1;

-- name: complaints_by_year
-- 311 restaurant complaints per year and how many match a known restaurant address.
SELECT year(created_date) AS year,
       count(*)           AS complaints,
       round(100.0 * avg((address_key IN (SELECT address_key FROM inspections
                                         WHERE facility_type_clean = 'restaurant'))::INT), 1)
                          AS pct_matched_to_restaurant
FROM complaints
WHERE created_date >= DATE '2019-01-01'
GROUP BY 1
ORDER BY 1;
