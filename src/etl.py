import pathlib
import duckdb

RAW = 'data/raw/PS_20174392719_1491204439457_log.csv'
pathlib.Path('data/processed').mkdir(parents=True, exist_ok=True)
con = duckdb.connect('data/warehouse.duckdb')

con.execute(f'''
CREATE OR REPLACE TABLE clean_txn AS
SELECT
  step,
  (step - 1) // 24 AS day,
  (step - 1) % 24 AS hour_of_day,
  type,
  amount,
  nameOrig AS orig,
  oldbalanceOrg AS orig_old,
  newbalanceOrig AS orig_new,
  nameDest AS dest,
  oldbalanceDest AS dest_old,
  newbalanceDest AS dest_new,
  ROUND(newbalanceOrig + amount - oldbalanceOrg, 2) AS err_orig,
  ROUND(oldbalanceDest + amount - newbalanceDest, 2) AS err_dest,
  CAST(isFraud AS INTEGER) AS is_fraud
FROM read_csv_auto('{RAW}')
WHERE amount IS NOT NULL
''')

# Small sample for the app and GitHub: all fraud rows plus 300k normal rows
con.execute('''
COPY (
  SELECT * FROM clean_txn WHERE is_fraud = 1
  UNION ALL
  SELECT * FROM (
    SELECT * FROM clean_txn WHERE is_fraud = 0
    USING SAMPLE reservoir(300000 ROWS) REPEATABLE (42)
  )
) TO 'data/processed/txn_sample.parquet' (FORMAT PARQUET)
''')

# Hourly summary for forecasting, R and the dashboard
con.execute('''
COPY (
  SELECT step, day, hour_of_day, COUNT(*) AS txns,
         ROUND(SUM(amount)) AS total_amount, SUM(is_fraud) AS fraud_txns
  FROM clean_txn GROUP BY step, day, hour_of_day ORDER BY step
) TO 'data/processed/hourly_summary.csv' (HEADER, DELIMITER ',')
''')
print('rows loaded:', con.execute('SELECT COUNT(*) FROM clean_txn').fetchone()[0])