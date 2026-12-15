import duckdb

con = duckdb.connect('data/warehouse.duckdb', read_only=True)
con.execute('''
COPY (
  SELECT type, COUNT(*) AS txns, SUM(is_fraud) AS fraud
  FROM clean_txn GROUP BY type ORDER BY type
) TO 'data/processed/fraud_by_type.csv' (HEADER, DELIMITER ',')
''')
print(open('data/processed/fraud_by_type.csv').read())