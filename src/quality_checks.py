import json
import os
import sys
import duckdb

con = duckdb.connect()
if os.path.exists('data/warehouse.duckdb'):
    con.execute("ATTACH 'data/warehouse.duckdb' AS wh (READ_ONLY)")
    con.execute('CREATE VIEW clean_txn AS SELECT * FROM wh.clean_txn')
else:  # used later by GitHub Actions, where only the sample exists
    con.execute("CREATE VIEW clean_txn AS SELECT * FROM 'data/processed/txn_sample.parquet'")

TYPES = "('PAYMENT','TRANSFER','CASH_OUT','DEBIT','CASH_IN')"
checks = {
    'has_rows': 'SELECT COUNT(*) > 0 FROM clean_txn',
    'no_null_amount': 'SELECT COUNT(*) = 0 FROM clean_txn WHERE amount IS NULL',
    'no_negative_amount': 'SELECT COUNT(*) = 0 FROM clean_txn WHERE amount < 0',
    'valid_types': f'SELECT COUNT(*) = 0 FROM clean_txn WHERE type NOT IN {TYPES}',
    'fraud_only_transfer_cashout': "SELECT COUNT(*) = 0 FROM clean_txn WHERE is_fraud = 1 AND type NOT IN ('TRANSFER','CASH_OUT')",
    'step_in_range': 'SELECT MIN(step) >= 1 AND MAX(step) <= 743 FROM clean_txn',
}
results = {name: bool(con.execute(sql).fetchone()[0]) for name, sql in checks.items()}

# Information only: share of transfers where the origin balance does not reconcile
mismatch = con.execute("SELECT AVG(CAST(ABS(err_orig) > 0.01 AS INTEGER)) FROM clean_txn WHERE type IN ('TRANSFER','CASH_OUT')").fetchone()[0]
report = {'checks': results, 'origin_balance_mismatch_rate': mismatch}
os.makedirs('docs', exist_ok=True)
with open('docs/data_quality_report.json', 'w') as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
sys.exit(0 if all(results.values()) else 1)