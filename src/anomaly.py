import json
import duckdb
from sklearn.ensemble import IsolationForest

con = duckdb.connect('data/warehouse.duckdb', read_only=True)

BASE = '''
SELECT step, amount, orig_old, orig_new, dest_old, dest_new, err_orig, err_dest,
       hour_of_day, CASE WHEN type = 'CASH_OUT' THEN 1 ELSE 0 END AS type_cash_out,
       is_fraud
FROM clean_txn WHERE type IN ('TRANSFER', 'CASH_OUT')
'''
FEATURES = ['amount', 'orig_old', 'orig_new', 'dest_old', 'dest_new',
            'err_orig', 'err_dest', 'hour_of_day', 'type_cash_out']

cut = int(con.execute(
    "SELECT quantile_cont(step, 0.7) FROM clean_txn WHERE type IN ('TRANSFER','CASH_OUT')"
).fetchone()[0])

# Unlabeled training sample from the earlier period (labels are NOT used to train)
train = con.execute(f'''
SELECT * FROM ({BASE}) WHERE step <= {cut}
USING SAMPLE reservoir(200000 ROWS) REPEATABLE (42)
''').df()
test = con.execute(f'SELECT * FROM ({BASE}) WHERE step > {cut}').df()

iso = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1)
iso.fit(train[FEATURES])
test['anomaly_score'] = -iso.score_samples(test[FEATURES])

k = int(len(test) * 0.01)
top = test.nlargest(k, 'anomaly_score')
base_rate = float(test['is_fraud'].mean())
precision_top = float(top['is_fraud'].mean())

metrics = {
    'evaluated_on': 'full data, later 30% of time',
    'reviewed_transactions_top_1pct': k,
    'fraud_caught_in_top_1pct': round(float(top['is_fraud'].sum() / test['is_fraud'].sum()), 4),
    'precision_in_top_1pct': round(precision_top, 4),
    'base_fraud_rate': round(base_rate, 4),
    'lift_vs_random_review': round(precision_top / base_rate, 1),
}
with open('outputs/metrics_anomaly.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))