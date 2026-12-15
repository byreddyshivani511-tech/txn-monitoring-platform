import json
import duckdb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

con = duckdb.connect('data/warehouse.duckdb', read_only=True)

BASE = '''
SELECT step, amount, orig_old, orig_new, dest_old, dest_new, err_orig, err_dest,
       hour_of_day, CASE WHEN type = 'CASH_OUT' THEN 1 ELSE 0 END AS type_cash_out,
       is_fraud
FROM clean_txn WHERE type IN ('TRANSFER', 'CASH_OUT')
'''
FEATURES = ['amount', 'orig_old', 'orig_new', 'dest_old', 'dest_new',
            'err_orig', 'err_dest', 'hour_of_day', 'type_cash_out']

# Earliest 70% of transactions for training, latest 30% for testing
cut = int(con.execute(
    "SELECT quantile_cont(step, 0.7) FROM clean_txn WHERE type IN ('TRANSFER','CASH_OUT')"
).fetchone()[0])

# Train on all fraud plus 200k normal rows; TEST on the real, untouched distribution
train = con.execute(f'''
SELECT * FROM ({BASE}) WHERE step <= {cut} AND is_fraud = 1
UNION ALL
SELECT * FROM (
  SELECT * FROM ({BASE}) WHERE step <= {cut} AND is_fraud = 0
  USING SAMPLE reservoir(200000 ROWS) REPEATABLE (42)
)
''').df()
test = con.execute(f'SELECT * FROM ({BASE}) WHERE step > {cut}').df()

print('split at step:', cut)
print('train rows:', len(train), '| fraud:', int(train['is_fraud'].sum()))
print('test rows:', len(test), '| fraud:', int(test['is_fraud'].sum()),
      '| fraud rate: %.4f%%' % (100 * test['is_fraud'].mean()))

model = RandomForestClassifier(
    n_estimators=100, max_depth=12,
    class_weight='balanced_subsample', n_jobs=-1, random_state=42)
model.fit(train[FEATURES], train['is_fraud'])

proba = model.predict_proba(test[FEATURES])[:, 1]
pred = (proba >= 0.5).astype(int)

# Simple rule to beat: flag any transaction that empties the sender's account
rule = ((test['orig_new'] == 0) & (test['orig_old'] > 0)).astype(int)

# Review workload: if analysts check only the riskiest 1%, how much fraud is found?
k = max(1, int(len(test) * 0.01))
top = test.assign(score=proba).nlargest(k, 'score')
captured = float(top['is_fraud'].sum() / test['is_fraud'].sum())

metrics = {
    'evaluated_on': 'full data, later 30% of time, real fraud rate',
    'model_pr_auc': round(float(average_precision_score(test['is_fraud'], proba)), 4),
    'model_precision': round(float(precision_score(test['is_fraud'], pred)), 4),
    'model_recall': round(float(recall_score(test['is_fraud'], pred)), 4),
    'fraud_caught_in_top_1pct_reviewed': round(captured, 4),
    'rule_precision': round(float(precision_score(test['is_fraud'], rule)), 4),
    'rule_recall': round(float(recall_score(test['is_fraud'], rule)), 4),
}
with open('outputs/metrics_full.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))