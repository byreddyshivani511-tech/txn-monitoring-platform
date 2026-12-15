import json
import duckdb
from flaml import AutoML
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

cut = int(con.execute(
    "SELECT quantile_cont(step, 0.7) FROM clean_txn WHERE type IN ('TRANSFER','CASH_OUT')"
).fetchone()[0])

# Same split as the hand-built Random Forest, so the comparison is fair
train = con.execute(f'''
SELECT * FROM ({BASE}) WHERE step <= {cut} AND is_fraud = 1
UNION ALL
SELECT * FROM (
  SELECT * FROM ({BASE}) WHERE step <= {cut} AND is_fraud = 0
  USING SAMPLE reservoir(200000 ROWS) REPEATABLE (42)
)
''').df()
test = con.execute(f'SELECT * FROM ({BASE}) WHERE step > {cut}').df()

automl = AutoML()
automl.fit(
    X_train=train[FEATURES], y_train=train['is_fraud'],
    task='classification', metric='ap',
    time_budget=180, estimator_list=['lgbm', 'xgboost', 'rf', 'extra_tree'],
    seed=42, verbose=1)

proba = automl.predict_proba(test[FEATURES])[:, 1]
pred = (proba >= 0.5).astype(int)

with open('outputs/metrics_full.json') as f:
    rf = json.load(f)

result = {
    'automl_best_model': str(automl.best_estimator),
    'automl_pr_auc': round(float(average_precision_score(test['is_fraud'], proba)), 4),
    'automl_precision': round(float(precision_score(test['is_fraud'], pred)), 4),
    'automl_recall': round(float(recall_score(test['is_fraud'], pred)), 4),
    'handbuilt_rf_pr_auc': rf['model_pr_auc'],
    'handbuilt_rf_precision': rf['model_precision'],
    'handbuilt_rf_recall': rf['model_recall'],
}
with open('outputs/metrics_automl.json', 'w') as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))