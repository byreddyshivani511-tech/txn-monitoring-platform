import json
import duckdb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

df = duckdb.sql('''
SELECT * FROM 'data/processed/txn_sample.parquet'
WHERE type IN ('TRANSFER', 'CASH_OUT')
''').df()

df['type_cash_out'] = (df['type'] == 'CASH_OUT').astype(int)
FEATURES = ['amount', 'orig_old', 'orig_new', 'dest_old', 'dest_new',
            'err_orig', 'err_dest', 'hour_of_day', 'type_cash_out']

# Time-based split: learn from early hours, test on later hours
train = df[df['step'] <= 600]
test = df[df['step'] > 600]
print('train rows:', len(train), '| fraud:', int(train['is_fraud'].sum()))
print('test rows:', len(test), '| fraud:', int(test['is_fraud'].sum()))

model = RandomForestClassifier(
    n_estimators=100, max_depth=12,
    class_weight='balanced_subsample', n_jobs=-1, random_state=42)
model.fit(train[FEATURES], train['is_fraud'])

proba = model.predict_proba(test[FEATURES])[:, 1]
pred = (proba >= 0.5).astype(int)

# Lift: if analysts only review the top 1% riskiest transactions, how much fraud is caught?
k = max(1, int(len(test) * 0.01))
top = test.assign(score=proba).nlargest(k, 'score')
captured = float(top['is_fraud'].sum() / test['is_fraud'].sum())

metrics = {
    'evaluated_on': 'sample (fraud rate is inflated here)',
    'pr_auc': round(float(average_precision_score(test['is_fraud'], proba)), 4),
    'precision_at_0.5': round(float(precision_score(test['is_fraud'], pred)), 4),
    'recall_at_0.5': round(float(recall_score(test['is_fraud'], pred)), 4),
    'fraud_caught_in_top_1pct': round(captured, 4),
}
importances = dict(sorted(zip(FEATURES, model.feature_importances_.round(4).tolist()),
                          key=lambda x: -x[1]))
metrics['feature_importances'] = importances

with open('outputs/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))