import duckdb
from sklearn.ensemble import RandomForestClassifier

con = duckdb.connect('data/warehouse.duckdb', read_only=True)

BASE = '''
SELECT step, type, amount, orig, dest, orig_old, orig_new, dest_old, dest_new,
       err_orig, err_dest, hour_of_day,
       CASE WHEN type = 'CASH_OUT' THEN 1 ELSE 0 END AS type_cash_out,
       is_fraud
FROM clean_txn WHERE type IN ('TRANSFER', 'CASH_OUT')
'''
FEATURES = ['amount', 'orig_old', 'orig_new', 'dest_old', 'dest_new',
            'err_orig', 'err_dest', 'hour_of_day', 'type_cash_out']

cut = int(con.execute(
    "SELECT quantile_cont(step, 0.7) FROM clean_txn WHERE type IN ('TRANSFER','CASH_OUT')"
).fetchone()[0])

train = con.execute(f'''
SELECT * FROM ({BASE}) WHERE step <= {cut} AND is_fraud = 1
UNION ALL
SELECT * FROM (
  SELECT * FROM ({BASE}) WHERE step <= {cut} AND is_fraud = 0
  USING SAMPLE reservoir(200000 ROWS) REPEATABLE (42)
)
''').df()
test = con.execute(f'SELECT * FROM ({BASE}) WHERE step > {cut}').df()

model = RandomForestClassifier(
    n_estimators=100, max_depth=12,
    class_weight='balanced_subsample', n_jobs=-1, random_state=42)
model.fit(train[FEATURES], train['is_fraud'])

test['risk_score'] = model.predict_proba(test[FEATURES])[:, 1].round(4)

# Alert queue: everything scored 0.05 or higher, riskiest first, capped at 5000 rows
alerts = (test[test['risk_score'] >= 0.05]
          .sort_values(['risk_score', 'amount'], ascending=False)
          .head(5000).copy())


def band(score):
    if score >= 0.9:
        return 'HIGH'
    if score >= 0.5:
        return 'MEDIUM'
    return 'LOW'


alerts['model_flag'] = alerts['risk_score'].apply(band)
alerts['txn_id'] = 'T' + alerts['step'].astype(str) + '-' + alerts['orig']
alerts = alerts.rename(columns={'is_fraud': 'actual_fraud'})
cols = ['txn_id', 'step', 'type', 'amount', 'orig', 'dest',
        'risk_score', 'model_flag', 'actual_fraud']
alerts[cols].to_csv('outputs/alerts.csv', index=False)

print('alerts exported:', len(alerts))
summary = alerts.groupby('model_flag')['actual_fraud'].agg(['count', 'sum'])
summary.columns = ['alerts', 'actual_fraud_in_band']
print(summary.to_string())
print('total fraud in test period:', int(test['is_fraud'].sum()))