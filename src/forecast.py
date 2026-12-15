import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv('data/processed/hourly_summary.csv')

# Chart that documents the sudden volume changes (used in the README)
daily = df.groupby('day')['txns'].mean()
plt.figure(figsize=(10, 3.5))
plt.bar(daily.index, daily.values, color='steelblue')
plt.axvspan(4.5, 16.5, color='green', alpha=0.15, label='forecast window (days 5-16)')
plt.xlabel('day')
plt.ylabel('avg transactions per hour')
plt.title('Daily volume changes sharply in this simulated data')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/daily_volume.png', dpi=120)
plt.close()

# Forecast inside the stable period only
d = df[(df['day'] >= 5) & (df['day'] <= 16)].copy().reset_index(drop=True)
d['lag24'] = d['txns'].shift(24)  # same hour yesterday
d = d.dropna().reset_index(drop=True)

X = pd.get_dummies(d[['hour_of_day']], columns=['hour_of_day'], dtype=float)
X['lag24'] = d['lag24']
y = d['txns']

train = d['day'] <= 13   # learn from days 6-13
test = d['day'] >= 14    # predict days 14-16

# Baselines
pred_yesterday = d.loc[test, 'lag24']
by_hour = d[train].groupby('hour_of_day')['txns'].mean()
pred_hour_avg = d.loc[test, 'hour_of_day'].map(by_hour)

lin = LinearRegression().fit(X[train], y[train])
pred_lin = lin.predict(X[test])

rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X[train], y[train])
pred_rf = rf.predict(X[test])

avg = float(y[test].mean())

def score(pred):
    mae = float(mean_absolute_error(y[test], pred))
    return {'mae': round(mae, 1),
            'mae_pct_of_avg': round(100 * mae / avg, 1),
            'r2': round(float(r2_score(y[test], pred)), 3)}

metrics = {
    'target': 'transactions per hour',
    'window': 'days 5-16 (stable period)',
    'train_hours': int(train.sum()),
    'test_hours': int(test.sum()),
    'avg_hourly_txns_in_test': round(avg, 1),
    'baseline_same_hour_yesterday': score(pred_yesterday),
    'baseline_hour_of_day_average': score(pred_hour_avg),
    'linear_regression': score(pred_lin),
    'random_forest': score(pred_rf),
}
with open('outputs/metrics_forecast.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))

plt.figure(figsize=(11, 4))
plt.plot(d['step'], y, label='actual', color='black', linewidth=1)
plt.plot(d.loc[test, 'step'], pred_lin, label='linear regression')
plt.plot(d.loc[test, 'step'], pred_rf, label='random forest')
plt.xlabel('hour (step)')
plt.ylabel('transactions per hour')
plt.title('Hourly volume, days 6-16: actual vs predicted (test = days 14-16)')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/forecast.png', dpi=120)