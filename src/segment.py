import duckdb
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

con = duckdb.connect('data/warehouse.duckdb', read_only=True)
acc = con.execute('''
SELECT dest,
       COUNT(*) AS txn_count,
       SUM(amount) AS total_received,
       AVG(amount) AS avg_amount,
       AVG(CASE WHEN type = 'TRANSFER' THEN 1.0 ELSE 0.0 END) AS share_transfer,
       MAX(is_fraud) AS had_fraud
FROM clean_txn
GROUP BY dest
HAVING COUNT(*) >= 3
''').df()
print('accounts with 3+ incoming transactions:', len(acc))

# Amounts are very skewed, so use log values, then put all features on one scale
X = np.column_stack([
    np.log1p(acc['txn_count']),
    np.log1p(acc['total_received']),
    np.log1p(acc['avg_amount']),
    acc['share_transfer'],
])
Xs = StandardScaler().fit_transform(X)

# Try 3 to 6 segments and keep the one with the best silhouette score
best_k, best_score = None, -1
for k in range(3, 7):
    km = KMeans(n_clusters=k, n_init=5, random_state=42).fit(Xs)
    score = silhouette_score(Xs, km.labels_, sample_size=10000, random_state=42)
    print('k =', k, '| silhouette =', round(score, 3))
    if score > best_score:
        best_k, best_score = k, score
print('chosen k:', best_k)

km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(Xs)
acc['segment'] = km.labels_

profile = acc.groupby('segment').agg(
    accounts=('dest', 'count'),
    avg_txn_count=('txn_count', 'mean'),
    avg_total_received=('total_received', 'mean'),
    avg_txn_amount=('avg_amount', 'mean'),
    share_transfer=('share_transfer', 'mean'),
    accounts_with_fraud=('had_fraud', 'sum'),
).round(2)
profile['fraud_account_rate_pct'] = (
    100 * profile['accounts_with_fraud'] / profile['accounts']).round(3)

print(profile.to_string())
profile.to_csv('outputs/segment_profile.csv')
acc.sample(min(20000, len(acc)), random_state=42).to_parquet(
    'data/processed/segments_sample.parquet')