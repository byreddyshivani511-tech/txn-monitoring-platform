import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitoring', layout='wide')
st.title('Transaction Monitoring Platform')
st.caption('Fraud detection on 6.3 million simulated mobile-money transactions (PaySim). '
           'The data is synthetic, so results are better than real life would be.')

by_type = pd.read_csv('data/processed/fraud_by_type.csv')
hourly = pd.read_csv('data/processed/hourly_summary.csv')
alerts = pd.read_csv('outputs/alerts.csv')
with open('outputs/metrics_full.json') as f:
    m = json.load(f)
with open('outputs/metrics_anomaly.json') as f:
    anomaly = json.load(f)

total = int(by_type['txns'].sum())
fraud = int(by_type['fraud'].sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric('Transactions', f'{total:,}')
c2.metric('Fraud cases', f'{fraud:,}')
c3.metric('Fraud rate', f'{100 * fraud / total:.2f}%')
c4.metric('Model recall (test)', f'{100 * m["model_recall"]:.2f}%')

tab1, tab2, tab3 = st.tabs(['Overview', 'Alerts', 'Model results'])

with tab1:
    st.subheader('Fraud rate by transaction type (%)')
    rate = by_type.assign(fraud_rate_pct=(100 * by_type['fraud'] / by_type['txns']).round(3))
    st.bar_chart(rate.set_index('type')['fraud_rate_pct'])
    st.subheader('Transactions per day')
    st.bar_chart(hourly.groupby('day')['txns'].sum())
    st.subheader('Fraud cases per day')
    st.bar_chart(hourly.groupby('day')['fraud_txns'].sum())

with tab2:
    st.subheader('Ranked alert queue')
    bands = st.multiselect('Risk band', ['HIGH', 'MEDIUM', 'LOW'],
                           default=['HIGH', 'MEDIUM', 'LOW'])
    kinds = sorted(alerts['type'].unique())
    types = st.multiselect('Transaction type', kinds, default=kinds)
    view = alerts[alerts['model_flag'].isin(bands) & alerts['type'].isin(types)]
    st.write(f'{len(view):,} alerts shown')
    st.dataframe(view, height=400)
    st.download_button('Download alerts as CSV', view.to_csv(index=False),
                       'alerts.csv', 'text/csv')
    st.caption('actual_fraud is the answer key from the simulated data, shown only to '
               'measure performance. A real bank would not have it at alert time.')

with tab3:
    st.subheader('Supervised model (Random Forest), tested on the later 30% of the data')
    st.json(m)
    st.subheader('Unsupervised model (Isolation Forest), no fraud labels used')
    st.json(anomaly)