# Transaction Monitoring Platform

Finding fraud in 6.3 million simulated mobile-money transactions, from raw data to a live app.

**Live app:** https://txn-monitoring-platform.streamlit.app/
**Dashboard:** https://datastudio.google.com/s/ipJYIRy82bg

*Built by Shivani Byreddy (https://www.linkedin.com/in/byreddy-shivani). Python, SQL, DuckDB, scikit-learn, R, Streamlit.*

---

## 1. What is this project? (in simple words)

Imagine a bank that handles millions of money transfers every month. A tiny number of them are fraud. Checking every transaction by hand is impossible, so analysts need a system that:

1. cleans and checks the data,
2. finds the suspicious transactions automatically,
3. gives analysts a short ranked list to review,
4. shows the results to managers in charts.

This project builds that whole chain. It uses **PaySim**, a public dataset of simulated mobile-money transactions where we already know which ones are fraud. Using it lets me practise on realistic data without any private customer information.

**Important:** the data is synthetic. Real bank data is messier, so real-life results would be lower than the numbers shown here.

---

## 2. Results at a glance

| Question | Answer |
|---|---|
| How many transactions? | 6,362,620 |
| How many are fraud? | 8,213 (0.13%) |
| Which transaction types have fraud? | Only TRANSFER (4,097) and CASH_OUT (4,116) |
| Fraud rate: TRANSFER vs CASH_OUT | 0.769% vs 0.184%, so TRANSFER is about 4 times riskier |
| Best model (Random Forest), tested on later data | Precision 99.8%, recall 99.96% |
| A simple rule ("flag accounts that were emptied") | Precision only 1.2% (almost all alarms are false) |
| If analysts review only the top 1% of model scores | They find 100% of the fraud in the test period |
| Isolation Forest (no fraud labels used) | Finds fraud 20 times better than random picking |

---

## 3. How it works, step by step

**Step 1: Load and clean the data (`src/etl.py`)**
The raw file is 471 MB, which is too big for Excel. The script reads it into **DuckDB** (a fast database that runs on one computer), renames the columns, and adds new columns: `hour_of_day`, and two balance checks (`err_orig`, `err_dest`) that test whether the sender and receiver balances add up after a transaction. It then saves a small sample file and a summary file that the charts use.

**Step 2: Check the data quality (`src/quality_checks.py`)**
Before using data, I test it: no missing amounts, no negative amounts, only known transaction types, fraud only in TRANSFER and CASH_OUT, and time steps in the expected range. If a check fails, the script stops. I also measured that about 90% of transfers have balances that do not add up exactly. This is a quirk of the simulator, so I recorded it as a limitation instead of hiding it.

**Step 3: Find fraud with a supervised model (`src/train_fraud.py`, `src/train_fraud_full.py`)**
A **Random Forest** is a set of decision trees that vote on each transaction. "Supervised" means it learns from examples that are already labelled fraud or not fraud.
- I trained it on earlier transactions and tested it on later ones, because a real system predicts the future from the past.
- My first test used a small sample and gave a perfect score. That looked suspicious, because the test set was tiny and half of it was fraud. So I retested on the full later 30% of the data (818,514 transactions, fraud rate 0.56%). That is the result in the table above.
- I did not use plain **accuracy**. A model that says "no fraud" every time is already 99.87% accurate and catches nothing.
- **Precision** means: of the transactions the model flags, how many are really fraud. **Recall** means: of all real fraud, how much the model catches.

**Step 4: Find unusual transactions without labels (`src/anomaly.py`)**
An **Isolation Forest** is told nothing about fraud. It only looks for transactions that are different from the rest. This matters because a new type of fraud has no labels yet. Reviewing its riskiest 1% (8,185 transactions) found 20.3% of all fraud, which is 20 times better than random.

**Step 5: Group accounts by behaviour (`src/segment.py`)**
**KMeans** is a method that groups similar items together. Almost every sending account in this dataset appears only once, so grouping senders makes no sense. I grouped the 382,604 receiving accounts that appear three or more times. The best number of groups was 3 (silhouette score 0.38, meaning moderately separated groups).

| Group | Accounts | What they look like | Accounts that received fraud |
|---|---|---|---|
| Low-activity receivers | 191,362 | few, small transactions | 0.63% |
| High-volume receivers | 133,304 | many transactions, large totals | 1.74% |
| Large-ticket transfer receivers | 57,938 | few but large, transfer-heavy | 2.11% |

Fraud was not used to build the groups. It was only used afterwards to compare them.

**Step 6: Forecast transaction volume (`src/forecast.py`)**
The volume in this dataset jumps suddenly between periods (busy on days 0 to 1 and 5 to 16, quiet on the other days), so I forecast only the steady days 5 to 16. I compared four methods on days 14 to 16:

| Method | Average error as a share of volume |
|---|---|
| Average for each hour of the day | 8.3% (best) |
| Linear Regression | 8.4% |
| Random Forest | 10.5% |
| Same hour yesterday | 10.8% |

The simplest method won. With only 192 hours of training data, a complicated model had no advantage, so I would use the simple one in practice.

**Step 7: Make the analyst's to-do list (`src/export_alerts.py`)**
This scores every transaction in the test period and keeps the 5,000 riskiest as a ranked queue with HIGH, MEDIUM and LOW bands.

| Band | Alerts | Real fraud in the band |
|---|---|---|
| HIGH | 4,542 | 4,542 |
| MEDIUM | 36 | 26 |
| LOW | 422 | 2 |

All 4,570 frauds in the test period are inside this queue of 5,000 alerts (about 0.6% of 818,514 transactions). The `actual_fraud` column is the answer key from the simulation. A real bank would not have it, so it is only kept to measure performance.

**Step 8: Try AutoML (`src/automl_compare.py`)**
**AutoML** tries many models automatically and picks the best. I used FLAML, which is free. It chose LightGBM and matched my Random Forest (precision 1.0, recall 99.72%). This is not DataRobot (a paid product), but it is the same idea.

**Step 9: Repeat key analysis in R (`notebooks/r_analysis.ipynb`)**
A chart of hourly volume, a regression showing that hour of day explains about 97% of volume in the steady period, and chi-square tests confirming that fraud rates differ by transaction type.

**Step 10: Reports for different audiences**
- `excel/alerts_report.xlsx`: an Excel workbook with colour-coded risk bands and a summary sheet. It is generated by Python (`src/make_excel_report.py`).
- Dashboard (link at the top): two pages of charts for managers.
- Live app (link at the top): filters, a download button and the model results.

---

## 4. Where everything is

| Folder or file | What it holds |
|---|---|
| `src/` | All the Python scripts, in the order above |
| `data/processed/` | Small cleaned files (the 471 MB original is not stored on GitHub) |
| `outputs/` | Model results (JSON files), the alert queue (`alerts.csv`), segment profile, charts |
| `notebooks/` | The R analysis |
| `excel/` | The Excel report |
| `docs/` | The data quality report |
| `app/streamlit_app.py` | The live app |
| `requirements.txt` | The Python packages the app needs |

---

## 5. How to run it yourself

1. Download the dataset **Synthetic Financial Datasets For Fraud Detection** (PaySim) from Kaggle and put the CSV in `data/raw/`.
2. Install the packages: `pip install pandas duckdb pyarrow scikit-learn matplotlib streamlit xgboost flaml xlsxwriter`
3. Run the scripts in this order: `python src/etl.py`, then `python src/quality_checks.py`, `python src/train_fraud_full.py`, `python src/anomaly.py`, `python src/segment.py`, `python src/forecast.py`, `python src/export_alerts.py`, `python src/automl_compare.py`.
4. Start the app: `streamlit run app/streamlit_app.py`

---

## 6. Limitations (please read)

- **The data is simulated.** Scores near 100% are mostly caused by balance patterns the simulator creates. Real data would give lower scores.
- **Volume changes abruptly** in this dataset, so the forecast covers only the steady days 5 to 16, and the test window is just 72 hours.
- **The R regression score** (97%) describes the pattern in the data it was fitted on. It is not a forecast accuracy.
- **Not included:** Excel VBA macros and a Power BI dashboard. The Excel report is built with Python, and the dashboard is built in Google Data Studio.

---

## 7. What I learned

- Test on realistic data, and be suspicious of a perfect score.
- Compare every model against a simple baseline. Sometimes the simple one wins.
- Choose the metric to fit the problem (precision and recall, not accuracy, for rare events).
- Explain limitations openly.