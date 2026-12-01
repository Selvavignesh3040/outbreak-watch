# Outbreak Watch

An early-warning pipeline built on a real, large public-health dataset: the Our World in Data COVID-19 file
(about 98 MB, 429,435 rows, 255 locations, up to August 2024).

For every country and day it answers one question: **will reported cases be at least 1.5x higher 14 days from now?**
The point of the project is not the COVID numbers. It is doing the whole data job properly: SQL feature
engineering at scale, a split by time so the model is tested on the future, honest metrics against a simple baseline,
drift monitoring, and a small API to serve it.

## Quick start

```bash
git clone https://github.com/Selvavignesh3040/outbreak-watch.git
cd outbreak-watch
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                  # 15 tests, uses a small synthetic file, no download needed
python -m outbreak download          # fetches the 98 MB CSV from GitHub
python -m outbreak build             # DuckDB SQL -> data/features.parquet  (about 2 seconds)
python -m outbreak train             # trains, evaluates, saves artifacts/
python -m outbreak monitor           # drift report
python -m outbreak serve             # API on http://127.0.0.1:8000  (docs at /docs)
```

Ask the API about a country on a date:

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"country":"India","date":"2022-01-10"}'
```

## How it works

1. **Build features (DuckDB).** One SQL statement reads the CSV and, per country, computes lagged growth rates
   (7, 14 and 28 days), rolling volatility, share of the previous peak and seasonality. A row only gets a lag value
   when the dates really are 7, 14 or 28 days apart, so gaps in reporting cannot create fake trends. Rows for regions
   such as "World" and days with fewer than 5 cases per million are dropped: 429,435 raw rows become 172,466 scored country-days.
2. **Label.** `surge = 1` if smoothed cases 14 days ahead are at least 1.5x today's. The last 14 days of every series
   have no label, so they never reach training.
3. **Split by date, not at random.** Train up to 2021-06-30, validation up to 2021-12-31, test from 2022-01-01 to
   2024-07-21. A random split would leak the future into training and flatter the model.
4. **Models.** Logistic regression and gradient boosting are compared on the validation set. The alert threshold is
   picked on validation so that at least 80% of surges are caught. The test set is only used once, at the end.
5. **Baseline.** A person's rule of thumb ("cases grew over the last week") is scored the same way, so the model has
   something real to beat.
6. **Monitor.** `outbreak monitor` compares the training period with the most recent year using the population stability
   index (PSI) and flags features that stopped being reported.

## Results (test period 2022-01-01 to 2024-07-21, 81,089 country-days, 18% are surges)

| | AUROC | Avg precision | Recall | Specificity | Precision |
|---|---|---|---|---|---|
| Baseline: 7-day growth rule | 0.676 | 0.278 | 0.77 | 0.50 | 0.25 |
| Gradient boosting | 0.724 | 0.440 | 0.64 | 0.63 | 0.28 |

Validation AUROC was 0.906, so the model got clearly worse on the future. Full numbers, per-continent results and the
calibration table are in `results/metrics.json`.

What I take from this, honestly:

- The model **beats the baseline** on ranking (AUROC 0.72 vs 0.68, average precision 0.44 vs 0.28), but it is a modest
  gain, not a strong predictor.
- **Recall on the test period was 0.64, below the 0.80 target** I set on validation. The threshold chosen on 2021 data
  did not carry over to 2022 onwards.
- **The model is overconfident on the test period.** In the 0.9 to 1.0 bucket it predicts 96% on average but 78% of
  those cases were real surges. Calibration would be the first thing to fix.
- **Why it degrades:** the world changed. Omicron, less testing and changed reporting mean the same growth signal means
  something different after 2021. The drift report backs this up: `cases` and `vaccinated` shifted a lot
  (PSI 0.45 and 8.3), and `stringency_index` and `reproduction_rate` are almost never reported in the last year.
- Performance is uneven by continent. Asia is best (AUROC 0.81), Oceania weakest (0.65).

Ideas I have not done yet: retrain on a rolling window, recalibrate the probabilities (isotonic or Platt),
pick the threshold on a more recent validation period, try other horizons, and add country-level features.

## Layout

```
outbreak/   config.py  data.py (DuckDB SQL)  train.py  evaluate.py  monitor.py  api.py  __main__.py
tests/      pytest, runs on a small synthetic file
results/    metrics.json and drift_report.json from the run above
```

## Data and limits

- Data: Our World in Data, COVID-19 dataset (github.com/owid/covid-19-data, archived August 2024).
  OWID publishes its data under Creative Commons BY. Please cite "Our World in Data (2024), COVID-19 Data" and note that
  data from third-party providers keeps the original providers' terms.
- Case counts depend on how much each country tested and reported, so "surge" here means *reported* surge.
- This is a learning project on historical data. It is **not** a public-health forecast or advice.

## Screenshots

### API Overview
![API overview](screenshots/01-api-overview.webp)

### Prediction Request
![Prediction request](screenshots/02-prediction-request.webp)

### Response Documentation
![Response documentation](screenshots/03-response-docs.webp)

### Validation Schema
![Validation schema](screenshots/04-validation-schema.webp)