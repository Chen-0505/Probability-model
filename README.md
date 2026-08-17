# Probability Model V1

V1 research tooling for estimating the probability that a stock rises over a
future holding window, then validating that probability with walk-forward
backtests.

The current model predicts:

```text
P(future horizon return > target return | current close information)
```

Default target:

```text
future 20-trading-day return > 0%
```

## Features

The V1 model uses six daily-price features:

- stock trailing 20-day return
- stock trailing 60-day return
- stock trailing 20-day realized volatility
- SPY trailing 20-day return
- sector ETF trailing 20-day return
- volume anomaly, defined as `log(current volume / trailing 20-day average volume)`

## Scripts

```text
scripts/download_price_csv.py
scripts/probability_backtest_v1.py
```

`download_price_csv.py` downloads daily CSV files from Yahoo's public chart
endpoint. If Yahoo rate-limits the request, rerun later or provide CSV exports
from another data provider.

`probability_backtest_v1.py` builds samples, trains a pure-Python logistic
regression model, runs a walk-forward backtest, and reports probability metrics.

## Quick Start

Download daily CSV files:

```bash
python3 scripts/download_price_csv.py \
  --symbols MSFT,SPY,QQQ \
  --range 10y \
  --output-dir data
```

Run the V1 backtest:

```bash
python3 scripts/probability_backtest_v1.py \
  --symbol MSFT \
  --sector-etf QQQ \
  --stock-csv data/MSFT.csv \
  --spy-csv data/SPY.csv \
  --sector-csv data/QQQ.csv \
  --signal-threshold 0.80 \
  --output output/msft_probability_backtest_v1_threshold_080.json
```

Test a harder target, such as future 20-day return above 5%:

```bash
python3 scripts/probability_backtest_v1.py \
  --symbol MSFT \
  --sector-etf QQQ \
  --stock-csv data/MSFT.csv \
  --spy-csv data/SPY.csv \
  --sector-csv data/QQQ.csv \
  --target-return 0.05 \
  --signal-threshold 0.60
```

## Output Metrics

Key output fields:

- `baseline_hit_rate`: historical hit rate without using the model.
- `signal_threshold`: probability cutoff for treating a prediction as a signal.
- `signal_rate`: share of walk-forward predictions that pass the threshold.
- `signal_hit_rate`: hit rate only when the model emits a signal.
- `signal_avg_future_return_pct`: average future return after model signals.
- `auc`: ranking quality, where 0.50 is random.
- `brier_score`: probability error; lower is better.
- `log_loss`: probability error that heavily penalizes confident wrong calls.
- `calibration`: compares predicted probability buckets with actual hit rates.

## Notes

This is research tooling only. It does not place trades and does not provide
financial advice.

Generated data and experiment outputs are intentionally ignored by git:

```text
data/
output/
state/
logs/
tmp/
```
