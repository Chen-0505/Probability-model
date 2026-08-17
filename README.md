# Probability Model V1/V2

Research tooling for estimating the probability that a stock clears a future
return or benchmark-relative event, then validating that probability with
walk-forward backtests.

The model predicts:

```text
P(future event is true | current close information)
```

Supported label modes:

```text
absolute:          future stock return > target return
outperform-spy:    future stock return - SPY return > target return
outperform-sector: future stock return - sector ETF return > target return
outperform-both:   stock beats both SPY and sector ETF by target return
```

## Features

The V2 model uses ten daily-price features:

- stock trailing 20-day return
- stock trailing 60-day return
- stock trailing 20-day realized volatility
- SPY trailing 20-day return
- sector ETF trailing 20-day return
- volume anomaly, defined as `log(current volume / trailing 20-day average volume)`
- stock 20-day return minus SPY 20-day return
- stock 20-day return minus sector ETF 20-day return
- stock 60-day return minus SPY 60-day return
- stock 60-day return minus sector ETF 60-day return

## Scripts

```text
scripts/download_price_csv.py
scripts/probability_backtest_v1.py
scripts/probability_backtest_v2.py
```

`download_price_csv.py` downloads daily CSV files from Yahoo's public chart
endpoint. If Yahoo rate-limits the request, rerun later or provide CSV exports
from another data provider.

`probability_backtest_v1.py` builds samples, trains a pure-Python logistic
regression model, runs a walk-forward backtest, and reports probability metrics.
`probability_backtest_v2.py` is a V2-named entrypoint that reuses the same
implementation for backward compatibility.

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

Run a V2 benchmark-relative backtest:

```bash
python3 scripts/probability_backtest_v2.py \
  --symbol MSFT \
  --sector-etf QQQ \
  --stock-csv data/MSFT.csv \
  --spy-csv data/SPY.csv \
  --sector-csv data/QQQ.csv \
  --label-mode outperform-both \
  --signal-threshold 0.80 \
  --thresholds 0.75,0.80,0.85 \
  --probability-band 0.80-0.90 \
  --output output/msft_probability_backtest_v2.json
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
- `threshold_scan`: one-run comparison across multiple probability thresholds.
- `probability_band`: optional interval rule such as `0.80-0.90`.
- `all_avg_excess_vs_spy_pct`: average future excess return versus SPY.
- `all_avg_excess_vs_sector_pct`: average future excess return versus sector ETF.
- `strategy.total_return_pct`: non-overlapping strategy return from model signals.
- `strategy.max_drawdown_pct`: maximum drawdown of the strategy equity curve.
- `strategy.equity_curve`: full curve in the output JSON file when `--output` is used.

When `--output` is provided, the full JSON file keeps the complete equity
curve. The terminal printout is compacted and shows only the number of curve
points plus the last five points.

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
