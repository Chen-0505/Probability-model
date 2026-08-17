# Probability Model V1/V2/V3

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

The V3 model uses daily-price, relative-strength, trend-quality, and volatility
features:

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
- price versus MA20 and MA50
- MA20 and MA50 slope
- MA20 above MA50 trend alignment
- drawdown from 20-day and 60-day highs
- extension versus MA20
- 20-day volatility versus 60-day volatility
- max daily drop and gain over the last 20 days
- RSI14

## Scripts

```text
scripts/download_price_csv.py
scripts/feature_diagnostics.py
scripts/probability_backtest_v1.py
scripts/probability_backtest_v2.py
scripts/probability_backtest_v3.py
scripts/probability_backtest_v4.py
```

`download_price_csv.py` downloads daily CSV files from Yahoo's public chart
endpoint. If Yahoo rate-limits the request, rerun later or provide CSV exports
from another data provider.

`probability_backtest_v1.py` builds samples, trains a pure-Python logistic
regression model, runs a walk-forward backtest, and reports probability metrics.
`probability_backtest_v2.py` and `probability_backtest_v3.py` are named
entrypoints that reuse the same implementation for backward compatibility.
`feature_diagnostics.py` ranks features with single-feature AUC, IC, bucket
tests, and optional leave-one-out model tests.
`probability_backtest_v4.py` runs purged walk-forward V4 experiments with
absolute and alpha labels, 5-day sampling, regime diagnostics, block-bootstrap
AUC confidence intervals, probability buckets, coefficient stability, and pooled
models.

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

Run a V3 trend-quality backtest:

```bash
python3 scripts/probability_backtest_v3.py \
  --symbol MSFT \
  --sector-etf QQQ \
  --stock-csv data/MSFT.csv \
  --spy-csv data/SPY.csv \
  --sector-csv data/QQQ.csv \
  --label-mode absolute \
  --target-return 0.02 \
  --signal-threshold 0.60 \
  --thresholds 0.45,0.50,0.55,0.60,0.65 \
  --probability-band 0.55-0.65 \
  --output output/msft_probability_backtest_v3_target_2pct.json
```

Run fast feature diagnostics across multiple stocks:

```bash
python3 scripts/feature_diagnostics.py \
  --symbols MSFT,AMZN,AAPL,GOOGL \
  --sector-etfs MSFT=QQQ,AMZN=XLY,AAPL=QQQ,GOOGL=QQQ \
  --target-return 0.02 \
  --skip-leave-one-out \
  --output output/feature_diagnostics_fast.json
```

Run the slower leave-one-out feature test for one stock:

```bash
python3 scripts/feature_diagnostics.py \
  --symbols MSFT \
  --sector-etfs QQQ \
  --target-return 0.02 \
  --epochs 200 \
  --output output/msft_feature_diagnostics_full.json
```

Run the V4 experiment matrix:

```bash
python3 scripts/probability_backtest_v4.py \
  --symbols MSFT,AMZN,AAPL,GOOGL \
  --sector-etfs MSFT=QQQ,AMZN=XLY,AAPL=QQQ,GOOGL=QQQ \
  --target-return 0.02 \
  --horizon-days 20 \
  --sample-step 5 \
  --signal-threshold 0.60 \
  --epochs 120 \
  --bootstrap-count 100 \
  --output output/probability_backtest_v4_report.json
```

V4 model matrix:

```text
V4-A_abs_core:             absolute-return label, core features
V4-B_alpha_core:           SPY-excess-return label, core features
V4-C_alpha_regime:         alpha label, core + regime/interactions
V4-D_pooled_alpha:         pooled alpha model with ticker intercepts
V4-E_pooled_alpha_regime:  pooled alpha model with ticker intercepts + regime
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
