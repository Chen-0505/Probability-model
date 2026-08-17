#!/usr/bin/env python3
"""V4 probability model research harness.

V4 focuses on validation quality rather than adding many indicators:
- 5-trading-day sampling
- 20-trading-day horizon
- purged walk-forward training
- absolute and SPY-excess labels
- market regime diagnostics
- probability buckets, calibration, year stability, coefficient stability
- single-ticker and pooled logistic-regression experiments

This is research tooling only. It does not place trades.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import probability_backtest_v1 as base  # noqa: E402


CORE_FEATURES = [
    "r20",
    "r60",
    "r60_vs_spy",
    "r60_vs_sector",
    "extension_vs_ma20",
    "vol20_vs_vol60",
    "drawdown_from_high",
    "volume_zscore",
    "max_daily_drop_20d",
]

REGIME_FEATURES = [
    "spy_bull",
    "spy_high_vol",
    "momentum_x_vol_regime",
    "r60_vs_spy_x_regime",
    "r60_vs_sector_x_regime",
    "extension_vs_ma20_sq",
]


@dataclass(frozen=True)
class V4Sample:
    ticker: str
    date: str
    idx: int
    label_end_idx: int
    label_end_date: str
    core_features: list[float]
    regime_features: list[float]
    label_abs: int
    label_alpha: int
    future_return: float
    future_spy_return: float
    future_excess_return: float
    regime: str


def pct_return(closes: list[float], idx: int, lookback: int) -> float:
    return closes[idx] / closes[idx - lookback] - 1.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: list[float]) -> float:
    return base.stdev(values)


def safe_auc(items: list[dict[str, Any]]) -> float | None:
    auc = base.auc_score(items)
    return round(auc, 4) if auc is not None else None


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return ordered[int(pos)]
    return ordered[low] * (high - pos) + ordered[high] * (pos - low)


def load_chart(data_dir: Path, ticker: str) -> dict[str, Any]:
    return base.load_csv_chart(ticker, data_dir / f"{ticker}.csv")


def build_samples_for_ticker(
    ticker: str,
    sector_etf: str,
    data_dir: Path,
    horizon_days: int,
    target_return: float,
    sample_step: int,
) -> list[V4Sample]:
    stock_rows = load_chart(data_dir, ticker)["rows"]
    spy_rows = load_chart(data_dir, "SPY")["rows"]
    sector_rows = load_chart(data_dir, sector_etf)["rows"]
    stock_by_date = {row["date"]: row for row in stock_rows}
    spy_by_date = {row["date"]: row for row in spy_rows}
    sector_by_date = {row["date"]: row for row in sector_rows}
    dates = [row["date"] for row in stock_rows if row["date"] in spy_by_date and row["date"] in sector_by_date]
    stock = [stock_by_date[date] for date in dates]
    spy = [spy_by_date[date] for date in dates]
    sector = [sector_by_date[date] for date in dates]
    stock_closes = [row["close"] for row in stock]
    spy_closes = [row["close"] for row in spy]
    sector_closes = [row["close"] for row in sector]
    volumes = [row["volume"] for row in stock]
    spy_vol20_series = [0.0] * len(dates)
    for idx in range(20, len(dates)):
        spy_logs = [
            math.log(spy_closes[j] / spy_closes[j - 1])
            for j in range(idx - 19, idx + 1)
            if spy_closes[j] > 0 and spy_closes[j - 1] > 0
        ]
        spy_vol20_series[idx] = stdev(spy_logs) * math.sqrt(252)

    samples: list[V4Sample] = []
    start = 200
    stop = len(dates) - horizon_days
    first_sample_offset = start % sample_step
    for idx in range(start + ((sample_step - first_sample_offset) % sample_step), stop, sample_step):
        daily_logs_20 = [
            math.log(stock_closes[j] / stock_closes[j - 1])
            for j in range(idx - 19, idx + 1)
            if stock_closes[j] > 0 and stock_closes[j - 1] > 0
        ]
        daily_logs_60 = [
            math.log(stock_closes[j] / stock_closes[j - 1])
            for j in range(idx - 59, idx + 1)
            if stock_closes[j] > 0 and stock_closes[j - 1] > 0
        ]
        simple_returns_20 = [
            stock_closes[j] / stock_closes[j - 1] - 1.0
            for j in range(idx - 19, idx + 1)
            if stock_closes[j] > 0 and stock_closes[j - 1] > 0
        ]
        volume_window = volumes[idx - 20 : idx]
        volume_std = stdev(volume_window)
        if volume_std <= 1e-12:
            continue
        price = stock_closes[idx]
        ma20 = mean(stock_closes[idx - 19 : idx + 1])
        high60 = max(stock_closes[idx - 59 : idx + 1])
        vol20 = stdev(daily_logs_20) * math.sqrt(252)
        vol60 = stdev(daily_logs_60) * math.sqrt(252)
        r20 = pct_return(stock_closes, idx, 20)
        r60 = pct_return(stock_closes, idx, 60)
        spy_r60 = pct_return(spy_closes, idx, 60)
        sector_r60 = pct_return(sector_closes, idx, 60)
        extension = price / ma20 - 1.0
        vol_regime = vol20 / vol60 - 1.0 if vol60 > 1e-12 else 0.0
        future_return = stock_closes[idx + horizon_days] / stock_closes[idx] - 1.0
        future_spy_return = spy_closes[idx + horizon_days] / spy_closes[idx] - 1.0
        future_excess = future_return - future_spy_return
        spy_ma200 = mean(spy_closes[idx - 199 : idx + 1])
        spy_bull = 1.0 if spy_closes[idx] > spy_ma200 else 0.0
        prior_spy_vols = [value for value in spy_vol20_series[20:idx] if value > 0]
        spy_vol_median = median(prior_spy_vols) if prior_spy_vols else spy_vol20_series[idx]
        spy_high_vol = 1.0 if spy_vol20_series[idx] > spy_vol_median else 0.0
        regime = ("Bull" if spy_bull else "Bear") + " + " + ("High Vol" if spy_high_vol else "Low Vol")
        core_features = [
            r20,
            r60,
            r60 - spy_r60,
            r60 - sector_r60,
            extension,
            vol_regime,
            price / high60 - 1.0,
            (volumes[idx] - mean(volume_window)) / volume_std,
            min(simple_returns_20) if simple_returns_20 else 0.0,
        ]
        regime_strength = 1.0 if spy_high_vol else 0.0
        regime_features = [
            spy_bull,
            spy_high_vol,
            r60 * vol_regime,
            (r60 - spy_r60) * regime_strength,
            (r60 - sector_r60) * regime_strength,
            extension * extension,
        ]
        samples.append(
            V4Sample(
                ticker=ticker,
                date=dates[idx],
                idx=idx,
                label_end_idx=idx + horizon_days,
                label_end_date=dates[idx + horizon_days],
                core_features=core_features,
                regime_features=regime_features,
                label_abs=1 if future_return > target_return else 0,
                label_alpha=1 if future_excess > target_return else 0,
                future_return=future_return,
                future_spy_return=future_spy_return,
                future_excess_return=future_excess,
                regime=regime,
            )
        )
    return samples


def standardize_train(xs: list[list[float]]) -> tuple[list[float], list[float]]:
    return base.standardize_train(xs)


def apply_standardization(x: list[float], means: list[float], stds: list[float]) -> list[float]:
    return base.apply_standardization(x, means, stds)


def fit_logistic(xs: list[list[float]], ys: list[int], epochs: int, learning_rate: float, l2: float) -> list[float]:
    return base.fit_logistic(xs, ys, epochs, learning_rate, l2)


def predict_logistic(weights: list[float], x: list[float]) -> float:
    return base.predict_logistic(weights, x)


def sample_features(sample: V4Sample, include_regime: bool, tickers: list[str] | None = None) -> list[float]:
    features = list(sample.core_features)
    if include_regime:
        features.extend(sample.regime_features)
    if tickers:
        features.extend(1.0 if sample.ticker == ticker else 0.0 for ticker in tickers)
    return features


def sample_label(sample: V4Sample, label_mode: str) -> int:
    if label_mode == "absolute":
        return sample.label_abs
    if label_mode == "alpha":
        return sample.label_alpha
    raise RuntimeError(f"Unsupported label_mode: {label_mode}")


def purged_train_set(samples: list[V4Sample], test_sample: V4Sample, pooled: bool) -> list[V4Sample]:
    if pooled:
        return [sample for sample in samples if sample.label_end_date < test_sample.date]
    return [sample for sample in samples if sample.idx < test_sample.idx and sample.label_end_idx < test_sample.idx]


def walk_forward_predictions(
    samples: list[V4Sample],
    label_mode: str,
    include_regime: bool,
    min_train_samples: int,
    retrain_every: int,
    epochs: int,
    learning_rate: float,
    l2: float,
    pooled: bool,
    tickers: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    ordered = sorted(samples, key=lambda sample: (sample.date, sample.ticker))
    feature_names = list(CORE_FEATURES)
    if include_regime:
        feature_names.extend(REGIME_FEATURES)
    if tickers:
        feature_names.extend([f"ticker_{ticker}" for ticker in tickers])
    predictions: list[dict[str, Any]] = []
    coefficient_records: list[dict[str, Any]] = []
    model_state: tuple[list[float], list[float], list[float], str] | None = None
    trained_at = -10**9
    for test_pos, sample in enumerate(ordered):
        train = purged_train_set(ordered, sample, pooled)
        if len(train) < min_train_samples:
            continue
        should_train = model_state is None or test_pos - trained_at >= retrain_every
        if should_train:
            xs_raw = [sample_features(item, include_regime, tickers) for item in train]
            means, stds = standardize_train(xs_raw)
            xs = [apply_standardization(x, means, stds) for x in xs_raw]
            ys = [sample_label(item, label_mode) for item in train]
            weights = fit_logistic(xs, ys, epochs=epochs, learning_rate=learning_rate, l2=l2)
            model_state = (weights, means, stds, sample.date)
            trained_at = test_pos
            for name, coefficient in zip(feature_names, weights[1:]):
                coefficient_records.append(
                    {
                        "date": sample.date,
                        "ticker": sample.ticker,
                        "feature": name,
                        "coefficient": coefficient,
                        "train_count": len(train),
                    }
                )
        if model_state is None:
            continue
        weights, means, stds, model_date = model_state
        x = apply_standardization(sample_features(sample, include_regime, tickers), means, stds)
        probability = predict_logistic(weights, x)
        predictions.append(
            {
                "date": sample.date,
                "ticker": sample.ticker,
                "probability": round(probability, 6),
                "label": sample_label(sample, label_mode),
                "future_return": sample.future_return,
                "future_return_pct": round(sample.future_return * 100, 2),
                "future_spy_return": sample.future_spy_return,
                "future_excess_return": sample.future_excess_return,
                "future_excess_return_pct": round(sample.future_excess_return * 100, 2),
                "regime": sample.regime,
                "label_end_date": sample.label_end_date,
                "model_date": model_date,
            }
        )
    return predictions, coefficient_records, feature_names


def log_loss(predictions: list[dict[str, Any]]) -> float | None:
    if not predictions:
        return None
    eps = 1e-12
    return -sum(
        item["label"] * math.log(max(item["probability"], eps))
        + (1 - item["label"]) * math.log(max(1 - item["probability"], eps))
        for item in predictions
    ) / len(predictions)


def brier_score(predictions: list[dict[str, Any]]) -> float | None:
    if not predictions:
        return None
    return sum((item["probability"] - item["label"]) ** 2 for item in predictions) / len(predictions)


def block_bootstrap_auc_ci(
    predictions: list[dict[str, Any]],
    block_size: int,
    n_bootstraps: int,
    seed: int,
) -> dict[str, Any]:
    auc = safe_auc(predictions)
    if auc is None or len(predictions) < block_size or n_bootstraps <= 0:
        return {"auc": auc, "auc_ci_lower": None, "auc_ci_upper": None, "n_bootstraps": 0}
    rng = random.Random(seed)
    blocks = [predictions[start : start + block_size] for start in range(0, len(predictions), block_size)]
    boot_aucs = []
    for _ in range(n_bootstraps):
        sample: list[dict[str, Any]] = []
        while len(sample) < len(predictions):
            sample.extend(rng.choice(blocks))
        sample = sample[: len(predictions)]
        boot_auc = base.auc_score(sample)
        if boot_auc is not None:
            boot_aucs.append(boot_auc)
    return {
        "auc": auc,
        "auc_ci_lower": round(percentile(boot_aucs, 0.025), 4) if boot_aucs else None,
        "auc_ci_upper": round(percentile(boot_aucs, 0.975), 4) if boot_aucs else None,
        "n_bootstraps": len(boot_aucs),
    }


def max_drawdown(equity_curve: list[dict[str, Any]]) -> float:
    peak = 1.0
    worst = 0.0
    for point in equity_curve:
        equity = point["equity"]
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1.0) if peak > 0 else worst
    return worst


def trade_backtest(predictions: list[dict[str, Any]], threshold: float, horizon_days: int) -> dict[str, Any]:
    ordered = sorted(predictions, key=lambda item: (item["ticker"], item["date"]))
    by_ticker: dict[str, list[dict[str, Any]]] = {}
    for item in ordered:
        by_ticker.setdefault(item["ticker"], []).append(item)
    all_trades = []
    for ticker, rows in by_ticker.items():
        position_until = ""
        for item in rows:
            if item["date"] <= position_until:
                continue
            if item["probability"] >= threshold:
                trade_return = item["future_return"]
                position_until = item["label_end_date"]
                trade = {**item, "trade_return": trade_return}
                all_trades.append(trade)
    equity = 1.0
    equity_curve = []
    for item in sorted(all_trades, key=lambda trade: (trade["date"], trade["ticker"])):
        equity *= 1.0 + item["trade_return"]
        equity_curve.append(
            {
                "date": item["date"],
                "ticker": item["ticker"],
                "equity": round(equity, 6),
                "trade_return": item["trade_return"],
            }
        )
    trade_returns = [item["trade_return"] for item in all_trades]
    wins = [value for value in trade_returns if value > 0]
    losses = [value for value in trade_returns if value <= 0]
    total_return = equity - 1.0
    periods = len(all_trades) * horizon_days
    annualized = (equity ** (252 / periods) - 1.0) if periods > 0 and equity > 0 else None
    trade_std = stdev(trade_returns)
    sharpe = (mean(trade_returns) / trade_std * math.sqrt(252 / horizon_days)) if trade_std > 1e-12 else None
    return {
        "method": "deduplicated_20d_hold_by_ticker",
        "threshold": threshold,
        "prediction_count": len(predictions),
        "signal_count": sum(1 for item in predictions if item["probability"] >= threshold),
        "actual_trade_count": len(all_trades),
        "trade_hit_rate": round(sum(item["label"] for item in all_trades) / len(all_trades), 4) if all_trades else None,
        "avg_trade_return_pct": round(mean(trade_returns) * 100, 2) if trade_returns else None,
        "median_trade_return_pct": round(median(trade_returns) * 100, 2) if trade_returns else None,
        "total_return_pct": round(total_return * 100, 2),
        "annualized_return_pct": round(annualized * 100, 2) if annualized is not None else None,
        "sharpe_ratio": round(sharpe, 3) if sharpe is not None else None,
        "max_drawdown_pct": round(max_drawdown(equity_curve) * 100, 2),
        "win_loss_ratio": round(len(wins) / len(losses), 3) if losses else None,
    }


def calibration(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bins = [(0.0, 0.4), (0.4, 0.45), (0.45, 0.5), (0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 1.0)]
    rows = []
    for low, high in bins:
        bucket = [item for item in predictions if low <= item["probability"] < high or (high == 1.0 and item["probability"] == 1.0)]
        if bucket:
            rows.append(summary_row(bucket, f"{low:.2f}-{high:.2f}"))
    return rows


def probability_buckets(predictions: list[dict[str, Any]], bucket_count: int) -> tuple[list[dict[str, Any]], float | None]:
    rows = sorted(predictions, key=lambda item: item["probability"])
    buckets = []
    for idx in range(bucket_count):
        start = len(rows) * idx // bucket_count
        end = len(rows) * (idx + 1) // bucket_count
        bucket = rows[start:end]
        if bucket:
            buckets.append(summary_row(bucket, f"Q{idx + 1}"))
    spread = None
    if len(buckets) >= 2:
        spread = round(buckets[-1]["mean_forward_return_pct"] - buckets[0]["mean_forward_return_pct"], 2)
    return buckets, spread


def summary_row(items: list[dict[str, Any]], name: str) -> dict[str, Any]:
    returns = [item["future_return"] for item in items]
    return {
        "bucket": name,
        "sample_count": len(items),
        "mean_probability": round(mean([item["probability"] for item in items]), 4),
        "actual_hit_rate": round(sum(item["label"] for item in items) / len(items), 4),
        "mean_forward_return_pct": round(mean(returns) * 100, 2),
        "median_forward_return_pct": round(median(returns) * 100, 2),
    }


def grouped_metrics(predictions: list[dict[str, Any]], group_key: str, threshold: float, horizon_days: int) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in predictions:
        groups.setdefault(str(item[group_key]), []).append(item)
    rows = []
    for group, items in sorted(groups.items()):
        row = {
            "group": group,
            "sample_count": len(items),
            "auc": safe_auc(items),
            "brier": round(brier_score(items), 4) if brier_score(items) is not None else None,
            "hit_rate": round(sum(item["label"] for item in items) / len(items), 4),
            "avg_forward_return_pct": round(mean([item["future_return"] for item in items]) * 100, 2),
            "trade_count": trade_backtest(items, threshold, horizon_days)["actual_trade_count"],
        }
        rows.append(row)
    return rows


def coefficient_stability(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_feature: dict[str, list[float]] = {}
    for record in records:
        by_feature.setdefault(record["feature"], []).append(record["coefficient"])
    rows = []
    for feature, values in sorted(by_feature.items()):
        rows.append(
            {
                "feature": feature,
                "fold_count": len(values),
                "mean_coefficient": round(mean(values), 4),
                "median_coefficient": round(median(values), 4),
                "std_coefficient": round(stdev(values), 4),
                "positive_ratio": round(sum(1 for value in values if value > 0) / len(values), 4),
                "negative_ratio": round(sum(1 for value in values if value < 0) / len(values), 4),
            }
        )
    return rows


def summarize_model(
    predictions: list[dict[str, Any]],
    coefficient_records: list[dict[str, Any]],
    threshold: float,
    horizon_days: int,
    block_size: int,
    n_bootstraps: int,
    seed: int,
) -> dict[str, Any]:
    auc_ci = block_bootstrap_auc_ci(predictions, block_size, n_bootstraps, seed)
    buckets, spread = probability_buckets(predictions, 5)
    trade = trade_backtest(predictions, threshold, horizon_days)
    years = grouped_metrics([{**item, "year": item["date"][:4]} for item in predictions], "year", threshold, horizon_days)
    positive_auc_years = [row for row in years if row["auc"] is not None and row["auc"] > 0.5]
    return {
        **auc_ci,
        "brier_score": round(brier_score(predictions), 4) if brier_score(predictions) is not None else None,
        "log_loss": round(log_loss(predictions), 4) if log_loss(predictions) is not None else None,
        "hit_rate": round(sum(item["label"] for item in predictions) / len(predictions), 4) if predictions else None,
        "average_forward_return_pct": round(mean([item["future_return"] for item in predictions]) * 100, 2) if predictions else None,
        "median_forward_return_pct": round(median([item["future_return"] for item in predictions]) * 100, 2) if predictions else None,
        "prediction_count": len(predictions),
        "signal_count": trade["signal_count"],
        "actual_trade_count": trade["actual_trade_count"],
        "q5_q1_return_spread_pct": spread,
        "trade_backtest": trade,
        "calibration": calibration(predictions),
        "probability_buckets": buckets,
        "year_stability": years,
        "positive_auc_year_ratio": round(len(positive_auc_years) / len(years), 4) if years else None,
        "regime_stability": grouped_metrics(predictions, "regime", threshold, horizon_days),
        "coefficient_stability": coefficient_stability(coefficient_records),
    }


def parse_symbols(value: str) -> list[str]:
    return [item.strip().upper() for item in value.split(",") if item.strip()]


def parse_sector_map(value: str, symbols: list[str]) -> dict[str, str]:
    if "=" not in value:
        return {symbol: value.strip().upper() for symbol in symbols}
    mapping = {}
    for item in value.split(","):
        if not item.strip():
            continue
        symbol, sector = item.split("=", 1)
        mapping[symbol.strip().upper()] = sector.strip().upper()
    missing = [symbol for symbol in symbols if symbol not in mapping]
    if missing:
        raise RuntimeError(f"Missing sector ETF mapping for: {', '.join(missing)}")
    return mapping


def run_experiment(args: argparse.Namespace, samples_by_ticker: dict[str, list[V4Sample]], model: dict[str, Any]) -> dict[str, Any]:
    pooled = model["pooled"]
    label_mode = model["label_mode"]
    include_regime = model["include_regime"]
    if pooled:
        samples = [sample for rows in samples_by_ticker.values() for sample in rows]
        tickers = sorted(samples_by_ticker)
        predictions, records, feature_names = walk_forward_predictions(
            samples,
            label_mode,
            include_regime,
            args.min_train_samples * max(1, len(samples_by_ticker) // 2),
            args.retrain_every,
            args.epochs,
            args.learning_rate,
            args.l2,
            pooled=True,
            tickers=tickers,
        )
        return {
            "model": model["name"],
            "label_mode": label_mode,
            "pooled": True,
            "feature_names": feature_names,
            "summary": summarize_model(
                predictions,
                records,
                args.signal_threshold,
                args.horizon_days,
                args.bootstrap_block_size,
                args.bootstrap_count,
                args.seed,
            ),
            "by_ticker": {
                ticker: summarize_model(
                    [item for item in predictions if item["ticker"] == ticker],
                    [record for record in records if record["ticker"] == ticker],
                    args.signal_threshold,
                    args.horizon_days,
                    args.bootstrap_block_size,
                    args.bootstrap_count,
                    args.seed,
                )
                for ticker in sorted(samples_by_ticker)
            },
        }

    by_ticker = {}
    all_predictions = []
    all_records = []
    feature_names = []
    for ticker, samples in sorted(samples_by_ticker.items()):
        predictions, records, feature_names = walk_forward_predictions(
            samples,
            label_mode,
            include_regime,
            args.min_train_samples,
            args.retrain_every,
            args.epochs,
            args.learning_rate,
            args.l2,
            pooled=False,
        )
        all_predictions.extend(predictions)
        all_records.extend(records)
        by_ticker[ticker] = summarize_model(
            predictions,
            records,
            args.signal_threshold,
            args.horizon_days,
            args.bootstrap_block_size,
            args.bootstrap_count,
            args.seed,
        )
    return {
        "model": model["name"],
        "label_mode": label_mode,
        "pooled": False,
        "feature_names": feature_names,
        "summary": summarize_model(
            all_predictions,
            all_records,
            args.signal_threshold,
            args.horizon_days,
            args.bootstrap_block_size,
            args.bootstrap_count,
            args.seed,
        ),
        "by_ticker": by_ticker,
    }


def comparison_row(result: dict[str, Any], ticker: str | None = None) -> dict[str, Any]:
    metrics = result["by_ticker"][ticker] if ticker else result["summary"]
    return {
        "model": result["model"],
        "ticker": ticker or "POOLED",
        "auc": metrics["auc"],
        "auc_95_ci": [metrics["auc_ci_lower"], metrics["auc_ci_upper"]],
        "brier": metrics["brier_score"],
        "q5_q1_return_spread_pct": metrics["q5_q1_return_spread_pct"],
        "sharpe": metrics["trade_backtest"]["sharpe_ratio"],
        "max_drawdown_pct": metrics["trade_backtest"]["max_drawdown_pct"],
        "trades": metrics["actual_trade_count"],
        "predictions": metrics["prediction_count"],
        "signals": metrics["signal_count"],
    }


def compact_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "output_file": report.get("output_file"),
        "definition": report["definition"],
        "comparison": report["comparison"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V4 purged probability-model experiment runner.")
    parser.add_argument("--symbols", default="MSFT,AMZN,AAPL,GOOGL")
    parser.add_argument("--sector-etfs", default="MSFT=QQQ,AMZN=XLY,AAPL=QQQ,GOOGL=QQQ")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--horizon-days", type=int, default=20)
    parser.add_argument("--sample-step", type=int, default=5)
    parser.add_argument("--purge-days", type=int, default=20)
    parser.add_argument("--target-return", type=float, default=0.02)
    parser.add_argument("--signal-threshold", type=float, default=0.60)
    parser.add_argument("--min-train-samples", type=int, default=100)
    parser.add_argument("--retrain-every", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--l2", type=float, default=0.02)
    parser.add_argument("--bootstrap-block-size", type=int, default=20)
    parser.add_argument("--bootstrap-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="output/probability_backtest_v4_report.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    symbols = parse_symbols(args.symbols)
    sector_map = parse_sector_map(args.sector_etfs, symbols)
    data_dir = Path(args.data_dir)
    samples_by_ticker = {
        symbol: build_samples_for_ticker(symbol, sector_map[symbol], data_dir, args.horizon_days, args.target_return, args.sample_step)
        for symbol in symbols
    }
    models = [
        {"name": "V4-A_abs_core", "label_mode": "absolute", "include_regime": False, "pooled": False},
        {"name": "V4-B_alpha_core", "label_mode": "alpha", "include_regime": False, "pooled": False},
        {"name": "V4-C_alpha_regime", "label_mode": "alpha", "include_regime": True, "pooled": False},
        {"name": "V4-D_pooled_alpha", "label_mode": "alpha", "include_regime": False, "pooled": True},
        {"name": "V4-E_pooled_alpha_regime", "label_mode": "alpha", "include_regime": True, "pooled": True},
    ]
    results = [run_experiment(args, samples_by_ticker, model) for model in models]
    comparison = {"POOLED": [comparison_row(result) for result in results]}
    for symbol in symbols:
        comparison[symbol] = [comparison_row(result, symbol) for result in results]
    report = {
        "as_of_utc": base.utc_now_iso(),
        "definition": {
            "symbols": symbols,
            "sector_etfs": sector_map,
            "target_return": args.target_return,
            "horizon_days": args.horizon_days,
            "sample_step": args.sample_step,
            "purge_days": args.purge_days,
            "signal_threshold": args.signal_threshold,
            "bootstrap_block_size": args.bootstrap_block_size,
            "bootstrap_count": args.bootstrap_count,
            "core_features": CORE_FEATURES,
            "regime_features": REGIME_FEATURES,
            "models": models,
            "note": "Purging is implemented by requiring training label_end_date/index to fall before the test observation.",
        },
        "comparison": comparison,
        "results": results,
    }
    if args.output:
        output_path = Path(args.output)
        report["output_file"] = str(output_path)
        base.write_json(output_path, report)
    print(json.dumps(compact_report(report), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
