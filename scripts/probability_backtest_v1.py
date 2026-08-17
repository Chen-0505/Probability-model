#!/usr/bin/env python3
"""V1/V2/V3 probability model and walk-forward backtest for a single stock.

The model predicts:
  P(future event is true | current close information)

Features:
- stock 20-day return
- stock 60-day return
- stock 20-day realized volatility
- SPY 20-day return
- sector ETF 20-day return
- volume anomaly
- stock 20-day relative strength versus SPY
- stock 20-day relative strength versus sector ETF
- stock 60-day relative strength versus SPY
- stock 60-day relative strength versus sector ETF
- price versus moving averages
- moving-average slopes and trend alignment
- drawdown from recent highs and extension versus MA20
- volatility regime and recent max daily move features
- RSI14

This is research tooling only. It does not place trades.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote


FEATURES = [
    "stock_r20",
    "stock_r60",
    "stock_vol20",
    "spy_r20",
    "sector_r20",
    "volume_anomaly",
    "r20_vs_spy",
    "r20_vs_sector",
    "r60_vs_spy",
    "r60_vs_sector",
    "price_vs_ma20",
    "price_vs_ma50",
    "ma20_slope_5",
    "ma50_slope_10",
    "ma20_above_ma50",
    "drawdown_from_20d_high",
    "drawdown_from_60d_high",
    "extension_vs_ma20",
    "vol20_vs_vol60",
    "max_daily_drop_20d",
    "max_daily_gain_20d",
    "rsi14",
]


@dataclass(frozen=True)
class Sample:
    date: str
    features: list[float]
    label: int
    future_return: float
    future_spy_return: float
    future_sector_return: float


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)


def run_curl_json(url: str) -> dict[str, Any]:
    cmd = [
        "curl",
        "-sS",
        "--fail",
        "--connect-timeout",
        "10",
        "--max-time",
        "30",
        "-A",
        "Mozilla/5.0",
        url,
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[:240] or f"curl failed for {url}")
    return json.loads(completed.stdout)


def run_curl_text(url: str) -> str:
    cmd = [
        "curl",
        "-sS",
        "--fail",
        "--connect-timeout",
        "10",
        "--max-time",
        "30",
        "-A",
        "Mozilla/5.0",
        url,
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[:240] or f"curl failed for {url}")
    return completed.stdout


def fetch_yahoo_chart(symbol: str, range_: str) -> dict[str, Any]:
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{quote(symbol)}?range={quote(range_)}&interval=1d&includePrePost=false"
    )
    data = run_curl_json(url)
    result = data["chart"]["result"][0]
    quote_data = result["indicators"]["quote"][0]
    rows = []
    for ts, close, volume in zip(
        result["timestamp"],
        quote_data["close"],
        quote_data["volume"],
    ):
        if close is None or volume is None:
            continue
        rows.append(
            {
                "date": datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat(),
                "close": float(close),
                "volume": float(volume),
            }
        )
    if not rows:
        raise RuntimeError(f"Yahoo returned no rows for {symbol}")
    return {"symbol": symbol, "source": "yahoo", "rows": rows}


def fetch_stooq_chart(symbol: str) -> dict[str, Any]:
    stooq_symbol = f"{symbol.lower()}.us"
    url = f"https://stooq.com/q/d/l/?s={quote(stooq_symbol)}&i=d"
    text = run_curl_text(url)
    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    if not first_line.startswith("Date,"):
        raise RuntimeError(f"Stooq did not return CSV for {symbol}: {first_line[:120]}")
    rows = []
    for line in [line.strip() for line in text.splitlines() if line.strip()][1:]:
        parts = line.split(",")
        if len(parts) < 6 or parts[4].lower() == "null":
            continue
        rows.append({"date": parts[0], "close": float(parts[4]), "volume": float(parts[5])})
    if not rows:
        raise RuntimeError(f"Stooq returned no rows for {symbol}")
    return {"symbol": symbol, "source": "stooq", "rows": rows}


def fetch_chart(symbol: str, range_: str, cache: dict[str, Any], refresh: bool) -> dict[str, Any]:
    symbol = symbol.upper()
    if not refresh and symbol in cache and cache[symbol].get("rows"):
        return cache[symbol]
    try:
        chart = fetch_yahoo_chart(symbol, range_)
    except Exception:
        chart = fetch_stooq_chart(symbol)
    cache[symbol] = {**chart, "cached_at_utc": utc_now_iso()}
    return cache[symbol]


def load_csv_chart(symbol: str, path: Path) -> dict[str, Any]:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        lower_to_name = {name.lower(): name for name in (reader.fieldnames or [])}
        date_key = lower_to_name.get("date")
        close_key = lower_to_name.get("close") or lower_to_name.get("adj close") or lower_to_name.get("adj_close")
        volume_key = lower_to_name.get("volume")
        if not date_key or not close_key or not volume_key:
            raise RuntimeError(f"{path} must contain Date, Close, and Volume columns")
        for raw in reader:
            date = str(raw[date_key]).strip()[:10]
            close_text = str(raw[close_key]).strip().replace(",", "")
            volume_text = str(raw[volume_key]).strip().replace(",", "")
            if not date or not close_text or not volume_text:
                continue
            rows.append({"date": date, "close": float(close_text), "volume": float(volume_text)})
    rows.sort(key=lambda row: row["date"])
    if not rows:
        raise RuntimeError(f"{path} contains no usable rows")
    return {"symbol": symbol.upper(), "source": f"csv:{path}", "rows": rows}


def pct_return(closes: list[float], idx: int, lookback: int) -> float:
    return closes[idx] / closes[idx - lookback] - 1.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = sum(values) / len(values)
    var = sum((value - avg) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(max(0.0, var))


def rsi(closes: list[float], idx: int, lookback: int = 14) -> float:
    gains = []
    losses = []
    for j in range(idx - lookback + 1, idx + 1):
        change = closes[j] / closes[j - 1] - 1.0
        if change >= 0:
            gains.append(change)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(abs(change))
    avg_gain = mean(gains)
    avg_loss = mean(losses)
    if avg_loss <= 1e-12:
        return 1.0
    rs = avg_gain / avg_loss
    return 1.0 - (1.0 / (1.0 + rs))


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def standardize_train(xs: list[list[float]]) -> tuple[list[float], list[float]]:
    cols = len(xs[0])
    means = [sum(row[i] for row in xs) / len(xs) for i in range(cols)]
    stds = []
    for i in range(cols):
        std = stdev([row[i] for row in xs])
        stds.append(std if std > 1e-12 else 1.0)
    return means, stds


def apply_standardization(x: list[float], means: list[float], stds: list[float]) -> list[float]:
    return [(value - means[i]) / stds[i] for i, value in enumerate(x)]


def fit_logistic(xs: list[list[float]], ys: list[int], epochs: int, learning_rate: float, l2: float) -> list[float]:
    weights = [0.0] * (len(xs[0]) + 1)
    n = len(xs)
    for _ in range(epochs):
        grads = [0.0] * len(weights)
        for x, y in zip(xs, ys):
            z = weights[0] + sum(weights[i + 1] * x[i] for i in range(len(x)))
            pred = sigmoid(z)
            err = pred - y
            grads[0] += err
            for i, value in enumerate(x):
                grads[i + 1] += err * value
        for i in range(len(weights)):
            penalty = l2 * weights[i] if i > 0 else 0.0
            weights[i] -= learning_rate * ((grads[i] / n) + penalty)
    return weights


def predict_logistic(weights: list[float], x: list[float]) -> float:
    return sigmoid(weights[0] + sum(weights[i + 1] * x[i] for i in range(len(x))))


def build_samples(
    stock_rows: list[dict[str, Any]],
    spy_rows: list[dict[str, Any]],
    sector_rows: list[dict[str, Any]],
    horizon_days: int,
    target_return: float,
    label_mode: str,
) -> list[Sample]:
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
    samples = []
    start = 60
    stop = len(dates) - horizon_days
    for idx in range(start, stop):
        daily_returns_20 = [
            math.log(stock_closes[j] / stock_closes[j - 1])
            for j in range(idx - 19, idx + 1)
            if stock_closes[j] > 0 and stock_closes[j - 1] > 0
        ]
        daily_returns_60 = [
            math.log(stock_closes[j] / stock_closes[j - 1])
            for j in range(idx - 59, idx + 1)
            if stock_closes[j] > 0 and stock_closes[j - 1] > 0
        ]
        avg_volume20 = sum(volumes[idx - 20 : idx]) / 20
        if avg_volume20 <= 0:
            continue
        future_return = stock_closes[idx + horizon_days] / stock_closes[idx] - 1.0
        future_spy_return = spy_closes[idx + horizon_days] / spy_closes[idx] - 1.0
        future_sector_return = sector_closes[idx + horizon_days] / sector_closes[idx] - 1.0
        stock_r20 = pct_return(stock_closes, idx, 20)
        stock_r60 = pct_return(stock_closes, idx, 60)
        spy_r20 = pct_return(spy_closes, idx, 20)
        spy_r60 = pct_return(spy_closes, idx, 60)
        sector_r20 = pct_return(sector_closes, idx, 20)
        sector_r60 = pct_return(sector_closes, idx, 60)
        price = stock_closes[idx]
        ma20 = mean(stock_closes[idx - 19 : idx + 1])
        ma50 = mean(stock_closes[idx - 49 : idx + 1])
        ma20_prev5 = mean(stock_closes[idx - 24 : idx - 4])
        ma50_prev10 = mean(stock_closes[idx - 59 : idx - 9])
        high20 = max(stock_closes[idx - 19 : idx + 1])
        high60 = max(stock_closes[idx - 59 : idx + 1])
        simple_returns_20 = [
            stock_closes[j] / stock_closes[j - 1] - 1.0
            for j in range(idx - 19, idx + 1)
            if stock_closes[j] > 0 and stock_closes[j - 1] > 0
        ]
        vol20 = stdev(daily_returns_20) * math.sqrt(252)
        vol60 = stdev(daily_returns_60) * math.sqrt(252)
        if label_mode == "absolute":
            label = 1 if future_return > target_return else 0
        elif label_mode == "outperform-spy":
            label = 1 if future_return - future_spy_return > target_return else 0
        elif label_mode == "outperform-sector":
            label = 1 if future_return - future_sector_return > target_return else 0
        elif label_mode == "outperform-both":
            label = 1 if min(future_return - future_spy_return, future_return - future_sector_return) > target_return else 0
        else:
            raise RuntimeError(f"Unsupported label_mode: {label_mode}")
        features = [
            stock_r20,
            stock_r60,
            vol20,
            spy_r20,
            sector_r20,
            math.log(max(volumes[idx], 1.0) / avg_volume20),
            stock_r20 - spy_r20,
            stock_r20 - sector_r20,
            stock_r60 - spy_r60,
            stock_r60 - sector_r60,
            price / ma20 - 1.0,
            price / ma50 - 1.0,
            ma20 / ma20_prev5 - 1.0,
            ma50 / ma50_prev10 - 1.0,
            1.0 if ma20 > ma50 else 0.0,
            price / high20 - 1.0,
            price / high60 - 1.0,
            abs(price / ma20 - 1.0),
            vol20 / vol60 - 1.0 if vol60 > 1e-12 else 0.0,
            min(simple_returns_20) if simple_returns_20 else 0.0,
            max(simple_returns_20) if simple_returns_20 else 0.0,
            rsi(stock_closes, idx),
        ]
        samples.append(
            Sample(
                date=dates[idx],
                features=features,
                label=label,
                future_return=future_return,
                future_spy_return=future_spy_return,
                future_sector_return=future_sector_return,
            )
        )
    return samples


def auc_score(items: list[dict[str, Any]]) -> float | None:
    positives = [item for item in items if item["label"] == 1]
    negatives = [item for item in items if item["label"] == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos["probability"] > neg["probability"]:
                wins += 1.0
            elif pos["probability"] == neg["probability"]:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def max_drawdown(equity_curve: list[dict[str, Any]]) -> float:
    peak = 1.0
    worst = 0.0
    for point in equity_curve:
        equity = point["equity"]
        peak = max(peak, equity)
        if peak > 0:
            worst = min(worst, equity / peak - 1.0)
    return worst


def signal_summary(
    predictions: list[dict[str, Any]],
    signal_fn: Any,
    rule_name: str,
    horizon_days: int,
    include_curve: bool,
) -> dict[str, Any]:
    signals = [item for item in predictions if signal_fn(item["probability"])]
    equity = 1.0
    equity_curve = []
    trades = []
    idx = 0
    while idx < len(predictions):
        item = predictions[idx]
        if signal_fn(item["probability"]):
            trade_return = item["future_return"]
            equity *= 1.0 + trade_return
            trades.append(item)
            equity_curve.append(
                {
                    "date": item["date"],
                    "equity": round(equity, 6),
                    "trade_return_pct": round(trade_return * 100, 2),
                    "probability": item["probability"],
                    "label": item["label"],
                }
            )
            idx += horizon_days
        else:
            equity_curve.append(
                {
                    "date": item["date"],
                    "equity": round(equity, 6),
                    "trade_return_pct": 0.0,
                    "probability": item["probability"],
                    "label": item["label"],
                }
            )
            idx += 1

    strategy = {
        "method": "non_overlapping_horizon_trades",
        "horizon_days": horizon_days,
        "trade_count": len(trades),
        "trade_hit_rate": round(sum(item["label"] for item in trades) / len(trades), 4) if trades else None,
        "total_return_pct": round((equity - 1.0) * 100, 2),
        "max_drawdown_pct": round(max_drawdown(equity_curve) * 100, 2),
        "avg_trade_return_pct": round(sum(item["future_return"] for item in trades) / len(trades) * 100, 2) if trades else None,
    }
    if include_curve:
        strategy["equity_curve"] = equity_curve

    return {
        "rule": rule_name,
        "signal_count": len(signals),
        "signal_rate": round(len(signals) / len(predictions), 4),
        "signal_hit_rate": round(sum(item["label"] for item in signals) / len(signals), 4) if signals else None,
        "signal_avg_future_return_pct": round(sum(item["future_return"] for item in signals) / len(signals) * 100, 2) if signals else None,
        "signal_avg_excess_vs_spy_pct": round(sum(item["future_excess_vs_spy"] for item in signals) / len(signals) * 100, 2) if signals else None,
        "signal_avg_excess_vs_sector_pct": round(sum(item["future_excess_vs_sector"] for item in signals) / len(signals) * 100, 2) if signals else None,
        "strategy": strategy,
    }


def summarize_predictions(
    predictions: list[dict[str, Any]],
    signal_threshold: float,
    horizon_days: int,
    thresholds: list[float],
    probability_band: tuple[float, float] | None,
) -> dict[str, Any]:
    eps = 1e-12
    log_loss = -sum(
        item["label"] * math.log(max(item["probability"], eps))
        + (1 - item["label"]) * math.log(max(1 - item["probability"], eps))
        for item in predictions
    ) / len(predictions)
    brier = sum((item["probability"] - item["label"]) ** 2 for item in predictions) / len(predictions)
    baseline_hit_rate = sum(item["label"] for item in predictions) / len(predictions)
    calibration = []
    for low in [i / 10 for i in range(10)]:
        high = low + 0.1
        bucket = [item for item in predictions if low <= item["probability"] < high or (high == 1.0 and item["probability"] == 1.0)]
        if bucket:
            calibration.append(
                {
                    "bucket": f"{low:.1f}-{high:.1f}",
                    "count": len(bucket),
                    "avg_probability": round(sum(item["probability"] for item in bucket) / len(bucket), 4),
                    "actual_hit_rate": round(sum(item["label"] for item in bucket) / len(bucket), 4),
                    "avg_future_return_pct": round(sum(item["future_return"] for item in bucket) / len(bucket) * 100, 2),
                }
            )
    threshold_scan = [
        signal_summary(
            predictions,
            signal_fn=lambda probability, threshold=threshold: probability >= threshold,
            rule_name=f"probability >= {threshold:.4f}",
            horizon_days=horizon_days,
            include_curve=False,
        )
        for threshold in thresholds
    ]
    band_summary = None
    if probability_band:
        low, high = probability_band
        band_summary = signal_summary(
            predictions,
            signal_fn=lambda probability: low <= probability <= high,
            rule_name=f"{low:.4f} <= probability <= {high:.4f}",
            horizon_days=horizon_days,
            include_curve=True,
        )

    primary = signal_summary(
        predictions,
        signal_fn=lambda probability: probability >= signal_threshold,
        rule_name=f"probability >= {signal_threshold:.4f}",
        horizon_days=horizon_days,
        include_curve=True,
    )
    return {
        "samples": len(predictions),
        "baseline_hit_rate": round(baseline_hit_rate, 4),
        "log_loss": round(log_loss, 4),
        "brier_score": round(brier, 4),
        "auc": round(auc_score(predictions), 4) if auc_score(predictions) is not None else None,
        "signal_threshold": signal_threshold,
        "all_avg_future_return_pct": round(sum(item["future_return"] for item in predictions) / len(predictions) * 100, 2),
        "all_avg_excess_vs_spy_pct": round(sum(item["future_excess_vs_spy"] for item in predictions) / len(predictions) * 100, 2),
        "all_avg_excess_vs_sector_pct": round(sum(item["future_excess_vs_sector"] for item in predictions) / len(predictions) * 100, 2),
        **{key: value for key, value in primary.items() if key != "rule"},
        "threshold_scan": threshold_scan,
        "probability_band": band_summary,
        "calibration": calibration,
    }


def walk_forward(
    samples: list[Sample],
    min_train_samples: int,
    retrain_every: int,
    epochs: int,
    learning_rate: float,
    l2: float,
) -> list[dict[str, Any]]:
    predictions = []
    model_state: tuple[list[float], list[float], list[float]] | None = None
    for idx in range(min_train_samples, len(samples)):
        should_train = model_state is None or (idx - min_train_samples) % retrain_every == 0
        if should_train:
            train = samples[:idx]
            means, stds = standardize_train([sample.features for sample in train])
            xs = [apply_standardization(sample.features, means, stds) for sample in train]
            ys = [sample.label for sample in train]
            weights = fit_logistic(xs, ys, epochs=epochs, learning_rate=learning_rate, l2=l2)
            model_state = (weights, means, stds)
        weights, means, stds = model_state
        sample = samples[idx]
        probability = predict_logistic(weights, apply_standardization(sample.features, means, stds))
        predictions.append(
            {
                "date": sample.date,
                "probability": round(probability, 6),
                "label": sample.label,
                "future_return": sample.future_return,
                "future_return_pct": round(sample.future_return * 100, 2),
                "future_spy_return": sample.future_spy_return,
                "future_spy_return_pct": round(sample.future_spy_return * 100, 2),
                "future_sector_return": sample.future_sector_return,
                "future_sector_return_pct": round(sample.future_sector_return * 100, 2),
                "future_excess_vs_spy": sample.future_return - sample.future_spy_return,
                "future_excess_vs_spy_pct": round((sample.future_return - sample.future_spy_return) * 100, 2),
                "future_excess_vs_sector": sample.future_return - sample.future_sector_return,
                "future_excess_vs_sector_pct": round((sample.future_return - sample.future_sector_return) * 100, 2),
                "features": {name: round(value, 6) for name, value in zip(FEATURES, sample.features)},
            }
        )
    return predictions


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_probability_band(value: str | None) -> tuple[float, float] | None:
    if not value:
        return None
    if "-" not in value:
        raise RuntimeError("--probability-band must look like 0.80-0.90")
    low_text, high_text = value.split("-", 1)
    low = float(low_text.strip())
    high = float(high_text.strip())
    if not 0 <= low <= high <= 1:
        raise RuntimeError("--probability-band must satisfy 0 <= low <= high <= 1")
    return low, high


def compact_for_stdout(value: Any) -> Any:
    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            if key == "equity_curve" and isinstance(item, list):
                compact["equity_curve_points"] = len(item)
                compact["equity_curve_tail"] = item[-5:]
            else:
                compact[key] = compact_for_stdout(item)
        return compact
    if isinstance(value, list):
        return [compact_for_stdout(item) for item in value]
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V1/V2/V3 stock probability model backtest.")
    parser.add_argument("--symbol", required=True, help="Stock ticker, e.g. MSFT.")
    parser.add_argument("--sector-etf", required=True, help="Sector ETF ticker, e.g. QQQ, SMH, XLF.")
    parser.add_argument("--range", default="10y", help="Yahoo range, e.g. 5y, 10y, max. Default: 10y.")
    parser.add_argument("--horizon-days", type=int, default=20)
    parser.add_argument("--target-return", type=float, default=0.0, help="Future return threshold as decimal. 0.05 means +5%%.")
    parser.add_argument(
        "--label-mode",
        choices=["absolute", "outperform-spy", "outperform-sector", "outperform-both"],
        default="absolute",
        help="Label definition. Benchmark-relative mode can use outperform-both.",
    )
    parser.add_argument("--min-train-samples", type=int, default=504, help="About two trading years by default.")
    parser.add_argument("--retrain-every", type=int, default=20)
    parser.add_argument("--signal-threshold", type=float, default=0.55)
    parser.add_argument("--thresholds", default="0.75,0.80,0.85", help="Comma-separated thresholds for one-run scanning.")
    parser.add_argument("--probability-band", default=None, help="Optional interval rule, e.g. 0.80-0.90.")
    parser.add_argument("--cache", default="state/probability_backtest_cache.json")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    parser.add_argument("--stock-csv", default=None, help="Optional local CSV for --symbol with Date, Close, Volume columns.")
    parser.add_argument("--spy-csv", default=None, help="Optional local CSV for SPY with Date, Close, Volume columns.")
    parser.add_argument("--sector-csv", default=None, help="Optional local CSV for --sector-etf with Date, Close, Volume columns.")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--l2", type=float, default=0.02)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    symbol = args.symbol.upper()
    sector = args.sector_etf.upper()
    cache_path = Path(args.cache)
    cache = load_json(cache_path, {})
    csv_inputs = {
        symbol: args.stock_csv,
        "SPY": args.spy_csv,
        sector: args.sector_csv,
    }
    charts = {}
    for ticker in sorted({symbol, "SPY", sector}):
        if csv_inputs.get(ticker):
            charts[ticker] = load_csv_chart(ticker, Path(csv_inputs[ticker]))
        else:
            charts[ticker] = fetch_chart(ticker, args.range, cache, args.refresh)
    if any(not csv_inputs.get(ticker) for ticker in charts):
        write_json(cache_path, cache)

    samples = build_samples(
        charts[symbol]["rows"],
        charts["SPY"]["rows"],
        charts[sector]["rows"],
        horizon_days=args.horizon_days,
        target_return=args.target_return,
        label_mode=args.label_mode,
    )
    if len(samples) <= args.min_train_samples:
        raise RuntimeError(
            f"Need more samples than min_train_samples. samples={len(samples)}, "
            f"min_train_samples={args.min_train_samples}"
        )

    predictions = walk_forward(
        samples,
        min_train_samples=args.min_train_samples,
        retrain_every=args.retrain_every,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2=args.l2,
    )
    report = {
        "as_of_utc": utc_now_iso(),
        "model": (
            "pure_python_logistic_regression_v3"
            if len(FEATURES) > 10
            else "pure_python_logistic_regression_v2"
            if args.label_mode != "absolute" or len(FEATURES) > 6
            else "pure_python_logistic_regression_v1"
        ),
        "definition": {
            "symbol": symbol,
            "sector_etf": sector,
            "horizon_days": args.horizon_days,
            "target_return": args.target_return,
            "label_mode": args.label_mode,
            "label": {
                "absolute": f"future_{args.horizon_days}d_stock_return > {args.target_return:.4f}",
                "outperform-spy": f"future_{args.horizon_days}d_stock_return - SPY return > {args.target_return:.4f}",
                "outperform-sector": f"future_{args.horizon_days}d_stock_return - sector ETF return > {args.target_return:.4f}",
                "outperform-both": f"min(stock excess vs SPY, stock excess vs sector ETF) > {args.target_return:.4f}",
            }[args.label_mode],
            "features": FEATURES,
            "volume_anomaly": "log(current volume / trailing 20-day average volume)",
            "volatility": "annualized standard deviation of trailing 20 daily log returns",
            "relative_strength": "stock trailing return minus benchmark trailing return",
            "trend_quality": "moving-average position, slope, trend alignment, recent drawdown, volatility regime, and RSI",
        },
        "data": {
            "sources": {ticker: chart.get("source") for ticker, chart in charts.items()},
            "sample_start": samples[0].date,
            "sample_end": samples[-1].date,
            "total_samples": len(samples),
            "walk_forward_start": predictions[0]["date"],
            "walk_forward_end": predictions[-1]["date"],
        },
        "metrics": summarize_predictions(
            predictions,
            args.signal_threshold,
            args.horizon_days,
            parse_float_list(args.thresholds),
            parse_probability_band(args.probability_band),
        ),
        "recent_predictions": predictions[-10:],
    }
    if args.output:
        output_path = Path(args.output)
        report["output_file"] = str(output_path)
        write_json(output_path, report)
    print_report = compact_for_stdout(report) if args.output else report
    print(json.dumps(print_report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
