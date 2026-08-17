#!/usr/bin/env python3
"""Feature diagnostics for the probability backtest model.

The diagnostics are intentionally lightweight:
- single-feature rank tests
- feature buckets
- leave-one-out walk-forward model tests

This is research tooling only. It does not place trades.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import probability_backtest_v1 as backtest  # noqa: E402


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x_avg = mean(xs)
    y_avg = mean(ys)
    x_var = sum((value - x_avg) ** 2 for value in xs)
    y_var = sum((value - y_avg) ** 2 for value in ys)
    if x_var <= 1e-18 or y_var <= 1e-18:
        return None
    cov = sum((x - x_avg) * (y - y_avg) for x, y in zip(xs, ys))
    return cov / math.sqrt(x_var * y_var)


def rank_auc(values: list[float], labels: list[int]) -> float | None:
    items = [{"probability": value, "label": label} for value, label in zip(values, labels)]
    return backtest.auc_score(items)


def bucket_summary(samples: list[backtest.Sample], feature_idx: int, bucket_count: int) -> list[dict[str, Any]]:
    rows = sorted(samples, key=lambda sample: sample.features[feature_idx])
    buckets = []
    for bucket_idx in range(bucket_count):
        start = len(rows) * bucket_idx // bucket_count
        end = len(rows) * (bucket_idx + 1) // bucket_count
        bucket = rows[start:end]
        if not bucket:
            continue
        feature_values = [sample.features[feature_idx] for sample in bucket]
        buckets.append(
            {
                "bucket": bucket_idx + 1,
                "count": len(bucket),
                "feature_min": round(min(feature_values), 6),
                "feature_max": round(max(feature_values), 6),
                "hit_rate": round(sum(sample.label for sample in bucket) / len(bucket), 4),
                "avg_future_return_pct": round(mean([sample.future_return for sample in bucket]) * 100, 2),
            }
        )
    return buckets


def select_features(samples: list[backtest.Sample], feature_indexes: list[int]) -> list[backtest.Sample]:
    return [replace(sample, features=[sample.features[idx] for idx in feature_indexes]) for sample in samples]


def model_auc(
    samples: list[backtest.Sample],
    min_train_samples: int,
    retrain_every: int,
    epochs: int,
    learning_rate: float,
    l2: float,
) -> float | None:
    predictions = backtest.walk_forward(
        samples,
        min_train_samples=min_train_samples,
        retrain_every=retrain_every,
        epochs=epochs,
        learning_rate=learning_rate,
        l2=l2,
    )
    return backtest.auc_score(predictions)


def load_samples(args: argparse.Namespace, symbol: str, sector: str) -> list[backtest.Sample]:
    data_dir = Path(args.data_dir)
    stock_csv = Path(args.stock_csv_pattern.format(symbol=symbol)) if args.stock_csv_pattern else data_dir / f"{symbol}.csv"
    spy_csv = Path(args.spy_csv) if args.spy_csv else data_dir / "SPY.csv"
    sector_csv = Path(args.sector_csv_pattern.format(symbol=symbol, sector=sector)) if args.sector_csv_pattern else data_dir / f"{sector}.csv"
    stock_chart = backtest.load_csv_chart(symbol, stock_csv)
    spy_chart = backtest.load_csv_chart("SPY", spy_csv)
    sector_chart = backtest.load_csv_chart(sector, sector_csv)
    return backtest.build_samples(
        stock_chart["rows"],
        spy_chart["rows"],
        sector_chart["rows"],
        horizon_days=args.horizon_days,
        target_return=args.target_return,
        label_mode=args.label_mode,
    )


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


def compact_report_for_stdout(report: dict[str, Any], output_path: str | None) -> dict[str, Any]:
    compact = {
        "output_file": output_path,
        "definition": report["definition"],
        "results": [],
    }
    for result in report["results"]:
        compact["results"].append(
            {
                "symbol": result["symbol"],
                "sector_etf": result["sector_etf"],
                "samples": result["samples"],
                "baseline_hit_rate": result["baseline_hit_rate"],
                "full_model_auc": result["full_model_auc"],
                "features_ranked_by": result["features_ranked_by"],
                "top_features": [
                    {
                        "feature": feature["feature"],
                        "single_feature_best_direction_auc": feature["single_feature_best_direction_auc"],
                        "single_feature_direction": feature["single_feature_direction"],
                        "ic_vs_future_return": feature["ic_vs_future_return"],
                        "ic_vs_label": feature["ic_vs_label"],
                        "auc_lost_when_removed": feature["auc_lost_when_removed"],
                    }
                    for feature in result["features"][:8]
                ],
            }
        )
    return compact


def diagnose_symbol(args: argparse.Namespace, symbol: str, sector: str) -> dict[str, Any]:
    samples = load_samples(args, symbol, sector)
    if len(samples) <= args.min_train_samples:
        raise RuntimeError(f"{symbol}: samples={len(samples)} must be greater than min_train_samples={args.min_train_samples}")

    labels = [sample.label for sample in samples]
    future_returns = [sample.future_return for sample in samples]
    full_auc = None
    if not args.skip_leave_one_out:
        full_auc = model_auc(
            samples,
            min_train_samples=args.min_train_samples,
            retrain_every=args.retrain_every,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            l2=args.l2,
        )
    features = []
    for idx, name in enumerate(backtest.FEATURES):
        values = [sample.features[idx] for sample in samples]
        raw_auc = rank_auc(values, labels)
        inverse_auc = 1.0 - raw_auc if raw_auc is not None else None
        best_auc = max(raw_auc, inverse_auc) if raw_auc is not None and inverse_auc is not None else None
        return_ic = pearson(values, future_returns)
        label_ic = pearson(values, [float(label) for label in labels])
        loo_auc = None
        if not args.skip_leave_one_out:
            loo_indexes = [feature_idx for feature_idx in range(len(backtest.FEATURES)) if feature_idx != idx]
            loo_auc = model_auc(
                select_features(samples, loo_indexes),
                min_train_samples=args.min_train_samples,
                retrain_every=args.retrain_every,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                l2=args.l2,
            )
        features.append(
            {
                "feature": name,
                "single_feature_auc": round(raw_auc, 4) if raw_auc is not None else None,
                "single_feature_best_direction_auc": round(best_auc, 4) if best_auc is not None else None,
                "single_feature_direction": "positive" if raw_auc is not None and raw_auc >= 0.5 else "negative",
                "ic_vs_future_return": round(return_ic, 4) if return_ic is not None else None,
                "ic_vs_label": round(label_ic, 4) if label_ic is not None else None,
                "leave_one_out_auc": round(loo_auc, 4) if loo_auc is not None else None,
                "auc_lost_when_removed": round(full_auc - loo_auc, 4) if full_auc is not None and loo_auc is not None else None,
                "buckets": bucket_summary(samples, idx, args.buckets),
            }
        )

    if args.skip_leave_one_out:
        features.sort(
            key=lambda row: row["single_feature_best_direction_auc"]
            if row["single_feature_best_direction_auc"] is not None
            else -999,
            reverse=True,
        )
    else:
        features.sort(key=lambda row: row["auc_lost_when_removed"] if row["auc_lost_when_removed"] is not None else -999, reverse=True)
    return {
        "symbol": symbol,
        "sector_etf": sector,
        "samples": len(samples),
        "sample_start": samples[0].date,
        "sample_end": samples[-1].date,
        "baseline_hit_rate": round(sum(labels) / len(labels), 4),
        "full_model_auc": round(full_auc, 4) if full_auc is not None else None,
        "features_ranked_by": "single_feature_best_direction_auc" if args.skip_leave_one_out else "auc_lost_when_removed",
        "features": features,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose feature usefulness for the probability model.")
    parser.add_argument("--symbols", required=True, help="Comma-separated stock tickers, e.g. MSFT,AMZN,AAPL,GOOGL.")
    parser.add_argument(
        "--sector-etfs",
        required=True,
        help="Either one ETF for all symbols, e.g. QQQ, or mapping, e.g. MSFT=QQQ,AMZN=XLY.",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--stock-csv-pattern", default=None, help="Optional pattern, e.g. data/{symbol}.csv.")
    parser.add_argument("--spy-csv", default=None)
    parser.add_argument("--sector-csv-pattern", default=None, help="Optional pattern, e.g. data/{sector}.csv.")
    parser.add_argument("--horizon-days", type=int, default=20)
    parser.add_argument("--target-return", type=float, default=0.02)
    parser.add_argument(
        "--label-mode",
        choices=["absolute", "outperform-spy", "outperform-sector", "outperform-both"],
        default="absolute",
    )
    parser.add_argument("--min-train-samples", type=int, default=504)
    parser.add_argument("--retrain-every", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--l2", type=float, default=0.02)
    parser.add_argument("--buckets", type=int, default=5)
    parser.add_argument(
        "--skip-leave-one-out",
        action="store_true",
        help="Run fast single-feature diagnostics only. Full leave-one-out can be slow.",
    )
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    symbols = parse_symbols(args.symbols)
    sector_map = parse_sector_map(args.sector_etfs, symbols)
    report = {
        "as_of_utc": backtest.utc_now_iso(),
        "definition": {
            "symbols": symbols,
            "sector_etfs": sector_map,
            "horizon_days": args.horizon_days,
            "target_return": args.target_return,
            "label_mode": args.label_mode,
            "epochs": args.epochs,
            "features": backtest.FEATURES,
            "criteria": {
                "single_feature_auc": "Raw ranking AUC using the feature value directly.",
                "single_feature_best_direction_auc": "max(AUC, 1 - AUC), useful when the predictive direction is negative.",
                "ic_vs_future_return": "Pearson correlation between feature value and future stock return.",
                "auc_lost_when_removed": "Full model AUC minus leave-one-out model AUC. Positive means the feature helped.",
                "buckets": "Feature values split into equal-count buckets sorted low to high.",
            },
        },
        "results": [diagnose_symbol(args, symbol, sector_map[symbol]) for symbol in symbols],
    }
    if args.output:
        output_path = Path(args.output)
        backtest.write_json(output_path, report)
    print_report = report if not args.output else compact_report_for_stdout(report, args.output)
    print(json.dumps(print_report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
