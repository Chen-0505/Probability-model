#!/usr/bin/env python3
"""Download daily price CSV files for probability backtests.

Outputs one CSV per ticker with:
  Date,Close,Volume

Uses Yahoo's public chart endpoint. This is a convenience downloader for
research data; if Yahoo rate-limits the request, rerun later or provide a CSV
export from another data provider.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote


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
        raise RuntimeError(completed.stderr[:300] or f"curl failed for {url}")
    return json.loads(completed.stdout)


def fetch_yahoo_rows(symbol: str, range_: str) -> list[dict[str, Any]]:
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
                "Date": datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat(),
                "Close": float(close),
                "Volume": int(volume),
            }
        )
    if not rows:
        raise RuntimeError(f"Yahoo returned no usable rows for {symbol}")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Date", "Close", "Volume"])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download daily CSVs for backtests.")
    parser.add_argument("--symbols", required=True, help="Comma-separated tickers, e.g. MSFT,SPY,QQQ.")
    parser.add_argument("--range", default="10y", help="Yahoo range, e.g. 5y, 10y, max. Default: 10y.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--sleep", type=float, default=1.0, help="Seconds to wait between tickers.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    symbols = [symbol.strip().upper() for symbol in args.symbols.split(",") if symbol.strip()]
    output_dir = Path(args.output_dir)
    results = []
    for idx, symbol in enumerate(symbols):
        try:
            rows = fetch_yahoo_rows(symbol, args.range)
            path = output_dir / f"{symbol}.csv"
            write_csv(path, rows)
            results.append({"symbol": symbol, "rows": len(rows), "file": str(path), "status": "ok"})
        except Exception as exc:
            results.append({"symbol": symbol, "status": "error", "reason": str(exc)})
        if idx < len(symbols) - 1:
            time.sleep(args.sleep)
    print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
