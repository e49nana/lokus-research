"""
Download MES / MNQ / MYM M1 OHLCV from Databento, save raw to data/raw/.

Unlike download_databento.py, this version keeps M1 bars intact. Aggregation
to M15 (or any other timeframe) is done separately, on-demand, in Python.

Rationale: M1 is the finest granularity we'll ever need for Lokus Phase 1a.
From M1 we can derive M5, M15, M30, H1, H4 locally — free and reproducible.
No need to re-download for every timeframe experiment.

Usage:
    # 1. Dry-run to estimate cost (no download)
    python scripts/download_databento_m1.py --dry-run

    # 2. Actual download
    python scripts/download_databento_m1.py --download

The API key must be in DATABENTO_API_KEY environment variable.

Output: data/raw/{symbol}_M1.parquet, schema:
    - DatetimeIndex (tz-aware UTC)
    - columns: open, high, low, close, volume
"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


SYMBOLS = ["MES.c.0", "MNQ.c.0", "MYM.c.0"]
DATASET = "GLBX.MDP3"
SCHEMA = "ohlcv-1m"
STYPE_IN = "continuous"
START_DATE = "2020-01-01"
END_DATE = (datetime.now(timezone.utc) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def get_client():
    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DATABENTO_API_KEY environment variable is not set."
        )
    import databento as db
    return db.Historical(api_key)


def estimate_cost(client, symbol: str) -> dict:
    print(f"  estimating {symbol}...")
    cost = client.metadata.get_cost(
        dataset=DATASET, symbols=[symbol], schema=SCHEMA,
        start=START_DATE, end=END_DATE, stype_in=STYPE_IN,
    )
    size = client.metadata.get_billable_size(
        dataset=DATASET, symbols=[symbol], schema=SCHEMA,
        start=START_DATE, end=END_DATE, stype_in=STYPE_IN,
    )
    return {
        "symbol": symbol,
        "price_usd": float(cost),
        "size_mb": size / 1024 / 1024,
    }


def download_symbol_m1(client, symbol: str, out_dir: Path) -> Path:
    """Download M1 raw OHLCV and save to parquet without aggregation."""
    clean_name = symbol.replace(".c.0", "").replace(".", "_")
    out_path = out_dir / f"{clean_name}_M1.parquet"
    print(f"\n=== {symbol} ===")
    print(f"  downloading M1 bars {START_DATE} → {END_DATE}...")

    data = client.timeseries.get_range(
        dataset=DATASET, symbols=[symbol], schema=SCHEMA,
        start=START_DATE, end=END_DATE, stype_in=STYPE_IN,
    )
    df = data.to_df()
    print(f"  received {len(df):,} M1 bars")

    if df.empty:
        raise RuntimeError(f"No data returned for {symbol}.")

    # Keep only the 5 OHLCV columns; preserve M1 granularity
    ohlcv = df[["open", "high", "low", "close", "volume"]].copy()

    # Ensure tz-aware UTC
    if ohlcv.index.tz is None:
        ohlcv.index = ohlcv.index.tz_localize("UTC")
    else:
        ohlcv.index = ohlcv.index.tz_convert("UTC")

    print(f"  range: {ohlcv.index.min()} → {ohlcv.index.max()}")
    print(f"  saving to {out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ohlcv.to_parquet(out_path)

    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--download", action="store_true")
    args = parser.parse_args()

    try:
        client = get_client()
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Dataset : {DATASET}")
    print(f"Schema  : {SCHEMA}")
    print(f"Symbols : {SYMBOLS}")
    print(f"Period  : {START_DATE} → {END_DATE}")
    print()

    if args.dry_run:
        print("=== DRY RUN ===")
        total_price = 0.0
        total_mb = 0.0
        for sym in SYMBOLS:
            info = estimate_cost(client, sym)
            print(f"  {info['symbol']:12s}  "
                  f"${info['price_usd']:>7.2f}  "
                  f"{info['size_mb']:>8.2f} MB")
            total_price += info["price_usd"]
            total_mb += info["size_mb"]
        print()
        print(f"  TOTAL       ${total_price:>7.2f}  {total_mb:>8.2f} MB")
        print()
        print("Re-run with --download to actually fetch.")

    elif args.download:
        out_dir = Path(__file__).parent.parent / "data" / "raw"
        print(f"About to download {len(SYMBOLS)} symbols to {out_dir}")
        print("Existing M1 files will be overwritten.")
        response = input("Continue? [y/N] ").strip().lower()
        if response != "y":
            print("Aborted.")
            return

        saved = []
        for sym in SYMBOLS:
            try:
                path = download_symbol_m1(client, sym, out_dir)
                saved.append(path)
            except Exception as e:
                print(f"  ERROR on {sym}: {e}")

        print()
        print("=== Download complete ===")
        for p in saved:
            size_mb = p.stat().st_size / 1024 / 1024
            print(f"  {p.name}  ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
