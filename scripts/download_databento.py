"""
Download MES / MNQ / MYM historical OHLCV M1 from Databento, aggregate
to M15, save to data/raw/ in the format expected by src/data_loader.py.

Usage:
    # 1. Dry-run to estimate cost (no download)
    python scripts/download_databento.py --dry-run

    # 2. If cost is acceptable, actual download
    python scripts/download_databento.py --download

The API key must be set in the DATABENTO_API_KEY environment variable.
NEVER paste the key inside this script.

Period: 2020-01-01 to today. Databento has micro contracts available
from 2019-05-06 onwards, so 2020 onward is fully covered.

Output: data/raw/{symbol}_M15.parquet, schema:
    - DatetimeIndex (tz-aware UTC, can be converted to NY by caller)
    - columns: open, high, low, close, volume
"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SYMBOLS = ["MES.c.0", "MNQ.c.0", "MYM.c.0"]
# .c.0 = continuous front-month, ratio-adjusted by Databento
# This avoids having to stitch individual contracts manually

DATASET = "GLBX.MDP3"     # CME Globex direct feed
SCHEMA = "ohlcv-1m"       # pre-aggregated M1 bars (cheapest option for OHLCV)
STYPE_IN = "continuous"   # tell Databento we're using continuous symbology

START_DATE = "2020-01-01"
# End date = yesterday (Databento historical data has ~24h delay)
END_DATE = (datetime.now(timezone.utc) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_client():
    """Build Databento historical client from env variable.

    Raises if DATABENTO_API_KEY is missing.
    """
    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DATABENTO_API_KEY environment variable is not set. "
            "Set it with: export DATABENTO_API_KEY=\"db-...\" "
            "in your ~/.zshrc then run: source ~/.zshrc"
        )

    import databento as db
    return db.Historical(api_key)


def estimate_cost(client, symbol: str) -> dict:
    """Query Databento's cost API without downloading.

    Returns:
        dict with keys 'size_gb', 'price_usd', 'n_records'
    """
    print(f"  estimating {symbol}...")
    cost = client.metadata.get_cost(
        dataset=DATASET,
        symbols=[symbol],
        schema=SCHEMA,
        start=START_DATE,
        end=END_DATE,
        stype_in=STYPE_IN,
    )
    size_info = client.metadata.get_billable_size(
        dataset=DATASET,
        symbols=[symbol],
        schema=SCHEMA,
        start=START_DATE,
        end=END_DATE,
        stype_in=STYPE_IN,
    )

    return {
        "symbol": symbol,
        "price_usd": float(cost),
        "size_bytes": int(size_info),
        "size_mb": size_info / 1024 / 1024,
    }


def download_symbol(client, symbol: str, out_dir: Path) -> Path:
    """Download one symbol's OHLCV M1 data, aggregate to M15, save to parquet.

    Args:
        client: databento.Historical instance.
        symbol: e.g. 'MES.c.0'.
        out_dir: where to save the parquet file.

    Returns:
        Path to saved file.
    """
    clean_name = symbol.replace(".c.0", "").replace(".", "_")
    out_path = out_dir / f"{clean_name}_M15.parquet"
    print(f"\n=== {symbol} ===")
    print(f"  downloading M1 bars {START_DATE} → {END_DATE}...")

    data = client.timeseries.get_range(
        dataset=DATASET,
        symbols=[symbol],
        schema=SCHEMA,
        start=START_DATE,
        end=END_DATE,
        stype_in=STYPE_IN,
    )

    df_m1 = data.to_df()
    print(f"  received {len(df_m1):,} M1 bars")

    if df_m1.empty:
        raise RuntimeError(f"No data returned for {symbol}. Check symbol validity.")

    # Databento returns a DataFrame with:
    #   - DatetimeIndex named 'ts_event' in UTC, tz-aware
    #   - columns: open, high, low, close, volume, symbol, ...
    # Normalize to the schema expected by src.data_loader
    ohlcv = df_m1[["open", "high", "low", "close", "volume"]].copy()

    # Ensure tz-aware UTC
    if ohlcv.index.tz is None:
        ohlcv.index = ohlcv.index.tz_localize("UTC")
    else:
        ohlcv.index = ohlcv.index.tz_convert("UTC")

    # Aggregate to M15
    # Use label='left' so 09:30-09:44 bars aggregate to a bar labeled 09:30
    # (consistent with the rest of our codebase)
    ohlcv_m15 = ohlcv.resample(
        "15min", label="left", closed="left",
    ).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["open"])  # drop empty periods

    print(f"  aggregated to {len(ohlcv_m15):,} M15 bars")
    print(f"  range: {ohlcv_m15.index.min()} → {ohlcv_m15.index.max()}")
    print(f"  saving to {out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ohlcv_m15.to_parquet(out_path)

    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true",
                        help="Estimate cost only, do not download.")
    group.add_argument("--download", action="store_true",
                        help="Actually download data.")
    args = parser.parse_args()

    try:
        client = get_client()
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Databento client authenticated.")
    print(f"Dataset : {DATASET}")
    print(f"Schema  : {SCHEMA}")
    print(f"Symbols : {SYMBOLS}")
    print(f"Period  : {START_DATE} → {END_DATE}")
    print()

    if args.dry_run:
        print("=== DRY RUN — estimating cost ===")
        total_price = 0.0
        total_size = 0
        for sym in SYMBOLS:
            info = estimate_cost(client, sym)
            print(f"  {info['symbol']:12s}  "
                  f"${info['price_usd']:>7.2f}  "
                  f"{info['size_mb']:>8.2f} MB")
            total_price += info["price_usd"]
            total_size += info["size_bytes"]

        print()
        print(f"  TOTAL       ${total_price:>7.2f}  "
              f"{total_size/1024/1024:>8.2f} MB")
        print()
        print("If this is acceptable, re-run with --download.")

    elif args.download:
        out_dir = Path(__file__).parent.parent / "data" / "raw"

        # Confirm with user
        print(f"About to download {len(SYMBOLS)} symbols to {out_dir}")
        print("This WILL consume Databento credits.")
        response = input("Continue? [y/N] ").strip().lower()
        if response != "y":
            print("Aborted.")
            return

        saved_paths = []
        for sym in SYMBOLS:
            try:
                path = download_symbol(client, sym, out_dir)
                saved_paths.append(path)
            except Exception as e:
                print(f"  ERROR on {sym}: {e}")

        print()
        print("=== Download complete ===")
        for p in saved_paths:
            size_mb = p.stat().st_size / 1024 / 1024
            print(f"  {p.name}  ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
