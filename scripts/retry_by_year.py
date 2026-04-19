"""Retry script downloading a symbol by yearly chunks."""
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

DATASET = "GLBX.MDP3"
SCHEMA = "ohlcv-1m"
STYPE_IN = "continuous"


def download_year(client, symbol, year):
    start = f"{year}-01-01"
    now = datetime.now(timezone.utc)
    if year == now.year:
        end = (now - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    else:
        end = f"{year + 1}-01-01"

    print(f"  [{year}] {start} -> {end} ... ", end="", flush=True)
    data = client.timeseries.get_range(
        dataset=DATASET, symbols=[symbol], schema=SCHEMA,
        start=start, end=end, stype_in=STYPE_IN,
    )
    df = data.to_df()
    print(f"{len(df):,} bars")
    return df


def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/retry_by_year.py SYMBOL")
        sys.exit(1)

    symbol = sys.argv[1]
    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        print("ERROR: DATABENTO_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    import databento as db
    client = db.Historical(api_key)

    clean_name = symbol.replace(".c.0", "").replace(".", "_")
    out_path = Path("data") / "raw" / f"{clean_name}_M1.parquet"

    print(f"=== {symbol} - yearly chunks ===")
    years = list(range(2020, datetime.now().year + 1))

    chunks = []
    for y in years:
        try:
            df = download_year(client, symbol, y)
            if not df.empty:
                chunks.append(df)
        except Exception as e:
            print(f"    ERROR on {y}: {e}")

    if not chunks:
        sys.exit(1)

    print(f"\n  concatenating {len(chunks)} chunks...")
    full = pd.concat(chunks, axis=0)
    full = full[["open", "high", "low", "close", "volume"]]
    if full.index.tz is None:
        full.index = full.index.tz_localize("UTC")
    else:
        full.index = full.index.tz_convert("UTC")
    full = full[~full.index.duplicated(keep="first")].sort_index()

    print(f"  total: {len(full):,} bars")
    print(f"  range: {full.index.min()} -> {full.index.max()}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out_path)
    print(f"  saved to {out_path}")


if __name__ == "__main__":
    main()
