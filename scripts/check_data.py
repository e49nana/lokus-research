"""
Quick data integrity check for lokus-research.

Verifies that all expected Databento parquet files exist under
data/raw/ and data/processed/, then reports basic health:
row count, date range, missing values, and time zone.

Usage:
    python scripts/check_data.py

Exits with status 1 if any file is missing or has issues, 0 otherwise.
Useful before running any notebook, and as a first step when
returning to the project after a break.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"

SYMBOLS = ["MES", "MNQ", "MYM"]
EXPECTED_M1 = {sym: RAW_DIR / f"{sym}_M1.parquet" for sym in SYMBOLS}
EXPECTED_M15 = {sym: PROC_DIR / f"{sym}_M15.parquet" for sym in SYMBOLS}


def check_frame(path: Path, expected_freq: str) -> tuple[bool, str]:
    """Return (ok, message) for one parquet file."""
    if not path.exists():
        return False, f"MISSING: {path}"

    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        return False, f"READ ERROR: {path}: {exc}"

    if len(df) == 0:
        return False, f"EMPTY: {path}"

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        return False, f"COLUMNS MISSING {missing}: {path}"

    if not isinstance(df.index, pd.DatetimeIndex):
        return False, f"INDEX NOT DATETIME: {path}"

    if df.index.tz is None:
        return False, f"INDEX NOT TZ-AWARE: {path}"

    n_nan = df[list(required)].isna().sum().sum()
    msg = (
        f"OK   {path.name:20s} "
        f"{len(df):>10,} rows  "
        f"{df.index.min().date()} to {df.index.max().date()}  "
        f"NaN={int(n_nan)}"
    )
    return True, msg


def main() -> int:
    print(f"Repo root: {REPO_ROOT}")
    print(f"Raw dir:   {RAW_DIR}")
    print(f"Proc dir:  {PROC_DIR}")
    print()

    all_ok = True

    print("== M1 raw ==")
    for sym, path in EXPECTED_M1.items():
        ok, msg = check_frame(path, "1min")
        print(msg)
        all_ok = all_ok and ok

    print()
    print("== M15 processed ==")
    for sym, path in EXPECTED_M15.items():
        ok, msg = check_frame(path, "15min")
        print(msg)
        all_ok = all_ok and ok

    print()
    if all_ok:
        print("All checks passed.")
        return 0
    else:
        print("One or more checks FAILED.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
