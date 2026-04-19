"""
Utility for aggregating M1 OHLCV bars to higher timeframes.

Given a DataFrame of M1 bars with tz-aware DatetimeIndex and columns
[open, high, low, close, volume], resample to any target frequency.

Supported targets: any pandas freq string, e.g.
  '5min', '15min', '30min', '1H', '4H', '1D'

Aggregation rules (standard OHLCV):
  open   → first
  high   → max
  low    → min
  close  → last
  volume → sum

The label convention is 'left closed, left labeled': a 15-min bar starting
at 09:30 contains all M1 bars from 09:30 through 09:44 (inclusive), and
the bar's index timestamp is 09:30. This matches the convention used
elsewhere in Lokus (src.utils.time_utils, src.backtest.engine).
"""

from __future__ import annotations
from typing import Optional

import pandas as pd


def resample_ohlcv(
    m1_df: pd.DataFrame,
    target_freq: str,
    drop_empty: bool = True,
) -> pd.DataFrame:
    """Aggregate M1 OHLCV bars to a higher timeframe.

    Args:
        m1_df: DataFrame with tz-aware DatetimeIndex and columns
            [open, high, low, close, volume].
        target_freq: pandas-compatible freq string, e.g. '5min', '15min',
            '30min', '1H', '4H', '1D'.
        drop_empty: if True, drop resampled bars that contain no M1 data
            (would have NaN open). Defaults True.

    Returns:
        DataFrame at the target frequency, same columns and tz as input.
    """
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(m1_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if not isinstance(m1_df.index, pd.DatetimeIndex):
        raise ValueError("m1_df must have a DatetimeIndex.")

    if m1_df.index.tz is None:
        raise ValueError(
            "m1_df.index must be tz-aware. Localize to UTC or your market tz."
        )

    aggregated = m1_df.resample(
        target_freq,
        label="left",
        closed="left",
    ).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })

    if drop_empty:
        aggregated = aggregated.dropna(subset=["open"])

    return aggregated


def load_and_resample(
    parquet_path,
    target_freq: str,
) -> pd.DataFrame:
    """Convenience: load a Parquet of M1 bars and resample in one call.

    Args:
        parquet_path: path to a _M1.parquet file in data/raw/.
        target_freq: e.g. '15min'.

    Returns:
        Resampled OHLCV DataFrame.
    """
    df = pd.read_parquet(parquet_path)
    return resample_ohlcv(df, target_freq)
