"""
ATR (Average True Range) calculation utility.

Used by the TORB strategy to size dynamic stop-losses:
    SL distance in price points = ATR(n) * multiplier

The True Range (TR) for a bar is:
    TR = max(
        high - low,
        abs(high - prev_close),
        abs(low  - prev_close),
    )

ATR is defined here as the simple rolling mean of TR over ``n`` bars,
rather than Wilder's smoothing. Reasons:
  - Deterministic under partial replays (SMA has no warm-up hidden state).
  - Easier to reason about in unit tests.
  - Difference vs Wilder's is small for n >= 14.

Design notes
------------
The recommended pattern is to compute ATR on M15 bars (a
"daily-ish" volatility estimate) and then, at the moment of an M1 entry,
call ``atr_at_timestamp(atr_series, entry_ts)`` which returns the most
recent ATR value strictly at or before ``entry_ts``. This guarantees
absence of lookahead: an entry never sees an ATR value computed from
data that occurred after the entry timestamp.

Public functions
----------------
compute_true_range(df) -> Series
    TR for each row of a tz-aware OHLC DataFrame.

compute_atr(df, n=14) -> Series
    Rolling-mean ATR over ``n`` bars. First ``n-1`` values are NaN.

atr_at_timestamp(series, target_ts) -> float
    Lookahead-free accessor: last defined ATR at or before ``target_ts``.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def compute_true_range(df: pd.DataFrame) -> pd.Series:
    """Compute the True Range (TR) for each bar.

    TR = max(high - low, |high - prev_close|, |low - prev_close|)

    The first bar has no prev_close, so TR = high - low for bar 0.

    Parameters
    ----------
    df : DataFrame with columns 'high', 'low', 'close' and a DatetimeIndex.

    Returns
    -------
    Series of TR values, same index as df.
    """
    required = {'high', 'low', 'close'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {missing}')

    if len(df) == 0:
        return pd.Series([], dtype=float, index=df.index)

    prev_close = df['close'].shift(1)
    hl = df['high'] - df['low']
    hc = (df['high'] - prev_close).abs()
    lc = (df['low'] - prev_close).abs()

    # For first bar, prev_close is NaN, so use only hl
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    tr.iloc[0] = hl.iloc[0]  # first bar has no prev_close
    tr.name = 'true_range'
    return tr


def compute_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Compute the ATR (Average True Range) over n bars using SMA of TR.

    ATR at bar i = mean(TR[i-n+1:i+1])

    For the first (n-1) bars, ATR is NaN because we don't have enough history.

    Parameters
    ----------
    df : DataFrame with 'high', 'low', 'close' columns.
    n : lookback period for the average (default 14).

    Returns
    -------
    Series of ATR values, same index as df. First (n-1) values are NaN.
    """
    if n < 1:
        raise ValueError(f'n must be >= 1, got {n}')

    tr = compute_true_range(df)
    atr = tr.rolling(window=n, min_periods=n).mean()
    atr.name = f'atr_{n}'
    return atr


def atr_at_timestamp(atr_series: pd.Series, target_ts: pd.Timestamp) -> float:
    """Get the ATR value at the bar closest to (but not after) target_ts.

    Used when we have ATR computed on M15 bars but want to apply it to an
    M1 entry at a specific timestamp. We take the last available M15 ATR
    value up to that timestamp — this is lookahead-free.

    Parameters
    ----------
    atr_series : Series of ATR values, indexed by timestamp.
    target_ts : Timestamp at which we want the ATR value.

    Returns
    -------
    float ATR value, or NaN if no value available.
    """
    if atr_series.empty:
        return float('nan')

    # Use searchsorted-like logic: find the last index <= target_ts
    valid = atr_series.loc[:target_ts]
    valid = valid.dropna()
    if valid.empty:
        return float('nan')
    return float(valid.iloc[-1])
