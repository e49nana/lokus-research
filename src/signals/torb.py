"""
Timely Opening Range Breakout (TORB) signal detector.

Reference
---------
Tsai, Wang et al. (2019).
"Assessing the Profitability of Timely Opening Range Breakout on Index
 Futures Markets". IEEE Access, DOI 10.1109/ACCESS.2019.2898252.

Key claim of the paper: on US index futures 2003-2013 (DJIA, S&P 500,
NASDAQ), a breakout of the first-minute range at the NY cash open,
held until session close, delivers annual returns above 8 percent with
p-values below 0.03.

Algorithm implemented here (M1 execution)
-----------------------------------------
For each NY trading day:

  1. Locate the M1 bar that opens at 9:30 ET.
  2. Define the probe range as [low, high] over the first
     ``probe_time_minutes`` bars (default 1).
  3. Walk forward bar by bar within the monitoring window (up to the
     ``monitoring_cutoff_hour:monitoring_cutoff_minute`` NY time).
     - If a bar closes above the probe high, emit a LONG signal at
       that bar and stop for the day.
     - If a bar closes below the probe low, emit a SHORT signal at
       that bar and stop for the day.
  4. If neither happens before the cutoff, no signal that day.

Design notes
------------
- Close-based breakout detection (not intrabar), which matches the paper
  and avoids intrabar ambiguity on very small bars.
- Exactly one signal per trading day at most. First break wins.
- Each signal carries the probe high, probe low, and the trading day so
  downstream consumers can audit or apply extra filters.
- Days without a 9:30 ET bar (US holidays, early closes, missing data)
  are silently skipped.
- No sizing, no stop-loss, no take-profit here. This module is strictly
  a signal emitter. Position sizing and risk management belong in the
  execution / backtest engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

import pandas as pd


NY_TZ = 'America/New_York'
MARKET_OPEN = (9, 30)  # 9:30 ET
MARKET_CLOSE = (16, 0)  # 16:00 ET


class TORBDirection(Enum):
    LONG = 'long'
    SHORT = 'short'


@dataclass(frozen=True)
class TORBSignal:
    """One TORB breakout signal.

    Attributes
    ----------
    bar_index : position in the input DataFrame of the bar emitting the signal
                (the bar whose close triggered the breakout).
    timestamp : entry timestamp (close of the triggering bar).
    direction : 'long' or 'short'.
    probe_high : high of the probe range (the level broken for long entries).
    probe_low  : low of the probe range (the level broken for short entries).
    trigger_close : close price of the triggering bar.
    trading_day : NY date of the trading session (for auditability).
    """
    bar_index: int
    timestamp: pd.Timestamp
    direction: TORBDirection
    probe_high: float
    probe_low: float
    trigger_close: float
    trading_day: pd.Timestamp


def _to_ny_date(ts: pd.Timestamp) -> pd.Timestamp:
    """Convert timestamp to NY date (midnight) for grouping by trading day."""
    ny_ts = ts.tz_convert(NY_TZ) if ts.tzinfo is not None else ts.tz_localize('UTC').tz_convert(NY_TZ)
    return pd.Timestamp(ny_ts.date())


def detect_torb_signals(
    df: pd.DataFrame,
    probe_time_minutes: int = 1,
    monitoring_cutoff_hour: int = 15,
    monitoring_cutoff_minute: int = 30,
) -> List[TORBSignal]:
    """Detect TORB breakout signals on M1 data.

    Parameters
    ----------
    df : DataFrame with tz-aware DatetimeIndex and OHLCV columns.
         Must be M1 granularity (or finer) for probe_time_minutes=1 to work.
    probe_time_minutes : length of the probe range window in minutes.
         Default 1 = Wang 2019 optimal for US index futures.
    monitoring_cutoff_hour, monitoring_cutoff_minute : after this NY time,
         no new TORB signal for this day (avoid EOD chop). Default 15:30 ET
         matches Phase 1a force_flat convention.

    Returns
    -------
    List of TORBSignal, sorted by timestamp.
    """
    if df.index.tz is None:
        raise ValueError('DataFrame must have tz-aware index')
    if probe_time_minutes < 1:
        raise ValueError(f'probe_time_minutes must be >= 1, got {probe_time_minutes}')

    required = {'high', 'low', 'close', 'open'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {missing}')

    if len(df) == 0:
        return []

    # Convert all timestamps to NY for grouping by trading day
    ny_index = df.index.tz_convert(NY_TZ)
    trading_days = ny_index.date
    df_ny = df.copy()
    df_ny['_ny_hour'] = ny_index.hour
    df_ny['_ny_minute'] = ny_index.minute
    df_ny['_ny_date'] = trading_days

    signals: List[TORBSignal] = []

    # Group by NY trading day
    for trading_day, day_mask in df_ny.groupby('_ny_date').groups.items():
        day_df = df_ny.loc[day_mask]

        # Find the bar at 9:30 ET (opening bar)
        open_mask = (
            (day_df['_ny_hour'] == MARKET_OPEN[0])
            & (day_df['_ny_minute'] == MARKET_OPEN[1])
        )
        open_bars = day_df[open_mask]
        if open_bars.empty:
            continue  # no 9:30 bar (holiday, early close, missing data)

        open_bar_loc = open_bars.index[0]
        open_bar_pos = day_df.index.get_loc(open_bar_loc)

        # Probe range: the first `probe_time_minutes` bars starting from 9:30
        probe_end_pos = open_bar_pos + probe_time_minutes
        if probe_end_pos > len(day_df):
            continue  # not enough bars for probe
        probe_bars = day_df.iloc[open_bar_pos:probe_end_pos]
        probe_high = probe_bars['high'].max()
        probe_low = probe_bars['low'].min()

        # Monitoring window: from end of probe to cutoff
        monitoring_bars = day_df.iloc[probe_end_pos:]
        # Filter by cutoff
        monitoring_bars = monitoring_bars[
            (monitoring_bars['_ny_hour'] < monitoring_cutoff_hour)
            | (
                (monitoring_bars['_ny_hour'] == monitoring_cutoff_hour)
                & (monitoring_bars['_ny_minute'] < monitoring_cutoff_minute)
            )
        ]

        # First bar whose CLOSE breaks above probe_high OR below probe_low
        for ts, row in monitoring_bars.iterrows():
            c = row['close']
            if c > probe_high:
                # Long breakout
                original_bar_idx = df.index.get_loc(ts)
                signals.append(TORBSignal(
                    bar_index=original_bar_idx,
                    timestamp=ts,
                    direction=TORBDirection.LONG,
                    probe_high=float(probe_high),
                    probe_low=float(probe_low),
                    trigger_close=float(c),
                    trading_day=pd.Timestamp(trading_day),
                ))
                break
            if c < probe_low:
                # Short breakout
                original_bar_idx = df.index.get_loc(ts)
                signals.append(TORBSignal(
                    bar_index=original_bar_idx,
                    timestamp=ts,
                    direction=TORBDirection.SHORT,
                    probe_high=float(probe_high),
                    probe_low=float(probe_low),
                    trigger_close=float(c),
                    trading_day=pd.Timestamp(trading_day),
                ))
                break

    # Sort by timestamp (groupby may not preserve order)
    signals.sort(key=lambda s: s.timestamp)
    return signals


def torb_signals_to_dataframe(signals: List[TORBSignal]) -> pd.DataFrame:
    """Convert a list of TORBSignal to a DataFrame for inspection."""
    if not signals:
        return pd.DataFrame(columns=[
            'bar_index', 'timestamp', 'direction', 'probe_high',
            'probe_low', 'trigger_close', 'trading_day',
        ])
    return pd.DataFrame([
        {
            'bar_index': s.bar_index,
            'timestamp': s.timestamp,
            'direction': s.direction.value,
            'probe_high': s.probe_high,
            'probe_low': s.probe_low,
            'trigger_close': s.trigger_close,
            'trading_day': s.trading_day,
        }
        for s in signals
    ])
