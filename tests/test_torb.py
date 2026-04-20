"""Tests for src/signals/torb.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.torb import (
    detect_torb_signals,
    TORBSignal,
    TORBDirection,
    torb_signals_to_dataframe,
)


def make_m1_day(
    date_str: str = '2024-01-02',
    open_price: float = 4700.0,
    probe_high: float = 4705.0,
    probe_low: float = 4695.0,
    breakout_pattern: str = 'flat',
    tz: str = 'UTC',
) -> pd.DataFrame:
    """Build one trading day of M1 bars (NY 9:30 → 16:00).

    Parameters
    ----------
    breakout_pattern : 'flat', 'break_up', 'break_down', 'break_up_then_down'
    """
    # NY 9:30 ET = UTC 14:30 ET (standard time) — but we generate in UTC
    # We'll build bars from NY 9:30 to 16:00, that's 6.5 hours = 390 bars
    start_ny = pd.Timestamp(f'{date_str} 09:30:00', tz='America/New_York')
    start_utc = start_ny.tz_convert('UTC')
    idx = pd.date_range(start_utc, periods=390, freq='1min', tz=tz)

    opens = np.full(390, open_price)
    highs = np.full(390, open_price + 0.5)
    lows = np.full(390, open_price - 0.5)
    closes = np.full(390, open_price)

    # First bar (9:30): set the probe range
    highs[0] = probe_high
    lows[0] = probe_low
    opens[0] = open_price
    closes[0] = open_price  # close inside probe range

    if breakout_pattern == 'flat':
        # All subsequent bars close within probe
        mid = (probe_high + probe_low) / 2
        closes[1:] = mid
        highs[1:] = probe_high - 0.5  # stay below probe_high
        lows[1:] = probe_low + 0.5
    elif breakout_pattern == 'break_up':
        # Bar 1 closes above probe_high
        closes[1] = probe_high + 2.0
        highs[1] = probe_high + 2.5
        lows[1] = probe_high - 0.5
    elif breakout_pattern == 'break_down':
        # Bar 1 closes below probe_low
        closes[1] = probe_low - 2.0
        highs[1] = probe_low + 0.5
        lows[1] = probe_low - 2.5
    elif breakout_pattern == 'break_up_delayed':
        # Bars 1-5 stay within, bar 6 breaks up
        closes[1:6] = (probe_high + probe_low) / 2
        highs[1:6] = probe_high - 0.5
        lows[1:6] = probe_low + 0.5
        closes[6] = probe_high + 3.0
        highs[6] = probe_high + 3.5
        lows[6] = probe_high - 1.0

    df = pd.DataFrame({
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': np.full(390, 1000),
    }, index=idx)
    return df


class TestBasicBreakouts:
    def test_flat_day_no_signal(self):
        df = make_m1_day(breakout_pattern='flat')
        signals = detect_torb_signals(df, probe_time_minutes=1)
        assert len(signals) == 0

    def test_long_breakout_emits_one_long(self):
        df = make_m1_day(breakout_pattern='break_up')
        signals = detect_torb_signals(df, probe_time_minutes=1)
        assert len(signals) == 1
        assert signals[0].direction == TORBDirection.LONG
        assert signals[0].probe_high == 4705.0
        assert signals[0].probe_low == 4695.0
        # Trigger close > probe_high
        assert signals[0].trigger_close > 4705.0

    def test_short_breakout_emits_one_short(self):
        df = make_m1_day(breakout_pattern='break_down')
        signals = detect_torb_signals(df, probe_time_minutes=1)
        assert len(signals) == 1
        assert signals[0].direction == TORBDirection.SHORT
        assert signals[0].trigger_close < 4695.0

    def test_delayed_breakout_captured(self):
        df = make_m1_day(breakout_pattern='break_up_delayed')
        signals = detect_torb_signals(df, probe_time_minutes=1)
        assert len(signals) == 1
        assert signals[0].direction == TORBDirection.LONG


class TestOnlyOneSignalPerDay:
    def test_first_breakout_wins(self):
        """If breakout then reverse, only first signal is emitted."""
        df = make_m1_day(breakout_pattern='break_up')
        # Manually add a bearish break later (but TORB should NOT emit it)
        df.loc[df.index[10], 'close'] = 4690.0
        df.loc[df.index[10], 'low'] = 4689.0
        signals = detect_torb_signals(df, probe_time_minutes=1)
        assert len(signals) == 1
        assert signals[0].direction == TORBDirection.LONG


class TestProbeTimeParameter:
    def test_probe_time_2min_uses_first_2_bars(self):
        """Probe 2-min: range is union of bar 0 and bar 1."""
        df = make_m1_day(
            probe_high=4705.0, probe_low=4695.0, breakout_pattern='flat'
        )
        # Bar 1 has high 4710 (extends the probe up)
        df.loc[df.index[1], 'high'] = 4710.0
        df.loc[df.index[1], 'low'] = 4695.0  # still inside
        # Bar 2 closes at 4708 (above 2-bar probe max 4710? no, below)
        df.loc[df.index[2], 'close'] = 4707.0
        df.loc[df.index[2], 'high'] = 4708.0
        df.loc[df.index[2], 'low'] = 4700.0
        # With probe_time=1, close 4707 > probe_high 4705 → LONG
        sig_1 = detect_torb_signals(df, probe_time_minutes=1)
        assert len(sig_1) == 1
        assert sig_1[0].direction == TORBDirection.LONG
        # With probe_time=2, probe_high = 4710, close 4707 not breaking → no signal
        sig_2 = detect_torb_signals(df, probe_time_minutes=2)
        assert len(sig_2) == 0


class TestCutoff:
    def test_signal_before_cutoff_emitted(self):
        df = make_m1_day(breakout_pattern='break_up')
        signals = detect_torb_signals(
            df, probe_time_minutes=1,
            monitoring_cutoff_hour=15, monitoring_cutoff_minute=30,
        )
        assert len(signals) == 1

    def test_signal_after_cutoff_suppressed(self):
        """Breakout at 15:45 should be suppressed by cutoff 15:30."""
        df = make_m1_day(probe_high=4705.0, probe_low=4695.0, breakout_pattern='flat')
        # 15:45 is minute index 375 (9:30 + 6h15min = 15:45)
        df.loc[df.index[375], 'close'] = 4720.0
        df.loc[df.index[375], 'high'] = 4722.0
        df.loc[df.index[375], 'low'] = 4710.0
        signals = detect_torb_signals(
            df, probe_time_minutes=1,
            monitoring_cutoff_hour=15, monitoring_cutoff_minute=30,
        )
        assert len(signals) == 0


class TestMultiDay:
    def test_two_days_two_signals(self):
        df1 = make_m1_day(date_str='2024-01-02', breakout_pattern='break_up')
        df2 = make_m1_day(date_str='2024-01-03', breakout_pattern='break_down')
        df = pd.concat([df1, df2])
        signals = detect_torb_signals(df, probe_time_minutes=1)
        assert len(signals) == 2
        assert signals[0].direction == TORBDirection.LONG
        assert signals[1].direction == TORBDirection.SHORT
        # Different trading days
        assert signals[0].trading_day != signals[1].trading_day


class TestValidation:
    def test_naive_index_raises(self):
        idx = pd.date_range('2024-01-02 14:30:00', periods=10, freq='1min')
        df = pd.DataFrame({
            'open': np.ones(10), 'high': np.ones(10),
            'low': np.ones(10), 'close': np.ones(10), 'volume': np.ones(10),
        }, index=idx)
        with pytest.raises(ValueError, match='tz-aware'):
            detect_torb_signals(df)

    def test_missing_column_raises(self):
        idx = pd.date_range('2024-01-02 14:30:00', periods=10, freq='1min', tz='UTC')
        df = pd.DataFrame({'high': np.ones(10), 'low': np.ones(10)}, index=idx)
        with pytest.raises(ValueError, match='Missing'):
            detect_torb_signals(df)

    def test_probe_time_zero_raises(self):
        df = make_m1_day()
        with pytest.raises(ValueError, match='probe_time_minutes'):
            detect_torb_signals(df, probe_time_minutes=0)

    def test_empty_dataframe_returns_empty(self):
        empty = pd.DataFrame(
            columns=['open', 'high', 'low', 'close', 'volume'],
            index=pd.DatetimeIndex([], tz='UTC'),
        )
        assert detect_torb_signals(empty) == []


class TestMissingOpeningBar:
    def test_no_0930_bar_no_signal(self):
        """If the day has no 9:30 bar (holiday/early close), skip it."""
        # Build a day starting at 10:00 instead of 9:30
        start_ny = pd.Timestamp('2024-01-02 10:00:00', tz='America/New_York')
        start_utc = start_ny.tz_convert('UTC')
        idx = pd.date_range(start_utc, periods=100, freq='1min', tz='UTC')
        df = pd.DataFrame({
            'open': np.full(100, 4700.0),
            'high': np.full(100, 4720.0),  # big range
            'low': np.full(100, 4680.0),
            'close': np.full(100, 4710.0),  # close above hypothetical probe
            'volume': np.full(100, 1000),
        }, index=idx)
        signals = detect_torb_signals(df)
        assert len(signals) == 0


class TestOutput:
    def test_signals_sorted_chronologically(self):
        df1 = make_m1_day(date_str='2024-01-04', breakout_pattern='break_up')
        df2 = make_m1_day(date_str='2024-01-02', breakout_pattern='break_down')
        df3 = make_m1_day(date_str='2024-01-03', breakout_pattern='break_up')
        df = pd.concat([df1, df2, df3]).sort_index()
        signals = detect_torb_signals(df, probe_time_minutes=1)
        assert len(signals) == 3
        # Check chronological order
        for i in range(len(signals) - 1):
            assert signals[i].timestamp < signals[i + 1].timestamp

    def test_dataframe_conversion(self):
        df = make_m1_day(breakout_pattern='break_up')
        signals = detect_torb_signals(df, probe_time_minutes=1)
        sig_df = torb_signals_to_dataframe(signals)
        assert len(sig_df) == 1
        assert list(sig_df.columns) == [
            'bar_index', 'timestamp', 'direction', 'probe_high',
            'probe_low', 'trigger_close', 'trading_day',
        ]
        assert sig_df.iloc[0]['direction'] == 'long'

    def test_empty_dataframe_conversion(self):
        sig_df = torb_signals_to_dataframe([])
        assert len(sig_df) == 0
        # Must still have all columns
        assert 'direction' in sig_df.columns


class TestBarIndexCorrectness:
    def test_bar_index_points_to_correct_bar(self):
        df = make_m1_day(breakout_pattern='break_up')
        signals = detect_torb_signals(df, probe_time_minutes=1)
        s = signals[0]
        # The trigger close should match df.iloc[s.bar_index]['close']
        assert df.iloc[s.bar_index]['close'] == s.trigger_close
        # And the timestamp should match
        assert df.index[s.bar_index] == s.timestamp
