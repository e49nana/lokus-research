"""Tests for src/utils/atr.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.atr import compute_true_range, compute_atr, atr_at_timestamp


def make_bars(
    n: int = 10,
    high_base: float = 105.0,
    low_base: float = 95.0,
    close_base: float = 100.0,
    freq: str = '15min',
    start: str = '2024-01-02 14:30:00',
    tz: str = 'UTC',
) -> pd.DataFrame:
    """Create a simple DataFrame of test bars."""
    idx = pd.date_range(start, periods=n, freq=freq, tz=tz)
    return pd.DataFrame({
        'open': np.full(n, close_base - 0.5),
        'high': np.full(n, high_base),
        'low': np.full(n, low_base),
        'close': np.full(n, close_base),
        'volume': np.full(n, 1000),
    }, index=idx)


class TestTrueRange:
    def test_flat_series_true_range_is_constant(self):
        df = make_bars(n=5, high_base=105.0, low_base=95.0, close_base=100.0)
        tr = compute_true_range(df)
        # high - low = 10 for each bar; with flat closes, no gap, all TR = 10
        assert len(tr) == 5
        assert all(tr == 10.0)

    def test_first_bar_uses_high_low_only(self):
        df = make_bars(n=3)
        df.loc[df.index[0], 'high'] = 110.0
        df.loc[df.index[0], 'low'] = 90.0
        df.loc[df.index[0], 'close'] = 100.0
        tr = compute_true_range(df)
        # No prev_close for bar 0, so TR = high - low = 20
        assert tr.iloc[0] == 20.0

    def test_gap_up_detected_by_high_prev_close(self):
        df = make_bars(n=3, close_base=100.0, high_base=105.0, low_base=95.0)
        # Bar 1: gap up, high = 120, low = 115, prev_close = 100
        df.loc[df.index[1], 'high'] = 120.0
        df.loc[df.index[1], 'low'] = 115.0
        df.loc[df.index[1], 'close'] = 118.0
        tr = compute_true_range(df)
        # TR bar 1 = max(120-115, |120-100|, |115-100|) = max(5, 20, 15) = 20
        assert tr.iloc[1] == 20.0

    def test_gap_down_detected_by_low_prev_close(self):
        df = make_bars(n=3, close_base=100.0)
        # Bar 1: gap down, high = 85, low = 80, prev_close = 100
        df.loc[df.index[1], 'high'] = 85.0
        df.loc[df.index[1], 'low'] = 80.0
        df.loc[df.index[1], 'close'] = 82.0
        tr = compute_true_range(df)
        # TR bar 1 = max(85-80, |85-100|, |80-100|) = max(5, 15, 20) = 20
        assert tr.iloc[1] == 20.0

    def test_empty_dataframe_returns_empty_series(self):
        df = pd.DataFrame(columns=['high', 'low', 'close'])
        tr = compute_true_range(df)
        assert len(tr) == 0

    def test_missing_column_raises(self):
        df = pd.DataFrame({'high': [1], 'low': [1]})  # no close
        with pytest.raises(ValueError, match='Missing'):
            compute_true_range(df)


class TestATR:
    def test_atr_flat_series_equals_range(self):
        df = make_bars(n=20, high_base=105.0, low_base=95.0)
        atr = compute_atr(df, n=14)
        # Each bar has TR = 10, so ATR should be 10 from bar 13 onwards
        assert atr.iloc[-1] == 10.0
        # First 13 bars should be NaN
        assert atr.iloc[:13].isna().all()
        assert not atr.iloc[13:].isna().any()

    def test_atr_with_different_n(self):
        df = make_bars(n=10)
        atr5 = compute_atr(df, n=5)
        atr3 = compute_atr(df, n=3)
        # With n=3, first 2 bars NaN; with n=5, first 4 bars NaN
        assert atr3.iloc[:2].isna().all()
        assert not atr3.iloc[2:].isna().any()
        assert atr5.iloc[:4].isna().all()
        assert not atr5.iloc[4:].isna().any()

    def test_atr_invalid_n_raises(self):
        df = make_bars(n=10)
        with pytest.raises(ValueError, match='n must be'):
            compute_atr(df, n=0)

    def test_atr_smaller_than_n_all_nan(self):
        df = make_bars(n=5)
        atr = compute_atr(df, n=14)
        assert atr.isna().all()

    def test_atr_name_reflects_window(self):
        df = make_bars(n=20)
        atr = compute_atr(df, n=14)
        assert atr.name == 'atr_14'


class TestAtrAtTimestamp:
    def test_returns_last_valid_value_before_target(self):
        df = make_bars(n=20, start='2024-01-02 14:30:00', freq='15min')
        atr = compute_atr(df, n=5)
        target = df.index[10]
        val = atr_at_timestamp(atr, target)
        assert val == atr.iloc[10]

    def test_returns_last_available_if_target_after_all_bars(self):
        df = make_bars(n=20, start='2024-01-02 14:30:00', freq='15min')
        atr = compute_atr(df, n=5)
        target = df.index[-1] + pd.Timedelta(days=5)
        val = atr_at_timestamp(atr, target)
        assert val == atr.iloc[-1]

    def test_returns_nan_if_target_before_any_valid(self):
        df = make_bars(n=20, start='2024-01-02 14:30:00', freq='15min')
        atr = compute_atr(df, n=5)
        target = df.index[0] - pd.Timedelta(days=1)
        val = atr_at_timestamp(atr, target)
        assert np.isnan(val)

    def test_returns_nan_on_empty_series(self):
        empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([], tz='UTC'))
        val = atr_at_timestamp(empty, pd.Timestamp('2024-01-02', tz='UTC'))
        assert np.isnan(val)

    def test_no_lookahead_bias(self):
        """Critical: we must never return an ATR value from AFTER the target."""
        df = make_bars(n=30, start='2024-01-02 14:30:00', freq='15min')
        # Vary the values over time
        df['high'] = df['high'] + np.arange(len(df))
        df['low'] = df['low'] - np.arange(len(df))
        atr = compute_atr(df, n=5)

        target = df.index[10]
        val = atr_at_timestamp(atr, target)

        # The value should equal atr at index 10 (not 11, 12, ...)
        assert val == atr.iloc[10]
