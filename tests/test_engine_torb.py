"""Tests for src/backtest/engine_torb.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine_torb import (
    TORBBacktestEngine,
    TORBBacktestResult,
    SkipReason,
)
from src.execution.trade_simulator import Direction, ExitReason
from src.signals.torb import TORBDirection
from src.utils.contracts import MES
from src.utils.atr import compute_atr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_m1_day(
    date_str: str = "2024-01-02",
    probe_high: float = 4705.0,
    probe_low: float = 4695.0,
    pattern: str = "break_up_then_flat",
    tz: str = "UTC",
) -> pd.DataFrame:
    """Build one trading day of M1 bars (NY 9:30 → 16:00).

    Patterns:
      flat                 : no breakout all day (close stays within probe)
      break_up_then_flat   : bar 1 closes above probe; then flat (TIME_STOP)
      break_up_then_sl     : bar 1 break up; bar 5 dumps to trigger SL
      break_down_then_flat : bar 1 closes below probe; flat (TIME_STOP)
    """
    start_ny = pd.Timestamp(f"{date_str} 09:30:00", tz="America/New_York")
    start_utc = start_ny.tz_convert("UTC")
    idx = pd.date_range(start_utc, periods=390, freq="1min", tz=tz)

    mid = (probe_high + probe_low) / 2
    opens = np.full(390, mid)
    highs = np.full(390, mid + 0.25)
    lows = np.full(390, mid - 0.25)
    closes = np.full(390, mid)

    # Bar 0 (9:30): sets the probe range
    highs[0] = probe_high
    lows[0] = probe_low
    opens[0] = mid
    closes[0] = mid

    if pattern == "flat":
        highs[1:] = probe_high - 0.5
        lows[1:] = probe_low + 0.5
        closes[1:] = mid
    elif pattern == "break_up_then_flat":
        # Bar 1 breaks up
        closes[1] = probe_high + 2.0
        highs[1] = probe_high + 2.5
        lows[1] = probe_high - 0.5
        # Then flat at new level (no SL trigger, no more motion)
        closes[2:] = probe_high + 2.0
        highs[2:] = probe_high + 2.25
        lows[2:] = probe_high + 1.75
    elif pattern == "break_up_then_sl":
        # Bar 1 breaks up
        closes[1] = probe_high + 2.0
        highs[1] = probe_high + 2.5
        lows[1] = probe_high - 0.5
        # Bars 2-4 consolidate near entry
        closes[2:5] = probe_high + 2.0
        highs[2:5] = probe_high + 2.5
        lows[2:5] = probe_high + 1.0
        # Bar 5: strong dump that pierces a typical ATR SL (~5 points below entry)
        lows[5] = probe_high - 10.0       # big dip
        highs[5] = probe_high + 1.0
        closes[5] = probe_high - 8.0
        opens[5] = probe_high + 1.0
        # Then rest of day flat at new lower level
        closes[6:] = probe_high - 8.0
        highs[6:] = probe_high - 7.5
        lows[6:] = probe_high - 8.5
    elif pattern == "break_down_then_flat":
        closes[1] = probe_low - 2.0
        highs[1] = probe_low + 0.5
        lows[1] = probe_low - 2.5
        closes[2:] = probe_low - 2.0
        highs[2:] = probe_low - 1.75
        lows[2:] = probe_low - 2.25

    return pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": np.full(390, 1000),
    }, index=idx)


def make_atr_series(df_m1: pd.DataFrame, value: float = 2.0) -> pd.Series:
    """Create a constant ATR series indexed like df_m1 (for simplicity)."""
    return pd.Series(value, index=df_m1.index, name="atr_14")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBasic:
    def test_no_signal_no_trade(self):
        df = make_m1_day(pattern="flat")
        atr = make_atr_series(df)
        engine = TORBBacktestEngine(contract=MES, probe_time_minutes=1)
        result = engine.run(df, atr)
        assert result.n_trades == 0
        assert result.n_signals == 0

    def test_break_up_produces_long_trade(self):
        df = make_m1_day(pattern="break_up_then_flat")
        atr = make_atr_series(df, value=2.0)
        engine = TORBBacktestEngine(contract=MES, probe_time_minutes=1)
        result = engine.run(df, atr)
        assert result.n_trades == 1
        t = result.trades[0]
        assert t.direction == Direction.LONG
        assert t.exit_reason == ExitReason.TIME_STOP
        # SL was placed at entry - 2 * 1.5 = entry - 3 points
        # entry = probe_high + 2 + 1 tick = 4707.25
        # SL initial = 4707.25 - 3 = 4704.25
        assert abs(t.sl_price_initial - (t.entry_price - 3.0)) < 0.5

    def test_break_down_produces_short_trade(self):
        df = make_m1_day(pattern="break_down_then_flat")
        atr = make_atr_series(df, value=2.0)
        engine = TORBBacktestEngine(contract=MES, probe_time_minutes=1)
        result = engine.run(df, atr)
        assert result.n_trades == 1
        t = result.trades[0]
        assert t.direction == Direction.SHORT


class TestSLHit:
    def test_sl_hit_exits_with_sl_reason(self):
        df = make_m1_day(pattern="break_up_then_sl")
        # Small ATR → tight SL → gets hit by the dip at bar 5
        atr = make_atr_series(df, value=1.0)
        engine = TORBBacktestEngine(contract=MES, probe_time_minutes=1, sl_atr_mult=1.5)
        result = engine.run(df, atr)
        assert result.n_trades == 1
        t = result.trades[0]
        assert t.exit_reason == ExitReason.SL
        # Net PnL should be negative
        assert t.net_pnl_usd < 0


class TestATRAvailability:
    def test_no_atr_skips_signal(self):
        df = make_m1_day(pattern="break_up_then_flat")
        # Empty ATR series → no value available at signal time
        atr = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        engine = TORBBacktestEngine(contract=MES)
        result = engine.run(df, atr)
        assert result.n_trades == 0
        assert result.n_skipped == 1
        assert result.skipped_signals[0].reason == SkipReason.ATR_UNAVAILABLE

    def test_negative_atr_skipped(self):
        df = make_m1_day(pattern="break_up_then_flat")
        atr = pd.Series(-1.0, index=df.index)  # invalid
        engine = TORBBacktestEngine(contract=MES)
        result = engine.run(df, atr)
        assert result.n_trades == 0
        assert result.n_skipped == 1

    def test_sl_distance_scales_with_atr(self):
        """Two runs with different ATR should produce different SL distances."""
        df = make_m1_day(pattern="break_up_then_flat")
        engine = TORBBacktestEngine(contract=MES, sl_atr_mult=1.5)

        atr_small = make_atr_series(df, value=1.0)
        atr_large = make_atr_series(df, value=4.0)

        r_small = engine.run(df, atr_small)
        r_large = engine.run(df, atr_large)

        t_s = r_small.trades[0]
        t_l = r_large.trades[0]

        # SL distance in points = ATR × 1.5
        sl_dist_small = t_s.entry_price - t_s.sl_price_initial
        sl_dist_large = t_l.entry_price - t_l.sl_price_initial

        # Large ATR → 4× larger SL distance
        assert sl_dist_large > 3 * sl_dist_small


class TestMaxOnePosition:
    def test_two_signals_same_day_impossible_but_two_days_both_trade(self):
        """TORB emits max 1 signal per day, so 2 days → 2 trades max."""
        d1 = make_m1_day(date_str="2024-01-02", pattern="break_up_then_flat")
        d2 = make_m1_day(date_str="2024-01-03", pattern="break_down_then_flat")
        df = pd.concat([d1, d2])
        atr = make_atr_series(df, value=2.0)
        engine = TORBBacktestEngine(contract=MES)
        result = engine.run(df, atr)
        assert result.n_trades == 2


class TestCommissionSlippage:
    def test_commission_equals_round_trip(self):
        df = make_m1_day(pattern="break_up_then_flat")
        atr = make_atr_series(df, value=2.0)
        engine = TORBBacktestEngine(contract=MES, quantity=5)
        result = engine.run(df, atr)
        t = result.trades[0]
        # 5 contracts × 2 sides × $1.11/contract/side = $11.10
        assert abs(t.commission_usd - 11.10) < 0.01

    def test_slippage_cost_recorded(self):
        df = make_m1_day(pattern="break_up_then_flat")
        atr = make_atr_series(df, value=2.0)
        engine = TORBBacktestEngine(contract=MES, quantity=5)
        result = engine.run(df, atr)
        t = result.trades[0]
        # Entry (1 tick) + exit (1 tick) = 2 ticks × $1.25 × 5 contracts = $12.50
        assert abs(t.slippage_cost_usd - 12.50) < 0.01


class TestValidation:
    def test_naive_index_raises(self):
        idx = pd.date_range("2024-01-02 14:30:00", periods=10, freq="1min")
        df = pd.DataFrame({
            "open": np.ones(10), "high": np.ones(10),
            "low": np.ones(10), "close": np.ones(10), "volume": np.ones(10),
        }, index=idx)
        atr = pd.Series(1.0, index=idx)
        engine = TORBBacktestEngine(contract=MES)
        with pytest.raises(ValueError, match="tz-aware"):
            engine.run(df, atr)


class TestResultInterface:
    def test_trades_df_has_same_columns_as_phase1a(self):
        df = make_m1_day(pattern="break_up_then_flat")
        atr = make_atr_series(df, value=2.0)
        engine = TORBBacktestEngine(contract=MES)
        result = engine.run(df, atr)
        tdf = result.trades_df()
        expected_cols = {
            "signal_bar", "entry_bar", "exit_bar", "direction",
            "entry_timestamp", "exit_timestamp",
            "entry_price", "exit_price",
            "sl_price_initial", "tp_price", "be_trigger_price",
            "be_armed", "exit_reason",
            "duration_minutes",
            "gross_pnl_usd", "commission_usd",
            "slippage_cost_usd", "net_pnl_usd",
            "symbol", "quantity",
        }
        assert set(tdf.columns) == expected_cols

    def test_summary_does_not_crash(self):
        df = make_m1_day(pattern="break_up_then_flat")
        atr = make_atr_series(df, value=2.0)
        engine = TORBBacktestEngine(contract=MES)
        result = engine.run(df, atr)
        s = result.summary()
        assert "TORBBacktestResult" in s
        assert "MES" in s

    def test_empty_summary_works(self):
        df = make_m1_day(pattern="flat")
        atr = make_atr_series(df)
        engine = TORBBacktestEngine(contract=MES)
        result = engine.run(df, atr)
        s = result.summary()
        assert "0 trades" in s


class TestTimeStopCorrectness:
    def test_exit_at_1530_force_flat(self):
        df = make_m1_day(pattern="break_up_then_flat")
        atr = make_atr_series(df, value=2.0)
        engine = TORBBacktestEngine(contract=MES)
        result = engine.run(df, atr)
        t = result.trades[0]
        assert t.exit_reason == ExitReason.TIME_STOP
        # Exit timestamp in NY should be at 15:30
        ny_exit = t.exit_timestamp.tz_convert("America/New_York")
        assert ny_exit.hour == 15
        assert ny_exit.minute == 30
