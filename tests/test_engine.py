"""Unit tests for src.backtest.engine."""

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.utils.contracts import MES, MNQ
from src.utils.time_utils import SkipCalendar
from src.backtest.engine import (
    BacktestEngine,
    BacktestResult,
    SkipReason,
    SkippedSignal,
)
from src.data_loader import generate_synthetic_ohlcv


NY = ZoneInfo("America/New_York")


# ===========================================================================
# Helpers to build deterministic scenarios
# ===========================================================================

def _build_bearish_scenario_df() -> pd.DataFrame:
    """Same bearish confluence-generating sequence as in test_confluence.py,
    plus 15 extra bars to give the trade simulator room to work.

    Signal is emitted around bar 15. Then we need 2+ subsequent bars for
    the trade simulation (SL/TP resolution).
    """
    highs = [100, 105, 110, 108, 106, 104, 103, 104, 105, 106,
             107, 105, 103, 102, 100, 106,
             # 15 more bars for trade management (drift lower)
             104, 102, 100, 98, 96, 94, 92, 90, 88, 86,
             84, 82, 80, 78, 76]
    lows = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105,
            106, 104, 102, 101, 99, 105,
            103, 101, 99, 97, 95, 93, 91, 89, 87, 85,
            83, 81, 79, 77, 75]
    opens = [99.5, 104.5, 109.5, 107.5, 105.5, 103.5, 102.5, 103.5, 104.5, 105.5,
             106.5, 104.5, 102.5, 101.5, 99.5, 105.5,
             103.5, 101.5, 99.5, 97.5, 95.5, 93.5, 91.5, 89.5, 87.5, 85.5,
             83.5, 81.5, 79.5, 77.5, 75.5]
    closes = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105,
              106, 104, 102, 101, 100, 105,
              103, 101, 99, 97, 95, 93, 91, 89, 87, 85,
              83, 81, 79, 77, 75]

    n = len(highs)
    # Use 1-min bars in MORNING session so the session filter doesn't skip
    start_ts = datetime(2026, 4, 15, 10, 0, tzinfo=NY)
    idx = pd.DatetimeIndex(
        [start_ts + timedelta(minutes=i) for i in range(n)],
        tz=NY,
    )
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes},
        index=idx,
    )


def _build_flat_scenario_df(n: int = 100) -> pd.DataFrame:
    """A flat series — no signals should be detected."""
    start_ts = datetime(2026, 4, 15, 10, 0, tzinfo=NY)
    idx = pd.DatetimeIndex(
        [start_ts + timedelta(minutes=i) for i in range(n)],
        tz=NY,
    )
    return pd.DataFrame({
        "open": np.full(n, 5000.0),
        "high": np.full(n, 5000.5),
        "low": np.full(n, 4999.5),
        "close": np.full(n, 5000.0),
    }, index=idx)


def _engine_with_permissive_params() -> BacktestEngine:
    """Engine config for testing synthetic series (lower strength, smaller
    thresholds, tick_size=1.0). Not for real backtests — for scenario tests."""
    return BacktestEngine(
        contract=MES,
        strength=2,
        break_threshold_ticks=1,
        confluence_window=3,
    )


# ===========================================================================
# Baseline: no signal means no trade
# ===========================================================================

class TestNoSignal:

    def test_flat_series_produces_zero_trades(self):
        df = _build_flat_scenario_df(n=100)
        engine = BacktestEngine(contract=MES)
        result = engine.run(df)

        assert result.n_trades == 0
        assert result.n_signals == 0
        assert result.bars_processed == 100
        assert result.trades_df().empty
        # summary() must work on empty results
        assert "0 trades" in result.summary()


# ===========================================================================
# Signal → trade integration
# ===========================================================================

class TestSingleTradeFlow:

    def test_bearish_scenario_produces_at_least_one_trade(self):
        df = _build_bearish_scenario_df()
        engine = BacktestEngine(
            contract=MES, strength=2, break_threshold_ticks=1,
            # Use looser risk so trades have a chance to resolve within our
            # short synthetic series
            sl_usd=25.0, tp_usd=50.0, be_trigger_usd=15.0,
        )
        result = engine.run(df)

        assert result.signals_detected >= 1
        assert result.n_trades >= 1

        trade = result.trades[0]
        assert trade.symbol == "MES"
        assert trade.direction.value == "short"

    def test_trades_df_has_all_expected_columns(self):
        df = _build_bearish_scenario_df()
        engine = BacktestEngine(
            contract=MES, strength=2, break_threshold_ticks=1,
            sl_usd=25.0, tp_usd=50.0, be_trigger_usd=15.0,
        )
        result = engine.run(df)
        tdf = result.trades_df()

        expected_cols = {
            "signal_bar", "entry_bar", "exit_bar", "direction",
            "entry_timestamp", "exit_timestamp",
            "entry_price", "exit_price",
            "exit_reason", "duration_minutes",
            "gross_pnl_usd", "commission_usd", "net_pnl_usd",
            "symbol", "quantity",
        }
        missing = expected_cols - set(tdf.columns)
        assert not missing, f"Missing columns: {missing}"


# ===========================================================================
# One-trade-at-a-time rule
# ===========================================================================

class TestPositionLock:

    def test_signal_during_open_position_is_skipped(self):
        """Build a scenario where TWO signals fire, but the first is still
        open when the second arrives. Second must be skipped."""
        # We'll use the bearish scenario and make the trade last long
        # (wide SL/TP so it doesn't exit quickly), then a second signal
        # should land during the open position.
        df = _build_bearish_scenario_df()

        # Very wide SL/TP so the trade runs to end-of-data
        engine = BacktestEngine(
            contract=MES, strength=2, break_threshold_ticks=1,
            sl_usd=1000.0, tp_usd=2000.0, be_trigger_usd=500.0,
        )
        result = engine.run(df)

        # If multiple signals were emitted, those after the first trade
        # should appear in skipped_signals with POSITION_ALREADY_OPEN
        if result.signals_detected >= 2:
            skip_reasons = [s.reason for s in result.skipped_signals]
            assert SkipReason.POSITION_ALREADY_OPEN in skip_reasons


# ===========================================================================
# Skip calendar rule
# ===========================================================================

class TestSkipCalendar:

    def test_signal_on_skip_date_is_not_traded(self, tmp_path):
        # Build a skip-calendar with our test date included
        df = _build_bearish_scenario_df()
        signal_date = df.index[0].date()  # 2026-04-15

        cal_path = tmp_path / "skip.csv"
        cal_path.write_text(
            f"date,reason\n{signal_date},TestSkip\n"
        )
        from src.utils.time_utils import load_skip_calendar
        cal = load_skip_calendar(cal_path)

        engine = BacktestEngine(
            contract=MES, strength=2, break_threshold_ticks=1,
            sl_usd=25.0, tp_usd=50.0, be_trigger_usd=15.0,
        )
        result = engine.run(df, skip_calendar=cal)

        # Signals were detected but none traded
        if result.signals_detected >= 1:
            assert result.n_trades == 0
            skip_reasons = [s.reason for s in result.skipped_signals]
            assert SkipReason.SKIP_CALENDAR_DATE in skip_reasons


# ===========================================================================
# Reproducibility
# ===========================================================================

class TestReproducibility:

    def test_same_input_same_output(self):
        df = _build_bearish_scenario_df()
        engine = BacktestEngine(
            contract=MES, strength=2, break_threshold_ticks=1,
            sl_usd=25.0, tp_usd=50.0, be_trigger_usd=15.0,
        )
        result1 = engine.run(df)
        result2 = engine.run(df)

        assert result1.n_trades == result2.n_trades
        if result1.n_trades > 0:
            for t1, t2 in zip(result1.trades, result2.trades):
                assert t1.net_pnl_usd == t2.net_pnl_usd
                assert t1.exit_reason == t2.exit_reason


# ===========================================================================
# Input validation
# ===========================================================================

class TestInputValidation:

    def test_rejects_non_datetime_index(self):
        df = pd.DataFrame({
            "open": [5000., 5001.], "high": [5002., 5003.],
            "low": [4998., 4999.], "close": [5001., 5002.],
        })  # default RangeIndex
        engine = BacktestEngine(contract=MES)
        with pytest.raises(ValueError, match="DatetimeIndex"):
            engine.run(df)

    def test_rejects_naive_index(self):
        df = pd.DataFrame({
            "open": [5000., 5001.], "high": [5002., 5003.],
            "low": [4998., 4999.], "close": [5001., 5002.],
        }, index=pd.DatetimeIndex(["2026-04-15 10:00", "2026-04-15 10:01"]))
        engine = BacktestEngine(contract=MES)
        with pytest.raises(ValueError, match="tz-aware"):
            engine.run(df)

    def test_rejects_missing_column(self):
        df = pd.DataFrame({
            "open": [5000., 5001.], "high": [5002., 5003.],
            # no 'low' or 'close'
        }, index=pd.DatetimeIndex(["2026-04-15 10:00", "2026-04-15 10:01"], tz=NY))
        engine = BacktestEngine(contract=MES)
        with pytest.raises(ValueError, match="Missing required column"):
            engine.run(df)


# ===========================================================================
# Smoke test with synthetic data
# ===========================================================================

class TestSmokeTest:
    """Run the engine on larger synthetic data to verify it doesn't crash."""

    def test_synthetic_500_bars(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30",
            n_bars=500,
            freq="1min",
            volatility=1.0,  # bigger moves → more chance of signals
            seed=42,
        )
        engine = BacktestEngine(contract=MES)
        result = engine.run(df)

        # Should complete without error
        assert result.bars_processed == 500
        # Summary is readable
        assert "MES" in result.summary()
        assert "Bars" in result.summary()

    def test_synthetic_2000_bars_realism(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30",
            n_bars=2000,
            freq="1min",
            volatility=0.5,
            seed=7,
        )
        engine = BacktestEngine(contract=MES)
        result = engine.run(df)

        # Sanity: n_trades <= n_signals (can't trade more than detected)
        assert result.n_trades <= result.n_signals
        # Sanity: trades + skipped = signals (accounting identity)
        assert result.n_trades + result.n_skipped == result.n_signals


# ===========================================================================
# BacktestResult API
# ===========================================================================

class TestBacktestResultAPI:

    def test_skipped_breakdown(self):
        """The breakdown dict should sum to n_skipped."""
        df = _build_bearish_scenario_df()
        engine = BacktestEngine(
            contract=MES, strength=2, break_threshold_ticks=1,
            sl_usd=1000.0, tp_usd=2000.0, be_trigger_usd=500.0,  # wide → locks
        )
        result = engine.run(df)

        breakdown = result.skipped_breakdown()
        assert sum(breakdown.values()) == result.n_skipped

    def test_summary_contains_key_info(self):
        df = _build_bearish_scenario_df()
        engine = BacktestEngine(
            contract=MES, strength=2, break_threshold_ticks=1,
            sl_usd=25.0, tp_usd=50.0, be_trigger_usd=15.0,
        )
        result = engine.run(df)
        summary = result.summary()

        # Summary should mention symbol, bars, signals
        assert "MES" in summary
        assert "Bars" in summary
        assert "Signals" in summary
