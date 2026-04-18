"""Unit tests for src.backtest.baselines.

Each baseline is tested in two ways:
  1. The raw signal generator produces sensible output on hand-crafted data.
  2. The generator + PreGeneratedSignalDetector + BacktestEngine integration
     works end-to-end without modifying the engine's contract.
"""

from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.utils.contracts import MES
from src.backtest.engine import BacktestEngine
from src.backtest.baselines import (
    generate_random_signals,
    calibrate_random_probability,
    generate_orb_signals,
    generate_bos_only_signals,
    PreGeneratedSignalDetector,
    DEFAULT_ORB_END,
)
from src.signals.confluence import PerfectConfluence, ConfluenceDirection
from src.data_loader import generate_synthetic_ohlcv


NY = ZoneInfo("America/New_York")


# ===========================================================================
# Helpers
# ===========================================================================

def _flat_df(n: int = 200, freq: str = "15min") -> pd.DataFrame:
    start = datetime(2026, 4, 15, 9, 30, tzinfo=NY)
    idx = pd.DatetimeIndex(
        [start + pd.Timedelta(f"{15*i}min") for i in range(n)],
        tz=NY,
    )
    return pd.DataFrame({
        "open": np.full(n, 5000.0),
        "high": np.full(n, 5000.5),
        "low": np.full(n, 4999.5),
        "close": np.full(n, 5000.0),
    }, index=idx)


# ===========================================================================
# B0 — Random
# ===========================================================================

class TestRandomSignals:

    def test_zero_probability_produces_zero_signals(self):
        df = _flat_df(n=500)
        signals = generate_random_signals(df, probability=0.0, seed=42)
        assert len(signals) == 0

    def test_probability_one_all_eligible_bars(self):
        """With p=1.0, every eligible (session-filtered) bar must emit."""
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=50, freq="15min", seed=1,
            session_hours_only=True,  # ensures every bar is eligible
        )
        signals = generate_random_signals(df, probability=1.0, seed=42)
        assert len(signals) == len(df)

    def test_reproducibility_same_seed(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=100, freq="15min", seed=1,
        )
        sig1 = generate_random_signals(df, probability=0.2, seed=42)
        sig2 = generate_random_signals(df, probability=0.2, seed=42)
        assert len(sig1) == len(sig2)
        for a, b in zip(sig1, sig2):
            assert a.bar_index == b.bar_index
            assert a.direction == b.direction

    def test_different_seeds_produce_different_signals(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=200, freq="15min", seed=1,
        )
        sig1 = generate_random_signals(df, probability=0.2, seed=1)
        sig2 = generate_random_signals(df, probability=0.2, seed=999)
        # Different seeds should give different signal sets
        bars1 = [s.bar_index for s in sig1]
        bars2 = [s.bar_index for s in sig2]
        assert bars1 != bars2

    def test_direction_is_roughly_balanced(self):
        """Over a large sample, bull and bear should be ~50/50."""
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=2000, freq="15min", seed=1,
            session_hours_only=True,
        )
        signals = generate_random_signals(df, probability=0.3, seed=42)
        assert len(signals) > 100  # enough for a statistical check
        n_bull = sum(
            1 for s in signals if s.direction == ConfluenceDirection.BULLISH
        )
        frac_bull = n_bull / len(signals)
        # Allow ± 10% deviation from 50/50 on a reasonable sample
        assert 0.4 < frac_bull < 0.6, f"bullish fraction {frac_bull} not ~0.5"

    def test_invalid_probability_raises(self):
        df = _flat_df(n=10)
        with pytest.raises(ValueError, match="probability"):
            generate_random_signals(df, probability=1.5)
        with pytest.raises(ValueError, match="probability"):
            generate_random_signals(df, probability=-0.1)

    def test_respects_session_filter(self):
        """No signals outside the allowed slots."""
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=500, freq="15min", seed=1,
            session_hours_only=False,  # includes off-hours bars
        )
        signals = generate_random_signals(
            df, probability=1.0, seed=42, enforce_session_filter=True,
        )
        # All emitted signals must land on eligible bars
        from src.utils.time_utils import is_signal_allowed_slot
        for s in signals:
            assert is_signal_allowed_slot(df.index[s.bar_index].to_pydatetime())


class TestCalibration:

    def test_calibration_hits_target_in_expectation(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=1000, freq="15min", seed=1,
            session_hours_only=True,
        )
        target = 50
        p = calibrate_random_probability(df, target_n_signals=target)
        # Check expectation by averaging several independent runs
        counts = []
        for seed in range(10):
            sigs = generate_random_signals(df, probability=p, seed=seed)
            counts.append(len(sigs))
        mean_count = np.mean(counts)
        # Should be near target; allow ± 20% because of randomness
        assert abs(mean_count - target) / target < 0.2, (
            f"calibration off: target {target}, mean {mean_count}"
        )

    def test_calibration_raises_on_no_eligible_bars(self):
        # All bars OFF_HOURS: build bars at 3am every day
        idx = pd.DatetimeIndex(
            [datetime(2026, 4, 15, 3, i, tzinfo=NY) for i in range(10)],
            tz=NY,
        )
        df = pd.DataFrame({
            "open": np.full(10, 100.0),
            "high": np.full(10, 101.0),
            "low": np.full(10, 99.0),
            "close": np.full(10, 100.0),
        }, index=idx)
        with pytest.raises(ValueError, match="No eligible"):
            calibrate_random_probability(df, target_n_signals=5)


# ===========================================================================
# B1 — ORB
# ===========================================================================

class TestORBSignals:

    def _build_day_with_breakout(self) -> pd.DataFrame:
        """Build 1 trading day of M15 bars with a clear upward breakout."""
        start = datetime(2026, 4, 15, 9, 30, tzinfo=NY)
        # Bars: 9:30, 9:45 (opening range), then 10:00 onwards
        # Opening range 9:30-10:00: range [4995, 5005]
        # Breakout to the upside at 10:30: close = 5010 > 5005
        times = [
            datetime(2026, 4, 15, h, m, tzinfo=NY)
            for h, m in [
                (9, 30), (9, 45),        # opening range
                (10, 0), (10, 15), (10, 30),  # breakout bars
                (10, 45), (11, 0),       # continuation
            ]
        ]
        data = [
            {"open": 5000, "high": 5005, "low": 4995, "close": 5002},  # 9:30
            {"open": 5002, "high": 5003, "low": 4998, "close": 5000},  # 9:45
            {"open": 5000, "high": 5004, "low": 4999, "close": 5003},  # 10:00: still in range
            {"open": 5003, "high": 5006, "low": 5002, "close": 5005},  # 10:15: still in range (close=high of range)
            {"open": 5005, "high": 5012, "low": 5004, "close": 5010},  # 10:30: BREAKOUT!
            {"open": 5010, "high": 5015, "low": 5008, "close": 5013},  # 10:45: continuation
            {"open": 5013, "high": 5014, "low": 5010, "close": 5012},  # 11:00
        ]
        return pd.DataFrame(data, index=pd.DatetimeIndex(times, tz=NY))

    def test_orb_fires_on_first_breakout(self):
        df = self._build_day_with_breakout()
        signals = generate_orb_signals(df, orb_end_time=DEFAULT_ORB_END)
        assert len(signals) == 1
        assert signals[0].direction == ConfluenceDirection.BULLISH
        # Signal at 10:30 (index 4 in our df)
        assert signals[0].bar_index == 4

    def test_orb_only_one_signal_per_day(self):
        """Once ORB fires, no more signals for that day."""
        df = self._build_day_with_breakout()
        signals = generate_orb_signals(df)
        assert len(signals) == 1

    def test_orb_no_signal_if_no_breakout(self):
        """If close stays inside the range all day, no ORB signal."""
        start = datetime(2026, 4, 15, 9, 30, tzinfo=NY)
        times = [start + pd.Timedelta(f"{15*i}min") for i in range(12)]
        # All closes within [4995, 5005]
        data = [
            {"open": 5000, "high": 5003, "low": 4998, "close": 5000}
            for _ in times
        ]
        df = pd.DataFrame(data, index=pd.DatetimeIndex(times, tz=NY))
        signals = generate_orb_signals(df)
        assert len(signals) == 0

    def test_orb_bearish_breakout(self):
        """Downside breakout → short signal."""
        start = datetime(2026, 4, 15, 9, 30, tzinfo=NY)
        times = [
            datetime(2026, 4, 15, h, m, tzinfo=NY)
            for h, m in [(9, 30), (9, 45), (10, 0), (10, 15), (10, 30)]
        ]
        data = [
            {"open": 5000, "high": 5005, "low": 4995, "close": 5002},  # 9:30
            {"open": 5002, "high": 5003, "low": 4998, "close": 5000},  # 9:45
            {"open": 5000, "high": 5002, "low": 4997, "close": 4998},  # 10:00: in range
            {"open": 4998, "high": 4999, "low": 4992, "close": 4993},  # 10:15: BREAKOUT
            {"open": 4993, "high": 4995, "low": 4990, "close": 4992},
        ]
        df = pd.DataFrame(data, index=pd.DatetimeIndex(times, tz=NY))
        signals = generate_orb_signals(df)
        assert len(signals) == 1
        assert signals[0].direction == ConfluenceDirection.BEARISH

    def test_orb_resets_each_trading_day(self):
        """Two consecutive trading days, each with its own breakout."""
        day1 = self._build_day_with_breakout()
        # Day 2 with the same pattern
        day2 = self._build_day_with_breakout()
        day2.index = day2.index + pd.Timedelta("1 day")
        df = pd.concat([day1, day2]).sort_index()
        signals = generate_orb_signals(df)
        assert len(signals) == 2

    def test_orb_respects_session_filter(self):
        """Breakout during lunch must not produce a signal."""
        times = [
            datetime(2026, 4, 15, h, m, tzinfo=NY)
            for h, m in [(9, 30), (9, 45), (12, 15), (12, 30)]
        ]
        data = [
            {"open": 5000, "high": 5005, "low": 4995, "close": 5002},  # 9:30
            {"open": 5002, "high": 5005, "low": 4998, "close": 5000},  # 9:45
            {"open": 5000, "high": 5012, "low": 4999, "close": 5010},  # 12:15 LUNCH - breakout but filtered
            {"open": 5010, "high": 5015, "low": 5008, "close": 5013},
        ]
        df = pd.DataFrame(data, index=pd.DatetimeIndex(times, tz=NY))
        signals = generate_orb_signals(df, enforce_session_filter=True)
        assert len(signals) == 0


# ===========================================================================
# B2 — BoS-only
# ===========================================================================

class TestBoSOnlySignals:

    def test_flat_series_no_signals(self):
        df = _flat_df(n=200)
        signals = generate_bos_only_signals(
            df, strength=2, break_threshold_ticks=1, tick_size=1.0,
            enforce_session_filter=False,
        )
        assert len(signals) == 0

    def test_uptrend_produces_bullish_bos(self):
        """A clear swing-high-followed-by-break sequence should produce
        at least one bullish BoS signal."""
        highs = [100, 105, 110, 108, 106, 109, 112, 113]  # peak 110, then break at bar 6
        lows = [h - 1 for h in highs]
        closes = highs
        start = datetime(2026, 4, 15, 10, 0, tzinfo=NY)
        idx = pd.DatetimeIndex([
            start + pd.Timedelta(f"{15*i}min") for i in range(len(highs))
        ], tz=NY)
        df = pd.DataFrame({
            "open": [h - 0.5 for h in highs],
            "high": highs, "low": lows, "close": closes,
        }, index=idx)

        signals = generate_bos_only_signals(
            df, strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        assert len(signals) >= 1
        assert any(s.direction == ConfluenceDirection.BULLISH for s in signals)


# ===========================================================================
# Integration: each baseline works end-to-end via PreGeneratedSignalDetector
# ===========================================================================

class TestEngineIntegration:

    def test_random_baseline_through_engine(self):
        """Random signals are consumed correctly by BacktestEngine."""
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=500, freq="15min",
            session_hours_only=True, seed=1,
        )
        signals = generate_random_signals(df, probability=0.1, seed=42)
        pre_det = PreGeneratedSignalDetector(signals)

        engine = BacktestEngine(contract=MES)
        result = engine.run(df, detector=pre_det)

        # Accounting: detected + skipped + traded identity
        assert result.signals_detected == len(signals)
        assert result.n_trades + result.n_skipped == result.n_signals

    def test_orb_baseline_through_engine(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=1000, freq="15min",
            session_hours_only=False,  # include pre-market to test ORB
            volatility=1.5, seed=7,
        )
        signals = generate_orb_signals(df)
        pre_det = PreGeneratedSignalDetector(signals)

        engine = BacktestEngine(contract=MES)
        result = engine.run(df, detector=pre_det)
        assert result.signals_detected == len(signals)

    def test_bos_baseline_through_engine(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=500, freq="15min",
            session_hours_only=True, volatility=1.0, seed=3,
        )
        signals = generate_bos_only_signals(df)
        pre_det = PreGeneratedSignalDetector(signals)

        engine = BacktestEngine(contract=MES)
        result = engine.run(df, detector=pre_det)
        assert result.signals_detected == len(signals)
        # BoS-only typically produces more signals than Perfect Confluence
        # because it has fewer constraints
        # We don't assert a specific count here — just that it runs.
