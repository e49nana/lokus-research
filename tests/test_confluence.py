"""Unit tests for src.signals.confluence.

Perfect Confluence semantics (Phase 1a answer = (b) with window=3):
  - Three components (MSB, BoS, OB touch) of same direction
  - Must co-occur within a window of 3 bars (span max-min <= 2)
  - Emitted at the bar of the last-completing component
  - Anti-duplicate: requires a new MSB before re-emitting
  - Session filter: suppresses emission on non-tradable slots
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.signals.confluence import (
    CONFLUENCE_WINDOW,
    ConfluenceDirection,
    ConfluenceDetector,
    PerfectConfluence,
    detect_confluences,
)


NY = ZoneInfo("America/New_York")


# ===========================================================================
# Helpers
# ===========================================================================

def _run(highs, lows, closes, timestamps=None, **kwargs):
    """Feed bars to a fresh detector; return all confluence signals."""
    det = ConfluenceDetector(**kwargs)
    signals = []
    if timestamps is None:
        timestamps = [None] * len(highs)
    for i, (h, l, c, ts) in enumerate(zip(highs, lows, closes, timestamps)):
        signals.extend(det.update(
            bar_index=i, high=h, low=l, close=c, timestamp=ts,
        ))
    return det, signals


def _ny(year, month, day, hour, minute):
    return datetime(year, month, day, hour, minute, tzinfo=NY)


# ===========================================================================
# Basic sanity: a flat series produces nothing
# ===========================================================================

class TestNoSignalBaseline:

    def test_flat_series(self):
        n = 50
        _, signals = _run(
            highs=np.full(n, 100.0),
            lows=np.full(n, 99.5),
            closes=np.full(n, 99.75),
            tick_size=1.0, strength=2, break_threshold_ticks=1,
            enforce_session_filter=False,
        )
        assert len(signals) == 0

    def test_rising_series_no_msb(self):
        """A monotonically rising series creates swings but no CHoCH so no MSB
        → no Perfect Confluence."""
        n = 30
        highs = np.linspace(100, 130, n) + np.sin(np.arange(n)) * 0.5
        lows = highs - 1
        closes = highs - 0.5
        _, signals = _run(
            highs, lows, closes,
            tick_size=1.0, strength=2, break_threshold_ticks=1,
            enforce_session_filter=False,
        )
        # May or may not have BoS, but no MSB (no CHoCH) → no confluence
        assert len(signals) == 0


# ===========================================================================
# Full bearish sequence
# ===========================================================================

class TestBearishConfluence:
    """Build a sequence that must trigger a bearish Perfect Confluence."""

    def _build_bearish_scenario(self):
        """Canonical bearish-confluence scenario:
          - swing high at bar 2  (price 110)
          - swing low  at bar 6  (price 102)
          - lower swing high at bar 10  (price 107)  → bearish CHoCH
          - close < 102 - 1 = 101 at bar 14          → bearish MSB (+ bearish BoS)
          - bar 15 retests the bearish OB (high/low of bar 10: high=107, low=106)
                   and bar_low <= 107 and bar_high >= 106 ? we construct it to touch
        """
        highs = [100, 105, 110, 108, 106, 104, 103, 104, 105, 106, 107, 105, 103, 102, 100, 106]
        lows = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 99, 105]
        closes = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 100, 105]
        # At bar 15: bar range [105, 106]; bearish OB is bar 10 [106, 107]
        # Touch check: bar_low(105) <= ob_top(107) AND bar_high(106) >= ob_bottom(106) → TRUE
        return highs, lows, closes

    def test_emits_bearish_confluence(self):
        highs, lows, closes = self._build_bearish_scenario()
        _, signals = _run(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
            enforce_session_filter=False,
        )
        bearish = [s for s in signals if s.direction == ConfluenceDirection.BEARISH]
        assert len(bearish) >= 1, f"Expected at least one bearish, got {signals}"

    def test_confluence_bar_is_within_window(self):
        """Emission bar = bar of the last-completing component. The span
        of the three components must be < 3."""
        highs, lows, closes = self._build_bearish_scenario()
        _, signals = _run(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
            enforce_session_filter=False,
        )
        for sig in signals:
            bars = [sig.msb_bar, sig.bos_bar, sig.touch_bar]
            span = max(bars) - min(bars)
            assert span < 3, (
                f"Signal at bar {sig.bar_index} has span {span}; bars={bars}"
            )
            assert max(bars) == sig.bar_index, (
                f"Emission should be at max(bars)={max(bars)}, got {sig.bar_index}"
            )

    def test_confluence_ob_levels_match_pivot_bar(self):
        """The OB top/bottom in the signal = high/low of the pivot bar."""
        highs, lows, closes = self._build_bearish_scenario()
        _, signals = _run(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
            enforce_session_filter=False,
        )
        bearish = [s for s in signals if s.direction == ConfluenceDirection.BEARISH]
        # Swing high at bar 10: high=107, low=106
        sig = bearish[0]
        assert sig.ob_top == pytest.approx(107.0)
        assert sig.ob_bottom == pytest.approx(106.0)


# ===========================================================================
# Window semantics (the heart of Sola's answer (b) N=3)
# ===========================================================================

class TestWindowSemantics:

    def test_window_of_zero_forces_same_bar(self):
        """window=1 means the three events must be on the SAME bar
        (span = 0, max - min = 0 < 1). This is option (a) strict."""
        # Build a scenario where MSB and BoS and touch are NOT on the same bar
        # → no confluence emitted under window=1.
        highs = [100, 105, 110, 108, 106, 104, 103, 104, 105, 106, 107, 105, 103, 102, 100, 106]
        lows = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 99, 105]
        closes = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 100, 105]
        _, signals = _run(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
            window=1,
            enforce_session_filter=False,
        )
        # With window=1 we expect fewer or zero signals vs window=3
        _, signals_w3 = _run(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
            window=3,
            enforce_session_filter=False,
        )
        assert len(signals) <= len(signals_w3)

    def test_window_larger_increases_signals(self):
        """A wider window should catch at least as many signals as a narrower
        one. The count is monotone-non-decreasing in window size."""
        highs = [100, 105, 110, 108, 106, 104, 103, 104, 105, 106, 107, 105, 103, 102, 100, 106]
        lows = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 99, 105]
        closes = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 100, 105]

        counts = []
        for w in [1, 2, 3, 5, 10]:
            _, signals = _run(
                highs, lows, closes,
                strength=2, break_threshold_ticks=1, tick_size=1.0,
                window=w,
                enforce_session_filter=False,
            )
            counts.append(len(signals))
        # Monotone non-decreasing
        assert all(counts[i] <= counts[i + 1] for i in range(len(counts) - 1)), \
            f"Signal count should be monotone in window size, got {counts}"


# ===========================================================================
# Anti-duplicate lock
# ===========================================================================

class TestAntiDuplicate:
    """After emitting a confluence, subsequent bars that keep touching the
    same OB should NOT re-emit without a new MSB."""

    def test_no_duplicate_while_touching_ob(self):
        # Build a scenario where bar 15 emits confluence, then bars 16-20 also
        # touch the OB (but no new MSB) — should NOT re-emit.
        highs = [100, 105, 110, 108, 106, 104, 103, 104, 105, 106, 107,
                 105, 103, 102, 100, 106, 106, 106, 106, 106, 106]
        lows = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106,
                104, 102, 101, 99, 105, 105, 105, 105, 105, 105]
        closes = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106,
                  104, 102, 101, 100, 105, 105, 105, 105, 105, 105]

        _, signals = _run(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
            enforce_session_filter=False,
        )
        bearish = [s for s in signals if s.direction == ConfluenceDirection.BEARISH]
        assert len(bearish) == 1, (
            f"Expected exactly 1 bearish confluence (anti-dup lock), "
            f"got {len(bearish)}: {bearish}"
        )


# ===========================================================================
# Session filter
# ===========================================================================

class TestSessionFilter:

    def test_confluence_during_lunch_suppressed(self):
        """If the completing bar falls during the lunch slot (12:00-13:30 ET),
        the confluence must NOT be emitted."""
        # Build a timestamp series centered on lunch
        # We use bars with tz-aware datetimes. The exact values don't matter
        # for the confluence logic; only slot classification does.
        # Build enough bars at lunch time to cover the scenario.
        highs = [100, 105, 110, 108, 106, 104, 103, 104, 105, 106, 107, 105, 103, 102, 100, 106]
        lows = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 99, 105]
        closes = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 100, 105]

        # All bars during lunch — emission bar would be 15 = still lunch
        lunch_start = _ny(2026, 4, 15, 12, 0)
        timestamps = [lunch_start + pd.Timedelta(minutes=15 * i) for i in range(len(highs))]
        # 16 bars * 15 min = 4 hours from 12:00 → last bar is at 15:45, in afternoon
        # We need to force all into lunch; use 1-min bars instead
        timestamps = [lunch_start + pd.Timedelta(minutes=1 * i) for i in range(len(highs))]

        _, signals = _run(
            highs, lows, closes,
            timestamps=timestamps,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
            enforce_session_filter=True,
        )
        assert len(signals) == 0, f"Expected no signal during lunch, got {signals}"

    def test_confluence_during_morning_allowed(self):
        """Same scenario but timestamps in morning session → signal emitted."""
        highs = [100, 105, 110, 108, 106, 104, 103, 104, 105, 106, 107, 105, 103, 102, 100, 106]
        lows = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 99, 105]
        closes = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 100, 105]

        morning_start = _ny(2026, 4, 15, 10, 0)
        timestamps = [morning_start + pd.Timedelta(minutes=1 * i) for i in range(len(highs))]

        _, signals = _run(
            highs, lows, closes,
            timestamps=timestamps,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
            enforce_session_filter=True,
        )
        # Now signal should be present
        assert any(s.direction == ConfluenceDirection.BEARISH for s in signals), \
            "Expected at least one bearish confluence in morning session"


# ===========================================================================
# DataFrame wrapper
# ===========================================================================

class TestDetectConfluences:

    def test_basic_usage(self):
        df = pd.DataFrame({
            "high": [100, 105, 110, 108, 106, 104, 103, 104, 105, 106,
                     107, 105, 103, 102, 100, 106],
            "low":  [99, 104, 109, 107, 105, 103, 102, 103, 104, 105,
                     106, 104, 102, 101, 99, 105],
            "close":[99, 104, 109, 107, 105, 103, 102, 103, 104, 105,
                     106, 104, 102, 101, 100, 105],
        })
        signals = detect_confluences(
            df,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
            enforce_session_filter=False,
        )
        assert isinstance(signals, list)
        assert all(isinstance(s, PerfectConfluence) for s in signals)

    def test_requires_tz_aware_index_if_session_filter(self):
        df = pd.DataFrame({
            "high": [100, 101, 102],
            "low":  [99, 100, 101],
            "close":[99.5, 100.5, 101.5],
        })
        with pytest.raises(ValueError, match="timestamp_col|tz-aware"):
            detect_confluences(df, enforce_session_filter=True)


# ===========================================================================
# Defaults sanity check
# ===========================================================================

class TestDefaults:

    def test_default_window_is_three(self):
        det = ConfluenceDetector()
        assert det.window == 3

    def test_default_strength_matches_spec(self):
        det = ConfluenceDetector()
        assert det.strength == 5
        assert det.break_threshold_ticks == 2
        assert det.tick_size == 0.25

    def test_session_filter_default_on(self):
        det = ConfluenceDetector()
        assert det.enforce_session_filter is True
