"""Unit tests for src.signals.order_block."""

import numpy as np
import pandas as pd
import pytest

from src.signals.order_block import (
    OrderBlock,
    OrderBlockTracker,
    add_ob_columns,
)


# ===========================================================================
# OrderBlock data model
# ===========================================================================

class TestOrderBlock:

    def test_basic_properties(self):
        ob = OrderBlock(bar_index=10, top=105.0, bottom=100.0, is_bullish=True)
        assert ob.bar_index == 10
        assert ob.top == 105.0
        assert ob.bottom == 100.0
        assert ob.is_bullish
        assert ob.size == 5.0
        assert ob.midpoint == 102.5

    def test_is_touched_by_strict_interior(self):
        ob = OrderBlock(bar_index=10, top=105.0, bottom=100.0, is_bullish=True)
        # Bar range entirely inside OB
        assert ob.is_touched_by(bar_high=103.0, bar_low=101.0)

    def test_is_touched_by_overlap_from_above(self):
        ob = OrderBlock(bar_index=10, top=105.0, bottom=100.0, is_bullish=True)
        # Bar range crosses the top of OB
        assert ob.is_touched_by(bar_high=107.0, bar_low=103.0)

    def test_is_touched_by_overlap_from_below(self):
        ob = OrderBlock(bar_index=10, top=105.0, bottom=100.0, is_bullish=True)
        # Bar range crosses the bottom
        assert ob.is_touched_by(bar_high=102.0, bar_low=98.0)

    def test_is_touched_by_exact_top_edge(self):
        """Touching the top edge exactly counts as a touch."""
        ob = OrderBlock(bar_index=10, top=105.0, bottom=100.0, is_bullish=True)
        assert ob.is_touched_by(bar_high=105.0, bar_low=104.0)

    def test_is_touched_by_exact_bottom_edge(self):
        ob = OrderBlock(bar_index=10, top=105.0, bottom=100.0, is_bullish=True)
        assert ob.is_touched_by(bar_high=101.0, bar_low=100.0)

    def test_not_touched_entirely_above(self):
        ob = OrderBlock(bar_index=10, top=105.0, bottom=100.0, is_bullish=True)
        assert not ob.is_touched_by(bar_high=110.0, bar_low=106.0)

    def test_not_touched_entirely_below(self):
        ob = OrderBlock(bar_index=10, top=105.0, bottom=100.0, is_bullish=True)
        assert not ob.is_touched_by(bar_high=99.0, bar_low=95.0)

    def test_immutability(self):
        ob = OrderBlock(bar_index=10, top=105.0, bottom=100.0, is_bullish=True)
        with pytest.raises(Exception):  # FrozenInstanceError
            ob.top = 999.0


# ===========================================================================
# OrderBlockTracker — streaming behavior
# ===========================================================================

def triangle_peak(strength: int, peak_offset: int):
    """Symmetric triangle with a clear high at peak_offset."""
    n = 2 * peak_offset + 1
    high = np.zeros(n)
    for i in range(n):
        high[i] = 100.0 - abs(i - peak_offset)
    low = high - 0.5
    return high, low


class TestTrackerSingleSwing:

    def test_no_ob_before_confirmation(self):
        """With strength=5 and a peak at bar 10, no OB exists until bar 15."""
        high, low = triangle_peak(strength=5, peak_offset=10)
        tracker = OrderBlockTracker(strength=5)
        for i in range(10 + 5):  # bars 0..14
            tracker.update(high[i], low[i])
        assert tracker.bullish_ob is None
        assert tracker.bearish_ob is None

    def test_bearish_ob_created_on_swing_high_confirmation(self):
        """Feed through bar 15. Swing high at 10 should create a bearish OB."""
        high, low = triangle_peak(strength=5, peak_offset=10)
        tracker = OrderBlockTracker(strength=5)
        for i in range(11 + 5):  # up to and including confirmation bar
            tracker.update(high[i], low[i])
        assert tracker.bearish_ob is not None
        assert tracker.bearish_ob.bar_index == 10
        assert tracker.bearish_ob.top == pytest.approx(100.0)
        assert tracker.bearish_ob.bottom == pytest.approx(99.5)
        assert not tracker.bearish_ob.is_bullish


class TestTrackerBullishOB:
    """Bullish OB comes from a swing LOW, not a swing high."""

    def test_bullish_ob_created_on_swing_low(self):
        # Inverted triangle: valley at bar 10
        n = 21
        low = np.zeros(n)
        for i in range(n):
            low[i] = 100.0 + abs(i - 10)  # low is 100 at peak, increases outward
        high = low + 0.5

        tracker = OrderBlockTracker(strength=5)
        for i in range(16):  # through confirmation at bar 15
            tracker.update(high[i], low[i])

        assert tracker.bullish_ob is not None
        assert tracker.bullish_ob.bar_index == 10
        assert tracker.bullish_ob.top == pytest.approx(100.5)
        assert tracker.bullish_ob.bottom == pytest.approx(100.0)
        assert tracker.bullish_ob.is_bullish


class TestTrackerReplacement:
    """New swing of same side replaces the previous OB."""

    def test_second_swing_high_replaces_bearish_ob(self):
        # Two successive peaks at bars 6 and 18 (strength=5 for realism)
        # Build manually to ensure clean pivots
        n = 30
        high = np.full(n, 50.0)
        # First peak at bar 6 (price 100)
        for i in range(1, 12):
            high[i] = 100 - abs(i - 6)
        # Second peak at bar 18 (price 110)
        for i in range(13, 24):
            high[i] = 110 - abs(i - 18)
        low = high - 0.5

        tracker = OrderBlockTracker(strength=5)
        for i in range(n):
            tracker.update(high[i], low[i])

        # The tracker should have the SECOND peak as its current bearish OB
        # (first one was replaced)
        assert tracker.bearish_ob is not None
        assert tracker.bearish_ob.bar_index == 18
        assert tracker.bearish_ob.top == pytest.approx(110.0)

    def test_opposite_side_swings_coexist(self):
        """A bearish OB and a bullish OB can both be tracked at the same time."""
        # Peak at bar 6, then valley at bar 18
        n = 30
        high = np.full(n, 100.0)
        low = np.full(n, 99.0)
        # Peak at bar 6
        for k in range(1, 6):
            high[6 - k] = 100 - k
            high[6 + k] = 100 - k
            low[6 - k] = 99.5 - k
            low[6 + k] = 99.5 - k
        high[6] = 100
        low[6] = 99.5
        # Valley at bar 18
        for k in range(1, 6):
            high[18 - k] = 95 + k
            high[18 + k] = 95 + k
            low[18 - k] = 94.5 + k
            low[18 + k] = 94.5 + k
        high[18] = 95
        low[18] = 94.5

        tracker = OrderBlockTracker(strength=5)
        for i in range(n):
            tracker.update(high[i], low[i])

        # Both OBs should now be set
        assert tracker.bearish_ob is not None
        assert tracker.bearish_ob.bar_index == 6
        assert tracker.bullish_ob is not None
        assert tracker.bullish_ob.bar_index == 18


class TestTrackerFlags:

    def test_flags_false_before_any_ob(self):
        tracker = OrderBlockTracker(strength=5)
        assert not tracker.last_bullish_ob_set
        assert not tracker.last_bearish_ob_set

    def test_flag_set_after_ob_creation(self):
        high, low = triangle_peak(strength=5, peak_offset=10)
        tracker = OrderBlockTracker(strength=5)
        for i in range(16):
            tracker.update(high[i], low[i])
        assert tracker.last_bearish_ob_set
        assert not tracker.last_bullish_ob_set


# ===========================================================================
# DataFrame wrapper
# ===========================================================================

class TestAddOBColumns:

    def test_flat_series_all_nan(self):
        n = 30
        df = pd.DataFrame({
            "high": np.full(n, 100.0),
            "low": np.full(n, 99.0),
        })
        out = add_ob_columns(df)
        # No swings on flat series, so all OB columns stay NaN
        assert out["bull_ob_top"].isna().all()
        assert out["bear_ob_top"].isna().all()

    def test_triangle_produces_forward_filled_bearish_ob(self):
        high, low = triangle_peak(strength=5, peak_offset=10)
        df = pd.DataFrame({"high": high, "low": low})
        out = add_ob_columns(df)

        # Before confirmation bar 15: NaN
        assert out["bear_ob_top"].iloc[14] != out["bear_ob_top"].iloc[14]  # NaN check

        # From bar 15 onwards: bearish OB filled
        assert out["bear_ob_top"].iloc[15] == pytest.approx(100.0)
        assert out["bear_ob_bottom"].iloc[15] == pytest.approx(99.5)
        assert out["bear_ob_bar_index"].iloc[15] == 10.0

        # OB persists on subsequent bars (forward-filled)
        assert out["bear_ob_top"].iloc[20] == pytest.approx(100.0)

    def test_preserves_input_columns(self):
        high, low = triangle_peak(strength=5, peak_offset=10)
        df = pd.DataFrame({
            "high": high,
            "low": low,
            "close": (high + low) / 2,
            "extra": np.arange(len(high)),
        })
        out = add_ob_columns(df)
        assert "close" in out.columns
        assert "extra" in out.columns
        # Input unchanged
        assert "bull_ob_top" not in df.columns


# ===========================================================================
# Invariants
# ===========================================================================

class TestInvariants:
    """Properties that must hold for any valid input."""

    def test_ob_top_always_geq_bottom(self):
        """For every created OB, top >= bottom (high >= low of pivot bar)."""
        rng = np.random.default_rng(seed=42)
        n = 200
        steps = rng.normal(0, 1, n)
        close = 100 + np.cumsum(steps)
        high = close + np.abs(rng.normal(0, 0.3, n))
        low = close - np.abs(rng.normal(0, 0.3, n))

        tracker = OrderBlockTracker(strength=5)
        for i in range(n):
            ob = tracker.update(high[i], low[i])
            if ob is not None:
                assert ob.top >= ob.bottom, (
                    f"OB at bar {ob.bar_index} has top {ob.top} < bottom {ob.bottom}"
                )
