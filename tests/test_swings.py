"""Unit tests for src.signals.swings.

The tests are built on HAND-CRAFTED price series where the expected pivots
are known a priori. This is the only honest way to validate a pivot detector:
we are not testing against another implementation, we are testing against
the mathematical definition.

Two detectors must agree:
  1. detect_swings_vectorized (numpy, batch)
  2. SwingDetector (streaming, deque-based)

If they ever disagree, one of them has a bug and all downstream phase 1a
results would be meaningless.
"""

import numpy as np
import pandas as pd
import pytest

from src.signals.swings import (
    STRENGTH,
    SWING_TOLERANCE,
    detect_swings_vectorized,
    SwingDetector,
    SwingEvent,
    add_swing_columns,
)


# ===========================================================================
# Hand-crafted series with known pivots
# ===========================================================================

def triangle_peak(strength: int = 5, peak_offset: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Perfect V-shape then inverted-V. Pivot at peak_offset by construction."""
    n = 2 * peak_offset + 1
    high = np.zeros(n)
    for i in range(n):
        high[i] = 100.0 - abs(i - peak_offset)
    low = high - 0.5
    return high, low


def flat_plateau(n: int = 20, value: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """Completely flat. No pivots should be detected (equals disqualify)."""
    return np.full(n, value), np.full(n, value - 0.5)


# ===========================================================================
# detect_swings_vectorized — basic cases
# ===========================================================================

class TestVectorizedBasic:

    def test_single_peak_detected(self):
        """A triangular peak at bar 10 in a 21-bar series should be a swing
        high."""
        high, low = triangle_peak(strength=STRENGTH, peak_offset=10)
        is_high, is_low = detect_swings_vectorized(high, low, strength=STRENGTH)

        # Exactly one swing high expected, at bar 10
        assert is_high.sum() == 1
        assert is_high[10]

    def test_single_peak_no_swing_low(self):
        """The triangular peak series creates a symmetric inverted V for the
        low, so there is a corresponding swing low at the same position... no,
        wait: triangle_peak gives low = high - 0.5, same shape, so the lowest
        low is the one opposite the peak... actually no: the lowest lows are
        at the EDGES of the series, not centered. So no swing low detected."""
        high, low = triangle_peak(strength=STRENGTH, peak_offset=10)
        is_high, is_low = detect_swings_vectorized(high, low, strength=STRENGTH)

        # There is no swing low because the low series (same shape) peaks
        # at position 10 too (tallest low), which is NOT a swing LOW.
        # The actual lows are at the edges, but those can't be validated
        # due to insufficient right/left context.
        assert is_low.sum() == 0

    def test_flat_series_no_pivots(self):
        """Equal-value bars must NOT produce pivots (strict superiority)."""
        high, low = flat_plateau(n=20, value=100.0)
        is_high, is_low = detect_swings_vectorized(high, low, strength=STRENGTH)
        assert is_high.sum() == 0
        assert is_low.sum() == 0

    def test_insufficient_data_returns_all_false(self):
        """With fewer than 2*strength+1 bars, no swing can be validated."""
        high = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
        low = high - 1
        is_high, is_low = detect_swings_vectorized(high, low, strength=STRENGTH)
        assert not is_high.any()
        assert not is_low.any()

    def test_swing_cannot_be_at_edge(self):
        """Bars within `strength` of either end cannot be validated."""
        high, low = triangle_peak(strength=STRENGTH, peak_offset=10)
        is_high, is_low = detect_swings_vectorized(high, low, strength=STRENGTH)
        # Bars 0..4 and (n-5)..(n-1) should always be False
        n = len(high)
        assert not is_high[:STRENGTH].any()
        assert not is_high[n - STRENGTH:].any()
        assert not is_low[:STRENGTH].any()
        assert not is_low[n - STRENGTH:].any()


class TestVectorizedEdgeCases:

    def test_two_adjacent_equal_highs_no_swing(self):
        """Two adjacent bars with identical highs: NEITHER is a swing high
        (equality disqualifies under tolerance rules)."""
        # Shape: rising then two-equal-peaks then falling
        high = np.array([
            90, 91, 92, 93, 94,       # rising
            100, 100,                  # twin peak
            94, 93, 92, 91, 90,       # falling
        ], dtype=float)
        low = high - 1
        # n = 12; center candidates are at indices 5..6 but both neighbors
        # equal → no swing
        is_high, _ = detect_swings_vectorized(high, low, strength=STRENGTH)
        # Neither of the peaks should register as a swing
        assert not is_high[5]
        assert not is_high[6]

    def test_tolerance_effect_near_boundary(self):
        """A bar higher than neighbors by EXACTLY tolerance should register.
        Slightly less than tolerance should NOT register."""
        # Build a symmetric series where the peak differs by exactly tolerance
        n = 2 * STRENGTH + 1
        high = np.full(n, 100.0)
        tol = SWING_TOLERANCE
        # Exactly tolerance above neighbors
        high[STRENGTH] = 100.0 + tol
        low = high - 1
        is_high, _ = detect_swings_vectorized(
            high, low, strength=STRENGTH, tolerance=tol
        )
        # This is the exact boundary: neighbors = center - tolerance → VALID
        # (condition is neighbor <= center - tolerance)
        assert is_high[STRENGTH]

        # Sub-tolerance difference: neighbors too close → NOT valid
        high[STRENGTH] = 100.0 + tol / 2
        is_high, _ = detect_swings_vectorized(
            high, low, strength=STRENGTH, tolerance=tol
        )
        assert not is_high[STRENGTH]

    def test_multiple_pivots_in_series(self):
        """Longer series with two distinct peaks."""
        # Peak at 10, valley at 20, peak at 30
        n = 41
        high = np.zeros(n)
        for i in range(n):
            high[i] = 100 - min(abs(i - 10), abs(i - 30))
        low = np.zeros(n)
        for i in range(n):
            low[i] = 50 + abs(i - 20) * 0.5
        # Make sure low is consistent (low <= high)
        low = np.minimum(low, high - 0.1)

        is_high, is_low = detect_swings_vectorized(high, low, strength=STRENGTH)
        # Two peaks expected
        assert is_high[10]
        assert is_high[30]

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="same length"):
            detect_swings_vectorized(
                np.array([1.0, 2.0]), np.array([1.0]), strength=5
            )

    def test_invalid_strength_raises(self):
        with pytest.raises(ValueError, match="strength"):
            detect_swings_vectorized(
                np.array([1.0, 2.0, 3.0]),
                np.array([0.5, 1.5, 2.5]),
                strength=0,
            )


# ===========================================================================
# SwingDetector — streaming
# ===========================================================================

class TestStreamingDetector:

    def test_triangle_peak_produces_one_high_event(self):
        high, low = triangle_peak(strength=STRENGTH, peak_offset=10)
        detector = SwingDetector()

        events: list[SwingEvent] = []
        for h, l in zip(high, low):
            events.extend(detector.update(h, l))

        highs = [e for e in events if e.is_high]
        assert len(highs) == 1
        assert highs[0].bar_index == 10
        assert highs[0].price == pytest.approx(100.0)

    def test_confirmation_latency_equals_strength(self):
        """A swing at bar i is confirmed only at bar i + strength."""
        high, low = triangle_peak(strength=STRENGTH, peak_offset=10)
        detector = SwingDetector()

        # Feed bars one at a time and record when the event appears
        event_bar = None
        for i, (h, l) in enumerate(zip(high, low)):
            events = detector.update(h, l)
            if any(e.is_high and e.bar_index == 10 for e in events):
                event_bar = i
                break

        assert event_bar == 10 + STRENGTH

    def test_last_swing_high_updated(self):
        high, low = triangle_peak(strength=STRENGTH, peak_offset=10)
        detector = SwingDetector()

        # Before confirmation, last_swing_high is None
        for i in range(10 + STRENGTH):
            detector.update(high[i], low[i])
        assert detector.last_swing_high is None

        # On the confirmation bar, it gets set
        detector.update(high[10 + STRENGTH], low[10 + STRENGTH])
        assert detector.last_swing_high == pytest.approx(100.0)
        assert detector.last_swing_high_bar == 10

    def test_flat_series_no_events(self):
        high, low = flat_plateau(n=20)
        detector = SwingDetector()
        events: list[SwingEvent] = []
        for h, l in zip(high, low):
            events.extend(detector.update(h, l))
        assert len(events) == 0


# ===========================================================================
# Invariant: streaming and vectorized must AGREE on every bar
# ===========================================================================

class TestEquivalence:
    """Property: the streaming detector and the vectorized detector must
    produce IDENTICAL outputs on any input. This is the invariant that
    protects us from having two implementations that drift apart."""

    def _check_equivalence(self, high: np.ndarray, low: np.ndarray):
        # Vectorized result
        v_high, v_low = detect_swings_vectorized(
            high, low, strength=STRENGTH, tolerance=SWING_TOLERANCE
        )

        # Streaming result — rebuild boolean arrays from events
        detector = SwingDetector()
        s_high = np.zeros(len(high), dtype=bool)
        s_low = np.zeros(len(low), dtype=bool)
        for i, (h, l) in enumerate(zip(high, low)):
            for event in detector.update(h, l):
                if event.is_high:
                    s_high[event.bar_index] = True
                else:
                    s_low[event.bar_index] = True

        np.testing.assert_array_equal(
            v_high, s_high,
            err_msg="vectorized vs streaming disagree on swing HIGHS",
        )
        np.testing.assert_array_equal(
            v_low, s_low,
            err_msg="vectorized vs streaming disagree on swing LOWS",
        )

    def test_triangle_peak(self):
        h, l = triangle_peak(strength=STRENGTH, peak_offset=10)
        self._check_equivalence(h, l)

    def test_flat(self):
        h, l = flat_plateau(n=30)
        self._check_equivalence(h, l)

    def test_random_walk(self):
        """Stress test: random walk of 500 bars. Both detectors must agree
        on every single bar regardless of input shape."""
        rng = np.random.default_rng(seed=42)
        steps = rng.normal(0, 1, 500)
        close = 100 + np.cumsum(steps)
        # Synthesize high/low as close +/- noise
        high = close + np.abs(rng.normal(0, 0.3, 500))
        low = close - np.abs(rng.normal(0, 0.3, 500))
        self._check_equivalence(high, low)

    def test_small_noise_series(self):
        """Short series with tight noise, worth testing because many pivots
        will be near-ties."""
        rng = np.random.default_rng(seed=123)
        close = 100 + rng.normal(0, 0.1, 50)
        high = close + 0.05
        low = close - 0.05
        self._check_equivalence(high, low)


# ===========================================================================
# DataFrame wrapper
# ===========================================================================

class TestAddSwingColumns:

    def test_basic_wrapping(self):
        high, low = triangle_peak(strength=STRENGTH, peak_offset=10)
        df = pd.DataFrame({"high": high, "low": low})
        out = add_swing_columns(df)

        # Original df not mutated
        assert "is_swing_high" not in df.columns

        # New columns exist and have right type
        assert "is_swing_high" in out.columns
        assert "is_swing_low" in out.columns
        assert out["is_swing_high"].dtype == bool

        # Pivot detected at index 10
        assert out["is_swing_high"].iloc[10]

    def test_preserves_index(self):
        high, low = triangle_peak(strength=STRENGTH, peak_offset=10)
        idx = pd.date_range("2026-01-01", periods=len(high), freq="15min")
        df = pd.DataFrame({"high": high, "low": low}, index=idx)
        out = add_swing_columns(df)
        assert (out.index == idx).all()

    def test_custom_column_names(self):
        high, low = triangle_peak(strength=STRENGTH, peak_offset=10)
        df = pd.DataFrame({"H": high, "L": low})
        out = add_swing_columns(df, high_col="H", low_col="L")
        assert out["is_swing_high"].iloc[10]
