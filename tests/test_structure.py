"""Unit tests for src.signals.structure.

Each test uses a hand-crafted OHLC sequence where I (the author) know
exactly when BoS, CHoCH, MSB should fire. If the detector disagrees,
there is a bug in the detector, not in the test.

Conventions used in test data:
  - `strength=2` is used in most tests to keep test sequences short.
    This is a test-only override; production uses strength=5.
  - tick_size=1.0 to make thresholds easy to read ($1 break threshold
    for break_threshold_ticks=1).
"""

import numpy as np
import pandas as pd
import pytest

from src.signals.structure import (
    BREAK_THRESHOLD_TICKS,
    StructureDetector,
    StructureEvent,
    EventType,
    add_structure_columns,
)


# ===========================================================================
# Helpers
# ===========================================================================

def _run_detector(highs, lows, closes, **kwargs):
    """Feed all bars to a fresh detector, return (detector, all_events)."""
    det = StructureDetector(**kwargs)
    all_events = []
    for h, l, c in zip(highs, lows, closes):
        events = det.update(h, l, c)
        all_events.extend(events)
    return det, all_events


def _filter(events, event_type):
    return [e for e in events if e.event_type == event_type]


# ===========================================================================
# BoS detection
# ===========================================================================

class TestBullishBoS:
    """A bullish BoS fires when close > last_swing_high + threshold."""

    def test_fires_after_swing_high_then_break(self):
        # Build a series with one clear swing high at index 2 (strength=2),
        # then a close that breaks above it by > threshold.
        #
        # Bars:  0   1   2   3   4   5   6
        # high: 100 105 110 108 106 109 112  (bar 2 is pivot, confirmed at bar 4)
        # low:   99 104 109 107 105 108 111
        # close: 99 104 109 107 105 108 112  (bar 6 breaks 110 + 1 = 111)
        highs = [100, 105, 110, 108, 106, 109, 112]
        lows = [99, 104, 109, 107, 105, 108, 111]
        closes = [99, 104, 109, 107, 105, 108, 112]

        det, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        bos = _filter(events, EventType.BULLISH_BOS)
        assert len(bos) == 1
        assert bos[0].bar_index == 6
        assert bos[0].reference_price == 110.0
        assert bos[0].trigger_price == 112.0

    def test_only_fires_once_per_swing(self):
        """After a bullish BoS, subsequent closes above the same swing high
        must NOT produce more events (flag stays True until a new swing high
        is confirmed)."""
        highs = [100, 105, 110, 108, 106, 109, 112, 113, 114]
        lows = [99, 104, 109, 107, 105, 108, 111, 112, 113]
        closes = [99, 104, 109, 107, 105, 108, 112, 113, 114]

        _, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        bos = _filter(events, EventType.BULLISH_BOS)
        assert len(bos) == 1
        assert bos[0].bar_index == 6

    def test_close_below_threshold_no_fire(self):
        """Close must exceed swing high by STRICTLY MORE than threshold."""
        # Bar 6 close = 110.5, threshold = 1.0, so 110.5 < 110 + 1 → no fire
        highs = [100, 105, 110, 108, 106, 109, 110.5]
        lows = [99, 104, 109, 107, 105, 108, 109.5]
        closes = [99, 104, 109, 107, 105, 108, 110.5]

        _, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        bos = _filter(events, EventType.BULLISH_BOS)
        assert len(bos) == 0


class TestBearishBoS:

    def test_fires_after_swing_low_then_break(self):
        # Mirror of bullish test
        highs = [110, 105, 100, 103, 105, 102, 99]
        lows = [109, 104, 99, 102, 104, 101, 98]
        closes = [109, 104, 99, 102, 104, 101, 97]  # bar 6 breaks 99 - 1 = 98

        _, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        bos = _filter(events, EventType.BEARISH_BOS)
        assert len(bos) == 1
        assert bos[0].bar_index == 6
        assert bos[0].reference_price == 99.0
        assert bos[0].trigger_price == 97.0


class TestBoSResetOnNewSwing:
    """After a new swing high is confirmed, a fresh bullish BoS can fire."""

    def test_new_swing_resets_flag(self):
        # First swing high at bar 2 (price 110) → BoS at bar 6 (close 112)
        # Then a new swing high at bar 9 (price 115) confirmed at bar 11
        # Then close > 115 + 1 at bar 13 → new BoS
        highs = [
            100, 105, 110, 108, 106, 109, 112,    # idx 0-6
            113, 114, 115, 113, 112, 114, 117      # idx 7-13
        ]
        lows = [h - 1 for h in highs]
        closes = list(highs)

        _, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        bos = _filter(events, EventType.BULLISH_BOS)
        # Two distinct BoS: one at bar 6 (vs. swing high 110), one at bar 13 (vs. 115)
        assert len(bos) >= 2
        assert any(e.bar_index == 6 and e.reference_price == 110.0 for e in bos)
        assert any(e.reference_price == 115.0 for e in bos)


# ===========================================================================
# CHoCH detection
# ===========================================================================

class TestBearishCHoCH:
    """A bearish CHoCH fires when a NEW swing high is confirmed AND it is
    LOWER than the previous swing high by more than threshold."""

    def test_lower_high_triggers_bearish_choch(self):
        # First swing high at bar 2 (price 110), confirmed at bar 4.
        # Second swing high at bar 8 (price 108), confirmed at bar 10.
        # 108 < 110 - 1 → bearish CHoCH should fire at bar 10 (confirmation bar),
        # tied to the SWING bar at index 8.
        highs = [100, 105, 110, 108, 106, 107, 106, 107, 108, 106, 104]
        lows = [h - 1 for h in highs]
        closes = list(highs)

        _, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        choch = _filter(events, EventType.BEARISH_CHOCH)
        assert len(choch) == 1
        assert choch[0].bar_index == 8  # the swing bar itself
        assert choch[0].reference_price == 110.0  # the previous high
        assert choch[0].trigger_price == 108.0    # the new (lower) high

    def test_higher_high_no_choch(self):
        """If the new swing high is HIGHER, no CHoCH."""
        # First swing at bar 2 (110), second at bar 8 (112): higher → no CHoCH
        highs = [100, 105, 110, 108, 106, 107, 108, 109, 112, 110, 108]
        lows = [h - 1 for h in highs]
        closes = list(highs)

        _, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        choch = _filter(events, EventType.BEARISH_CHOCH)
        assert len(choch) == 0


class TestBullishCHoCH:

    def test_higher_low_triggers_bullish_choch(self):
        """A new swing low higher than previous by > threshold = bullish CHoCH."""
        # First swing low at bar 2 (price 90), second at bar 8 (price 92)
        highs = [100, 95, 91, 93, 95, 94, 95, 94, 93, 95, 97]
        lows = [99, 94, 90, 92, 94, 93, 94, 93, 92, 94, 96]
        closes = list(highs)

        _, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        choch = _filter(events, EventType.BULLISH_CHOCH)
        assert len(choch) == 1
        assert choch[0].bar_index == 8
        assert choch[0].reference_price == 90.0
        assert choch[0].trigger_price == 92.0


# ===========================================================================
# MSB detection — the trickiest, with the key "uses opposite pole" subtlety
# ===========================================================================

class TestBearishMSB:
    """A bearish MSB requires:
       1. A pending bearish CHoCH (set by a lower swing high)
       2. A subsequent close < last_swing_LOW - threshold

    Note: the MSB trigger is last_swing_LOW, not the swing high that
    triggered the CHoCH. This is the subtlety worth testing.
    """

    def test_full_sequence(self):
        # Sequence designed carefully (equal neighbors disqualify swings):
        #  - bar 2: swing high at 110 (high strictly above neighbors; confirmed bar 4)
        #  - bar 6: swing low at 102  (low strictly below neighbors 103, 104, 103, 104)
        #          (confirmed at bar 8)
        #  - bar 10: lower swing high at 107 (confirmed bar 12) → bearish CHoCH
        #          (107 < 110 - 1 ✓)
        #  - bar 14: close = 100, threshold test: 100 < 102 - 1 = 101 ✓
        #          → bearish MSB using last swing low 102
        highs = [100, 105, 110, 108, 106, 104, 103, 104, 105, 106, 107, 105, 103, 102, 100]
        lows = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 99]
        closes = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 100]

        det, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )

        choch = _filter(events, EventType.BEARISH_CHOCH)
        msb = _filter(events, EventType.BEARISH_MSB)

        assert len(choch) >= 1, f"expected bearish CHoCH, got events: {events}"
        assert len(msb) >= 1, f"expected bearish MSB, got events: {events}"

        # MSB references the swing LOW, not the swing HIGH that caused CHoCH
        msb_event = msb[0]
        assert msb_event.reference_price == 102.0, (
            f"MSB should reference swing low 102, got {msb_event.reference_price}"
        )

    def test_msb_consumes_choch(self):
        """Once an MSB fires, the CHoCH flag is cleared. A second MSB
        cannot fire without a new CHoCH."""
        # Same as above but extended with more bars continuing lower —
        # no additional MSB should fire until a new CHoCH occurs.
        highs = [100, 105, 110, 108, 106, 104, 103, 104, 105, 106, 107, 105, 103, 102, 100, 98, 96]
        lows = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 99, 97, 95]
        closes = [99, 104, 109, 107, 105, 103, 102, 103, 104, 105, 106, 104, 102, 101, 100, 98, 95]

        _, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        msb = _filter(events, EventType.BEARISH_MSB)
        assert len(msb) == 1  # exactly one, not two


class TestBullishMSB:

    def test_full_sequence_mirrored(self):
        # Mirror of bearish: low → high → higher-low (CHoCH bullish) →
        # close > swing high + threshold (MSB bullish)
        #
        # Expected:
        #  - bar 2: swing low at 90 (confirmed bar 4)
        #  - bar 6: swing high at 98 (strictly above neighbors 97, 96, 97, 96)
        #          (confirmed bar 8)
        #  - bar 10: higher swing low at 93 (confirmed bar 12)
        #          → bullish CHoCH (93 > 90 + 1 ✓)
        #  - bar 14: close = 100 > 98 + 1 = 99 → bullish MSB
        #          using last swing high 98
        lows = [100, 95, 90, 92, 94, 96, 97, 96, 95, 94, 93, 95, 97, 99, 100]
        highs = [101, 96, 91, 93, 95, 97, 98, 97, 96, 95, 94, 96, 98, 100, 101]
        closes = [101, 96, 91, 93, 95, 97, 98, 97, 96, 95, 94, 96, 98, 99, 100]

        _, events = _run_detector(
            highs, lows, closes,
            strength=2, break_threshold_ticks=1, tick_size=1.0,
        )
        choch = _filter(events, EventType.BULLISH_CHOCH)
        msb = _filter(events, EventType.BULLISH_MSB)
        assert len(choch) >= 1, f"expected bullish CHoCH, got events: {events}"
        assert len(msb) >= 1, f"expected bullish MSB, got events: {events}"
        assert msb[0].reference_price == 98.0  # swing high, not swing low


# ===========================================================================
# DataFrame wrapper
# ===========================================================================

class TestAddStructureColumns:

    def test_returns_copy_with_six_new_columns(self):
        n = 20
        df = pd.DataFrame({
            "high": np.linspace(100, 110, n),
            "low": np.linspace(99, 109, n),
            "close": np.linspace(99.5, 109.5, n),
        })
        out = add_structure_columns(df, tick_size=1.0)

        for col in ["bullish_bos", "bearish_bos",
                    "bullish_choch", "bearish_choch",
                    "bullish_msb", "bearish_msb"]:
            assert col in out.columns
            assert out[col].dtype == bool

        # Input not mutated
        assert "bullish_bos" not in df.columns

    def test_empty_detections_on_flat_series(self):
        n = 30
        df = pd.DataFrame({
            "high": np.full(n, 100.0),
            "low": np.full(n, 99.0),
            "close": np.full(n, 99.5),
        })
        out = add_structure_columns(df, tick_size=1.0)
        # No swings possible on flat series, therefore no structure events
        for col in ["bullish_bos", "bearish_bos",
                    "bullish_choch", "bearish_choch",
                    "bullish_msb", "bearish_msb"]:
            assert not out[col].any(), f"Expected no {col} on flat series"


# ===========================================================================
# Regression: default parameters match Phase 1a spec
# ===========================================================================

class TestSpecDefaults:

    def test_default_strength_matches_spec(self):
        det = StructureDetector()
        assert det.strength == 5

    def test_default_break_threshold_ticks_matches_spec(self):
        det = StructureDetector()
        assert det.break_threshold_ticks == 2

    def test_mes_mnq_tick_size_default(self):
        det = StructureDetector()
        assert det.tick_size == 0.25

    def test_default_threshold_value(self):
        det = StructureDetector()
        # 2 ticks * 0.25 = 0.5 points on MES/MNQ
        assert det.break_threshold == 0.5

    def test_mym_tick_size_override(self):
        det = StructureDetector(tick_size=1.0)
        assert det.break_threshold == 2.0
