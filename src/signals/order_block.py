"""
Order Block tracking for Lokus v1 Phase 1a.

Ported from v5 of SwingWithBoS (SwingWithBoSVersion5.cs OrderBlockModule):
  - Creates a new Order Block each time a swing is confirmed
  - The OB equals the full range [low, high] of the SWING BAR ITSELF
    (v5's simplification; not the "last opposing candle" classical SMC definition)
  - At most one bullish OB and one bearish OB tracked simultaneously;
    a new swing replaces the existing OB of the same side
  - Flags LastBullishOBSet / LastBearishOBSet track whether an OB has
    ever been created (to avoid reading uninitialized values)

Relationship with swings:
  - A swing LOW spawns a BULLISH OB (the low we want to retest as support)
  - A swing HIGH spawns a BEARISH OB (the high we want to retest as resistance)

Bar touch test (used by the entry signal detector):
  "The current bar touches the OB" iff
     bar_low <= OB_top   AND   bar_high >= OB_bottom
  (Standard interval intersection check.)

Typical sequence for a bullish Perfect Confluence:
  1. swing low confirmed  -> bullish OB created at [swing_low, swing_high_of_same_bar]
  2. bullish BoS triggered (close > last swing high + threshold)
  3. bullish MSB fires (after a bullish CHoCH + close above last swing high)
  4. Price retests the bullish OB on a later bar -> ENTRY SIGNAL candidate
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.signals.swings import SwingDetector, STRENGTH, SWING_TOLERANCE


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrderBlock:
    """An immutable snapshot of an Order Block at creation time.

    Attributes:
        bar_index: bar at which the OB was created (the pivot bar).
        top: upper bound of the OB (= High of the pivot bar).
        bottom: lower bound (= Low of the pivot bar).
        is_bullish: True for bullish OB (from swing low),
                    False for bearish OB (from swing high).
    """
    bar_index: int
    top: float
    bottom: float
    is_bullish: bool

    @property
    def size(self) -> float:
        """Height of the OB in price points."""
        return self.top - self.bottom

    @property
    def midpoint(self) -> float:
        return (self.top + self.bottom) / 2.0

    def is_touched_by(self, bar_high: float, bar_low: float) -> bool:
        """Does the given bar's range intersect the OB's range ?

        Returns True iff the interval [bar_low, bar_high] overlaps
        [self.bottom, self.top] in any way, including exact-edge touches.

        Matches v5 DetectEntryPoints: (barLow <= OBTop && barHigh >= OBBottom).
        """
        return bar_low <= self.top and bar_high >= self.bottom


# ---------------------------------------------------------------------------
# Streaming tracker
# ---------------------------------------------------------------------------

@dataclass
class OrderBlockTracker:
    """Streaming tracker that maintains the current bullish/bearish OB.

    This class OWNS a SwingDetector instance, same as StructureDetector does.
    Feeding the same (high, low) to both detectors would double-count; compose
    at a higher level instead. For Phase 1a, we'll build a single unified
    detector that shares one SwingDetector with StructureDetector and
    OrderBlockTracker.

    Usage alone (not wired with structure):
        tracker = OrderBlockTracker()
        for h, l in bars:
            tracker.update(h, l)
            if tracker.bullish_ob is not None:
                ...  # use tracker.bullish_ob

    For a richer pipeline use ConfluenceDetector (built next step).
    """
    strength: int = STRENGTH
    swing_tolerance: float = SWING_TOLERANCE

    # Internal
    _swings: SwingDetector = field(init=False)

    # Current OBs (None until first swing of that side fires)
    bullish_ob: Optional[OrderBlock] = field(init=False, default=None)
    bearish_ob: Optional[OrderBlock] = field(init=False, default=None)

    # Pending bar buffer: we need the swing bar's OHL after detection lag.
    # Since SwingDetector reports events at bar (current - strength), we
    # must remember the highs/lows seen `strength` bars ago. The simplest
    # correct way is to maintain a deque of (high, low) of length strength+1.
    _bar_history: list = field(init=False, default_factory=list)

    def __post_init__(self):
        self._swings = SwingDetector(
            strength=self.strength,
            tolerance=self.swing_tolerance,
        )

    def update(self, high: float, low: float) -> Optional[OrderBlock]:
        """Feed one new bar. If this bar confirms a swing, create/replace
        the corresponding OB. Returns the newly created OB if any, else None.

        Because the swing detector has a `strength`-bar lag, the OB is
        created retrospectively at the swing bar (current_bar - strength).
        The swing bar's own high/low must still be accessible — we look
        them up via _bar_history.
        """
        # Append the new bar to the history
        self._bar_history.append((high, low))

        events = self._swings.update(high, low)

        if not events:
            return None

        # One or two events possible (rare but possible: simultaneous
        # confirmation of a swing high and a swing low on the same center
        # bar; this can happen on an inside-bar with extreme range).
        newly_created: Optional[OrderBlock] = None

        for sw in events:
            # sw.bar_index is the bar at the CENTER of the cache
            # (= current_bar - strength). We need its high/low.
            # It sits `strength` positions from the end of _bar_history,
            # i.e. at index `len(_bar_history) - 1 - strength`.
            idx_in_history = len(self._bar_history) - 1 - self.strength
            assert idx_in_history >= 0, (
                "Invariant violated: swing event fired before "
                "enough bars accumulated in history."
            )
            pivot_high, pivot_low = self._bar_history[idx_in_history]

            ob = OrderBlock(
                bar_index=sw.bar_index,
                top=pivot_high,
                bottom=pivot_low,
                is_bullish=not sw.is_high,  # swing LOW -> bullish OB
            )

            if ob.is_bullish:
                self.bullish_ob = ob
            else:
                self.bearish_ob = ob

            # If both created in the same update, we return the LAST one;
            # callers who care about both should use tracker.bullish_ob/bearish_ob
            # directly.
            newly_created = ob

        return newly_created

    # Convenience flags mirroring v5 C# property names
    @property
    def last_bullish_ob_set(self) -> bool:
        return self.bullish_ob is not None

    @property
    def last_bearish_ob_set(self) -> bool:
        return self.bearish_ob is not None


# ---------------------------------------------------------------------------
# DataFrame wrapper
# ---------------------------------------------------------------------------

def add_ob_columns(
    df: pd.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    strength: int = STRENGTH,
    swing_tolerance: float = SWING_TOLERANCE,
) -> pd.DataFrame:
    """Add OB state columns to a DataFrame.

    For each bar, records the currently-active bullish and bearish OBs
    (their top/bottom as forward-filled values; None before first OB exists).

    Returns a COPY of df with new columns:
        - bull_ob_top, bull_ob_bottom, bull_ob_bar_index  (NaN if none yet)
        - bear_ob_top, bear_ob_bottom, bear_ob_bar_index  (NaN if none yet)

    These forward-filled states are what the confluence/entry detector
    will read at each bar.
    """
    tracker = OrderBlockTracker(strength=strength, swing_tolerance=swing_tolerance)

    n = len(df)
    bull_top = np.full(n, np.nan)
    bull_bot = np.full(n, np.nan)
    bull_bar = np.full(n, np.nan)
    bear_top = np.full(n, np.nan)
    bear_bot = np.full(n, np.nan)
    bear_bar = np.full(n, np.nan)

    highs = df[high_col].to_numpy()
    lows = df[low_col].to_numpy()

    for i in range(n):
        tracker.update(highs[i], lows[i])
        # Record current state at bar i (AFTER processing bar i)
        if tracker.bullish_ob is not None:
            bull_top[i] = tracker.bullish_ob.top
            bull_bot[i] = tracker.bullish_ob.bottom
            bull_bar[i] = tracker.bullish_ob.bar_index
        if tracker.bearish_ob is not None:
            bear_top[i] = tracker.bearish_ob.top
            bear_bot[i] = tracker.bearish_ob.bottom
            bear_bar[i] = tracker.bearish_ob.bar_index

    result = df.copy()
    result["bull_ob_top"] = bull_top
    result["bull_ob_bottom"] = bull_bot
    result["bull_ob_bar_index"] = bull_bar
    result["bear_ob_top"] = bear_top
    result["bear_ob_bottom"] = bear_bot
    result["bear_ob_bar_index"] = bear_bar
    return result
