"""
Swing pivot detection for Lokus v1 Phase 1a.

Direct port of the v5 C# logic from SwingWithBoSVersion5.cs:
  - ProcessSwingHigh / ProcessSwingLow
  - ValidateSwing
  - cache of size 2*Strength+1

Algorithmic definition:
  A bar at index i is a SWING HIGH iff:
      High[i] >= High[i-k] + tolerance   for all k in {1, ..., Strength}
      High[i] >= High[i+k] + tolerance   for all k in {1, ..., Strength}
  (Strict comparisons, i.e. equal neighbors disqualify the candidate.)

  A swing LOW is defined symmetrically on Low.

Latency:
  A swing at bar i can only be detected at bar i + Strength.
  Before that, we have not yet seen the right-side bars.
  This lag is INHERENT to the method — pretending otherwise would be
  lookahead bias in a backtest.

Implementation choices:
  - We provide TWO APIs:
      1. detect_swings_vectorized() — batch, fast, for backtests.
      2. SwingDetector — streaming, matches the C# OnBarUpdate loop
         exactly for use in state machines or live-replay debugging.
  - Both return identical results. A property-based test
    (test_scalar_vs_vectorized_equivalence) verifies this invariant.

Parameters (frozen per Phase 1a spec):
  STRENGTH        = 5
  SWING_TOLERANCE = 0.0001
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from collections import deque

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants frozen by Phase 1a spec
# ---------------------------------------------------------------------------

STRENGTH = 5
SWING_TOLERANCE = 0.0001


# ---------------------------------------------------------------------------
# Vectorized batch detector — use this for backtests
# ---------------------------------------------------------------------------

def detect_swings_vectorized(
    high: np.ndarray,
    low: np.ndarray,
    strength: int = STRENGTH,
    tolerance: float = SWING_TOLERANCE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect all swing highs and swing lows in a price series.

    A bar i is a swing high iff high[i] is strictly greater than
    high[j] - tolerance for every j in [i-strength, i+strength] with j != i.
    Symmetric for swing lows on the low series.

    Bars within `strength` of either end of the array cannot be validated and
    are returned as False.

    Args:
        high: 1D array of bar highs, chronological order.
        low:  1D array of bar lows, same length as high.
        strength: half-window size. Default 5 per Phase 1a spec.
        tolerance: minimum strict-superiority margin. Default 0.0001.

    Returns:
        (is_swing_high, is_swing_low) — two boolean arrays of the same length
        as the inputs. is_swing_high[i] is True iff bar i is a swing high.

    Raises:
        ValueError: on mismatched array lengths, insufficient data, or
                    invalid strength.
    """
    if len(high) != len(low):
        raise ValueError(
            f"high and low must have same length, got {len(high)} vs {len(low)}"
        )
    if strength < 1:
        raise ValueError(f"strength must be >= 1, got {strength}")

    n = len(high)
    is_swing_high = np.zeros(n, dtype=bool)
    is_swing_low = np.zeros(n, dtype=bool)

    if n < 2 * strength + 1:
        # Not enough data to validate any swing; return all False.
        return is_swing_high, is_swing_low

    # For each candidate index i, check that all neighbors in the window
    # are strictly below (for high) or above (for low) by at least `tolerance`.
    # We use np arithmetic inside a for-loop over neighbor offsets — this is
    # O(n * strength) which for strength=5 is effectively O(n) and fast.

    # Start with "candidate is the max / min of the window"
    # Initialize all True, then disqualify wherever a neighbor violates.
    high_candidate = np.ones(n, dtype=bool)
    low_candidate = np.ones(n, dtype=bool)

    # Mask out the unreachable edges first
    high_candidate[:strength] = False
    high_candidate[n - strength:] = False
    low_candidate[:strength] = False
    low_candidate[n - strength:] = False

    # Check each neighbor offset k in {1..strength}
    for k in range(1, strength + 1):
        # Slices are safe because we masked out the edges above
        left_h = high[strength - k : n - strength - k]   # high at offset -k
        right_h = high[strength + k : n - strength + k]  # high at offset +k
        center_h = high[strength : n - strength]

        # candidate at center must be STRICTLY greater than both neighbors
        # (i.e. neighbor <= center - tolerance is DISQUALIFYING)
        h_still_valid = (left_h <= center_h - tolerance) & \
                        (right_h <= center_h - tolerance)

        high_candidate[strength : n - strength] &= h_still_valid

        left_l = low[strength - k : n - strength - k]
        right_l = low[strength + k : n - strength + k]
        center_l = low[strength : n - strength]

        l_still_valid = (left_l >= center_l + tolerance) & \
                        (right_l >= center_l + tolerance)

        low_candidate[strength : n - strength] &= l_still_valid

    return high_candidate, low_candidate


# ---------------------------------------------------------------------------
# Streaming detector — matches NinjaScript OnBarUpdate step-by-step
# ---------------------------------------------------------------------------

@dataclass
class SwingEvent:
    """A single confirmed swing event."""
    bar_index: int          # index in original series (not cache position)
    price: float
    is_high: bool           # True for swing high, False for swing low


@dataclass
class SwingDetector:
    """Streaming swing detector for bar-by-bar processing.

    Mirrors the NinjaScript OnBarUpdate loop from SwingWithBoSVersion5.cs:
      - Maintains a rolling cache of size cache_size = 2*strength+1
      - On each new bar, checks if the candidate bar (at cache center)
        satisfies the swing condition relative to the other bars in cache.

    Use this for live-replay debugging and for building state machines
    (BoS, CHoCH, MSB) that react to swing events as they're confirmed.

    For raw batch backtests over historical data, prefer
    detect_swings_vectorized() — it produces identical results much faster.

    Attributes:
        strength: half-window size.
        tolerance: superiority margin.
    """
    strength: int = STRENGTH
    tolerance: float = SWING_TOLERANCE

    # Internal state
    _high_cache: deque = field(init=False)
    _low_cache: deque = field(init=False)
    _bar_counter: int = field(init=False, default=0)

    # Reference values kept after detection — these mirror the
    # lastSwingHighValue / lastSwingLowValue in the C# code.
    last_swing_high: Optional[float] = field(init=False, default=None)
    last_swing_low: Optional[float] = field(init=False, default=None)
    last_swing_high_bar: Optional[int] = field(init=False, default=None)
    last_swing_low_bar: Optional[int] = field(init=False, default=None)

    def __post_init__(self):
        self._cache_size = 2 * self.strength + 1
        self._high_cache = deque(maxlen=self._cache_size)
        self._low_cache = deque(maxlen=self._cache_size)

    def update(self, high: float, low: float) -> List[SwingEvent]:
        """Feed one new bar and return any swing events confirmed by it.

        The event, if any, refers to the bar that was at the CENTER of the
        cache when this update completed — i.e. bar (current - strength).

        Returns:
            List of SwingEvent (0 to 2 events possible per bar: a high or low
            or both).
        """
        events: List[SwingEvent] = []

        self._high_cache.append(high)
        self._low_cache.append(low)
        current_bar = self._bar_counter
        self._bar_counter += 1

        # Cache must be full before we can validate the center
        if len(self._high_cache) < self._cache_size:
            return events

        center_offset_from_current = self.strength
        center_bar = current_bar - center_offset_from_current

        # Candidate high/low at the center of the cache
        candidate_high = self._high_cache[self.strength]
        candidate_low = self._low_cache[self.strength]

        if self._validate_swing(self._high_cache, self.strength, is_high=True):
            self.last_swing_high = candidate_high
            self.last_swing_high_bar = center_bar
            events.append(SwingEvent(
                bar_index=center_bar,
                price=candidate_high,
                is_high=True,
            ))

        if self._validate_swing(self._low_cache, self.strength, is_high=False):
            self.last_swing_low = candidate_low
            self.last_swing_low_bar = center_bar
            events.append(SwingEvent(
                bar_index=center_bar,
                price=candidate_low,
                is_high=False,
            ))

        return events

    def _validate_swing(
        self,
        cache: deque,
        center_index: int,
        is_high: bool,
    ) -> bool:
        """Port of the v5 C# ValidateSwing function.

        Returns True iff the bar at cache[center_index] is strictly the
        high-est (or lowest) in the cache, modulo the tolerance.
        """
        candidate = cache[center_index]
        for i, value in enumerate(cache):
            if i == center_index:
                continue
            if is_high and value > candidate - self.tolerance:
                return False
            if not is_high and value < candidate + self.tolerance:
                return False
        return True


# ---------------------------------------------------------------------------
# Convenience wrapper for DataFrames
# ---------------------------------------------------------------------------

def add_swing_columns(
    df: pd.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    strength: int = STRENGTH,
    tolerance: float = SWING_TOLERANCE,
) -> pd.DataFrame:
    """Add is_swing_high and is_swing_low boolean columns to a DataFrame.

    Convenience around detect_swings_vectorized(). Returns a COPY of the
    DataFrame with two new boolean columns. Input is never mutated.

    Args:
        df: DataFrame with high/low columns.
        high_col: name of the high column.
        low_col: name of the low column.
        strength, tolerance: passed to the vectorized detector.

    Returns:
        New DataFrame = df.copy() + ['is_swing_high', 'is_swing_low'].
    """
    is_high, is_low = detect_swings_vectorized(
        df[high_col].to_numpy(),
        df[low_col].to_numpy(),
        strength=strength,
        tolerance=tolerance,
    )
    result = df.copy()
    result["is_swing_high"] = is_high
    result["is_swing_low"] = is_low
    return result
