"""
Market structure events for Lokus v1 Phase 1a.

Ported from v5 of SwingWithBoS (SwingWithBoSVersion5.cs):
  - Break of Structure (BoS)
  - Change of Character (CHoCH)
  - Market Structure Break (MSB)

Semantics recap:
  BOS (bullish): close > last_swing_high + threshold
                 Fires ONCE per swing_high (reset on new swing high confirmation).

  CHOCH (bearish): when a new swing HIGH is confirmed AND it is lower than the
                   previous swing high (by at least threshold).
                   Signals potential trend reversal (from up to down).

  MSB (bearish): after a bearish CHoCH, confirmed when close < last_swing_LOW
                 by at least threshold. Consumes the CHoCH flag.

The key subtlety is that a bearish MSB uses the swing LOW as its trigger level,
not the swing HIGH that triggered the CHoCH. This reflects the SMC idea that
"the structure only truly breaks when price violates the opposite pole".

Threshold computation:
  threshold = break_threshold_ticks * tick_size
  For MES/MNQ: 2 * 0.25 = 0.5 points
  For MYM:     2 * 1.00 = 2 points
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np
import pandas as pd

from src.signals.swings import SwingDetector, SwingEvent, STRENGTH, SWING_TOLERANCE


# ---------------------------------------------------------------------------
# Constants frozen by Phase 1a spec
# ---------------------------------------------------------------------------

BREAK_THRESHOLD_TICKS = 2


# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    BULLISH_BOS = "bullish_bos"
    BEARISH_BOS = "bearish_bos"
    BULLISH_CHOCH = "bullish_choch"
    BEARISH_CHOCH = "bearish_choch"
    BULLISH_MSB = "bullish_msb"
    BEARISH_MSB = "bearish_msb"


@dataclass
class StructureEvent:
    """A single market-structure event tied to a specific bar."""
    bar_index: int
    event_type: EventType
    reference_price: float      # price level that triggered (swing high/low)
    trigger_price: float        # close that caused the break, or the swing's price for CHoCH

    @property
    def is_bullish(self) -> bool:
        return self.event_type in {
            EventType.BULLISH_BOS,
            EventType.BULLISH_CHOCH,
            EventType.BULLISH_MSB,
        }


# ---------------------------------------------------------------------------
# Streaming structure detector — matches v5 C# OnBarUpdate flow
# ---------------------------------------------------------------------------

@dataclass
class StructureDetector:
    """Streaming detector for BoS, CHoCH, MSB events.

    Call update(high, low, close) once per bar, in order. The detector
    maintains internal state reflecting the v5 C# flags:
        - lastSwingHighValue / lastSwingLowValue (via wrapped SwingDetector)
        - bullishBreakDetected / bearishBreakDetected
        - previousSwingHigh / previousSwingLow
        - bullishCHoCHDetected / bearishCHoCHDetected

    Returns a list of StructureEvent per bar (possibly empty).

    This class OWNS a SwingDetector instance; you should not feed swings
    externally. That keeps the confirmed swing state strictly in sync with
    structure detection — same invariant as in the C# code.
    """
    strength: int = STRENGTH
    break_threshold_ticks: int = BREAK_THRESHOLD_TICKS
    tick_size: float = 0.25                 # default MES/MNQ; override for MYM
    swing_tolerance: float = SWING_TOLERANCE

    # Internal state
    _swings: SwingDetector = field(init=False)
    _bar_counter: int = field(init=False, default=0)

    _bullish_break_detected: bool = field(init=False, default=False)
    _bearish_break_detected: bool = field(init=False, default=False)

    _previous_swing_high: Optional[float] = field(init=False, default=None)
    _previous_swing_low: Optional[float] = field(init=False, default=None)

    _bullish_choch_detected: bool = field(init=False, default=False)
    _bearish_choch_detected: bool = field(init=False, default=False)

    def __post_init__(self):
        self._swings = SwingDetector(
            strength=self.strength,
            tolerance=self.swing_tolerance,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def break_threshold(self) -> float:
        """The absolute price threshold for a valid break."""
        return self.break_threshold_ticks * self.tick_size

    @property
    def last_swing_high(self) -> Optional[float]:
        return self._swings.last_swing_high

    @property
    def last_swing_low(self) -> Optional[float]:
        return self._swings.last_swing_low

    def update(self, high: float, low: float, close: float) -> List[StructureEvent]:
        """Feed one bar; return all structure events triggered by it.

        Order of processing matches v5 C# OnBarUpdate:
          1. Update swings (possibly confirms a new swing high/low at
             bar (current - strength)).
          2. On new swing confirmation, check for CHoCH.
          3. Reset the break flag corresponding to the confirmed swing.
          4. Check BoS on current close vs. last confirmed swing.
          5. Check MSB if a CHoCH is pending.
        """
        events: List[StructureEvent] = []
        current_bar = self._bar_counter
        self._bar_counter += 1

        # Step 1–3 : swing updates (which also produce CHoCH events)
        swing_events = self._swings.update(high, low)
        for sw in swing_events:
            events.extend(self._on_swing_confirmed(sw))

        # Step 4 : check BoS on current close
        events.extend(self._check_bos(current_bar, close))

        # Step 5 : check MSB if CHoCH pending
        events.extend(self._check_msb(current_bar, close))

        return events

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _on_swing_confirmed(self, sw: SwingEvent) -> List[StructureEvent]:
        """Called when the underlying SwingDetector confirms a swing.

        This mirrors the logic in v5's ProcessSwingHigh / ProcessSwingLow.
        Two things happen:
          - CHoCH check (bearish for new swing high, bullish for new swing low)
          - Reset of the matching break flag, so a new BoS can fire against
            the refreshed reference.
        """
        events: List[StructureEvent] = []
        thr = self.break_threshold

        if sw.is_high:
            # CHoCH bearish: new swing high LOWER than previous swing high
            if self._previous_swing_high is not None:
                if sw.price < self._previous_swing_high - thr:
                    self._bearish_choch_detected = True
                    events.append(StructureEvent(
                        bar_index=sw.bar_index,
                        event_type=EventType.BEARISH_CHOCH,
                        reference_price=self._previous_swing_high,
                        trigger_price=sw.price,
                    ))
            self._previous_swing_high = sw.price
            self._bullish_break_detected = False  # reset for the new reference

        else:
            # CHoCH bullish: new swing low HIGHER than previous swing low
            if self._previous_swing_low is not None:
                if sw.price > self._previous_swing_low + thr:
                    self._bullish_choch_detected = True
                    events.append(StructureEvent(
                        bar_index=sw.bar_index,
                        event_type=EventType.BULLISH_CHOCH,
                        reference_price=self._previous_swing_low,
                        trigger_price=sw.price,
                    ))
            self._previous_swing_low = sw.price
            self._bearish_break_detected = False  # reset for the new reference

        return events

    def _check_bos(self, bar_index: int, close: float) -> List[StructureEvent]:
        """Fire BoS events when close breaks the last confirmed swing.

        Mirrors v5 lines ~347-360. Each BoS fires AT MOST ONCE per swing;
        the flag is reset when the next swing of that side is confirmed.
        """
        events: List[StructureEvent] = []
        thr = self.break_threshold

        last_high = self._swings.last_swing_high
        last_low = self._swings.last_swing_low

        if (last_high is not None
                and not self._bullish_break_detected
                and close > last_high + thr):
            self._bullish_break_detected = True
            events.append(StructureEvent(
                bar_index=bar_index,
                event_type=EventType.BULLISH_BOS,
                reference_price=last_high,
                trigger_price=close,
            ))

        if (last_low is not None
                and not self._bearish_break_detected
                and close < last_low - thr):
            self._bearish_break_detected = True
            events.append(StructureEvent(
                bar_index=bar_index,
                event_type=EventType.BEARISH_BOS,
                reference_price=last_low,
                trigger_price=close,
            ))

        return events

    def _check_msb(self, bar_index: int, close: float) -> List[StructureEvent]:
        """Fire MSB events when a pending CHoCH is confirmed by the opposite
        pole being broken.

        Mirrors v5 DetectMSB (lines ~606-625).
        CRITICAL: bearish MSB uses last_swing_LOW as trigger (not last_swing_high);
                  bullish MSB uses last_swing_HIGH.
        The CHoCH flag is consumed on confirmation.
        """
        events: List[StructureEvent] = []
        thr = self.break_threshold

        if self._bearish_choch_detected:
            last_low = self._swings.last_swing_low
            if last_low is not None and close < last_low - thr:
                self._bearish_choch_detected = False
                events.append(StructureEvent(
                    bar_index=bar_index,
                    event_type=EventType.BEARISH_MSB,
                    reference_price=last_low,
                    trigger_price=close,
                ))

        if self._bullish_choch_detected:
            last_high = self._swings.last_swing_high
            if last_high is not None and close > last_high + thr:
                self._bullish_choch_detected = False
                events.append(StructureEvent(
                    bar_index=bar_index,
                    event_type=EventType.BULLISH_MSB,
                    reference_price=last_high,
                    trigger_price=close,
                ))

        return events


# ---------------------------------------------------------------------------
# DataFrame wrapper — runs the streaming detector across a full series
# ---------------------------------------------------------------------------

def add_structure_columns(
    df: pd.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    strength: int = STRENGTH,
    break_threshold_ticks: int = BREAK_THRESHOLD_TICKS,
    tick_size: float = 0.25,
) -> pd.DataFrame:
    """Add structure event columns to a DataFrame.

    For each event type, adds a boolean column. The columns are:
      - bullish_bos, bearish_bos
      - bullish_choch, bearish_choch
      - bullish_msb, bearish_msb
    Each True at the bar where that event fired.

    Args:
        df: DataFrame with high/low/close columns.
        high_col, low_col, close_col: column names.
        strength, break_threshold_ticks, tick_size: detector params.

    Returns:
        A COPY of the DataFrame with six new boolean columns added.
    """
    detector = StructureDetector(
        strength=strength,
        break_threshold_ticks=break_threshold_ticks,
        tick_size=tick_size,
    )

    n = len(df)
    cols = {
        EventType.BULLISH_BOS.value:    np.zeros(n, dtype=bool),
        EventType.BEARISH_BOS.value:    np.zeros(n, dtype=bool),
        EventType.BULLISH_CHOCH.value:  np.zeros(n, dtype=bool),
        EventType.BEARISH_CHOCH.value:  np.zeros(n, dtype=bool),
        EventType.BULLISH_MSB.value:    np.zeros(n, dtype=bool),
        EventType.BEARISH_MSB.value:    np.zeros(n, dtype=bool),
    }

    highs = df[high_col].to_numpy()
    lows = df[low_col].to_numpy()
    closes = df[close_col].to_numpy()

    for i in range(n):
        events = detector.update(highs[i], lows[i], closes[i])
        for ev in events:
            cols[ev.event_type.value][ev.bar_index] = True

    result = df.copy()
    for name, arr in cols.items():
        result[name] = arr
    return result
