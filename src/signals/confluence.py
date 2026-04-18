"""
Perfect Confluence detector for Lokus v1 Phase 1a.

This module unifies the logic of structure events and order blocks into a
single detector that produces Perfect Confluence signals — the core edge
Sola traded manually for 7 months.

Semantics (Phase 1a answer = (b) with N=3):

A Perfect Confluence (bullish) fires at bar i iff all THREE events of the
same direction have occurred within the window [i-2, i]:
  - Bullish MSB
  - Bullish BoS
  - A bar whose range touches the currently-active bullish Order Block
    (that is: bar_low <= bull_ob_top AND bar_high >= bull_ob_bottom)

The signal is emitted at the bar of the LAST of the three events.

Anti-duplicate rule:
  After emitting a bullish Perfect Confluence, the detector remains locked
  and will not emit another bullish confluence until a NEW bullish MSB
  fires. The bearish branch is independent.

Session filter:
  A confluence that would complete on a non-tradable slot (lunch, power
  hour, off-hours) is IGNORED. It does not get deferred.

Architectural note:
  Rather than composing three separate detectors (each with its own inner
  SwingDetector) — which would waste work and risk subtle desync — this
  class integrates structure + order block logic into a single update()
  method. A single SwingDetector is shared.

  The atomic detectors (SwingDetector, StructureDetector, OrderBlockTracker)
  remain available for isolated testing, baselines, and debugging.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd

from src.signals.swings import SwingDetector, STRENGTH, SWING_TOLERANCE
from src.signals.order_block import OrderBlock
from src.utils.time_utils import is_signal_allowed_slot


# ---------------------------------------------------------------------------
# Constants frozen by Phase 1a spec
# ---------------------------------------------------------------------------

BREAK_THRESHOLD_TICKS = 2
CONFLUENCE_WINDOW = 3                   # "N=3" per Sola's choice


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class ConfluenceDirection(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"


@dataclass
class PerfectConfluence:
    """A single Perfect Confluence signal.

    Attributes:
        bar_index: the bar at which the signal is emitted (= bar of the
            last-completed of the three components).
        direction: BULLISH or BEARISH.
        msb_bar: bar of the MSB that contributed.
        bos_bar: bar of the BoS that contributed.
        touch_bar: bar of the OB touch that contributed.
        ob_top: top of the OB touched (for downstream SL reasoning).
        ob_bottom: bottom of the OB touched.
        trigger_close: close price at the emission bar.
    """
    bar_index: int
    direction: ConfluenceDirection
    msb_bar: int
    bos_bar: int
    touch_bar: int
    ob_top: float
    ob_bottom: float
    trigger_close: float


# ---------------------------------------------------------------------------
# Per-direction tracking state
# ---------------------------------------------------------------------------

@dataclass
class _DirectionalState:
    """Rolling state kept separately for bullish and bearish branches.

    Tracks the most recent occurrence of each of the three component events,
    so we can check at each bar whether all three landed within the window.
    """
    # Structure flags (same semantics as v5 C#)
    break_detected: bool = False          # bullish_break_detected or bearish_break_detected
    choch_pending: bool = False

    # Last event bar-indices (None if not yet seen)
    last_msb_bar: Optional[int] = None
    last_bos_bar: Optional[int] = None
    last_ob_touch_bar: Optional[int] = None

    # Current OB on this side (set by _on_swing_confirmed)
    ob: Optional[OrderBlock] = None

    # Lock after emission — requires a NEW MSB to unlock
    # When an MSB fires, we compare its bar to msb_bar_at_last_emission.
    # If strictly greater, the lock is released.
    msb_bar_at_last_emission: Optional[int] = None

    def is_locked(self) -> bool:
        """Locked iff we already emitted on the current MSB and no newer MSB
        has arrived since."""
        if self.msb_bar_at_last_emission is None:
            return False
        # Locked while last_msb_bar equals the lock reference
        return self.last_msb_bar == self.msb_bar_at_last_emission


# ---------------------------------------------------------------------------
# Unified detector
# ---------------------------------------------------------------------------

@dataclass
class ConfluenceDetector:
    """Streaming detector for Perfect Confluence events.

    Combines swing, structure, order-block, and session logic into one
    coherent update loop.

    Usage:
        det = ConfluenceDetector(tick_size=0.25)
        for i, row in df.iterrows():
            events = det.update(
                bar_index=i,
                high=row.high, low=row.low, close=row.close,
                timestamp=row.timestamp,   # tz-aware datetime
            )
            for ev in events:
                ...  # process Perfect Confluence
    """
    strength: int = STRENGTH
    break_threshold_ticks: int = BREAK_THRESHOLD_TICKS
    tick_size: float = 0.25
    swing_tolerance: float = SWING_TOLERANCE
    window: int = CONFLUENCE_WINDOW
    enforce_session_filter: bool = True

    # Internal
    _swings: SwingDetector = field(init=False)
    _bull: _DirectionalState = field(init=False, default_factory=_DirectionalState)
    _bear: _DirectionalState = field(init=False, default_factory=_DirectionalState)

    # Reference swing values (shared across both directions, mirrors v5 C#)
    _previous_swing_high: Optional[float] = field(init=False, default=None)
    _previous_swing_low: Optional[float] = field(init=False, default=None)

    # Bar history for OB creation (need to look up swing-bar OHL after lag)
    _bar_history: List[Tuple[float, float]] = field(init=False, default_factory=list)

    def __post_init__(self):
        self._swings = SwingDetector(
            strength=self.strength,
            tolerance=self.swing_tolerance,
        )

    @property
    def break_threshold(self) -> float:
        return self.break_threshold_ticks * self.tick_size

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def update(
        self,
        bar_index: int,
        high: float,
        low: float,
        close: float,
        timestamp: Optional[datetime] = None,
    ) -> List[PerfectConfluence]:
        """Feed one bar. Returns any Perfect Confluence signals emitted by it.

        Args:
            bar_index: sequential bar index (must be monotonic; caller's
                responsibility).
            high, low, close: OHLC (open is not needed for confluence).
            timestamp: tz-aware datetime of the bar. If provided and
                `enforce_session_filter=True`, signals are suppressed on
                non-tradable slots.

        Returns:
            0, 1, or (very rarely) 2 PerfectConfluence events.
        """
        self._bar_history.append((high, low))

        # 1. Update swings first
        swing_events = self._swings.update(high, low)
        for sw in swing_events:
            self._on_swing_confirmed(sw)

        # 2. Check BoS on this bar's close
        self._update_bos(bar_index, close)

        # 3. Check MSB on this bar's close
        self._update_msb(bar_index, close)

        # 4. Check OB touch on this bar's range
        self._update_ob_touch(bar_index, high, low)

        # 5. Check if a Perfect Confluence is now complete
        emitted: List[PerfectConfluence] = []

        # Session filter (applied at emission time, not event time)
        if self.enforce_session_filter and timestamp is not None:
            if not is_signal_allowed_slot(timestamp):
                return emitted

        for direction, state in [
            (ConfluenceDirection.BULLISH, self._bull),
            (ConfluenceDirection.BEARISH, self._bear),
        ]:
            signal = self._try_emit(bar_index, close, direction, state)
            if signal is not None:
                emitted.append(signal)

        return emitted

    # ------------------------------------------------------------------
    # Per-event handlers
    # ------------------------------------------------------------------

    def _on_swing_confirmed(self, sw) -> None:
        """Handle a swing confirmation: update OB, reset BoS flag, check CHoCH."""
        thr = self.break_threshold

        # Look up OHL of the swing bar for OB creation
        idx_in_history = len(self._bar_history) - 1 - self.strength
        pivot_high, pivot_low = self._bar_history[idx_in_history]

        if sw.is_high:
            # CHoCH bearish: new swing high lower than previous by > threshold
            if (self._previous_swing_high is not None
                    and sw.price < self._previous_swing_high - thr):
                self._bear.choch_pending = True
            self._previous_swing_high = sw.price
            self._bull.break_detected = False   # allow new bullish BoS

            # Bearish OB created on this swing high
            self._bear.ob = OrderBlock(
                bar_index=sw.bar_index,
                top=pivot_high,
                bottom=pivot_low,
                is_bullish=False,
            )
        else:
            # Swing low — mirror
            if (self._previous_swing_low is not None
                    and sw.price > self._previous_swing_low + thr):
                self._bull.choch_pending = True
            self._previous_swing_low = sw.price
            self._bear.break_detected = False

            self._bull.ob = OrderBlock(
                bar_index=sw.bar_index,
                top=pivot_high,
                bottom=pivot_low,
                is_bullish=True,
            )

    def _update_bos(self, bar_index: int, close: float) -> None:
        """Fire BoS flags when close breaks the last swing by > threshold."""
        thr = self.break_threshold

        last_high = self._swings.last_swing_high
        if (last_high is not None
                and not self._bull.break_detected
                and close > last_high + thr):
            self._bull.break_detected = True
            self._bull.last_bos_bar = bar_index

        last_low = self._swings.last_swing_low
        if (last_low is not None
                and not self._bear.break_detected
                and close < last_low - thr):
            self._bear.break_detected = True
            self._bear.last_bos_bar = bar_index

    def _update_msb(self, bar_index: int, close: float) -> None:
        """MSB confirmation: pending CHoCH + close past the OPPOSITE pole."""
        thr = self.break_threshold

        if self._bear.choch_pending:
            last_low = self._swings.last_swing_low
            if last_low is not None and close < last_low - thr:
                self._bear.choch_pending = False
                self._bear.last_msb_bar = bar_index

        if self._bull.choch_pending:
            last_high = self._swings.last_swing_high
            if last_high is not None and close > last_high + thr:
                self._bull.choch_pending = False
                self._bull.last_msb_bar = bar_index

    def _update_ob_touch(self, bar_index: int, high: float, low: float) -> None:
        """Record an OB touch if the current bar's range intersects an
        active OB."""
        if self._bull.ob is not None and self._bull.ob.is_touched_by(high, low):
            self._bull.last_ob_touch_bar = bar_index
        if self._bear.ob is not None and self._bear.ob.is_touched_by(high, low):
            self._bear.last_ob_touch_bar = bar_index

    def _try_emit(
        self,
        bar_index: int,
        close: float,
        direction: ConfluenceDirection,
        state: _DirectionalState,
    ) -> Optional[PerfectConfluence]:
        """If all three components are present within the window AND the
        state is not locked, emit a Perfect Confluence and lock."""

        # All three components must exist
        if state.last_msb_bar is None:
            return None
        if state.last_bos_bar is None:
            return None
        if state.last_ob_touch_bar is None:
            return None

        # Window check: the emission bar (i.e. the max of the three)
        # must be the current bar, and the min must be within window
        bars = [state.last_msb_bar, state.last_bos_bar, state.last_ob_touch_bar]
        span = max(bars) - min(bars)
        if span >= self.window:
            return None

        # Only emit on the bar where the last-completing event is the CURRENT bar.
        # (Otherwise we'd re-emit every bar while the window is still valid.)
        if max(bars) != bar_index:
            return None

        # Lock check — already emitted on this MSB ?
        if state.is_locked():
            return None

        # All good — emit
        assert state.ob is not None, "Invariant: ob must exist if ob_touch_bar set"
        signal = PerfectConfluence(
            bar_index=bar_index,
            direction=direction,
            msb_bar=state.last_msb_bar,
            bos_bar=state.last_bos_bar,
            touch_bar=state.last_ob_touch_bar,
            ob_top=state.ob.top,
            ob_bottom=state.ob.bottom,
            trigger_close=close,
        )
        # Engage the lock: remember which MSB we just emitted on
        state.msb_bar_at_last_emission = state.last_msb_bar
        return signal


# ---------------------------------------------------------------------------
# DataFrame wrapper
# ---------------------------------------------------------------------------

def detect_confluences(
    df: pd.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    timestamp_col: Optional[str] = None,
    strength: int = STRENGTH,
    break_threshold_ticks: int = BREAK_THRESHOLD_TICKS,
    tick_size: float = 0.25,
    window: int = CONFLUENCE_WINDOW,
    enforce_session_filter: bool = True,
) -> List[PerfectConfluence]:
    """Run the ConfluenceDetector across an OHLC DataFrame.

    Returns a list of PerfectConfluence signals in chronological order.

    Args:
        df: DataFrame sorted by time ascending.
        high_col, low_col, close_col: column names.
        timestamp_col: optional column of tz-aware datetimes. If None and
            enforce_session_filter=True, the df INDEX is used if it is a
            DatetimeIndex. Otherwise a ValueError is raised.
        strength, break_threshold_ticks, tick_size, window: detector params.
        enforce_session_filter: if True, requires timestamps and filters
            out non-tradable slots.
    """
    detector = ConfluenceDetector(
        strength=strength,
        break_threshold_ticks=break_threshold_ticks,
        tick_size=tick_size,
        window=window,
        enforce_session_filter=enforce_session_filter,
    )

    highs = df[high_col].to_numpy()
    lows = df[low_col].to_numpy()
    closes = df[close_col].to_numpy()

    # Resolve timestamps
    if enforce_session_filter:
        if timestamp_col is not None:
            timestamps = df[timestamp_col].to_list()
        elif isinstance(df.index, pd.DatetimeIndex):
            if df.index.tz is None:
                raise ValueError(
                    "DataFrame has a naive DatetimeIndex; either pass "
                    "timestamp_col or tz-localize the index, or set "
                    "enforce_session_filter=False."
                )
            timestamps = df.index.to_pydatetime().tolist()
        else:
            raise ValueError(
                "enforce_session_filter=True requires either timestamp_col "
                "or a tz-aware DatetimeIndex on df."
            )
    else:
        timestamps = [None] * len(df)

    signals: List[PerfectConfluence] = []
    for i in range(len(df)):
        events = detector.update(
            bar_index=i,
            high=highs[i],
            low=lows[i],
            close=closes[i],
            timestamp=timestamps[i],
        )
        signals.extend(events)

    return signals
