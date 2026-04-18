"""
Baseline signal generators for Lokus v1 Phase 1a.

Three baselines against which Perfect Confluence must be compared:

  B0 — Random:
       At each tradable bar, emit a signal with probability p. Direction is
       uniformly random. The p parameter is intended to be calibrated post-hoc
       to match the Perfect Confluence trade count on the same dataset.

  B1 — ORB (Opening Range Breakout):
       Define the range as the [low, high] of the first N minutes of the
       NY morning session (default 30 min = 9:30-10:00 ET). Then the first
       bar whose close breaks above OR below that range triggers a signal
       in the direction of the break. One signal max per trading day.

  B2 — BoS-only:
       Reuse the Break-of-Structure detector from signals.structure, but
       emit a signal on EVERY BoS event (no CHoCH, no MSB, no OB touch).
       This tests whether the confluence is doing anything beyond the
       simple BoS.

All three emit objects of type `PerfectConfluence` with placeholder values
for the unused fields (msb_bar, bos_bar, touch_bar, ob_top, ob_bottom), so
that BacktestEngine can consume them without modification.

The baselines honor the same session filter and skip-calendar rules as
Perfect Confluence — that's the whole point of the comparison.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, time, date
from typing import List, Optional

import numpy as np
import pandas as pd

from src.signals.confluence import PerfectConfluence, ConfluenceDirection
from src.signals.structure import StructureDetector, EventType
from src.utils.time_utils import (
    NY_TZ, is_signal_allowed_slot, to_ny, classify_slot, SessionSlot,
    MORNING_START,
)


# ---------------------------------------------------------------------------
# Shared helper: wrap internal signal into PerfectConfluence shape
# ---------------------------------------------------------------------------

def _to_signal(
    bar_index: int,
    direction: ConfluenceDirection,
    close_price: float,
) -> PerfectConfluence:
    """Wrap a baseline signal as a PerfectConfluence so the engine can consume it.

    The fields msb_bar, bos_bar, touch_bar are all set to bar_index as a
    placeholder. ob_top and ob_bottom are set to close_price because the
    baselines don't have an Order Block.
    """
    return PerfectConfluence(
        bar_index=bar_index,
        direction=direction,
        msb_bar=bar_index,
        bos_bar=bar_index,
        touch_bar=bar_index,
        ob_top=close_price,
        ob_bottom=close_price,
        trigger_close=close_price,
    )


# ---------------------------------------------------------------------------
# B0 — Random signals
# ---------------------------------------------------------------------------

def generate_random_signals(
    df: pd.DataFrame,
    probability: float,
    seed: Optional[int] = 42,
    enforce_session_filter: bool = True,
    close_col: str = "close",
) -> List[PerfectConfluence]:
    """Generate signals uniformly at random.

    At each tradable bar, emits a signal with probability p. Direction is
    uniformly random (50/50 long/short).

    Args:
        df: DataFrame with tz-aware DatetimeIndex.
        probability: per-bar probability of emitting a signal. Typical
            values calibrate so that the number of signals matches
            Perfect Confluence on the same dataset.
        seed: random seed for reproducibility.
        enforce_session_filter: if True, only bars during morning/afternoon
            slots can emit signals.
        close_col: column name for the close price.

    Returns:
        List of PerfectConfluence in chronological order.

    Raises:
        ValueError: if probability not in [0, 1], or df lacks tz.
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {probability}")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("df must have a tz-aware DatetimeIndex.")

    rng = np.random.default_rng(seed)
    timestamps = list(df.index.to_pydatetime())
    closes = df[close_col].to_numpy()

    signals: List[PerfectConfluence] = []
    for i, ts in enumerate(timestamps):
        if enforce_session_filter and not is_signal_allowed_slot(ts):
            continue
        if rng.random() < probability:
            direction = (
                ConfluenceDirection.BULLISH
                if rng.random() < 0.5 else ConfluenceDirection.BEARISH
            )
            signals.append(_to_signal(i, direction, float(closes[i])))
    return signals


def calibrate_random_probability(
    df: pd.DataFrame,
    target_n_signals: int,
    enforce_session_filter: bool = True,
) -> float:
    """Compute the `probability` parameter such that generate_random_signals
    produces approximately `target_n_signals` on `df`.

    Uses the empirical ratio: p = target / n_eligible_bars where n_eligible_bars
    is the number of bars that pass the session filter.
    """
    if enforce_session_filter:
        timestamps = df.index.to_pydatetime()
        n_eligible = sum(1 for ts in timestamps if is_signal_allowed_slot(ts))
    else:
        n_eligible = len(df)

    if n_eligible == 0:
        raise ValueError("No eligible bars — cannot calibrate probability.")

    return target_n_signals / n_eligible


# ---------------------------------------------------------------------------
# B1 — Opening Range Breakout (ORB)
# ---------------------------------------------------------------------------

# Default ORB range: first 30 min of NY morning = 9:30 - 10:00 ET
DEFAULT_ORB_END = time(10, 0)


def generate_orb_signals(
    df: pd.DataFrame,
    orb_end_time: time = DEFAULT_ORB_END,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    enforce_session_filter: bool = True,
) -> List[PerfectConfluence]:
    """Generate Opening Range Breakout signals.

    For each trading day:
      1. Compute the range [low, high] of bars in [MORNING_START, orb_end_time).
      2. After orb_end_time, the first bar whose close > range_high triggers
         a long; the first close < range_low triggers a short.
      3. At most one ORB signal per day (the first breakout, whichever side).

    Args:
        df: DataFrame with tz-aware DatetimeIndex.
        orb_end_time: end of the opening range (exclusive). Default 10:00 ET.
        enforce_session_filter: if True, the breakout must occur during an
            allowed signal slot (morning or afternoon). If the breakout would
            fall during lunch or power hour, it is skipped.

    Returns:
        List of PerfectConfluence sorted chronologically.
    """
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("df must have a tz-aware DatetimeIndex.")

    ny_index = df.index.tz_convert(NY_TZ)
    closes = df[close_col].to_numpy()
    highs = df[high_col].to_numpy()
    lows = df[low_col].to_numpy()

    signals: List[PerfectConfluence] = []

    # Group bars by trading date (NY local)
    trading_dates = ny_index.date

    current_date: Optional[date] = None
    range_high: Optional[float] = None
    range_low: Optional[float] = None
    triggered_today: bool = False

    for i in range(len(df)):
        ts = ny_index[i]
        d = trading_dates[i]
        t = ts.time()

        # New trading day resets ORB state
        if d != current_date:
            current_date = d
            range_high = None
            range_low = None
            triggered_today = False

        # Build range during [MORNING_START, orb_end_time)
        if MORNING_START <= t < orb_end_time:
            h = float(highs[i])
            l = float(lows[i])
            range_high = h if range_high is None else max(range_high, h)
            range_low = l if range_low is None else min(range_low, l)
            continue

        # After orb_end_time, check for breakout
        if triggered_today:
            continue
        if range_high is None or range_low is None:
            # No range built (e.g., weekend, holiday) — skip
            continue

        if enforce_session_filter and not is_signal_allowed_slot(ts):
            continue

        close_px = float(closes[i])
        if close_px > range_high:
            signals.append(_to_signal(i, ConfluenceDirection.BULLISH, close_px))
            triggered_today = True
        elif close_px < range_low:
            signals.append(_to_signal(i, ConfluenceDirection.BEARISH, close_px))
            triggered_today = True

    return signals


# ---------------------------------------------------------------------------
# B2 — BoS-only
# ---------------------------------------------------------------------------

def generate_bos_only_signals(
    df: pd.DataFrame,
    strength: int = 5,
    break_threshold_ticks: int = 2,
    tick_size: float = 0.25,
    swing_tolerance: float = 0.0001,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    enforce_session_filter: bool = True,
) -> List[PerfectConfluence]:
    """Generate signals on EVERY BoS event, ignoring MSB / CHoCH / OB touches.

    A bullish BoS → bullish signal; a bearish BoS → bearish signal. No
    other filtering except session.

    This is the "is the confluence doing anything ?" ablation.

    Args:
        df: OHLC DataFrame with tz-aware DatetimeIndex.
        strength, break_threshold_ticks, tick_size, swing_tolerance:
            forwarded to StructureDetector. Defaults match Phase 1a spec.

    Returns:
        List of PerfectConfluence in chronological order.
    """
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("df must have a tz-aware DatetimeIndex.")

    detector = StructureDetector(
        strength=strength,
        break_threshold_ticks=break_threshold_ticks,
        tick_size=tick_size,
        swing_tolerance=swing_tolerance,
    )

    highs = df[high_col].to_numpy()
    lows = df[low_col].to_numpy()
    closes = df[close_col].to_numpy()
    timestamps = list(df.index.to_pydatetime())

    signals: List[PerfectConfluence] = []

    for i in range(len(df)):
        events = detector.update(highs[i], lows[i], closes[i])
        if enforce_session_filter and not is_signal_allowed_slot(timestamps[i]):
            continue
        for ev in events:
            if ev.event_type == EventType.BULLISH_BOS:
                signals.append(_to_signal(
                    i, ConfluenceDirection.BULLISH, float(closes[i])
                ))
            elif ev.event_type == EventType.BEARISH_BOS:
                signals.append(_to_signal(
                    i, ConfluenceDirection.BEARISH, float(closes[i])
                ))
            # Ignore CHoCH and MSB events — not used in this baseline

    return signals


# ---------------------------------------------------------------------------
# Adapter: pre-generated signals → engine-compatible detector
# ---------------------------------------------------------------------------

@dataclass
class PreGeneratedSignalDetector:
    """A pseudo-detector that replays a pre-built list of signals.

    Lets BacktestEngine run over baseline-generated signals using the exact
    same code path (and same one-trade-at-a-time, skip-calendar, etc. rules)
    as Perfect Confluence.

    The `update()` method matches ConfluenceDetector.update() signature.
    """
    signals: List[PerfectConfluence]
    _signals_by_bar: dict = field(init=False)

    def __post_init__(self):
        # Build a dict: bar_index -> list of signals at that bar
        self._signals_by_bar = {}
        for sig in self.signals:
            self._signals_by_bar.setdefault(sig.bar_index, []).append(sig)

    def update(
        self,
        bar_index: int,
        high: float,
        low: float,
        close: float,
        timestamp: Optional[datetime] = None,
    ) -> List[PerfectConfluence]:
        """Return any signals pre-assigned to this bar. Inputs ignored."""
        return list(self._signals_by_bar.get(bar_index, []))
