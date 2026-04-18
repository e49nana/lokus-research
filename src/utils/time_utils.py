"""
Time utilities for Lokus v1 Phase 1a.

Handles:
  - Timezone conversions between UTC and America/New_York.
  - Classification of bars into NY session slots (morning / lunch /
    afternoon / power_hour / off_hours).
  - Loading and querying the skip calendar (FOMC, NFP, CPI, holidays).
  - Decision helpers "is this bar tradable?".

Design notes:
  - All slot boundaries are defined in EASTERN time (America/New_York),
    so they automatically account for DST transitions.
  - Input timestamps are always timezone-aware. We reject naive datetimes
    to prevent timezone-ambiguity bugs.
  - Slot boundaries match Lokus Phase 1a spec answer (a):
      Morning     : 09:30 – 12:00 ET  (signals allowed)
      Lunch       : 12:00 – 13:30 ET  (SKIP)
      Afternoon   : 13:30 – 15:30 ET  (signals allowed)
      Power hour  : 15:30 – 16:00 ET  (SKIP new signals)
      Flat-by     : 15:55 ET
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, time, date
from enum import Enum
from pathlib import Path
from typing import Optional, Set, Union
from zoneinfo import ZoneInfo

import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")

# Session slot boundaries (ET), aligned with Phase 1a spec answer (a)
MORNING_START = time(9, 30)
MORNING_END = time(12, 0)
LUNCH_START = time(12, 0)
LUNCH_END = time(13, 30)
AFTERNOON_START = time(13, 30)
AFTERNOON_END = time(15, 30)
POWER_HOUR_START = time(15, 30)
POWER_HOUR_END = time(16, 0)

# Forced-flat semantics
# ---------------------
# The trading rule is "close all positions by 15:55 ET". But the ENFORCEMENT
# in a backtest depends on bar granularity:
#   - On M1 bars, the bar that opens at 15:55:00 ET is the trigger.
#   - On M15 bars, 15:55 falls INSIDE the 15:45-16:00 bar. We have no intra-
#     bar price at 15:55, so we must force-flat on a bar-boundary either
#     earlier (at 15:30 or 15:45 open) or later (at 16:00 open).
# Phase 1a convention (Sola's manual behavior): flat at the OPEN of the first
# bar whose timestamp is >= 15:30 ET. On M15 this is either the 15:30 or the
# 15:45 bar depending on when the position opened. On M1 this is the 15:30
# bar (giving 25 extra minutes of protection vs. the theoretical 15:55
# deadline, which is the CONSERVATIVE side).
FORCE_FLAT_FROM = time(15, 30)

# Informational only — reflects the Bulenox/CME deadline (16:00 ET = 3:00 PM CT)
# minus 5 minutes safety margin. Used for documentation, not enforcement.
FLAT_BY = time(15, 55)


class SessionSlot(str, Enum):
    """Classification of a bar timestamp within a trading day.

    String-valued enum so it serializes cleanly in CSV/Parquet trade logs.
    """
    MORNING = "morning"           # 09:30 – 12:00 ET, signals allowed
    LUNCH = "lunch"               # 12:00 – 13:30 ET, skip
    AFTERNOON = "afternoon"       # 13:30 – 15:30 ET, signals allowed
    POWER_HOUR = "power_hour"     # 15:30 – 16:00 ET, skip new signals
    OFF_HOURS = "off_hours"       # Everything else (overnight, weekend)


SIGNAL_ALLOWED_SLOTS = {SessionSlot.MORNING, SessionSlot.AFTERNOON}


# ---------------------------------------------------------------------------
# Timezone conversion helpers
# ---------------------------------------------------------------------------

def ensure_aware(ts: datetime) -> datetime:
    """Reject naive datetimes to prevent silent timezone bugs.

    All Lokus code must pass timezone-aware datetimes. If a datetime arrives
    without tzinfo, we refuse it explicitly rather than guess.

    Raises:
        ValueError: if ts has no tzinfo attached.
    """
    if ts.tzinfo is None:
        raise ValueError(
            f"Naive datetime rejected: {ts}. Attach a timezone (UTC or ET) "
            "before passing to Lokus time utilities."
        )
    return ts


def to_ny(ts: datetime) -> datetime:
    """Convert a timezone-aware datetime to America/New_York."""
    return ensure_aware(ts).astimezone(NY_TZ)


def to_utc(ts: datetime) -> datetime:
    """Convert a timezone-aware datetime to UTC."""
    return ensure_aware(ts).astimezone(UTC_TZ)


def ny_now() -> datetime:
    """Current time in NY timezone. Useful for logs and debugging."""
    return datetime.now(tz=NY_TZ)


# ---------------------------------------------------------------------------
# Session slot classification
# ---------------------------------------------------------------------------

def classify_slot(ts: datetime) -> SessionSlot:
    """Classify a single timestamp into its NY session slot.

    Boundary convention: slot_start <= t < slot_end.
    So exactly 09:30:00 ET is MORNING, 12:00:00 ET is LUNCH, etc.

    Args:
        ts: timezone-aware datetime. Will be converted to NY tz internally.

    Returns:
        SessionSlot enum value.
    """
    ts_ny = to_ny(ts)

    # Weekends are always off-hours regardless of time of day
    if ts_ny.weekday() >= 5:  # Saturday=5, Sunday=6
        return SessionSlot.OFF_HOURS

    t = ts_ny.time()

    if MORNING_START <= t < MORNING_END:
        return SessionSlot.MORNING
    if LUNCH_START <= t < LUNCH_END:
        return SessionSlot.LUNCH
    if AFTERNOON_START <= t < AFTERNOON_END:
        return SessionSlot.AFTERNOON
    if POWER_HOUR_START <= t < POWER_HOUR_END:
        return SessionSlot.POWER_HOUR

    return SessionSlot.OFF_HOURS


def is_signal_allowed_slot(ts: datetime) -> bool:
    """Whether a new trade signal may be taken at this timestamp.

    True only during morning (09:30-12:00) or afternoon (13:30-15:30) ET.
    """
    return classify_slot(ts) in SIGNAL_ALLOWED_SLOTS


def is_past_flat_time(ts: datetime) -> bool:
    """Whether this timestamp triggers a forced flat-exit on any open position.

    Convention (Phase 1a, M15-compatible):
      - Returns True iff ts (converted to NY tz) is at or after 15:30 ET.
      - This triggers an exit at the OPEN of the bar. On M15 the first bar
        of the power hour is 15:30 ET. On M1 the first bar of the power
        hour is also 15:30 ET. Either way, the trade is forced out before
        the end of the session.
      - This is intentionally conservative vs. the theoretical 15:55 ET
        deadline (see FLAT_BY). The extra 25-minute margin matches Sola's
        manual practice of cutting positions at the entry to power hour.

    Timezone handling: the input ts may be in any tz-aware timezone (UTC,
    NY, etc.); conversion to NY is done automatically.
    """
    ts_ny = to_ny(ts)
    return ts_ny.time() >= FORCE_FLAT_FROM


def classify_slots_vectorized(index: pd.DatetimeIndex) -> pd.Series:
    """Vectorized slot classification over a pandas DatetimeIndex.

    Much faster than calling classify_slot() in a Python loop when processing
    millions of 1-min bars. Result is a categorical Series aligned to `index`.

    Args:
        index: timezone-aware DatetimeIndex (any tz; converted to NY internally).

    Returns:
        pd.Series of str values matching SessionSlot.value, indexed like input.
    """
    if index.tz is None:
        raise ValueError("classify_slots_vectorized requires a tz-aware index")

    ny_index = index.tz_convert(NY_TZ)
    t = ny_index.time
    weekday = ny_index.weekday

    # Start with off_hours as default
    result = pd.Series([SessionSlot.OFF_HOURS.value] * len(index), index=index)

    is_weekday = weekday < 5

    in_morning = is_weekday & (t >= MORNING_START) & (t < MORNING_END)
    in_lunch = is_weekday & (t >= LUNCH_START) & (t < LUNCH_END)
    in_afternoon = is_weekday & (t >= AFTERNOON_START) & (t < AFTERNOON_END)
    in_power_hour = is_weekday & (t >= POWER_HOUR_START) & (t < POWER_HOUR_END)

    result[in_morning] = SessionSlot.MORNING.value
    result[in_lunch] = SessionSlot.LUNCH.value
    result[in_afternoon] = SessionSlot.AFTERNOON.value
    result[in_power_hour] = SessionSlot.POWER_HOUR.value

    return result.astype("category")


# ---------------------------------------------------------------------------
# Skip calendar
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SkipCalendar:
    """Set of dates where Lokus must not take any signal.

    The file format is a CSV with at least two columns:
        date,reason[,source_url]
    Example:
        2026-01-28,FOMC
        2026-02-07,NFP
        2026-02-12,CPI
        2026-01-01,Holiday-NewYear

    Comments (lines starting with #) and blank lines are ignored.
    """
    dates: frozenset[date]
    reasons: dict[date, str]

    def is_skip_day(self, ts_or_date: Union[datetime, date]) -> bool:
        """Check if a given date (or datetime's date) is a skip day."""
        if isinstance(ts_or_date, datetime):
            # For datetimes, use the NY-local date (a trade day ending 16:00 ET
            # is the same calendar date as its open 09:30 ET).
            d = to_ny(ts_or_date).date()
        else:
            d = ts_or_date
        return d in self.dates

    def reason(self, d: date) -> Optional[str]:
        """Get the reason for a skip day, or None if not a skip day."""
        return self.reasons.get(d)

    def __len__(self) -> int:
        return len(self.dates)

    def __contains__(self, item) -> bool:
        return self.is_skip_day(item)


def load_skip_calendar(path: Union[str, Path]) -> SkipCalendar:
    """Load skip calendar from CSV file.

    Expected columns: date (YYYY-MM-DD), reason (free text).
    Optional columns ignored. Comments (#) and blank lines skipped.

    Args:
        path: Path to CSV file.

    Returns:
        Immutable SkipCalendar.

    Raises:
        FileNotFoundError: if path does not exist.
        ValueError: if CSV is malformed (missing required columns, bad dates).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Skip calendar not found: {path}")

    df = pd.read_csv(path, comment="#", skip_blank_lines=True)

    required_cols = {"date", "reason"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(
            f"Skip calendar {path} missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    # Parse dates strictly — no coercion to NaT for bad values
    try:
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d").dt.date
    except ValueError as e:
        raise ValueError(
            f"Skip calendar {path} contains malformed dates. "
            f"Expected YYYY-MM-DD. Error: {e}"
        ) from e

    # Build the immutable set and reasons dict
    dates = frozenset(df["date"].tolist())
    reasons = dict(zip(df["date"], df["reason"]))

    if len(dates) != len(df):
        # Duplicate dates silently collapsed by frozenset — warn the caller
        import warnings
        n_dupes = len(df) - len(dates)
        warnings.warn(
            f"Skip calendar {path} contains {n_dupes} duplicate date(s). "
            "Duplicates silently merged; verify your CSV."
        )

    return SkipCalendar(dates=dates, reasons=reasons)


# ---------------------------------------------------------------------------
# Tradable-day decision
# ---------------------------------------------------------------------------

def is_tradable_day(
    ts_or_date: Union[datetime, date],
    calendar: Optional[SkipCalendar] = None,
) -> bool:
    """High-level check: is Lokus allowed to open any trade today ?

    False on weekends, on calendar skip days, or if the input is invalid.
    True otherwise.

    Args:
        ts_or_date: a datetime (tz-aware) or a date.
        calendar: optional skip calendar. If None, only weekend check applies.

    Returns:
        True iff Lokus may take a signal on this date.
    """
    if isinstance(ts_or_date, datetime):
        d = to_ny(ts_or_date).date()
    else:
        d = ts_or_date

    # Weekends
    if d.weekday() >= 5:
        return False

    # Skip calendar
    if calendar is not None and calendar.is_skip_day(d):
        return False

    return True
