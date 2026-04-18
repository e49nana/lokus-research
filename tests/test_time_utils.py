"""Unit tests for src.utils.time_utils.

Tests cover the tricky cases:
  - Slot boundaries (exact edges)
  - DST transitions (the main source of bugs in financial code)
  - Weekend handling
  - Naive datetime rejection
  - Skip calendar loading with edge cases
  - Vectorized slot classification
"""

from datetime import datetime, date, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.utils.time_utils import (
    NY_TZ,
    UTC_TZ,
    SessionSlot,
    SIGNAL_ALLOWED_SLOTS,
    ensure_aware,
    to_ny,
    to_utc,
    classify_slot,
    is_signal_allowed_slot,
    is_past_flat_time,
    classify_slots_vectorized,
    SkipCalendar,
    load_skip_calendar,
    is_tradable_day,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_calendar_file(tmp_path) -> Path:
    """Minimal valid skip calendar on disk."""
    p = tmp_path / "skip.csv"
    p.write_text(
        "# Lokus skip calendar sample\n"
        "date,reason\n"
        "2026-01-28,FOMC\n"
        "2026-02-06,NFP\n"
        "2026-02-12,CPI\n"
        "2026-01-01,Holiday\n"
    )
    return p


# ---------------------------------------------------------------------------
# ensure_aware / to_ny / to_utc
# ---------------------------------------------------------------------------

class TestEnsureAware:

    def test_aware_passthrough(self):
        ts = datetime(2026, 4, 15, 10, 30, tzinfo=NY_TZ)
        assert ensure_aware(ts) is ts

    def test_naive_rejected(self):
        with pytest.raises(ValueError, match="Naive datetime"):
            ensure_aware(datetime(2026, 4, 15, 10, 30))


class TestTimezoneConversion:

    def test_utc_to_ny_winter(self):
        # January: EST = UTC-5
        utc_ts = datetime(2026, 1, 15, 14, 30, tzinfo=UTC_TZ)  # 14:30 UTC
        ny = to_ny(utc_ts)
        assert ny.hour == 9
        assert ny.minute == 30
        assert ny.tzinfo == NY_TZ

    def test_utc_to_ny_summer(self):
        # June: EDT = UTC-4 (DST in effect)
        utc_ts = datetime(2026, 6, 15, 13, 30, tzinfo=UTC_TZ)  # 13:30 UTC
        ny = to_ny(utc_ts)
        assert ny.hour == 9
        assert ny.minute == 30

    def test_ny_to_utc_roundtrip(self):
        ny_ts = datetime(2026, 3, 15, 10, 0, tzinfo=NY_TZ)
        back = to_ny(to_utc(ny_ts))
        assert back == ny_ts


# ---------------------------------------------------------------------------
# classify_slot — boundary tests are critical here
# ---------------------------------------------------------------------------

class TestClassifySlot:
    """Verify the exact edge behavior of slot classification."""

    def _ny(self, y, m, d, hh, mm):
        return datetime(y, m, d, hh, mm, tzinfo=NY_TZ)

    def test_morning_start_exact(self):
        # 09:30:00 must be MORNING (inclusive left boundary)
        assert classify_slot(self._ny(2026, 4, 15, 9, 30)) == SessionSlot.MORNING

    def test_morning_middle(self):
        assert classify_slot(self._ny(2026, 4, 15, 10, 45)) == SessionSlot.MORNING

    def test_morning_end_exact_is_lunch(self):
        # 12:00:00 transitions to LUNCH (exclusive right boundary)
        assert classify_slot(self._ny(2026, 4, 15, 12, 0)) == SessionSlot.LUNCH

    def test_lunch_middle(self):
        assert classify_slot(self._ny(2026, 4, 15, 12, 45)) == SessionSlot.LUNCH

    def test_lunch_end_exact_is_afternoon(self):
        # 13:30:00 transitions to AFTERNOON
        assert classify_slot(self._ny(2026, 4, 15, 13, 30)) == SessionSlot.AFTERNOON

    def test_afternoon_middle(self):
        assert classify_slot(self._ny(2026, 4, 15, 14, 45)) == SessionSlot.AFTERNOON

    def test_afternoon_end_exact_is_power_hour(self):
        # 15:30:00 transitions to POWER_HOUR
        assert classify_slot(self._ny(2026, 4, 15, 15, 30)) == SessionSlot.POWER_HOUR

    def test_power_hour_middle(self):
        assert classify_slot(self._ny(2026, 4, 15, 15, 45)) == SessionSlot.POWER_HOUR

    def test_power_hour_end_exact_is_off_hours(self):
        # 16:00:00 transitions to OFF_HOURS
        assert classify_slot(self._ny(2026, 4, 15, 16, 0)) == SessionSlot.OFF_HOURS

    def test_premarket_is_off_hours(self):
        assert classify_slot(self._ny(2026, 4, 15, 7, 0)) == SessionSlot.OFF_HOURS

    def test_late_evening_is_off_hours(self):
        assert classify_slot(self._ny(2026, 4, 15, 22, 0)) == SessionSlot.OFF_HOURS

    def test_saturday_always_off_hours(self):
        # April 18, 2026 is a Saturday — even at 10:00 ET
        sat_morning = datetime(2026, 4, 18, 10, 0, tzinfo=NY_TZ)
        assert sat_morning.weekday() == 5
        assert classify_slot(sat_morning) == SessionSlot.OFF_HOURS

    def test_sunday_always_off_hours(self):
        sunday = datetime(2026, 4, 19, 10, 0, tzinfo=NY_TZ)
        assert sunday.weekday() == 6
        assert classify_slot(sunday) == SessionSlot.OFF_HOURS


class TestDSTBoundaries:
    """The DST transition dates historically break financial code.

    In the US, DST starts on the 2nd Sunday of March and ends on the
    1st Sunday of November.
    - 2026 DST start: 2026-03-08 (spring forward: 02:00 -> 03:00 local)
    - 2026 DST end:   2026-11-01 (fall back: 02:00 -> 01:00 local)
    """

    def test_utc_to_ny_day_before_dst_start(self):
        # 2026-03-06 is Friday EST (UTC-5). DST starts Sunday 03-08.
        # Use Friday, not Saturday 03-07, because weekends are off-hours.
        utc_ts = datetime(2026, 3, 6, 14, 30, tzinfo=UTC_TZ)
        ny = to_ny(utc_ts)
        assert ny.hour == 9 and ny.minute == 30
        assert classify_slot(utc_ts) == SessionSlot.MORNING

    def test_utc_to_ny_day_after_dst_start(self):
        # 2026-03-09 is EDT (UTC-4). 09:30 ET is now 13:30 UTC.
        utc_ts = datetime(2026, 3, 9, 13, 30, tzinfo=UTC_TZ)
        ny = to_ny(utc_ts)
        assert ny.hour == 9 and ny.minute == 30
        assert classify_slot(utc_ts) == SessionSlot.MORNING

    def test_utc_to_ny_day_before_dst_end(self):
        # 2026-10-31 is EDT (UTC-4)
        utc_ts = datetime(2026, 10, 30, 13, 30, tzinfo=UTC_TZ)  # Friday
        ny = to_ny(utc_ts)
        assert ny.hour == 9 and ny.minute == 30

    def test_utc_to_ny_day_after_dst_end(self):
        # 2026-11-02 is EST (UTC-5). 09:30 ET is 14:30 UTC.
        utc_ts = datetime(2026, 11, 2, 14, 30, tzinfo=UTC_TZ)  # Monday
        ny = to_ny(utc_ts)
        assert ny.hour == 9 and ny.minute == 30
        assert classify_slot(utc_ts) == SessionSlot.MORNING


class TestSignalAllowed:

    def test_morning_allowed(self):
        assert is_signal_allowed_slot(datetime(2026, 4, 15, 10, 0, tzinfo=NY_TZ))

    def test_afternoon_allowed(self):
        assert is_signal_allowed_slot(datetime(2026, 4, 15, 14, 0, tzinfo=NY_TZ))

    def test_lunch_not_allowed(self):
        assert not is_signal_allowed_slot(datetime(2026, 4, 15, 12, 30, tzinfo=NY_TZ))

    def test_power_hour_not_allowed(self):
        assert not is_signal_allowed_slot(datetime(2026, 4, 15, 15, 45, tzinfo=NY_TZ))

    def test_overnight_not_allowed(self):
        assert not is_signal_allowed_slot(datetime(2026, 4, 15, 3, 0, tzinfo=NY_TZ))


class TestFlatTime:
    """Forced-flat semantics (M15-compatible): trigger at >= 15:30 ET.

    The convention is DELIBERATELY earlier than the 15:55 ET documentary
    marker, because on M15 bars 15:55 falls intra-bar and we need a clean
    bar-boundary exit.
    """

    # --- Within NY timezone ---

    def test_before_flat_1521(self):
        """15:21 ET → still in afternoon session, trade can continue."""
        assert not is_past_flat_time(datetime(2026, 4, 15, 15, 21, tzinfo=NY_TZ))

    def test_m15_bar_1515_not_past_flat(self):
        """The 15:15 M15 bar open — still before 15:30 trigger."""
        assert not is_past_flat_time(datetime(2026, 4, 15, 15, 15, tzinfo=NY_TZ))

    def test_m15_bar_1530_is_past_flat(self):
        """The 15:30 M15 bar open — exactly at the trigger, force flat."""
        assert is_past_flat_time(datetime(2026, 4, 15, 15, 30, tzinfo=NY_TZ))

    def test_m15_bar_1545_is_past_flat(self):
        """The 15:45 M15 bar — still past flat (late afternoon)."""
        assert is_past_flat_time(datetime(2026, 4, 15, 15, 45, tzinfo=NY_TZ))

    def test_m1_bar_1559_is_past_flat(self):
        """Every M1 bar from 15:30 onward must trigger flat."""
        assert is_past_flat_time(datetime(2026, 4, 15, 15, 59, tzinfo=NY_TZ))

    def test_after_close_is_past_flat(self):
        """16:00 and beyond — well past flat."""
        assert is_past_flat_time(datetime(2026, 4, 15, 16, 0, tzinfo=NY_TZ))

    # --- Across timezones — the timezone-aware behavior is critical ---

    def test_utc_timestamp_converted_correctly_winter(self):
        """20:30 UTC in January = 15:30 EST = FLAT trigger."""
        # January: EST = UTC-5, so 20:30 UTC == 15:30 ET
        utc_ts = datetime(2026, 1, 15, 20, 30, tzinfo=UTC_TZ)
        assert is_past_flat_time(utc_ts)

    def test_utc_timestamp_converted_correctly_summer(self):
        """19:30 UTC in June = 15:30 EDT = FLAT trigger (DST)."""
        # June: EDT = UTC-4, so 19:30 UTC == 15:30 ET
        utc_ts = datetime(2026, 6, 15, 19, 30, tzinfo=UTC_TZ)
        assert is_past_flat_time(utc_ts)

    def test_utc_1529_et_not_past_flat_winter(self):
        """20:29 UTC in January = 15:29 EST = still tradable."""
        utc_ts = datetime(2026, 1, 15, 20, 29, tzinfo=UTC_TZ)
        assert not is_past_flat_time(utc_ts)

    def test_chicago_timestamp_converted(self):
        """14:30 CT = 15:30 ET = FLAT trigger."""
        # NinjaTrader exports in Chicago time by default
        chicago_tz = ZoneInfo("America/Chicago")
        ct_ts = datetime(2026, 4, 15, 14, 30, tzinfo=chicago_tz)
        assert is_past_flat_time(ct_ts)


# ---------------------------------------------------------------------------
# Vectorized classification — the one that runs on millions of bars
# ---------------------------------------------------------------------------

class TestVectorizedClassify:

    def test_matches_scalar_on_sample(self):
        # Build a minute-resolution index spanning one full trading day
        idx_utc = pd.date_range(
            start="2026-04-15 08:00",
            end="2026-04-15 22:00",
            freq="15min",
            tz="UTC",
        )
        vec = classify_slots_vectorized(idx_utc)

        # Compare to scalar classification for each point
        for ts in idx_utc:
            expected = classify_slot(ts).value
            actual = vec.loc[ts]
            assert actual == expected, (
                f"Mismatch at {ts}: expected {expected}, got {actual}"
            )

    def test_weekend_all_off_hours(self):
        # Saturday 2026-04-18
        idx = pd.date_range(
            start="2026-04-18 09:00",
            end="2026-04-18 16:00",
            freq="30min",
            tz=NY_TZ,
        )
        vec = classify_slots_vectorized(idx)
        assert (vec == SessionSlot.OFF_HOURS.value).all()

    def test_rejects_naive_index(self):
        naive = pd.date_range(start="2026-04-15", periods=5, freq="1h")
        with pytest.raises(ValueError, match="tz-aware"):
            classify_slots_vectorized(naive)


# ---------------------------------------------------------------------------
# Skip calendar
# ---------------------------------------------------------------------------

class TestSkipCalendar:

    def test_load_basic(self, sample_calendar_file):
        cal = load_skip_calendar(sample_calendar_file)
        assert len(cal) == 4
        assert date(2026, 1, 28) in cal.dates
        assert date(2026, 2, 6) in cal.dates

    def test_is_skip_day_date(self, sample_calendar_file):
        cal = load_skip_calendar(sample_calendar_file)
        assert cal.is_skip_day(date(2026, 1, 28))
        assert not cal.is_skip_day(date(2026, 1, 29))

    def test_is_skip_day_datetime(self, sample_calendar_file):
        cal = load_skip_calendar(sample_calendar_file)
        # Datetime on a skip date regardless of time of day
        assert cal.is_skip_day(datetime(2026, 1, 28, 14, 30, tzinfo=NY_TZ))
        assert not cal.is_skip_day(datetime(2026, 1, 29, 14, 30, tzinfo=NY_TZ))

    def test_reason_lookup(self, sample_calendar_file):
        cal = load_skip_calendar(sample_calendar_file)
        assert cal.reason(date(2026, 1, 28)) == "FOMC"
        assert cal.reason(date(2026, 2, 6)) == "NFP"
        assert cal.reason(date(2026, 4, 15)) is None

    def test_contains_operator(self, sample_calendar_file):
        cal = load_skip_calendar(sample_calendar_file)
        assert date(2026, 1, 28) in cal
        assert date(2026, 4, 15) not in cal

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_skip_calendar(tmp_path / "nonexistent.csv")

    def test_missing_column_raises(self, tmp_path):
        p = tmp_path / "bad.csv"
        p.write_text("foo,bar\n2026-01-01,baz\n")
        with pytest.raises(ValueError, match="missing required columns"):
            load_skip_calendar(p)

    def test_bad_date_format_raises(self, tmp_path):
        p = tmp_path / "baddate.csv"
        p.write_text("date,reason\n01/28/2026,FOMC\n")
        with pytest.raises(ValueError, match="malformed dates"):
            load_skip_calendar(p)

    def test_duplicate_dates_warn(self, tmp_path):
        p = tmp_path / "dup.csv"
        p.write_text(
            "date,reason\n"
            "2026-01-28,FOMC\n"
            "2026-01-28,DuplicateEntry\n"
        )
        with pytest.warns(UserWarning, match="duplicate"):
            cal = load_skip_calendar(p)
        assert len(cal) == 1

    def test_comments_ignored(self, tmp_path):
        p = tmp_path / "comments.csv"
        p.write_text(
            "# This is a comment\n"
            "date,reason\n"
            "# Another comment\n"
            "2026-01-28,FOMC\n"
            "\n"
            "2026-02-06,NFP\n"
        )
        cal = load_skip_calendar(p)
        assert len(cal) == 2


# ---------------------------------------------------------------------------
# is_tradable_day — integrated logic
# ---------------------------------------------------------------------------

class TestIsTradableDay:

    def test_regular_weekday_no_cal(self):
        # Wednesday 2026-04-15, no calendar
        assert is_tradable_day(date(2026, 4, 15))

    def test_saturday_not_tradable(self):
        # Saturday 2026-04-18
        assert not is_tradable_day(date(2026, 4, 18))

    def test_sunday_not_tradable(self):
        # Sunday 2026-04-19
        assert not is_tradable_day(date(2026, 4, 19))

    def test_skip_day_not_tradable(self, sample_calendar_file):
        cal = load_skip_calendar(sample_calendar_file)
        assert not is_tradable_day(date(2026, 1, 28), calendar=cal)

    def test_datetime_input(self, sample_calendar_file):
        cal = load_skip_calendar(sample_calendar_file)
        ts = datetime(2026, 1, 28, 10, 0, tzinfo=NY_TZ)
        assert not is_tradable_day(ts, calendar=cal)

    def test_non_skip_weekday_with_cal(self, sample_calendar_file):
        cal = load_skip_calendar(sample_calendar_file)
        # Wednesday not in calendar
        assert is_tradable_day(date(2026, 4, 15), calendar=cal)
