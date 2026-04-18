"""Unit tests for src.data_loader."""

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    REQUIRED_COLUMNS,
    detect_format,
    load_ohlcv,
    check_quality,
    generate_synthetic_ohlcv,
    _normalize,
)


NY = ZoneInfo("America/New_York")
CHICAGO = ZoneInfo("America/Chicago")


# ===========================================================================
# Format detection
# ===========================================================================

class TestDetectFormat:

    def test_parquet_by_extension(self, tmp_path):
        p = tmp_path / "data.parquet"
        p.touch()
        assert detect_format(p) == "parquet"

    def test_pq_by_extension(self, tmp_path):
        p = tmp_path / "data.pq"
        p.touch()
        assert detect_format(p) == "parquet"

    def test_csv_ninjatrader_semicolon(self, tmp_path):
        p = tmp_path / "export.csv"
        p.write_text("Time;Open;High;Low;Close;Volume\n")
        assert detect_format(p) == "csv_ninjatrader"

    def test_csv_rithmic_date_time_cols(self, tmp_path):
        p = tmp_path / "rithmic.csv"
        p.write_text("Date,Time,Open,High,Low,Close,Volume\n")
        assert detect_format(p) == "csv_rithmic"

    def test_csv_generic_fallback(self, tmp_path):
        p = tmp_path / "other.csv"
        p.write_text("timestamp,open,high,low,close,volume\n")
        assert detect_format(p) == "csv_generic"

    def test_unknown_extension_raises(self, tmp_path):
        p = tmp_path / "data.xlsx"
        p.touch()
        with pytest.raises(ValueError, match="auto-detect"):
            detect_format(p)


# ===========================================================================
# NinjaTrader CSV loading
# ===========================================================================

class TestLoadNinjaTraderCSV:

    def test_basic_load(self, tmp_path):
        p = tmp_path / "mes.csv"
        p.write_text(
            "Time;Open;High;Low;Close;Volume\n"
            "2024-01-02 09:30:00;4745.50;4748.25;4744.75;4747.00;1234\n"
            "2024-01-02 09:31:00;4747.00;4749.00;4746.00;4748.50;980\n"
            "2024-01-02 09:32:00;4748.50;4750.00;4747.50;4749.25;1100\n"
        )
        df = load_ohlcv(p, strict=True)

        assert len(df) == 3
        assert list(df.columns) == REQUIRED_COLUMNS
        # Index should be in NY tz now (converted from Chicago)
        assert str(df.index.tz) == "America/New_York"
        # First bar at 09:30 CT = 10:30 ET
        assert df.index[0].hour == 10
        assert df.index[0].minute == 30


# ===========================================================================
# Rithmic CSV loading
# ===========================================================================

class TestLoadRithmicCSV:

    def test_basic_load(self, tmp_path):
        p = tmp_path / "rith.csv"
        p.write_text(
            "Date,Time,Open,High,Low,Close,Volume\n"
            "2024-01-02,09:30:00,4745.50,4748.25,4744.75,4747.00,1234\n"
            "2024-01-02,09:31:00,4747.00,4749.00,4746.00,4748.50,980\n"
        )
        df = load_ohlcv(p, strict=True)

        assert len(df) == 2
        assert "open" in df.columns and "close" in df.columns


# ===========================================================================
# Generic CSV loading
# ===========================================================================

class TestLoadGenericCSV:

    def test_basic_load_utc_localized(self, tmp_path):
        p = tmp_path / "gen.csv"
        p.write_text(
            "timestamp,open,high,low,close,volume\n"
            "2024-01-02T14:30:00,4745.50,4748.25,4744.75,4747.00,1234\n"
            "2024-01-02T14:31:00,4747.00,4749.00,4746.00,4748.50,980\n"
        )
        df = load_ohlcv(p, strict=True)

        assert len(df) == 2
        assert str(df.index.tz) == "America/New_York"
        # 14:30 UTC = 09:30 ET (EST, winter)
        assert df.index[0].hour == 9
        assert df.index[0].minute == 30


# ===========================================================================
# Parquet
# ===========================================================================

class TestLoadParquet:

    def test_roundtrip_parquet(self, tmp_path):
        # Skip if pyarrow not available in the current environment
        pytest.importorskip("pyarrow")

        # Build synthetic DF, save to parquet, reload
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=100, seed=42
        )
        p = tmp_path / "synth.parquet"
        df.to_parquet(p)

        loaded = load_ohlcv(p, strict=True)
        assert len(loaded) == len(df)
        assert (loaded.index == df.index).all()
        assert np.allclose(loaded["close"].values, df["close"].values)


# ===========================================================================
# Normalization
# ===========================================================================

class TestNormalize:

    def test_dedupes_and_sorts(self):
        idx = pd.DatetimeIndex([
            "2024-01-02 09:31", "2024-01-02 09:30",
            "2024-01-02 09:30",  # duplicate
            "2024-01-02 09:32",
        ], tz="America/New_York")
        df = pd.DataFrame({
            "open": [1., 2., 3., 4.],
            "high": [1., 2., 3., 4.],
            "low":  [1., 2., 3., 4.],
            "close":[1., 2., 3., 4.],
            "volume": [10, 20, 30, 40],
        }, index=idx)

        out = _normalize(df)
        assert len(out) == 3
        assert out.index.is_monotonic_increasing

    def test_rejects_naive_index(self):
        idx = pd.DatetimeIndex(["2024-01-02 09:30", "2024-01-02 09:31"])
        df = pd.DataFrame({
            "open": [1., 2.], "high": [1., 2.],
            "low": [1., 2.], "close": [1., 2.],
            "volume": [10, 20],
        }, index=idx)
        with pytest.raises(ValueError, match="tz-aware"):
            _normalize(df)

    def test_rejects_missing_columns(self):
        idx = pd.DatetimeIndex(["2024-01-02 09:30"], tz="UTC")
        df = pd.DataFrame({"open": [1.], "high": [2.], "low": [0.5]}, index=idx)
        with pytest.raises(ValueError, match="Missing required columns"):
            _normalize(df)


# ===========================================================================
# Quality checks
# ===========================================================================

class TestQualityReport:

    def test_clean_synthetic_passes(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=500, seed=1
        )
        report = check_quality(df)
        assert report.is_clean, report.summary()

    def test_detects_nan(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=50, seed=1
        )
        df.loc[df.index[10], "close"] = np.nan
        report = check_quality(df)
        assert report.has_nan
        assert report.n_nan >= 1
        assert not report.is_clean

    def test_detects_invalid_ohlc(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=50, seed=1
        )
        # Break the invariant: put close above high
        df.loc[df.index[5], "close"] = df.loc[df.index[5], "high"] + 10
        report = check_quality(df)
        assert report.n_invalid_ohlc >= 1
        assert not report.is_clean

    def test_summary_is_readable(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=100, seed=1
        )
        report = check_quality(df)
        summary = report.summary()
        assert "QualityReport" in summary
        assert "Total bars" in summary


class TestLoadStrictMode:

    def test_strict_raises_on_dirty_data(self, tmp_path):
        p = tmp_path / "dirty.csv"
        # Build a CSV with a clearly invalid OHLC row
        p.write_text(
            "timestamp,open,high,low,close,volume\n"
            "2024-01-02T14:30:00,4745.50,4748.25,4744.75,4747.00,1234\n"
            "2024-01-02T14:31:00,4747.00,4749.00,4750.00,4748.50,980\n"  # low>high
        )
        with pytest.raises(ValueError, match="Quality check"):
            load_ohlcv(p, strict=True)

    def test_non_strict_only_warns(self, tmp_path):
        p = tmp_path / "dirty.csv"
        p.write_text(
            "timestamp,open,high,low,close,volume\n"
            "2024-01-02T14:30:00,4745.50,4748.25,4744.75,4747.00,1234\n"
            "2024-01-02T14:31:00,4747.00,4749.00,4750.00,4748.50,980\n"
        )
        with pytest.warns(UserWarning, match="Quality check"):
            df = load_ohlcv(p, strict=False)
        # Still returns a df even with issues
        assert len(df) == 2


# ===========================================================================
# Synthetic generator
# ===========================================================================

class TestSyntheticGenerator:

    def test_produces_clean_data(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=200, seed=42
        )
        report = check_quality(df)
        assert report.is_clean, report.summary()

    def test_respects_session_hours_only_flag(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=100, seed=42,
            session_hours_only=True,
        )
        # All bars should be on weekdays in morning or afternoon slots
        from src.utils.time_utils import classify_slot, SessionSlot, SIGNAL_ALLOWED_SLOTS
        for ts in df.index:
            slot = classify_slot(ts)
            assert slot in SIGNAL_ALLOWED_SLOTS, f"Bar at {ts} in slot {slot}"

    def test_reproducible_with_seed(self):
        df1 = generate_synthetic_ohlcv(start="2024-01-02", n_bars=50, seed=123)
        df2 = generate_synthetic_ohlcv(start="2024-01-02", n_bars=50, seed=123)
        pd.testing.assert_frame_equal(df1, df2)

    def test_correct_length(self):
        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=50, seed=1
        )
        assert len(df) == 50
