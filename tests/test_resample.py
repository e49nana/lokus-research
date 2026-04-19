"""Unit tests for src.utils.resample."""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.utils.resample import resample_ohlcv, load_and_resample


UTC = ZoneInfo("UTC")
NY = ZoneInfo("America/New_York")


def _make_m1_df(n: int = 60, tz=UTC) -> pd.DataFrame:
    """Build a minute-level OHLCV DataFrame with known prices."""
    start = datetime(2024, 1, 2, 14, 30, tzinfo=tz)  # 09:30 NY
    idx = pd.DatetimeIndex(
        [start + pd.Timedelta(minutes=i) for i in range(n)],
        tz=tz,
    )
    # Trend up from 5000 to 5000 + n-1
    close = 5000.0 + np.arange(n, dtype=float)
    return pd.DataFrame({
        "open": close - 0.5,
        "high": close + 0.25,
        "low": close - 0.75,
        "close": close,
        "volume": np.ones(n, dtype=np.int64) * 100,
    }, index=idx)


class TestResampleOhlcv:

    def test_m1_to_m15_correct_aggregation(self):
        df = _make_m1_df(n=60)   # 60 minutes → 4 bars of 15min
        out = resample_ohlcv(df, "15min")
        assert len(out) == 4

        # First bar: minutes 0-14. open=M1[0].open=4999.5, close=M1[14].close=5014
        first = out.iloc[0]
        assert first["open"] == df.iloc[0]["open"]
        assert first["close"] == df.iloc[14]["close"]
        assert first["high"] == df.iloc[0:15]["high"].max()
        assert first["low"] == df.iloc[0:15]["low"].min()
        assert first["volume"] == 15 * 100

    def test_m1_to_h1_correct_aggregation(self):
        # Align start to an hour boundary to get clean 2-bar result
        start = datetime(2024, 1, 2, 14, 0, tzinfo=UTC)
        idx = pd.DatetimeIndex(
            [start + pd.Timedelta(minutes=i) for i in range(120)],
            tz=UTC,
        )
        close = 5000.0 + np.arange(120, dtype=float)
        df = pd.DataFrame({
            "open": close - 0.5, "high": close + 0.25, "low": close - 0.75,
            "close": close, "volume": np.ones(120, dtype=np.int64) * 100,
        }, index=idx)

        out = resample_ohlcv(df, "1h")
        assert len(out) == 2
        first = out.iloc[0]
        assert first["open"] == df.iloc[0]["open"]
        assert first["close"] == df.iloc[59]["close"]
        assert first["volume"] == 60 * 100

    def test_label_and_close_convention_left(self):
        """A 15-min bar at 09:30 should contain M1 bars from 09:30 to 09:44."""
        df = _make_m1_df(n=60)
        out = resample_ohlcv(df, "15min")
        # The first output bar timestamp should equal the first input bar
        assert out.index[0] == df.index[0]

    def test_preserves_timezone(self):
        df_utc = _make_m1_df(n=30, tz=UTC)
        out = resample_ohlcv(df_utc, "15min")
        assert out.index.tz is UTC

        df_ny = _make_m1_df(n=30, tz=NY)
        out_ny = resample_ohlcv(df_ny, "15min")
        assert out_ny.index.tz is NY

    def test_drop_empty_removes_nan_periods(self):
        # Create M1 df with a 30-min gap in the middle
        n_before = 15
        n_after = 15
        start_before = datetime(2024, 1, 2, 14, 30, tzinfo=UTC)
        start_after = datetime(2024, 1, 2, 15, 30, tzinfo=UTC)
        idx_before = [start_before + pd.Timedelta(minutes=i) for i in range(n_before)]
        idx_after = [start_after + pd.Timedelta(minutes=i) for i in range(n_after)]
        idx = pd.DatetimeIndex(idx_before + idx_after, tz=UTC)
        df = pd.DataFrame({
            "open": np.arange(30, dtype=float) + 5000,
            "high": np.arange(30, dtype=float) + 5001,
            "low": np.arange(30, dtype=float) + 4999,
            "close": np.arange(30, dtype=float) + 5000,
            "volume": np.ones(30, dtype=np.int64) * 100,
        }, index=idx)

        # With drop_empty=True, the empty 14:45 and 15:00 and 15:15 periods
        # should be removed (assuming they have no data).
        out_dropped = resample_ohlcv(df, "15min", drop_empty=True)
        out_kept = resample_ohlcv(df, "15min", drop_empty=False)
        assert len(out_dropped) <= len(out_kept)
        # In out_dropped, no NaN opens
        assert not out_dropped["open"].isna().any()

    def test_requires_tz_aware(self):
        df = _make_m1_df(n=30)
        df.index = df.index.tz_localize(None)
        with pytest.raises(ValueError, match="tz-aware"):
            resample_ohlcv(df, "15min")

    def test_requires_datetime_index(self):
        df = pd.DataFrame({
            "open": [1, 2], "high": [1, 2], "low": [1, 2],
            "close": [1, 2], "volume": [1, 1],
        })
        with pytest.raises(ValueError, match="DatetimeIndex"):
            resample_ohlcv(df, "15min")

    def test_missing_columns_raises(self):
        df = _make_m1_df(n=30)
        df = df.drop(columns=["volume"])
        with pytest.raises(ValueError, match="Missing"):
            resample_ohlcv(df, "15min")

    def test_volume_is_summed_not_averaged(self):
        df = _make_m1_df(n=60)
        out = resample_ohlcv(df, "15min")
        # Each M1 has volume 100. 15 M1 bars per 15-min bar → volume = 1500
        assert (out["volume"] == 1500).all()

    def test_high_is_max_low_is_min(self):
        df = _make_m1_df(n=30)
        # Inject known extremes
        df.iloc[7, df.columns.get_loc("high")] = 99999.0
        df.iloc[10, df.columns.get_loc("low")] = 1.0
        out = resample_ohlcv(df, "15min")
        # Both extremes fall in the first 15-min bar (minutes 0-14)
        assert out.iloc[0]["high"] == 99999.0
        assert out.iloc[0]["low"] == 1.0


class TestLoadAndResample:

    def test_round_trip_via_parquet(self, tmp_path):
        df = _make_m1_df(n=60)
        path = tmp_path / "test_M1.parquet"
        df.to_parquet(path)

        out = load_and_resample(path, "15min")
        assert len(out) == 4
        assert out["volume"].iloc[0] == 1500
