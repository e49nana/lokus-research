"""Unit tests for src.backtest.walk_forward."""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.backtest.walk_forward import (
    FoldSpec,
    DEFAULT_FOLDS,
    DEFAULT_HOLDOUT,
    split_by_fold,
    walk_forward_splits,
    get_holdout,
    describe_folds,
)


NY = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")


# ===========================================================================
# Helpers
# ===========================================================================

def _daily_df(start: str, end: str, tz=NY) -> pd.DataFrame:
    """Build a daily-resolution DataFrame spanning [start, end]."""
    idx = pd.date_range(start=start, end=end, freq="D", tz=tz)
    return pd.DataFrame({
        "open": np.arange(len(idx), dtype=float),
        "high": np.arange(len(idx), dtype=float) + 1,
        "low": np.arange(len(idx), dtype=float) - 1,
        "close": np.arange(len(idx), dtype=float),
        "volume": np.ones(len(idx), dtype=np.int64),
    }, index=idx)


# ===========================================================================
# FoldSpec validation
# ===========================================================================

class TestFoldSpec:

    def test_valid_fold_constructs(self):
        f = FoldSpec(
            name="test",
            train_start=date(2020, 1, 1), train_end=date(2022, 1, 1),
            test_start=date(2022, 1, 1), test_end=date(2022, 4, 1),
        )
        assert f.name == "test"

    def test_train_after_test_raises(self):
        with pytest.raises(ValueError, match="Invalid fold"):
            FoldSpec(
                name="bad",
                train_start=date(2022, 1, 1), train_end=date(2022, 4, 1),
                test_start=date(2020, 1, 1), test_end=date(2022, 1, 1),
            )

    def test_train_overlaps_test_raises(self):
        with pytest.raises(ValueError, match="Invalid fold"):
            FoldSpec(
                name="overlap",
                train_start=date(2020, 1, 1), train_end=date(2022, 6, 1),
                test_start=date(2022, 1, 1), test_end=date(2022, 4, 1),
            )

    def test_adjacent_train_test_allowed(self):
        """train_end == test_start is the standard walk-forward layout."""
        f = FoldSpec(
            name="adjacent",
            train_start=date(2020, 1, 1), train_end=date(2022, 1, 1),
            test_start=date(2022, 1, 1), test_end=date(2022, 4, 1),
        )
        assert f.train_end == f.test_start

    def test_immutability(self):
        f = FoldSpec(
            name="f", train_start=date(2020, 1, 1), train_end=date(2021, 1, 1),
            test_start=date(2021, 1, 1), test_end=date(2022, 1, 1),
        )
        with pytest.raises(Exception):  # FrozenInstanceError
            f.name = "changed"


# ===========================================================================
# split_by_fold — boundary correctness
# ===========================================================================

class TestSplitByFold:

    def test_basic_split(self):
        df = _daily_df("2020-01-01", "2023-12-31")
        fold = FoldSpec(
            name="f1",
            train_start=date(2020, 1, 1), train_end=date(2022, 1, 1),
            test_start=date(2022, 1, 1), test_end=date(2022, 4, 1),
        )
        train, test = split_by_fold(df, fold)

        # Train covers 2020-01-01 to 2021-12-31 = 2 years = 731 days
        # (2020 is a leap year)
        assert len(train) == 731
        # Test covers 2022-01-01 to 2022-03-31 = 90 days
        assert len(test) == 90

    def test_start_boundary_inclusive(self):
        """A bar exactly at test_start belongs to test."""
        df = _daily_df("2020-01-01", "2023-12-31")
        fold = FoldSpec(
            name="f",
            train_start=date(2020, 1, 1), train_end=date(2022, 1, 1),
            test_start=date(2022, 1, 1), test_end=date(2022, 4, 1),
        )
        _, test = split_by_fold(df, fold)
        # 2022-01-01 should be the first day of test
        assert test.index[0].date() == date(2022, 1, 1)

    def test_end_boundary_exclusive(self):
        """train_end is exclusive. A bar at exactly train_end goes to test."""
        df = _daily_df("2020-01-01", "2023-12-31")
        fold = FoldSpec(
            name="f",
            train_start=date(2020, 1, 1), train_end=date(2022, 1, 1),
            test_start=date(2022, 1, 1), test_end=date(2022, 4, 1),
        )
        train, _ = split_by_fold(df, fold)
        # 2021-12-31 is the last day of train
        assert train.index[-1].date() == date(2021, 12, 31)

    def test_no_overlap(self):
        """Train and test are disjoint."""
        df = _daily_df("2020-01-01", "2023-12-31")
        fold = DEFAULT_FOLDS[0]
        train, test = split_by_fold(df, fold)
        train_dates = set(train.index.tz_convert(NY).date)
        test_dates = set(test.index.tz_convert(NY).date)
        assert len(train_dates & test_dates) == 0

    def test_empty_train_if_out_of_range(self):
        df = _daily_df("2023-01-01", "2023-12-31")
        fold = FoldSpec(
            name="f",
            train_start=date(2020, 1, 1), train_end=date(2022, 1, 1),
            test_start=date(2022, 1, 1), test_end=date(2022, 4, 1),
        )
        train, test = split_by_fold(df, fold)
        assert train.empty
        assert test.empty


class TestTimezoneHandling:
    """Splits are defined in NY date. A UTC timestamp must be reclassified."""

    def test_utc_timestamp_reclassified_to_ny_date(self):
        # Build df with UTC timestamps near the boundary
        # 2022-04-01 01:00 UTC = 2022-03-31 21:00 EDT → NY date = 2022-03-31
        # 2022-04-01 05:00 UTC = 2022-04-01 01:00 EDT → NY date = 2022-04-01
        idx = pd.DatetimeIndex([
            datetime(2022, 4, 1, 1, 0, tzinfo=UTC),   # NY: March 31 ← train
            datetime(2022, 4, 1, 5, 0, tzinfo=UTC),   # NY: April 1  ← test
        ], tz=UTC)
        df = pd.DataFrame(
            {"open": [1.0, 2.0], "high": [1, 2], "low": [1, 2],
             "close": [1, 2], "volume": [10, 20]},
            index=idx,
        )

        fold = FoldSpec(
            name="f",
            train_start=date(2022, 1, 1), train_end=date(2022, 4, 1),
            test_start=date(2022, 4, 1), test_end=date(2022, 7, 1),
        )
        train, test = split_by_fold(df, fold)
        assert len(train) == 1
        assert len(test) == 1
        # Verify the right bar went where
        assert train.index[0] == idx[0]
        assert test.index[0] == idx[1]

    def test_rejects_naive_index(self):
        idx = pd.DatetimeIndex(["2022-01-01", "2022-02-01"])
        df = pd.DataFrame({"open": [1, 2], "high": [1, 2],
                           "low": [1, 2], "close": [1, 2], "volume": [1, 1]},
                          index=idx)
        fold = DEFAULT_FOLDS[0]
        with pytest.raises(ValueError, match="tz-aware"):
            split_by_fold(df, fold)

    def test_rejects_non_datetime_index(self):
        df = pd.DataFrame({"open": [1, 2], "high": [1, 2],
                           "low": [1, 2], "close": [1, 2], "volume": [1, 1]})
        fold = DEFAULT_FOLDS[0]
        with pytest.raises(ValueError, match="DatetimeIndex"):
            split_by_fold(df, fold)


# ===========================================================================
# walk_forward_splits iterator
# ===========================================================================

class TestWalkForwardSplits:

    def test_yields_four_default_folds(self):
        df = _daily_df("2020-01-01", "2024-12-31")
        results = list(walk_forward_splits(df))
        assert len(results) == 4

    def test_train_grows_across_folds(self):
        """Expanding-window: each subsequent fold has at least as much train data."""
        df = _daily_df("2020-01-01", "2024-12-31")
        results = list(walk_forward_splits(df))
        sizes = [len(train) for fold, train, test in results]
        # Strictly non-decreasing
        for i in range(len(sizes) - 1):
            assert sizes[i] <= sizes[i + 1], (
                f"Train shrank from fold {i} ({sizes[i]}) to "
                f"fold {i+1} ({sizes[i+1]})"
            )

    def test_test_periods_are_disjoint(self):
        """No two test periods share a date."""
        df = _daily_df("2020-01-01", "2024-12-31")
        all_test_dates = set()
        for fold, train, test in walk_forward_splits(df):
            test_dates = set(test.index.tz_convert(NY).date)
            overlap = all_test_dates & test_dates
            assert not overlap, (
                f"Fold {fold.name} test period overlaps previous test: {overlap}"
            )
            all_test_dates |= test_dates

    def test_custom_folds_respected(self):
        df = _daily_df("2023-01-01", "2023-12-31")
        custom = [
            FoldSpec(name="c1",
                     train_start=date(2023, 1, 1), train_end=date(2023, 4, 1),
                     test_start=date(2023, 4, 1), test_end=date(2023, 5, 1)),
            FoldSpec(name="c2",
                     train_start=date(2023, 1, 1), train_end=date(2023, 7, 1),
                     test_start=date(2023, 7, 1), test_end=date(2023, 8, 1)),
        ]
        results = list(walk_forward_splits(df, folds=custom))
        assert len(results) == 2
        assert [f.name for f, _, _ in results] == ["c1", "c2"]


# ===========================================================================
# Holdout protection
# ===========================================================================

class TestHoldout:

    def test_holdout_disjoint_from_walk_forward(self):
        df = _daily_df("2020-01-01", "2025-12-31")
        wf_data, hd_data = get_holdout(df)

        wf_dates = set(wf_data.index.tz_convert(NY).date)
        hd_dates = set(hd_data.index.tz_convert(NY).date)
        assert len(wf_dates & hd_dates) == 0

    def test_holdout_covers_expected_period(self):
        df = _daily_df("2020-01-01", "2025-12-31")
        _, hd_data = get_holdout(df)
        assert hd_data.index[0].date() == date(2024, 7, 1)
        # Holdout end is 2025-07-01 exclusive → last day is 2025-06-30
        assert hd_data.index[-1].date() == date(2025, 6, 30)

    def test_walk_forward_folds_all_within_wf_region(self):
        """Every walk-forward fold must be entirely within wf_data."""
        df = _daily_df("2020-01-01", "2025-12-31")
        wf_data, hd_data = get_holdout(df)

        for fold, train, test in walk_forward_splits(wf_data):
            assert not train.empty, f"{fold.name} train is empty"
            assert not test.empty, f"{fold.name} test is empty"
            # No overlap with holdout
            wf_dates = set(train.index.tz_convert(NY).date) | \
                       set(test.index.tz_convert(NY).date)
            hd_dates = set(hd_data.index.tz_convert(NY).date)
            assert len(wf_dates & hd_dates) == 0


# ===========================================================================
# describe_folds utility
# ===========================================================================

class TestDescribeFolds:

    def test_returns_dataframe_with_expected_columns(self):
        df = _daily_df("2020-01-01", "2024-12-31")
        summary = describe_folds(df)
        expected_cols = {
            "fold_name", "train_start", "train_end",
            "test_start", "test_end",
            "train_bars", "test_bars", "train_days", "test_days",
        }
        assert expected_cols.issubset(summary.columns)
        assert len(summary) == 4

    def test_train_bars_monotonic(self):
        """Expanding window → train_bars should be non-decreasing."""
        df = _daily_df("2020-01-01", "2024-12-31")
        summary = describe_folds(df)
        train_bars = summary["train_bars"].tolist()
        for i in range(len(train_bars) - 1):
            assert train_bars[i] <= train_bars[i + 1]

    def test_sane_fold_sizes(self):
        """On a realistic 5-year dataset, each fold should have meaningful data."""
        df = _daily_df("2020-01-01", "2024-12-31")
        summary = describe_folds(df)
        # All folds have >= 30 test days
        assert (summary["test_days"] >= 30).all()
        # All folds have >= 1 year of train
        assert (summary["train_days"] >= 365).all()


# ===========================================================================
# Integration: apply an engine to each fold
# ===========================================================================

class TestEngineIntegration:
    """Sanity-check that BacktestEngine works on each fold."""

    def test_engine_runs_on_each_fold(self):
        from src.utils.contracts import MES
        from src.backtest.engine import BacktestEngine
        from src.data_loader import generate_synthetic_ohlcv

        # Synthetic 5-year dataset at 15-min bars. ~5 years * 252 * 18 = ~22k
        # We'll shorten to keep the test fast: 10k bars.
        df = generate_synthetic_ohlcv(
            start="2020-01-02 09:30",
            n_bars=10000,
            freq="15min",
            seed=42,
        )
        engine = BacktestEngine(contract=MES)

        # Reduce to a simpler 2-fold custom split that fits the dataset range
        folds = [
            FoldSpec(name="f1",
                     train_start=date(2020, 1, 1), train_end=date(2021, 1, 1),
                     test_start=date(2021, 1, 1), test_end=date(2021, 4, 1)),
            FoldSpec(name="f2",
                     train_start=date(2020, 1, 1), train_end=date(2021, 4, 1),
                     test_start=date(2021, 4, 1), test_end=date(2021, 7, 1)),
        ]

        results_per_fold = []
        for fold, train, test in walk_forward_splits(df, folds=folds):
            if test.empty:
                continue
            result = engine.run(test)
            results_per_fold.append((fold.name, result))

        # All folds completed without error
        assert len(results_per_fold) >= 1
        for name, result in results_per_fold:
            assert result.bars_processed > 0
