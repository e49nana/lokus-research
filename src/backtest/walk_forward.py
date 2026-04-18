"""
Walk-forward splitter for Lokus v1 Phase 1a.

Produces a sequence of (train, test) pairs from a time-indexed DataFrame,
following the Phase 1a spec:

  Fold 1:  Train 2020-2021       →  Test 2022 Q1
  Fold 2:  Train 2020-2022 Q1    →  Test 2022 Q2-Q3
  Fold 3:  Train 2020-2022 Q3    →  Test 2022 Q4 - 2023 Q2
  Fold 4:  Train 2020-2023 Q2    →  Test 2023 Q3 - 2024 Q2

Plus a final "holdout" period (2024 Q3 - 2025 Q2 onwards) that is NOT
touched during walk-forward — reserved for the single final validation
run once all decisions have been made.

This module only produces the splits. Applying an engine to each fold
and aggregating results is the caller's job (notebook or higher-level
orchestrator).

Design notes:
  - Splits are expanding-window by default (train grows, test is the new
    block). This is more defensible than rolling-window for a limited
    dataset like Phase 1a (6 years).
  - We define splits by CALENDAR dates, not by row counts, so that
    all three instruments (MES/MNQ/MYM) get splits aligned in time
    even if their bar counts differ slightly.
  - The DEFAULT_FOLDS below is the Phase 1a spec. Callers can supply
    custom folds for other research questions (e.g. monthly rolling).
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterator, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd


NY = ZoneInfo("America/New_York")


# ---------------------------------------------------------------------------
# Fold specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FoldSpec:
    """Specification of one train/test fold by calendar dates.

    Attributes:
        name: human-readable identifier (e.g. 'fold_1').
        train_start: inclusive date (NY local).
        train_end:   exclusive date. Train data has ts.date() < train_end.
        test_start:  inclusive date. Test data has ts.date() >= test_start.
        test_end:    exclusive date.
    """
    name: str
    train_start: date
    train_end: date
    test_start: date
    test_end: date

    def __post_init__(self):
        if not (self.train_start < self.train_end
                <= self.test_start < self.test_end):
            raise ValueError(
                f"Invalid fold {self.name}: "
                f"train [{self.train_start}, {self.train_end}) "
                f"must precede test [{self.test_start}, {self.test_end})."
            )


# ---------------------------------------------------------------------------
# Phase 1a default folds
# ---------------------------------------------------------------------------

DEFAULT_FOLDS: List[FoldSpec] = [
    FoldSpec(
        name="fold_1",
        train_start=date(2020, 1, 1), train_end=date(2022, 1, 1),
        test_start=date(2022, 1, 1), test_end=date(2022, 4, 1),
    ),
    FoldSpec(
        name="fold_2",
        train_start=date(2020, 1, 1), train_end=date(2022, 4, 1),
        test_start=date(2022, 4, 1), test_end=date(2022, 10, 1),
    ),
    FoldSpec(
        name="fold_3",
        train_start=date(2020, 1, 1), train_end=date(2022, 10, 1),
        test_start=date(2022, 10, 1), test_end=date(2023, 7, 1),
    ),
    FoldSpec(
        name="fold_4",
        train_start=date(2020, 1, 1), train_end=date(2023, 7, 1),
        test_start=date(2023, 7, 1), test_end=date(2024, 7, 1),
    ),
]

# Holdout period — used ONCE for the final validation after all design
# decisions are frozen.
DEFAULT_HOLDOUT = FoldSpec(
    name="holdout",
    # Placeholder train range (holdout fold has no training; we expand train
    # to cover all walk-forward data).
    train_start=date(2020, 1, 1), train_end=date(2024, 7, 1),
    test_start=date(2024, 7, 1), test_end=date(2025, 7, 1),
)


# ---------------------------------------------------------------------------
# Core splitter
# ---------------------------------------------------------------------------

def split_by_fold(
    df: pd.DataFrame,
    fold: FoldSpec,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into (train, test) slices according to the fold.

    Args:
        df: DataFrame with a tz-aware DatetimeIndex. The index will be
            converted to NY tz for date-boundary comparisons.
        fold: FoldSpec defining the train/test calendar dates.

    Returns:
        Tuple (train_df, test_df). Each is a view-like slice.

    Raises:
        ValueError: if df has no tz or wrong index type.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df must have a DatetimeIndex.")
    if df.index.tz is None:
        raise ValueError("df.index must be tz-aware.")

    # Use NY-local date for boundary comparisons so that e.g. a bar at
    # 2022-04-01 00:00 ET is classified as April 1st regardless of UTC offset.
    ny_dates = df.index.tz_convert(NY).date

    train_mask = (ny_dates >= fold.train_start) & (ny_dates < fold.train_end)
    test_mask = (ny_dates >= fold.test_start) & (ny_dates < fold.test_end)

    return df.loc[train_mask], df.loc[test_mask]


def walk_forward_splits(
    df: pd.DataFrame,
    folds: Optional[Sequence[FoldSpec]] = None,
) -> Iterator[Tuple[FoldSpec, pd.DataFrame, pd.DataFrame]]:
    """Yield (fold, train_df, test_df) for each fold in order.

    Args:
        df: Full DataFrame with tz-aware DatetimeIndex.
        folds: list of FoldSpec. Defaults to DEFAULT_FOLDS (Phase 1a spec).

    Yields:
        Tuples (fold, train_df, test_df).
    """
    if folds is None:
        folds = DEFAULT_FOLDS

    for fold in folds:
        train, test = split_by_fold(df, fold)
        yield fold, train, test


def get_holdout(
    df: pd.DataFrame,
    holdout: Optional[FoldSpec] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (walk_forward_data, holdout_test_data).

    walk_forward_data covers everything up to holdout.test_start and can be
    freely used during walk-forward. holdout_test_data should be touched
    only ONCE at the end, for the final validation run.
    """
    if holdout is None:
        holdout = DEFAULT_HOLDOUT

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df must have a DatetimeIndex.")
    if df.index.tz is None:
        raise ValueError("df.index must be tz-aware.")

    ny_dates = df.index.tz_convert(NY).date
    wf_mask = ny_dates < holdout.test_start
    holdout_mask = (ny_dates >= holdout.test_start) & (ny_dates < holdout.test_end)

    return df.loc[wf_mask], df.loc[holdout_mask]


# ---------------------------------------------------------------------------
# Convenience: summarize folds
# ---------------------------------------------------------------------------

def describe_folds(
    df: pd.DataFrame,
    folds: Optional[Sequence[FoldSpec]] = None,
) -> pd.DataFrame:
    """Build a summary DataFrame showing how many bars each fold contains.

    Useful for sanity-checking that no fold ended up empty or wildly
    unbalanced.

    Returns:
        DataFrame with one row per fold and columns:
            fold_name, train_start, train_end, test_start, test_end,
            train_bars, test_bars, train_days, test_days
    """
    if folds is None:
        folds = DEFAULT_FOLDS

    rows = []
    for fold in folds:
        train, test = split_by_fold(df, fold)
        train_days = 0 if train.empty else (
            train.index.tz_convert(NY).date.max()
            - train.index.tz_convert(NY).date.min()
        ).days + 1
        test_days = 0 if test.empty else (
            test.index.tz_convert(NY).date.max()
            - test.index.tz_convert(NY).date.min()
        ).days + 1
        rows.append({
            "fold_name": fold.name,
            "train_start": fold.train_start,
            "train_end": fold.train_end,
            "test_start": fold.test_start,
            "test_end": fold.test_end,
            "train_bars": len(train),
            "test_bars": len(test),
            "train_days": train_days,
            "test_days": test_days,
        })

    return pd.DataFrame(rows)
