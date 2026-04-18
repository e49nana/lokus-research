"""
Data loader for Lokus v1 Phase 1a.

Reads historical OHLCV data from various sources (NinjaTrader CSV export,
generic Parquet, generic CSV) and normalizes to the Lokus internal schema.

Internal schema (after loading):
  - Index: tz-aware DatetimeIndex in America/New_York
  - Columns: open, high, low, close, volume (all float64 except volume which
    may be int64)
  - No missing values; no duplicate timestamps; strictly monotonic ascending.

Quality checks verify the data is fit for backtesting. They are strict by
default — a bad dataset should fail loading, not silently produce garbage.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union, Literal
import warnings

import numpy as np
import pandas as pd

from src.utils.time_utils import NY_TZ, UTC_TZ


# ---------------------------------------------------------------------------
# Canonical schema
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Source format auto-detection
# ---------------------------------------------------------------------------

SourceFormat = Literal["parquet", "csv_ninjatrader", "csv_rithmic", "csv_generic"]


def detect_format(path: Union[str, Path]) -> SourceFormat:
    """Best-effort format detection based on file extension and contents.

    Rules:
        - .parquet / .pq extensions → parquet
        - .csv → inspect the header line
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in (".parquet", ".pq"):
        return "parquet"

    if suffix == ".csv":
        # Read just the header
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            header = f.readline().strip().lower()

        # NinjaTrader export columns often look like:
        # "Time;Open;High;Low;Close;Volume" (semicolon-separated)
        if ";" in header and "time" in header:
            return "csv_ninjatrader"

        # Rithmic exports usually have comma-separated columns with
        # specific names (Date, Time, Open, High, Low, Close, Volume)
        if "," in header and "date" in header and "time" in header:
            return "csv_rithmic"

        return "csv_generic"

    raise ValueError(f"Cannot auto-detect format for file: {path}")


# ---------------------------------------------------------------------------
# Loaders per format
# ---------------------------------------------------------------------------

def _load_parquet(path: Path) -> pd.DataFrame:
    """Load a Parquet file.

    Expected to already have a proper DatetimeIndex and the canonical columns.
    If not, caller must rename columns before validation.
    """
    df = pd.read_parquet(path)
    return df


def _load_csv_ninjatrader(path: Path) -> pd.DataFrame:
    """Load a NinjaTrader CSV export.

    NinjaTrader default format:
      Time;Open;High;Low;Close;Volume
      2024-01-02 09:30:00;4745.50;4748.25;4744.75;4747.00;1234

    Times are in the chart's configured timezone (typically exchange time,
    America/Chicago for CME futures).
    """
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip().lower() for c in df.columns]

    # NinjaTrader sometimes uses "Time" or "Timestamp"
    time_col = None
    for candidate in ["time", "timestamp", "datetime"]:
        if candidate in df.columns:
            time_col = candidate
            break
    if time_col is None:
        raise ValueError(
            f"NinjaTrader CSV at {path} has no time column. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.rename(columns={time_col: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Assume NinjaTrader exports in America/Chicago (CME exchange time)
    # unless already tz-aware
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("America/Chicago")

    df = df.set_index("timestamp")
    return df


def _load_csv_rithmic(path: Path) -> pd.DataFrame:
    """Load a Rithmic direct CSV export.

    Rithmic format (varies somewhat by export version):
      Date,Time,Open,High,Low,Close,Volume
      2024-01-02,09:30:00,4745.50,4748.25,4744.75,4747.00,1234

    Times are usually in UTC or exchange time. We assume exchange time
    (America/Chicago) unless column names hint otherwise.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "date" in df.columns and "time" in df.columns:
        # Combine date + time
        df["timestamp"] = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str)
        )
        df = df.drop(columns=["date", "time"])
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    else:
        raise ValueError(
            f"Rithmic CSV at {path} has no date/time or timestamp column. "
            f"Found columns: {list(df.columns)}"
        )

    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("America/Chicago")

    df = df.set_index("timestamp")
    return df


def _load_csv_generic(path: Path) -> pd.DataFrame:
    """Fallback CSV loader: expects a `timestamp` column already parseable."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "timestamp" not in df.columns:
        raise ValueError(
            f"Generic CSV at {path} requires a 'timestamp' column. "
            f"Found: {list(df.columns)}"
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if df["timestamp"].dt.tz is None:
        # Assume UTC for truly generic sources
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")

    df = df.set_index("timestamp")
    return df


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def _normalize(df: pd.DataFrame, target_tz: str = "America/New_York") -> pd.DataFrame:
    """Bring any loaded df into canonical form.

    - Lowercase column names
    - Convert index to target_tz
    - Keep only canonical columns (keep extras if present but REQUIRED must exist)
    - Sort ascending
    - Dedupe (keeping first)
    """
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # Must have DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(
            "After loading, df must have a DatetimeIndex. "
            f"Got index type: {type(df.index).__name__}"
        )

    # Must be tz-aware
    if df.index.tz is None:
        raise ValueError(
            "After loading, df.index must be tz-aware. "
            "Use a loader that localizes the timestamps."
        )

    # Convert to target timezone
    df.index = df.index.tz_convert(target_tz)

    # Must have required columns
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Got: {list(df.columns)}"
        )

    # Dtypes
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype(np.int64)

    # Sort and dedupe
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]

    return df


# ---------------------------------------------------------------------------
# Quality report
# ---------------------------------------------------------------------------

@dataclass
class QualityReport:
    """Summary of data quality issues found in a DataFrame."""
    total_bars: int
    date_range_start: Optional[pd.Timestamp]
    date_range_end: Optional[pd.Timestamp]

    has_nan: bool
    n_nan: int

    n_zero_volume_bars: int
    zero_volume_pct: float

    n_invalid_ohlc: int          # where high < low or close outside [low, high]
    invalid_ohlc_pct: float

    n_duplicate_timestamps: int  # should be 0 after _normalize
    n_non_monotonic: int          # should be 0 after _normalize

    large_gaps_minutes: List[int]   # gaps > expected_freq_minutes * tolerance
    n_large_gaps: int

    warnings: List[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        """A dataset is clean iff no hard errors (NaN, invalid OHLC, dupes, non-monotonic)."""
        return (
            not self.has_nan
            and self.n_invalid_ohlc == 0
            and self.n_duplicate_timestamps == 0
            and self.n_non_monotonic == 0
        )

    def summary(self) -> str:
        status = "CLEAN" if self.is_clean else "ISSUES"
        lines = [
            f"QualityReport: {status}",
            f"  Total bars       : {self.total_bars}",
            f"  Range            : {self.date_range_start} → {self.date_range_end}",
            f"  NaN bars         : {self.n_nan} ({'FAIL' if self.has_nan else 'OK'})",
            f"  Zero-vol bars    : {self.n_zero_volume_bars} ({self.zero_volume_pct:.2%})",
            f"  Invalid OHLC     : {self.n_invalid_ohlc} ({self.invalid_ohlc_pct:.2%})",
            f"  Duplicate idx    : {self.n_duplicate_timestamps}",
            f"  Non-monotonic    : {self.n_non_monotonic}",
            f"  Large gaps       : {self.n_large_gaps}",
        ]
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)


def check_quality(
    df: pd.DataFrame,
    expected_freq_minutes: int = 15,
    gap_tolerance_factor: float = 5.0,
) -> QualityReport:
    """Build a QualityReport for an already-normalized DataFrame.

    Args:
        df: DataFrame with canonical schema.
        expected_freq_minutes: expected bar frequency. Default 15 minutes
            (Phase 1a baseline). Use 1 for M1 data.
        gap_tolerance_factor: multiplier for what counts as a "large gap".
            A gap between consecutive bars > expected_freq * tolerance is
            flagged as large. Default 5x = 75 minutes gap for 15-min data.
            (Normal market closures are much larger and are expected;
             we filter those out with a smart rule below.)
    """
    n = len(df)

    # NaNs
    nan_mask = df[REQUIRED_COLUMNS].isna().any(axis=1)
    n_nan = int(nan_mask.sum())

    # Zero volume
    n_zero_vol = int((df["volume"] == 0).sum())
    zero_vol_pct = n_zero_vol / max(n, 1)

    # Invalid OHLC: high < low OR close not in [low, high] OR open not in [low, high]
    invalid = (
        (df["high"] < df["low"])
        | (df["close"] > df["high"])
        | (df["close"] < df["low"])
        | (df["open"] > df["high"])
        | (df["open"] < df["low"])
    )
    n_invalid = int(invalid.sum())
    invalid_pct = n_invalid / max(n, 1)

    # Duplicates and monotonicity (should both be 0 after _normalize)
    n_dupes = int(df.index.duplicated().sum())
    n_non_mono = int((df.index.to_series().diff() < pd.Timedelta(0)).sum())

    # Gap detection: look for gaps > freq * tolerance, excluding expected
    # closures (weekends, overnight futures halts). Heuristic: a gap is
    # "suspicious" if it's on the same trading day (Mon-Fri in ET) and
    # during what should be an active session.
    deltas_minutes = (
        df.index.to_series().diff().dt.total_seconds() / 60
    ).dropna()
    threshold = expected_freq_minutes * gap_tolerance_factor
    suspicious_gaps = deltas_minutes[deltas_minutes > threshold]

    # Filter out gaps that straddle market closures (Fri evening → Mon morning,
    # overnight halts, lunch-to-afternoon crossings). Heuristic: cap at what
    # could plausibly be an intra-day issue within one session.
    # For a 15-min bar frequency, a real intra-session gap would be 30-120
    # minutes (1-2 bars missing to an outright session-length gap).
    # Gaps > 120 min are ignored as "legitimate breaks" (overnight, weekends,
    # lunch). Session boundaries trigger natural gaps too:
    #   - 12:00 → 13:30 (lunch) = 90 min
    #   - 15:30 → 09:30 next day = 1080 min
    max_plausible_intra_session_gap = 120
    flagged_gaps_minutes = [
        int(g) for g in suspicious_gaps.values
        if threshold < g <= max_plausible_intra_session_gap
    ]

    warnings_list = []
    if zero_vol_pct > 0.05:
        warnings_list.append(
            f"High zero-volume rate: {zero_vol_pct:.2%}. "
            "Verify export settings — zero-vol bars usually indicate illiquid sessions."
        )
    if invalid_pct > 0:
        warnings_list.append(
            f"Found {n_invalid} bars with invalid OHLC relationships — "
            "these must be cleaned before use."
        )

    return QualityReport(
        total_bars=n,
        date_range_start=df.index.min() if n else None,
        date_range_end=df.index.max() if n else None,
        has_nan=bool(n_nan > 0),
        n_nan=n_nan,
        n_zero_volume_bars=n_zero_vol,
        zero_volume_pct=zero_vol_pct,
        n_invalid_ohlc=n_invalid,
        invalid_ohlc_pct=invalid_pct,
        n_duplicate_timestamps=n_dupes,
        n_non_monotonic=n_non_mono,
        large_gaps_minutes=flagged_gaps_minutes,
        n_large_gaps=len(flagged_gaps_minutes),
        warnings=warnings_list,
    )


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------

def load_ohlcv(
    path: Union[str, Path],
    format: Optional[SourceFormat] = None,
    target_tz: str = "America/New_York",
    strict: bool = True,
    expected_freq_minutes: int = 15,
) -> pd.DataFrame:
    """Load OHLCV data and return a clean, normalized DataFrame.

    Args:
        path: File path.
        format: Override format auto-detection.
        target_tz: Timezone for the returned index. Default "America/New_York".
        strict: If True, raise on any quality issue (NaN, invalid OHLC,
            duplicates, non-monotonic). If False, warn and continue.
        expected_freq_minutes: expected bar frequency for gap-detection.
            Default 15 (M15, Phase 1a baseline).

    Returns:
        Normalized DataFrame ready for backtest.

    Raises:
        ValueError: if strict=True and the data fails quality checks.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    fmt = format or detect_format(path)

    loaders = {
        "parquet": _load_parquet,
        "csv_ninjatrader": _load_csv_ninjatrader,
        "csv_rithmic": _load_csv_rithmic,
        "csv_generic": _load_csv_generic,
    }
    if fmt not in loaders:
        raise ValueError(f"Unsupported format: {fmt}")

    raw = loaders[fmt](path)
    df = _normalize(raw, target_tz=target_tz)

    report = check_quality(df, expected_freq_minutes=expected_freq_minutes)
    if not report.is_clean:
        msg = f"Quality check failed for {path}:\n{report.summary()}"
        if strict:
            raise ValueError(msg)
        else:
            warnings.warn(msg)

    return df


# ---------------------------------------------------------------------------
# Synthetic data generator for testing
# ---------------------------------------------------------------------------

def generate_synthetic_ohlcv(
    start: Union[str, pd.Timestamp],
    n_bars: int,
    freq: str = "15min",
    start_price: float = 5000.0,
    volatility: float = 0.5,
    tz: str = "America/New_York",
    seed: Optional[int] = 42,
    session_hours_only: bool = True,
) -> pd.DataFrame:
    """Produce a synthetic OHLCV DataFrame for testing.

    Uses a simple random-walk for close, then derives open/high/low around it.

    Args:
        start: first timestamp.
        n_bars: total bars to generate.
        freq: pandas frequency string ('15min', '1min', etc.).
        start_price: first close.
        volatility: stddev of per-bar log returns.
        tz: timezone for the index.
        seed: random seed for reproducibility.
        session_hours_only: if True, filter to NY morning+afternoon slots.
            If False, produces bars 24/7.

    Returns:
        DataFrame with canonical schema, NY-tz index.
    """
    rng = np.random.default_rng(seed)

    start_ts = pd.Timestamp(start, tz=tz) if pd.Timestamp(start).tz is None \
        else pd.Timestamp(start).tz_convert(tz)

    if session_hours_only:
        # Iteratively generate in large chunks and filter until we have n_bars.
        # We start with a generous multiplier; if insufficient, we extend.
        from datetime import time as dt_time

        def _filter_to_session(candidate_idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
            is_weekday = candidate_idx.weekday < 5
            t = candidate_idx.time
            in_morning = (t >= dt_time(9, 30)) & (t < dt_time(12, 0))
            in_afternoon = (t >= dt_time(13, 30)) & (t < dt_time(15, 30))
            mask = is_weekday & (in_morning | in_afternoon)
            return candidate_idx[mask]

        # Estimated ratio of session-bars to total: ~18 bars/day out of 96
        # for 15min bars = ~19%. Include weekend → ~13%. Multiply by 10 for safety.
        multiplier = 10
        while True:
            total = n_bars * multiplier
            candidate_idx = pd.date_range(
                start=start_ts, periods=total, freq=freq, tz=tz
            )
            filtered = _filter_to_session(candidate_idx)
            if len(filtered) >= n_bars:
                idx = filtered[:n_bars]
                break
            multiplier *= 2
            if multiplier > 1000:  # sanity cutoff
                raise RuntimeError(
                    f"Could not generate {n_bars} session-only bars starting at "
                    f"{start_ts} with freq={freq}. Consider session_hours_only=False."
                )
    else:
        idx = pd.date_range(start=start_ts, periods=n_bars, freq=freq, tz=tz)

    returns = rng.normal(0, volatility, len(idx))
    close = start_price * np.exp(np.cumsum(returns / 100))

    # Open = previous close (or start_price for first bar)
    open_ = np.empty_like(close)
    open_[0] = start_price
    open_[1:] = close[:-1]

    # High/Low: add noise around the max/min of open and close
    noise_high = np.abs(rng.normal(0, volatility / 2, len(idx)))
    noise_low = np.abs(rng.normal(0, volatility / 2, len(idx)))
    high = np.maximum(open_, close) + noise_high
    low = np.minimum(open_, close) - noise_low

    # Volume: lognormal
    volume = rng.lognormal(mean=8, sigma=1, size=len(idx)).astype(np.int64)

    df = pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }, index=idx)

    return df
