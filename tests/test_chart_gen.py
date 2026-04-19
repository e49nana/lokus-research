"""Unit tests for src.analysis.chart_gen.

We cannot assert visual quality, but we can verify:
  - PNG files are actually created
  - Files end up in correct buckets (winners/losers/scratches)
  - Filenames encode trade info correctly
  - Edge cases (empty data, trade outside OHLC range) are handled safely
"""

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

# Use non-interactive matplotlib backend for headless testing
import matplotlib
matplotlib.use("Agg")

from src.analysis.chart_gen import (
    plot_trade,
    generate_all_charts,
    _build_filename,
    _bucket_for_trade,
    _slice_context,
)


NY = ZoneInfo("America/New_York")


# ===========================================================================
# Fixtures
# ===========================================================================

def _make_ohlc_df(n: int = 200) -> pd.DataFrame:
    """Simple deterministic OHLC series with tz-aware index."""
    start = datetime(2024, 4, 15, 9, 30, tzinfo=NY)
    idx = pd.DatetimeIndex(
        [start + timedelta(minutes=15 * i) for i in range(n)],
        tz=NY,
    )
    close = 5000 + np.cumsum(np.sin(np.arange(n) * 0.1)) * 2
    return pd.DataFrame({
        "open": close - 0.5,
        "high": close + 1.0,
        "low": close - 1.0,
        "close": close,
    }, index=idx)


def _make_trade_row(
    entry_offset: int = 30,
    duration_bars: int = 4,
    is_winner: bool = True,
    direction: str = "long",
    ohlc_df: pd.DataFrame = None,
) -> pd.Series:
    """Build a fake Trade row referencing bars in ohlc_df."""
    if ohlc_df is None:
        ohlc_df = _make_ohlc_df()
    entry_ts = ohlc_df.index[entry_offset]
    exit_ts = ohlc_df.index[entry_offset + duration_bars]
    entry_price = 5000.0
    exit_price = 5020.0 if is_winner else 4992.0
    pnl = 488.9 if is_winner else -217.35
    exit_reason = "tp" if is_winner else "sl"
    return pd.Series({
        "signal_bar": entry_offset,
        "entry_bar": entry_offset,
        "exit_bar": entry_offset + duration_bars,
        "direction": direction,
        "entry_timestamp": entry_ts,
        "exit_timestamp": exit_ts,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "sl_price_initial": 4992.0,
        "tp_price": 5020.0,
        "be_trigger_price": 5006.0,
        "be_armed": False,
        "exit_reason": exit_reason,
        "duration_minutes": duration_bars * 15,
        "gross_pnl_usd": 500.0 if is_winner else -200.0,
        "commission_usd": 11.1,
        "slippage_cost_usd": 2.0,
        "net_pnl_usd": pnl,
        "symbol": "MES",
        "quantity": 5,
    })


# ===========================================================================
# Filename and bucket helpers
# ===========================================================================

class TestBuildFilename:

    def test_winner_filename(self):
        trade = _make_trade_row(is_winner=True, direction="long")
        fname = _build_filename(trade)
        assert fname.endswith(".png")
        assert "long" in fname
        assert "tp" in fname
        assert "p489" in fname  # pnl +488.9 rounded to +489 → "p489"

    def test_loser_filename(self):
        trade = _make_trade_row(is_winner=False, direction="short")
        fname = _build_filename(trade)
        assert "short" in fname
        assert "sl" in fname
        assert "m217" in fname  # -217.35 rounded to -217 → "m217"

    def test_timestamp_in_filename(self):
        trade = _make_trade_row()
        fname = _build_filename(trade)
        # Format YYYY-MM-DD_HH-MM at the start
        import re
        assert re.match(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}_", fname)


class TestBucketForTrade:

    def test_winner_bucket(self):
        assert _bucket_for_trade(_make_trade_row(is_winner=True)) == "winners"

    def test_loser_bucket(self):
        assert _bucket_for_trade(_make_trade_row(is_winner=False)) == "losers"

    def test_scratch_bucket(self):
        trade = _make_trade_row(is_winner=True)
        trade["net_pnl_usd"] = 0.0
        assert _bucket_for_trade(trade) == "scratches"


# ===========================================================================
# Context slicing
# ===========================================================================

class TestSliceContext:

    def test_slice_contains_entry_and_exit(self):
        ohlc = _make_ohlc_df()
        trade = _make_trade_row(entry_offset=50, duration_bars=3, ohlc_df=ohlc)
        ctx = _slice_context(ohlc, trade, bars_before=10, bars_after=5)
        # Should contain the entry and exit bars
        entry_ts = trade["entry_timestamp"]
        exit_ts = trade["exit_timestamp"]
        assert entry_ts in ctx.index
        assert exit_ts in ctx.index

    def test_slice_honors_bars_before_after(self):
        ohlc = _make_ohlc_df()
        trade = _make_trade_row(entry_offset=50, duration_bars=3, ohlc_df=ohlc)
        ctx = _slice_context(ohlc, trade, bars_before=10, bars_after=5)
        # Expected length: 10 before + 1 entry + 3 duration + 5 after + 1 (exit bar counted)
        # Actually: start = 50-10 = 40, end = 53+5+1 = 59. 59-40 = 19 rows.
        assert len(ctx) == 19

    def test_edges_clipped(self):
        """If the trade is near the start of ohlc_df, slice should clip safely."""
        ohlc = _make_ohlc_df(n=50)
        trade = _make_trade_row(entry_offset=5, duration_bars=2, ohlc_df=ohlc)
        ctx = _slice_context(ohlc, trade, bars_before=30, bars_after=10)
        # Start clipped to 0, not -25
        assert ctx.index[0] == ohlc.index[0]

    def test_rejects_naive_ohlc(self):
        ohlc = _make_ohlc_df()
        ohlc.index = ohlc.index.tz_localize(None)  # strip tz
        trade = _make_trade_row(ohlc_df=_make_ohlc_df())  # trade made from original
        with pytest.raises(ValueError, match="tz-aware"):
            _slice_context(ohlc, trade, bars_before=10, bars_after=5)


# ===========================================================================
# plot_trade end-to-end
# ===========================================================================

class TestPlotTrade:

    def test_produces_png_file(self, tmp_path):
        ohlc = _make_ohlc_df()
        trade = _make_trade_row(ohlc_df=ohlc)
        out_path = tmp_path / "test_trade.png"
        result = plot_trade(trade, ohlc, output_path=out_path)
        assert result == out_path
        assert out_path.exists()
        # A valid PNG starts with magic bytes 89 50 4E 47
        with open(out_path, "rb") as f:
            header = f.read(4)
        assert header == b"\x89PNG"

    def test_no_output_path_no_file(self, tmp_path):
        """If output_path=None and show=False, no file is written."""
        ohlc = _make_ohlc_df()
        trade = _make_trade_row(ohlc_df=ohlc)
        result = plot_trade(trade, ohlc, output_path=None, show=False)
        assert result is None

    def test_creates_parent_dir_if_missing(self, tmp_path):
        """output_path with nonexistent parent dir should still work."""
        ohlc = _make_ohlc_df()
        trade = _make_trade_row(ohlc_df=ohlc)
        out_path = tmp_path / "sub" / "deep" / "chart.png"
        result = plot_trade(trade, ohlc, output_path=out_path)
        assert out_path.exists()

    def test_short_trade_works(self, tmp_path):
        """Trade of duration 1 bar should still produce a valid chart."""
        ohlc = _make_ohlc_df()
        trade = _make_trade_row(duration_bars=1, ohlc_df=ohlc)
        out_path = tmp_path / "short.png"
        plot_trade(trade, ohlc, output_path=out_path)
        assert out_path.exists()

    def test_long_and_short_both_work(self, tmp_path):
        ohlc = _make_ohlc_df()
        for direction in ("long", "short"):
            trade = _make_trade_row(direction=direction, ohlc_df=ohlc)
            out_path = tmp_path / f"{direction}.png"
            plot_trade(trade, ohlc, output_path=out_path)
            assert out_path.exists()

    def test_winner_and_loser_both_work(self, tmp_path):
        ohlc = _make_ohlc_df()
        for is_winner, name in [(True, "winner"), (False, "loser")]:
            trade = _make_trade_row(is_winner=is_winner, ohlc_df=ohlc)
            out_path = tmp_path / f"{name}.png"
            plot_trade(trade, ohlc, output_path=out_path)
            assert out_path.exists()


# ===========================================================================
# generate_all_charts — batch
# ===========================================================================

class TestGenerateAllCharts:

    def test_creates_bucket_directories(self, tmp_path):
        ohlc = _make_ohlc_df()
        trades = pd.DataFrame([
            _make_trade_row(entry_offset=30, is_winner=True, ohlc_df=ohlc),
            _make_trade_row(entry_offset=60, is_winner=False, ohlc_df=ohlc),
        ])
        records = generate_all_charts(trades, ohlc, tmp_path, verbose=False)
        assert (tmp_path / "winners").exists()
        assert (tmp_path / "losers").exists()
        assert (tmp_path / "scratches").exists()
        assert len(records) == 2

    def test_files_in_correct_buckets(self, tmp_path):
        ohlc = _make_ohlc_df()
        trades = pd.DataFrame([
            _make_trade_row(entry_offset=30, is_winner=True, ohlc_df=ohlc),
            _make_trade_row(entry_offset=60, is_winner=False, ohlc_df=ohlc),
        ])
        generate_all_charts(trades, ohlc, tmp_path, verbose=False)

        winners = list((tmp_path / "winners").glob("*.png"))
        losers = list((tmp_path / "losers").glob("*.png"))
        assert len(winners) == 1
        assert len(losers) == 1

    def test_max_charts_limits_output(self, tmp_path):
        ohlc = _make_ohlc_df(n=500)
        trades = pd.DataFrame([
            _make_trade_row(entry_offset=30 + 10*i, is_winner=(i % 2 == 0), ohlc_df=ohlc)
            for i in range(10)
        ])
        records = generate_all_charts(
            trades, ohlc, tmp_path, max_charts=3, verbose=False,
        )
        assert len(records) == 3

    def test_returns_records_with_filepaths(self, tmp_path):
        ohlc = _make_ohlc_df()
        trades = pd.DataFrame([
            _make_trade_row(entry_offset=30, is_winner=True, ohlc_df=ohlc),
        ])
        records = generate_all_charts(trades, ohlc, tmp_path, verbose=False)
        assert "trade_index" in records.columns
        assert "bucket" in records.columns
        assert "filepath" in records.columns
        assert "status" in records.columns
        # Successful record
        assert records.iloc[0]["status"] == "ok"
        # File actually exists at recorded path
        assert Path(records.iloc[0]["filepath"]).exists()

    def test_empty_trades_df_creates_dirs_no_files(self, tmp_path):
        ohlc = _make_ohlc_df()
        trades = pd.DataFrame(columns=[
            "entry_timestamp", "exit_timestamp", "direction",
            "entry_price", "exit_price", "sl_price_initial",
            "tp_price", "be_trigger_price", "be_armed",
            "exit_reason", "duration_minutes",
            "gross_pnl_usd", "commission_usd", "slippage_cost_usd",
            "net_pnl_usd", "symbol", "quantity",
            "signal_bar", "entry_bar", "exit_bar",
        ])
        records = generate_all_charts(trades, ohlc, tmp_path, verbose=False)
        assert records.empty
        # Dirs exist but are empty
        assert (tmp_path / "winners").exists()
        assert not any((tmp_path / "winners").iterdir())
