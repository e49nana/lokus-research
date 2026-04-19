"""
Chart generation for Lokus v1 Phase 1a.

Generates one PNG per trade showing OHLC context around entry and exit,
with SL/TP/BE levels, entry/exit markers, and summary annotations.

Use these charts to:
  1. Visually audit signal detection against what you'd recognize by eye.
  2. Discover patterns in winners vs. losers that the statistical features
     don't capture.
  3. Communicate trades in reports and presentations.

Outputs are organized by outcome:
  charts/winners/    — trades with net_pnl_usd > 0
  charts/losers/     — trades with net_pnl_usd < 0
  charts/scratches/  — trades with net_pnl_usd == 0 (or near zero)

File naming: {timestamp}_{direction}_{exit_reason}_pnl{amount}.png
  e.g. 2024-04-15_14-30_long_tp_pnl+488.png
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Union, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_BARS_BEFORE = 30
DEFAULT_BARS_AFTER = 10
DEFAULT_FIG_SIZE = (14, 7)
DEFAULT_DPI = 100

# Colors
COLOR_BULL_CANDLE = "#26a69a"   # greenish
COLOR_BEAR_CANDLE = "#ef5350"   # reddish
COLOR_ENTRY_MARKER = "#2196f3"   # blue
COLOR_EXIT_WIN = "#26a69a"
COLOR_EXIT_LOSS = "#ef5350"
COLOR_SL_LINE = "#c62828"
COLOR_TP_LINE = "#2e7d32"
COLOR_BE_LINE = "#fb8c00"
COLOR_ENTRY_LINE = "#1565c0"


# ---------------------------------------------------------------------------
# Helper: slice context window around a trade
# ---------------------------------------------------------------------------

def _slice_context(
    ohlc_df: pd.DataFrame,
    trade: pd.Series,
    bars_before: int,
    bars_after: int,
) -> pd.DataFrame:
    """Extract the bars to display for a given trade.

    Uses entry_bar and exit_bar indices if present in the trade row,
    otherwise falls back to timestamp matching.
    """
    # Find the row nearest to entry_timestamp in ohlc_df
    entry_ts = pd.Timestamp(trade["entry_timestamp"])
    if entry_ts.tz is None:
        raise ValueError("entry_timestamp must be tz-aware.")

    if ohlc_df.index.tz is None:
        raise ValueError("ohlc_df.index must be tz-aware.")

    # Locate the nearest index position for entry
    # searchsorted returns the insertion index
    # use index.get_indexer with 'nearest' for robustness
    entry_idx_arr = ohlc_df.index.get_indexer([entry_ts], method="nearest")
    entry_pos = int(entry_idx_arr[0])

    exit_ts = pd.Timestamp(trade["exit_timestamp"])
    exit_idx_arr = ohlc_df.index.get_indexer([exit_ts], method="nearest")
    exit_pos = int(exit_idx_arr[0])

    start = max(0, entry_pos - bars_before)
    end = min(len(ohlc_df), exit_pos + bars_after + 1)
    return ohlc_df.iloc[start:end].copy()


# ---------------------------------------------------------------------------
# Core chart function — matplotlib candlestick without mplfinance dependency
# ---------------------------------------------------------------------------

def _draw_candles(ax, df: pd.DataFrame) -> None:
    """Draw candlestick plot on ax from a DataFrame with OHLC columns.

    Implementation without mplfinance to avoid extra dependencies and
    to have full control over styling. Uses matplotlib only.
    """
    # Convert timestamps to matplotlib-numerical for positioning
    times = mdates.date2num(df.index.to_pydatetime())

    # Compute bar width as 70% of the median gap (so candles don't touch)
    if len(times) > 1:
        width = (times[1] - times[0]) * 0.7
    else:
        width = 0.001

    for i, (t, row) in enumerate(zip(times, df.itertuples(index=False))):
        o = row.open
        h = row.high
        l = row.low
        c = row.close
        color = COLOR_BULL_CANDLE if c >= o else COLOR_BEAR_CANDLE

        # Wick: vertical line from low to high
        ax.plot([t, t], [l, h], color=color, linewidth=1.0, zorder=2)
        # Body: rectangle from open to close
        body_height = abs(c - o)
        body_bottom = min(o, c)
        # If body is essentially flat, still draw a visible line
        if body_height < 1e-9:
            ax.plot([t - width/2, t + width/2], [c, c],
                    color=color, linewidth=1.5, zorder=2)
        else:
            ax.add_patch(plt.Rectangle(
                (t - width/2, body_bottom),
                width, body_height,
                facecolor=color, edgecolor=color, linewidth=0.8, zorder=2,
            ))

    # Format x-axis as datetime
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")


# ---------------------------------------------------------------------------
# Public API — plot a single trade
# ---------------------------------------------------------------------------

def plot_trade(
    trade: pd.Series,
    ohlc_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    bars_before: int = DEFAULT_BARS_BEFORE,
    bars_after: int = DEFAULT_BARS_AFTER,
    figsize: tuple = DEFAULT_FIG_SIZE,
    dpi: int = DEFAULT_DPI,
    show: bool = False,
) -> Path | None:
    """Plot one trade and optionally save to a PNG file.

    Args:
        trade: a Series representing one row of BacktestEngine.trades_df().
        ohlc_df: full OHLC DataFrame with tz-aware DatetimeIndex.
        output_path: if provided, save to this path. If None and show=False,
            the figure is created in memory and closed silently.
        bars_before, bars_after: window of context around the trade.
        figsize, dpi: matplotlib figure sizing.
        show: if True, call plt.show() (for interactive use).

    Returns:
        Path to saved file if output_path provided, else None.
    """
    context = _slice_context(ohlc_df, trade, bars_before, bars_after)
    if context.empty:
        raise ValueError(
            f"No OHLC data found around trade entry at {trade['entry_timestamp']}."
        )

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    _draw_candles(ax, context)

    # Plot levels as horizontal lines spanning the trade's bars
    entry_t = mdates.date2num(pd.Timestamp(trade["entry_timestamp"]).to_pydatetime())
    exit_t = mdates.date2num(pd.Timestamp(trade["exit_timestamp"]).to_pydatetime())

    entry_price = float(trade["entry_price"])
    exit_price = float(trade["exit_price"])
    sl_price = float(trade["sl_price_initial"])
    tp_price = float(trade["tp_price"])
    be_price = float(trade["be_trigger_price"])

    # Horizontal level lines
    ax.axhline(entry_price, color=COLOR_ENTRY_LINE, linestyle="-",
               linewidth=1.2, alpha=0.7, label=f"Entry: {entry_price:.2f}")
    ax.axhline(sl_price, color=COLOR_SL_LINE, linestyle="--",
               linewidth=1.0, alpha=0.6, label=f"SL init: {sl_price:.2f}")
    ax.axhline(tp_price, color=COLOR_TP_LINE, linestyle="--",
               linewidth=1.0, alpha=0.6, label=f"TP: {tp_price:.2f}")
    ax.axhline(be_price, color=COLOR_BE_LINE, linestyle=":",
               linewidth=1.0, alpha=0.6, label=f"BE trigger: {be_price:.2f}")

    # Entry marker
    direction_str = str(trade["direction"])
    entry_marker = "^" if direction_str == "long" else "v"
    ax.scatter([entry_t], [entry_price], color=COLOR_ENTRY_MARKER,
               marker=entry_marker, s=150, zorder=5,
               edgecolors="black", linewidths=1.2,
               label=f"Entry ({direction_str})")

    # Exit marker
    pnl = float(trade["net_pnl_usd"])
    exit_color = COLOR_EXIT_WIN if pnl > 0 else (COLOR_EXIT_LOSS if pnl < 0 else "gray")
    ax.scatter([exit_t], [exit_price], color=exit_color,
               marker="X", s=150, zorder=5,
               edgecolors="black", linewidths=1.2,
               label=f"Exit ({trade['exit_reason']})")

    # Title with summary info
    sym = trade.get("symbol", "UNKNOWN")
    dur = int(trade["duration_minutes"])
    title = (
        f"{sym}  {direction_str.upper()}  "
        f"{pd.Timestamp(trade['entry_timestamp']).strftime('%Y-%m-%d %H:%M')}  "
        f"→ exit: {trade['exit_reason']}  "
        f"duration: {dur}m  "
        f"net PnL: ${pnl:+.2f}"
    )
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel("Price")
    ax.grid(alpha=0.2, linestyle=":")
    ax.legend(loc="best", fontsize=8, framealpha=0.85)

    fig.tight_layout()

    saved_path = None
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        saved_path = output_path

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


# ---------------------------------------------------------------------------
# Filename helper
# ---------------------------------------------------------------------------

def _build_filename(trade: pd.Series) -> str:
    """Build a descriptive filename for a trade chart.

    Format: YYYY-MM-DD_HH-MM_direction_exitreason_pnl[+|-]N.png
    """
    ts = pd.Timestamp(trade["entry_timestamp"])
    ts_str = ts.strftime("%Y-%m-%d_%H-%M")
    direction = str(trade["direction"])
    exit_reason = str(trade["exit_reason"])
    pnl = float(trade["net_pnl_usd"])
    pnl_str = f"{pnl:+.0f}".replace("+", "p").replace("-", "m")
    return f"{ts_str}_{direction}_{exit_reason}_pnl{pnl_str}.png"


def _bucket_for_trade(trade: pd.Series) -> str:
    pnl = float(trade["net_pnl_usd"])
    if pnl > 0:
        return "winners"
    if pnl < 0:
        return "losers"
    return "scratches"


# ---------------------------------------------------------------------------
# Batch generation
# ---------------------------------------------------------------------------

def generate_all_charts(
    trades_df: pd.DataFrame,
    ohlc_df: pd.DataFrame,
    output_dir: Union[str, Path],
    bars_before: int = DEFAULT_BARS_BEFORE,
    bars_after: int = DEFAULT_BARS_AFTER,
    max_charts: Optional[int] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Generate PNG charts for every trade and save them under output_dir.

    Creates subdirectories output_dir/winners, /losers, /scratches.

    Args:
        trades_df: from BacktestEngine.trades_df().
        ohlc_df: full OHLC data (tz-aware DatetimeIndex).
        output_dir: root directory for charts.
        bars_before, bars_after: context window.
        max_charts: if set, only generate the first N trades (for quick smoke
            tests on huge trade logs).
        verbose: print progress every 50 charts.

    Returns:
        DataFrame with columns [trade_index, bucket, filepath] recording
        where each chart was saved.
    """
    output_dir = Path(output_dir)
    for sub in ("winners", "losers", "scratches"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    records = []
    n_total = len(trades_df) if max_charts is None else min(max_charts, len(trades_df))

    for i, (idx, trade) in enumerate(trades_df.iterrows()):
        if max_charts is not None and i >= max_charts:
            break

        bucket = _bucket_for_trade(trade)
        fname = _build_filename(trade)
        path = output_dir / bucket / fname

        try:
            saved = plot_trade(
                trade, ohlc_df,
                output_path=path,
                bars_before=bars_before,
                bars_after=bars_after,
            )
            records.append({
                "trade_index": idx,
                "bucket": bucket,
                "filepath": str(saved) if saved else None,
                "status": "ok",
                "error": None,
            })
        except Exception as e:
            records.append({
                "trade_index": idx,
                "bucket": bucket,
                "filepath": None,
                "status": "error",
                "error": str(e),
            })
            if verbose:
                print(f"  [error] trade {idx}: {e}")

        if verbose and (i + 1) % 50 == 0:
            print(f"  generated {i+1}/{n_total} charts")

    return pd.DataFrame(records)
