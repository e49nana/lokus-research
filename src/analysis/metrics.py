"""
Performance metrics for Lokus v1 Phase 1a.

Computes standard trading-strategy statistics from a Trade log (as produced
by BacktestEngine).

Two conventions coexist and are deliberately kept distinct:

  PER-TRADE metrics (n_observations = n_trades)
    Useful for low-frequency strategies (Perfect Confluence produces ~1-3
    trades/week). Not directly annualizable.

  PER-DAY metrics (n_observations = n_trading_days)
    Standard academic form. Annualizable via sqrt(252). Biased for low-
    frequency strategies (many zero-return days inflate Sharpe denominator
    inversely).

Each metric function is documented with its convention. `compute_all_metrics`
returns both sets.

The CVaR (aka Expected Shortfall) is reported at 5% by default, matching
the Phase 1a spec. All monetary values are USD.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Dict, List
import warnings

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Distribution metrics
# ---------------------------------------------------------------------------

def win_rate(pnl: np.ndarray) -> float:
    """Fraction of trades with strictly positive net PnL.

    Scratches (PnL == 0) and losers are counted equivalently for the
    denominator.
    """
    if len(pnl) == 0:
        return float("nan")
    return float((pnl > 0).sum() / len(pnl))


def avg_win(pnl: np.ndarray) -> float:
    """Mean PnL of winning trades only."""
    wins = pnl[pnl > 0]
    if len(wins) == 0:
        return float("nan")
    return float(wins.mean())


def avg_loss(pnl: np.ndarray) -> float:
    """Mean PnL of losing trades only (negative number)."""
    losses = pnl[pnl < 0]
    if len(losses) == 0:
        return float("nan")
    return float(losses.mean())


def payoff_ratio(pnl: np.ndarray) -> float:
    """avg_win / |avg_loss|. Infinity if no losses, NaN if no wins or no trades."""
    aw = avg_win(pnl)
    al = avg_loss(pnl)
    if np.isnan(aw):
        return float("nan")
    if np.isnan(al):
        return float("inf")
    return float(aw / abs(al))


def expectancy(pnl: np.ndarray) -> float:
    """Average PnL per trade.

    This is the most important single number for a low-frequency strategy:
    over time, E * n_trades ≈ total PnL.
    """
    if len(pnl) == 0:
        return float("nan")
    return float(pnl.mean())


def profit_factor(pnl: np.ndarray) -> float:
    """Sum of winning PnL / absolute sum of losing PnL.

    PF > 1.0 means profitable. PF = 2.0 means wins pay losses twice over.
    Returns inf if there are no losses, NaN if no trades.
    """
    if len(pnl) == 0:
        return float("nan")
    gross_wins = pnl[pnl > 0].sum()
    gross_losses = -pnl[pnl < 0].sum()  # make positive
    if gross_losses == 0:
        return float("inf") if gross_wins > 0 else float("nan")
    return float(gross_wins / gross_losses)


# ---------------------------------------------------------------------------
# Risk metrics
# ---------------------------------------------------------------------------

def max_drawdown(pnl: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of the cumulative PnL curve.

    Returns a non-positive number (loss magnitude). A max DD of -$1500 means
    the equity curve at its worst was $1500 below its prior high.
    """
    if len(pnl) == 0:
        return 0.0
    equity = np.cumsum(pnl)
    running_max = np.maximum.accumulate(equity)
    drawdown = equity - running_max
    return float(drawdown.min())


def max_drawdown_duration(pnl: np.ndarray) -> int:
    """Longest stretch of trades during which equity stayed below a prior peak.

    Expressed in trade count. For day-based equivalent, compute on the
    daily equity curve.
    """
    if len(pnl) == 0:
        return 0
    equity = np.cumsum(pnl)
    running_max = np.maximum.accumulate(equity)
    underwater = equity < running_max

    max_duration = 0
    current = 0
    for flag in underwater:
        if flag:
            current += 1
            max_duration = max(max_duration, current)
        else:
            current = 0
    return int(max_duration)


def cvar(pnl: np.ndarray, alpha: float = 0.05) -> float:
    """Conditional Value at Risk (aka Expected Shortfall).

    Average of the worst `alpha` fraction of trade outcomes. At alpha=0.05,
    this is the mean PnL of the worst 5% of trades.

    Returns a non-positive number for typical strategies. NaN if there
    are fewer than 1/alpha trades (can't reliably estimate the tail).
    """
    n = len(pnl)
    if n == 0:
        return float("nan")
    if n * alpha < 1:
        return float("nan")
    k = max(1, int(np.floor(n * alpha)))
    sorted_pnl = np.sort(pnl)
    return float(sorted_pnl[:k].mean())


def downside_deviation(pnl: np.ndarray, target: float = 0.0) -> float:
    """Standard deviation of downside deviations only.

    Sqrt of the mean of min(0, r - target)**2. Used as denominator of Sortino.
    Returns NaN if no downside observations.
    """
    if len(pnl) == 0:
        return float("nan")
    downside = np.minimum(pnl - target, 0) ** 2
    if (downside == 0).all():
        return 0.0
    return float(np.sqrt(downside.mean()))


# ---------------------------------------------------------------------------
# Sharpe / Sortino / Calmar — per-trade convention
# ---------------------------------------------------------------------------

def sharpe_per_trade(pnl: np.ndarray) -> float:
    """Mean PnL / stddev PnL over trades.

    NOT annualized. Suitable for comparing strategies of similar trade
    frequency. For an annualized figure with trade-level data, multiply by
    sqrt(n_trades_per_year) — but note this assumes trades are iid and the
    distribution is stable, which is usually false.
    """
    if len(pnl) < 2:
        return float("nan")
    mean = pnl.mean()
    std = pnl.std(ddof=1)
    if std == 0:
        return float("nan")
    return float(mean / std)


def sortino_per_trade(pnl: np.ndarray, target: float = 0.0) -> float:
    """Sharpe variant using downside deviation instead of stddev.

    More informative when PnL distribution is skewed (typical for trading:
    capped losses, unbounded wins).
    """
    if len(pnl) < 2:
        return float("nan")
    mean = pnl.mean() - target
    dd = downside_deviation(pnl, target=target)
    if dd == 0 or np.isnan(dd):
        return float("nan")
    return float(mean / dd)


def calmar_per_trade(pnl: np.ndarray) -> float:
    """Total PnL / |max drawdown|.

    Ratio of total gain to worst DD. >1 means total equity gain > worst DD.
    """
    if len(pnl) == 0:
        return float("nan")
    total = pnl.sum()
    dd = max_drawdown(pnl)
    if dd == 0:
        return float("inf") if total > 0 else 0.0
    return float(total / abs(dd))


# ---------------------------------------------------------------------------
# Daily aggregation + per-day metrics
# ---------------------------------------------------------------------------

def build_daily_pnl(trades_df: pd.DataFrame) -> pd.Series:
    """Aggregate trades to a daily PnL series indexed by trading date.

    Days with no trades get PnL = 0. Index starts at the first trading day
    and ends at the last trading day, filled with 0 in between.

    Args:
        trades_df: must contain `exit_timestamp` (tz-aware) and `net_pnl_usd`.

    Returns:
        pd.Series indexed by date, values in USD.
    """
    if trades_df.empty:
        return pd.Series(dtype=float)

    df = trades_df.copy()
    # Use exit date (= day on which PnL was realized)
    df["exit_date"] = pd.to_datetime(df["exit_timestamp"]).dt.tz_convert("America/New_York").dt.date
    daily = df.groupby("exit_date")["net_pnl_usd"].sum()

    # Fill non-trading days with 0 between first and last trading dates
    # (business-day calendar only — skip weekends)
    start = daily.index.min()
    end = daily.index.max()
    full_idx = pd.date_range(start=start, end=end, freq="B").date
    daily = daily.reindex(full_idx, fill_value=0.0)
    daily.name = "daily_net_pnl_usd"
    return daily


def sharpe_per_day(trades_df: pd.DataFrame, annualization_factor: int = 252) -> float:
    """Annualized Sharpe ratio on daily PnL.

    Standard definition: mean(daily_pnl) / std(daily_pnl) * sqrt(252).

    Zero days (no trades) are included — this matches the academic
    convention but is sometimes called "mean-daily Sharpe" by practitioners.
    """
    daily = build_daily_pnl(trades_df)
    if len(daily) < 2:
        return float("nan")
    mean = daily.mean()
    std = daily.std(ddof=1)
    if std == 0:
        return float("nan")
    return float(mean / std * np.sqrt(annualization_factor))


def sortino_per_day(trades_df: pd.DataFrame,
                    annualization_factor: int = 252) -> float:
    """Annualized Sortino ratio on daily PnL."""
    daily = build_daily_pnl(trades_df)
    if len(daily) < 2:
        return float("nan")
    mean = daily.mean()
    dd = downside_deviation(daily.to_numpy(), target=0.0)
    if dd == 0 or np.isnan(dd):
        return float("nan")
    return float(mean / dd * np.sqrt(annualization_factor))


# ---------------------------------------------------------------------------
# Exit reason breakdown
# ---------------------------------------------------------------------------

def exit_reason_breakdown(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Per-exit-reason count, share, total PnL, and PnL contribution.

    Returns a DataFrame indexed by exit_reason with columns:
        count, share, total_pnl, avg_pnl, pnl_share
    """
    if trades_df.empty:
        return pd.DataFrame(
            columns=["count", "share", "total_pnl", "avg_pnl", "pnl_share"]
        )

    grouped = trades_df.groupby("exit_reason")["net_pnl_usd"]
    total_trades = len(trades_df)
    total_pnl = trades_df["net_pnl_usd"].sum()

    out = pd.DataFrame({
        "count": grouped.count(),
        "total_pnl": grouped.sum(),
        "avg_pnl": grouped.mean(),
    })
    out["share"] = out["count"] / total_trades
    out["pnl_share"] = (
        out["total_pnl"] / total_pnl
        if total_pnl != 0 else float("nan")
    )
    return out[["count", "share", "total_pnl", "avg_pnl", "pnl_share"]]


# ---------------------------------------------------------------------------
# All-in-one summary
# ---------------------------------------------------------------------------

@dataclass
class MetricsReport:
    """Bundle of all Phase 1a metrics for a single strategy run.

    Use compute_all_metrics(result) to build this from a BacktestResult.
    """
    # Counts
    n_trades: int
    n_winners: int
    n_losers: int
    n_scratches: int
    n_days: int

    # Distribution
    win_rate: float
    avg_win_usd: float
    avg_loss_usd: float
    expectancy_usd: float
    payoff_ratio: float
    best_trade_usd: float
    worst_trade_usd: float

    # PnL aggregate
    total_pnl_usd: float
    total_commission_usd: float
    total_slippage_usd: float

    # Risk
    max_drawdown_usd: float
    max_drawdown_duration_trades: int
    cvar_5pct_usd: float

    # Ratios
    profit_factor: float
    sharpe_per_trade: float
    sortino_per_trade: float
    calmar_per_trade: float

    # Per-day (annualized)
    sharpe_per_day: float
    sortino_per_day: float

    # Breakdowns (DataFrames — not printed in summary)
    exit_reasons: pd.DataFrame = field(repr=False)
    daily_pnl: pd.Series = field(repr=False)

    def summary(self) -> str:
        """Human-readable one-screen summary."""
        lines = [
            "MetricsReport",
            f"  Trades         : {self.n_trades} ({self.n_winners}W / {self.n_losers}L / {self.n_scratches}S)",
            f"  Trading days   : {self.n_days}",
            f"  Win rate       : {self.win_rate:.1%}",
            f"  Expectancy     : ${self.expectancy_usd:,.2f} / trade",
            f"  Avg win/loss   : ${self.avg_win_usd:,.2f} / ${self.avg_loss_usd:,.2f}",
            f"  Payoff ratio   : {self.payoff_ratio:.2f}",
            f"  Best/worst     : ${self.best_trade_usd:,.2f} / ${self.worst_trade_usd:,.2f}",
            "",
            f"  Total PnL      : ${self.total_pnl_usd:,.2f}",
            f"  Commissions    : ${self.total_commission_usd:,.2f}",
            f"  Slippage cost  : ${self.total_slippage_usd:,.2f}",
            "",
            f"  Max drawdown   : ${self.max_drawdown_usd:,.2f} over {self.max_drawdown_duration_trades} trades",
            f"  CVaR (5%)      : ${self.cvar_5pct_usd:,.2f}",
            "",
            f"  Profit factor  : {self.profit_factor:.2f}",
            f"  Sharpe/trade   : {self.sharpe_per_trade:.3f}",
            f"  Sortino/trade  : {self.sortino_per_trade:.3f}",
            f"  Calmar/trade   : {self.calmar_per_trade:.3f}",
            f"  Sharpe/day (annualized)  : {self.sharpe_per_day:.3f}",
            f"  Sortino/day (annualized) : {self.sortino_per_day:.3f}",
        ]
        return "\n".join(lines)


def compute_all_metrics(result_or_trades_df) -> MetricsReport:
    """Build a full MetricsReport from a BacktestResult or trades DataFrame.

    Args:
        result_or_trades_df: either a BacktestResult (imported lazily to
            avoid circular dep) or a pd.DataFrame matching trades_df()
            schema.

    Returns:
        MetricsReport.
    """
    # Accept either a BacktestResult or a DataFrame directly
    if isinstance(result_or_trades_df, pd.DataFrame):
        trades_df = result_or_trades_df
    else:
        # Duck-typing — anything with trades_df() method
        trades_df = result_or_trades_df.trades_df()

    if trades_df.empty:
        return _empty_metrics_report()

    pnl = trades_df["net_pnl_usd"].to_numpy()
    winners = int((pnl > 0).sum())
    losers = int((pnl < 0).sum())
    scratches = int((pnl == 0).sum())

    daily = build_daily_pnl(trades_df)

    return MetricsReport(
        # Counts
        n_trades=len(pnl),
        n_winners=winners,
        n_losers=losers,
        n_scratches=scratches,
        n_days=int(len(daily)),
        # Distribution
        win_rate=win_rate(pnl),
        avg_win_usd=avg_win(pnl),
        avg_loss_usd=avg_loss(pnl),
        expectancy_usd=expectancy(pnl),
        payoff_ratio=payoff_ratio(pnl),
        best_trade_usd=float(pnl.max()),
        worst_trade_usd=float(pnl.min()),
        # Aggregates
        total_pnl_usd=float(pnl.sum()),
        total_commission_usd=float(trades_df["commission_usd"].sum()),
        total_slippage_usd=float(trades_df["slippage_cost_usd"].sum()),
        # Risk
        max_drawdown_usd=max_drawdown(pnl),
        max_drawdown_duration_trades=max_drawdown_duration(pnl),
        cvar_5pct_usd=cvar(pnl, alpha=0.05),
        # Ratios
        profit_factor=profit_factor(pnl),
        sharpe_per_trade=sharpe_per_trade(pnl),
        sortino_per_trade=sortino_per_trade(pnl),
        calmar_per_trade=calmar_per_trade(pnl),
        # Per-day
        sharpe_per_day=sharpe_per_day(trades_df),
        sortino_per_day=sortino_per_day(trades_df),
        # Breakdowns
        exit_reasons=exit_reason_breakdown(trades_df),
        daily_pnl=daily,
    )


def _empty_metrics_report() -> MetricsReport:
    """Build a neutral MetricsReport for a result with zero trades."""
    return MetricsReport(
        n_trades=0, n_winners=0, n_losers=0, n_scratches=0, n_days=0,
        win_rate=float("nan"),
        avg_win_usd=float("nan"), avg_loss_usd=float("nan"),
        expectancy_usd=float("nan"), payoff_ratio=float("nan"),
        best_trade_usd=float("nan"), worst_trade_usd=float("nan"),
        total_pnl_usd=0.0, total_commission_usd=0.0, total_slippage_usd=0.0,
        max_drawdown_usd=0.0, max_drawdown_duration_trades=0,
        cvar_5pct_usd=float("nan"),
        profit_factor=float("nan"),
        sharpe_per_trade=float("nan"), sortino_per_trade=float("nan"),
        calmar_per_trade=float("nan"),
        sharpe_per_day=float("nan"), sortino_per_day=float("nan"),
        exit_reasons=pd.DataFrame(),
        daily_pnl=pd.Series(dtype=float),
    )


# ---------------------------------------------------------------------------
# Comparison across strategies
# ---------------------------------------------------------------------------

def compare_strategies(
    named_reports: Dict[str, MetricsReport],
) -> pd.DataFrame:
    """Build a comparison DataFrame with one column per strategy.

    Useful for quickly seeing Perfect Confluence next to its baselines.

    Args:
        named_reports: dict mapping strategy name → MetricsReport.

    Returns:
        DataFrame with metrics as rows, strategies as columns.
    """
    rows = [
        "n_trades", "n_winners", "n_losers",
        "win_rate", "expectancy_usd",
        "avg_win_usd", "avg_loss_usd", "payoff_ratio",
        "total_pnl_usd", "max_drawdown_usd", "cvar_5pct_usd",
        "profit_factor",
        "sharpe_per_trade", "sortino_per_trade", "calmar_per_trade",
        "sharpe_per_day", "sortino_per_day",
    ]
    data = {}
    for name, report in named_reports.items():
        data[name] = [getattr(report, r) for r in rows]

    return pd.DataFrame(data, index=rows)
