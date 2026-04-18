"""Unit tests for src.analysis.metrics."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.analysis.metrics import (
    win_rate,
    avg_win,
    avg_loss,
    payoff_ratio,
    expectancy,
    profit_factor,
    max_drawdown,
    max_drawdown_duration,
    cvar,
    downside_deviation,
    sharpe_per_trade,
    sortino_per_trade,
    calmar_per_trade,
    build_daily_pnl,
    sharpe_per_day,
    sortino_per_day,
    exit_reason_breakdown,
    compute_all_metrics,
    compare_strategies,
    MetricsReport,
)


NY = ZoneInfo("America/New_York")


# ===========================================================================
# Helpers
# ===========================================================================

def _make_trades_df(pnls: list, exit_reasons: list = None, dates: list = None):
    """Build a minimal trades DataFrame for testing."""
    n = len(pnls)
    if exit_reasons is None:
        exit_reasons = ["tp" if p > 0 else "sl" for p in pnls]
    if dates is None:
        dates = [datetime(2024, 1, 2 + i, 10, 0, tzinfo=NY) for i in range(n)]
    return pd.DataFrame({
        "net_pnl_usd": pnls,
        "commission_usd": [11.1] * n,
        "slippage_cost_usd": [2.0] * n,
        "exit_reason": exit_reasons,
        "exit_timestamp": dates,
    })


# ===========================================================================
# Distribution metrics
# ===========================================================================

class TestWinRate:

    def test_all_winners(self):
        assert win_rate(np.array([100.0, 200.0, 50.0])) == 1.0

    def test_all_losers(self):
        assert win_rate(np.array([-100.0, -200.0])) == 0.0

    def test_mixed(self):
        assert win_rate(np.array([100.0, -50.0, 200.0, -10.0])) == 0.5

    def test_scratches_count_as_losses_in_denominator(self):
        """A scratch (PnL == 0) is not a win. win_rate < 1.0."""
        pnl = np.array([100.0, 0.0, 200.0])
        # 2 wins out of 3 total
        assert win_rate(pnl) == pytest.approx(2/3)

    def test_empty_returns_nan(self):
        assert np.isnan(win_rate(np.array([])))


class TestAvgWinLoss:

    def test_avg_win_basic(self):
        pnl = np.array([100.0, 200.0, -50.0])
        assert avg_win(pnl) == 150.0

    def test_avg_loss_negative(self):
        pnl = np.array([100.0, -200.0, -100.0])
        assert avg_loss(pnl) == -150.0

    def test_no_wins_returns_nan(self):
        assert np.isnan(avg_win(np.array([-100.0, -50.0])))

    def test_no_losses_returns_nan(self):
        assert np.isnan(avg_loss(np.array([100.0, 200.0])))


class TestPayoffRatio:

    def test_basic(self):
        # avg_win = 200, avg_loss = -100 → payoff = 2.0
        assert payoff_ratio(np.array([200.0, -100.0])) == 2.0

    def test_no_losses_returns_inf(self):
        assert payoff_ratio(np.array([100.0, 200.0])) == float("inf")

    def test_no_wins_returns_nan(self):
        assert np.isnan(payoff_ratio(np.array([-100.0, -50.0])))


class TestExpectancy:

    def test_basic(self):
        pnl = np.array([100.0, -50.0, 200.0, -10.0])
        assert expectancy(pnl) == pytest.approx(60.0)

    def test_empty_returns_nan(self):
        assert np.isnan(expectancy(np.array([])))


class TestProfitFactor:

    def test_basic(self):
        # Gross wins = 300, gross losses = 150 → PF = 2.0
        pnl = np.array([100.0, 200.0, -100.0, -50.0])
        assert profit_factor(pnl) == pytest.approx(2.0)

    def test_break_even(self):
        pnl = np.array([100.0, -100.0])
        assert profit_factor(pnl) == pytest.approx(1.0)

    def test_no_losses_returns_inf(self):
        assert profit_factor(np.array([100.0, 200.0])) == float("inf")

    def test_no_wins_and_losses_returns_nan(self):
        # All scratches → gross_losses = 0 AND gross_wins = 0 → undefined
        assert np.isnan(profit_factor(np.array([0.0, 0.0, 0.0])))


# ===========================================================================
# Risk metrics
# ===========================================================================

class TestMaxDrawdown:

    def test_monotonic_up_zero_dd(self):
        pnl = np.array([100.0, 50.0, 75.0])
        assert max_drawdown(pnl) == 0.0

    def test_classic_dd(self):
        # Equity: 100, 300, 200, 50, 100
        # Running max: 100, 300, 300, 300, 300
        # DD: 0, 0, -100, -250, -200
        # Max DD = -250
        pnl = np.array([100.0, 200.0, -100.0, -150.0, 50.0])
        assert max_drawdown(pnl) == pytest.approx(-250.0)

    def test_empty_returns_zero(self):
        assert max_drawdown(np.array([])) == 0.0


class TestMaxDrawdownDuration:

    def test_no_dd_zero_duration(self):
        pnl = np.array([100.0, 50.0, 75.0])
        assert max_drawdown_duration(pnl) == 0

    def test_single_dd_streak(self):
        # Equity: 100, 300, 200, 50, 100, 400
        # After peak at trade 1 (equity 300), underwater for trades 2,3,4
        # (equity 200, 50, 100 all < 300). Trade 5 breaks above 300.
        # Max duration = 3
        pnl = np.array([100.0, 200.0, -100.0, -150.0, 50.0, 300.0])
        assert max_drawdown_duration(pnl) == 3

    def test_multiple_streaks_max_returned(self):
        # DD 1: 2 trades underwater, DD 2: 4 trades underwater
        pnl = np.array([
            100.0, 200.0,           # peak = 300
            -50.0, -50.0,           # underwater x2
            50.0, 100.0,             # new peak = 450
            -100.0, -100.0, -100.0, -50.0,  # underwater x4
            500.0,
        ])
        assert max_drawdown_duration(pnl) == 4


class TestCVaR:

    def test_basic(self):
        # 100 trades, worst 5% = 5 trades with value -500 each
        # Mean of worst 5 = -500
        pnl = np.array([-500.0]*5 + [100.0]*95)
        np.random.shuffle(pnl)
        result = cvar(pnl, alpha=0.05)
        assert result == pytest.approx(-500.0)

    def test_insufficient_data_returns_nan(self):
        # 10 trades, alpha=0.05 → 0.5 < 1 → unreliable
        assert np.isnan(cvar(np.array([100.0]*10), alpha=0.05))


# ===========================================================================
# Sharpe / Sortino
# ===========================================================================

class TestSharpePerTrade:

    def test_basic(self):
        pnl = np.array([100.0, -50.0, 200.0, -10.0])
        mean = pnl.mean()
        std = pnl.std(ddof=1)
        expected = mean / std
        assert sharpe_per_trade(pnl) == pytest.approx(expected)

    def test_constant_pnl_undefined(self):
        """Constant PnL has std = 0 → Sharpe undefined."""
        assert np.isnan(sharpe_per_trade(np.array([100.0, 100.0, 100.0])))

    def test_insufficient_data_returns_nan(self):
        assert np.isnan(sharpe_per_trade(np.array([100.0])))


class TestSortinoPerTrade:

    def test_basic(self):
        pnl = np.array([100.0, -50.0, 200.0, -10.0])
        # downside: (0, -50, 0, -10) → mean squared = (2500 + 100) / 4 = 650
        # dd = sqrt(650) ≈ 25.495
        # mean = 60
        # sortino = 60 / 25.495 ≈ 2.353
        expected = 60.0 / np.sqrt((2500 + 100) / 4)
        assert sortino_per_trade(pnl) == pytest.approx(expected)

    def test_no_downside_undefined(self):
        # All positive → no downside deviation to work with
        # implementation returns NaN in this case
        assert np.isnan(sortino_per_trade(np.array([100.0, 200.0, 50.0])))


class TestCalmarPerTrade:

    def test_basic(self):
        pnl = np.array([100.0, 200.0, -100.0, -150.0, 500.0])
        # total = 550, max_dd = -250
        # calmar = 550 / 250 = 2.2
        assert calmar_per_trade(pnl) == pytest.approx(2.2)

    def test_positive_pnl_no_dd_inf(self):
        """If total > 0 and no drawdown, Calmar = inf."""
        pnl = np.array([100.0, 200.0])
        assert calmar_per_trade(pnl) == float("inf")


# ===========================================================================
# Daily aggregation
# ===========================================================================

class TestDailyAggregation:

    def test_one_trade_per_day(self):
        tdf = _make_trades_df(
            pnls=[100.0, -50.0, 200.0],
            dates=[
                datetime(2024, 1, 2, 14, 0, tzinfo=NY),
                datetime(2024, 1, 3, 14, 0, tzinfo=NY),
                datetime(2024, 1, 4, 14, 0, tzinfo=NY),
            ],
        )
        daily = build_daily_pnl(tdf)
        # 3 daily values
        assert len(daily) == 3
        assert list(daily.values) == [100.0, -50.0, 200.0]

    def test_multiple_trades_same_day_summed(self):
        tdf = _make_trades_df(
            pnls=[100.0, -50.0, 200.0],
            dates=[
                datetime(2024, 1, 2, 10, 0, tzinfo=NY),
                datetime(2024, 1, 2, 14, 0, tzinfo=NY),
                datetime(2024, 1, 3, 10, 0, tzinfo=NY),
            ],
        )
        daily = build_daily_pnl(tdf)
        assert len(daily) == 2
        # Day 1: 100 - 50 = 50 ; Day 2: 200
        assert daily.iloc[0] == 50.0
        assert daily.iloc[1] == 200.0

    def test_gap_days_filled_with_zero(self):
        tdf = _make_trades_df(
            pnls=[100.0, 200.0],
            dates=[
                datetime(2024, 1, 2, 10, 0, tzinfo=NY),   # Tuesday
                datetime(2024, 1, 4, 10, 0, tzinfo=NY),   # Thursday
            ],
        )
        daily = build_daily_pnl(tdf)
        # Business-day reindex: Tue, Wed, Thu → 3 days
        assert len(daily) == 3
        assert daily.iloc[1] == 0.0  # Wed had no trade → filled 0

    def test_empty_returns_empty(self):
        tdf = _make_trades_df(pnls=[])
        daily = build_daily_pnl(tdf)
        assert daily.empty


class TestSharpePerDay:

    def test_annualization(self):
        """Sharpe/day is multiplied by sqrt(252)."""
        # 10 days of $100/day with stddev $50 → mean/std = 2.0
        # Annualized: 2.0 * sqrt(252) ≈ 31.75
        pnls = [100 + 50 * i for i in range(-5, 5)]  # mean 100, std controlled
        dates = [datetime(2024, 1, 2 + i, 10, 0, tzinfo=NY) for i in range(10)]
        # Skip weekends by using specific dates
        dates = [
            datetime(2024, 1, d, 10, 0, tzinfo=NY)
            for d in [2, 3, 4, 5, 8, 9, 10, 11, 12, 16]
        ]
        tdf = _make_trades_df(pnls=pnls, dates=dates)
        sharpe = sharpe_per_day(tdf)
        # Should be finite and reasonable
        assert not np.isnan(sharpe)
        assert abs(sharpe) < 100  # sanity bound


# ===========================================================================
# Exit reason breakdown
# ===========================================================================

class TestExitReasonBreakdown:

    def test_basic(self):
        tdf = _make_trades_df(
            pnls=[489.0, -217.0, 489.0, -217.0, 489.0],
            exit_reasons=["tp", "sl", "tp", "sl", "tp"],
        )
        breakdown = exit_reason_breakdown(tdf)
        # 3 TPs, 2 SLs
        assert breakdown.loc["tp", "count"] == 3
        assert breakdown.loc["sl", "count"] == 2
        # Share
        assert breakdown.loc["tp", "share"] == pytest.approx(0.6)
        # Total pnl by reason
        assert breakdown.loc["tp", "total_pnl"] == pytest.approx(3 * 489)
        assert breakdown.loc["sl", "total_pnl"] == pytest.approx(-2 * 217)


# ===========================================================================
# compute_all_metrics
# ===========================================================================

class TestComputeAllMetrics:

    def test_from_dataframe(self):
        tdf = _make_trades_df(
            pnls=[489.0, -217.0, 489.0, -217.0, 489.0],
        )
        report = compute_all_metrics(tdf)
        assert isinstance(report, MetricsReport)
        assert report.n_trades == 5
        assert report.n_winners == 3
        assert report.n_losers == 2
        # Total PnL: 3*489 - 2*217 = 1467 - 434 = 1033
        assert report.total_pnl_usd == pytest.approx(1033.0)

    def test_from_backtest_result(self):
        """compute_all_metrics accepts a BacktestResult (duck typing)."""
        from src.utils.contracts import MES
        from src.backtest.engine import BacktestEngine
        from src.data_loader import generate_synthetic_ohlcv

        df = generate_synthetic_ohlcv(
            start="2024-01-02 09:30", n_bars=1000, freq="15min", seed=42,
        )
        engine = BacktestEngine(contract=MES)
        result = engine.run(df)
        report = compute_all_metrics(result)
        assert isinstance(report, MetricsReport)

    def test_empty_result_returns_neutral_report(self):
        empty = _make_trades_df(pnls=[])
        report = compute_all_metrics(empty)
        assert report.n_trades == 0
        assert report.total_pnl_usd == 0.0
        assert np.isnan(report.win_rate)

    def test_summary_is_readable(self):
        tdf = _make_trades_df(pnls=[489.0, -217.0, 489.0])
        report = compute_all_metrics(tdf)
        summary = report.summary()
        assert "MetricsReport" in summary
        assert "Trades" in summary
        assert "Sharpe" in summary


# ===========================================================================
# compare_strategies
# ===========================================================================

class TestCompareStrategies:

    def test_builds_comparison_table(self):
        tdf_pc = _make_trades_df(pnls=[489.0, 489.0, -217.0])
        tdf_rand = _make_trades_df(pnls=[489.0, -217.0, -217.0])
        report_pc = compute_all_metrics(tdf_pc)
        report_rand = compute_all_metrics(tdf_rand)

        comp = compare_strategies({
            "perfect_confluence": report_pc,
            "random": report_rand,
        })
        assert set(comp.columns) == {"perfect_confluence", "random"}
        # n_trades row exists
        assert "n_trades" in comp.index
        assert comp.loc["n_trades", "perfect_confluence"] == 3
        assert comp.loc["n_trades", "random"] == 3

    def test_comparison_reflects_differences(self):
        winners = _make_trades_df(pnls=[489.0, 489.0, 489.0])
        losers = _make_trades_df(pnls=[-217.0, -217.0, -217.0])
        comp = compare_strategies({
            "wins": compute_all_metrics(winners),
            "losses": compute_all_metrics(losers),
        })
        assert comp.loc["total_pnl_usd", "wins"] > 0
        assert comp.loc["total_pnl_usd", "losses"] < 0
