"""
Backtest engine for Lokus v1 Phase 1a.

Orchestrates the full pipeline: OHLCV data in → list of trades out.

Contract:
  - One trade at a time (Phase 1a answer (a) to question 4)
  - Strict chronological processing, no lookahead
  - Skip-calendar filter applied on top of session filter
  - One instrument per BacktestEngine run (multi-instrument orchestration
    is the caller's responsibility for now)

What this module does NOT do:
  - Walk-forward splitting (step 11)
  - Baseline strategies (step 10)
  - Performance metrics (step 12)
  - Statistical significance testing (step 13)

A BacktestResult bundles the full trade log plus basic bookkeeping
(bars processed, signals emitted, signals skipped and why) so callers
can audit what happened without re-running.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional

import numpy as np
import pandas as pd

from src.signals.confluence import (
    ConfluenceDetector,
    PerfectConfluence,
    ConfluenceDirection,
    CONFLUENCE_WINDOW,
    BREAK_THRESHOLD_TICKS,
)
from src.signals.swings import STRENGTH, SWING_TOLERANCE
from src.execution.trade_simulator import (
    simulate_trade,
    setup_from_confluence,
    Trade,
    DEFAULT_QTY,
    DEFAULT_SL_USD,
    DEFAULT_TP_USD,
    DEFAULT_BE_TRIGGER_USD,
)
from src.utils.contracts import ContractSpec
from src.utils.time_utils import SkipCalendar, is_tradable_day, to_ny


# ---------------------------------------------------------------------------
# Skip reasons (for audit)
# ---------------------------------------------------------------------------

class SkipReason(str, Enum):
    POSITION_ALREADY_OPEN = "position_already_open"
    SKIP_CALENDAR_DATE = "skip_calendar_date"
    INSUFFICIENT_FORWARD_BARS = "insufficient_forward_bars"


@dataclass
class SkippedSignal:
    """Record of a signal that was detected but not traded."""
    bar_index: int
    timestamp: datetime
    direction: ConfluenceDirection
    reason: SkipReason


# ---------------------------------------------------------------------------
# Result bundle
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """Bundle of everything produced by a backtest run.

    Attributes:
        trades: list of executed Trades in chronological order
        skipped_signals: list of signals that were detected but not taken
        bars_processed: total number of bars iterated over
        signals_detected: total raw signals from ConfluenceDetector
        start_timestamp, end_timestamp: range covered by the backtest
        symbol: instrument symbol
    """
    trades: List[Trade]
    skipped_signals: List[SkippedSignal]
    bars_processed: int
    signals_detected: int
    start_timestamp: Optional[datetime]
    end_timestamp: Optional[datetime]
    symbol: str

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def n_signals(self) -> int:
        return self.signals_detected

    @property
    def n_skipped(self) -> int:
        return len(self.skipped_signals)

    def skipped_breakdown(self) -> dict[str, int]:
        """Count of skipped signals by reason."""
        counts: dict[str, int] = {}
        for s in self.skipped_signals:
            counts[s.reason.value] = counts.get(s.reason.value, 0) + 1
        return counts

    def trades_df(self) -> pd.DataFrame:
        """Convert the trade log to a pandas DataFrame for analysis.

        Each row is one trade with all fields from the Trade dataclass,
        including PnL decomposition, entry/exit times, exit reason, etc.
        """
        if not self.trades:
            return pd.DataFrame(columns=[
                "signal_bar", "entry_bar", "exit_bar", "direction",
                "entry_timestamp", "exit_timestamp",
                "entry_price", "exit_price",
                "sl_price_initial", "tp_price", "be_trigger_price",
                "be_armed", "exit_reason",
                "duration_minutes",
                "gross_pnl_usd", "commission_usd",
                "slippage_cost_usd", "net_pnl_usd",
                "symbol", "quantity",
            ])
        rows = []
        for t in self.trades:
            rows.append({
                "signal_bar": t.signal_bar,
                "entry_bar": t.entry_bar,
                "exit_bar": t.exit_bar,
                "direction": t.direction.value,
                "entry_timestamp": t.entry_timestamp,
                "exit_timestamp": t.exit_timestamp,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "sl_price_initial": t.sl_price_initial,
                "tp_price": t.tp_price,
                "be_trigger_price": t.be_trigger_price,
                "be_armed": t.be_armed,
                "exit_reason": t.exit_reason.value,
                "duration_minutes": t.duration_minutes,
                "gross_pnl_usd": t.gross_pnl_usd,
                "commission_usd": t.commission_usd,
                "slippage_cost_usd": t.slippage_cost_usd,
                "net_pnl_usd": t.net_pnl_usd,
                "symbol": t.symbol,
                "quantity": t.quantity,
            })
        return pd.DataFrame(rows)

    def summary(self) -> str:
        """One-screen human-readable summary."""
        n = self.n_trades
        if n == 0:
            return (
                f"BacktestResult [{self.symbol}]: "
                f"{self.bars_processed} bars, {self.signals_detected} signals "
                f"detected, 0 trades executed. "
                f"Skipped: {self.skipped_breakdown()}"
            )
        df = self.trades_df()
        total_pnl = df["net_pnl_usd"].sum()
        winners = (df["net_pnl_usd"] > 0).sum()
        losers = (df["net_pnl_usd"] < 0).sum()
        scratches = n - winners - losers
        win_rate = winners / n if n else 0.0
        avg_win = df.loc[df["net_pnl_usd"] > 0, "net_pnl_usd"].mean() if winners else 0.0
        avg_loss = df.loc[df["net_pnl_usd"] < 0, "net_pnl_usd"].mean() if losers else 0.0

        exit_counts = df["exit_reason"].value_counts().to_dict()

        lines = [
            f"BacktestResult [{self.symbol}]",
            f"  Period         : {self.start_timestamp} → {self.end_timestamp}",
            f"  Bars           : {self.bars_processed}",
            f"  Signals        : {self.signals_detected} detected, "
            f"{self.n_skipped} skipped, {n} traded",
            f"  Skip breakdown : {self.skipped_breakdown()}",
            f"  Trades         : {n} ({winners}W / {losers}L / {scratches}S)",
            f"  Win rate       : {win_rate:.1%}",
            f"  Avg win / loss : ${avg_win:,.2f} / ${avg_loss:,.2f}",
            f"  Total net P&L  : ${total_pnl:,.2f}",
            f"  Exit reasons   : {exit_counts}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

@dataclass
class BacktestEngine:
    """Single-instrument backtest orchestrator.

    Usage:
        from src.utils.contracts import MES
        engine = BacktestEngine(contract=MES)
        result = engine.run(df, skip_calendar=cal)
        print(result.summary())
        trades_df = result.trades_df()
    """
    contract: ContractSpec

    # Confluence detector params (match Phase 1a defaults)
    strength: int = STRENGTH
    break_threshold_ticks: int = BREAK_THRESHOLD_TICKS
    confluence_window: int = CONFLUENCE_WINDOW
    swing_tolerance: float = SWING_TOLERANCE

    # Trade sizing / risk
    quantity: int = DEFAULT_QTY
    sl_usd: float = DEFAULT_SL_USD
    tp_usd: float = DEFAULT_TP_USD
    be_trigger_usd: float = DEFAULT_BE_TRIGGER_USD

    # Behavior
    enforce_session_filter: bool = True

    def run(
        self,
        df: pd.DataFrame,
        skip_calendar: Optional[SkipCalendar] = None,
        high_col: str = "high",
        low_col: str = "low",
        open_col: str = "open",
        close_col: str = "close",
        detector: Optional[object] = None,
    ) -> BacktestResult:
        """Run a full backtest over a prepared OHLCV DataFrame.

        Args:
            df: OHLCV DataFrame with a tz-aware DatetimeIndex. Must have
                high/low/open/close columns.
            skip_calendar: optional SkipCalendar. Signals falling on a
                skip-date are not traded.
            *_col: column name overrides.
            detector: optional pre-built detector. If None, the engine
                creates a default ConfluenceDetector with its configured
                parameters. Any object that exposes a compatible
                `update(bar_index, high, low, close, timestamp)` method
                is accepted — this allows running baselines (see
                backtest.baselines.PreGeneratedSignalDetector).

        Returns:
            BacktestResult with trade log and audit information.
        """
        self._validate_inputs(df, high_col, low_col, open_col, close_col)

        if detector is None:
            detector = ConfluenceDetector(
                strength=self.strength,
                break_threshold_ticks=self.break_threshold_ticks,
                tick_size=self.contract.tick_size,
                swing_tolerance=self.swing_tolerance,
                window=self.confluence_window,
                enforce_session_filter=self.enforce_session_filter,
            )

        highs = df[high_col].to_numpy()
        lows = df[low_col].to_numpy()
        opens = df[open_col].to_numpy()
        closes = df[close_col].to_numpy()
        timestamps = list(df.index.to_pydatetime())

        trades: List[Trade] = []
        skipped: List[SkippedSignal] = []
        signals_detected = 0

        # State: bar index at which the currently-open position will exit.
        # None means "no open position". We use exit_bar to gate new signals.
        open_position_exit_bar: Optional[int] = None

        for i in range(len(df)):
            # 1. Close out the "open_position" gate if we've passed its exit
            if open_position_exit_bar is not None and i > open_position_exit_bar:
                open_position_exit_bar = None

            # 2. Feed bar to the detector
            events = detector.update(
                bar_index=i,
                high=highs[i],
                low=lows[i],
                close=closes[i],
                timestamp=timestamps[i],
            )

            for signal in events:
                signals_detected += 1
                skip_reason = self._should_skip(
                    signal, timestamps[i], open_position_exit_bar, i, len(df),
                    skip_calendar,
                )
                if skip_reason is not None:
                    skipped.append(SkippedSignal(
                        bar_index=signal.bar_index,
                        timestamp=timestamps[i],
                        direction=signal.direction,
                        reason=skip_reason,
                    ))
                    continue

                # 3. Execute the trade
                trade = self._execute_trade(
                    signal=signal,
                    signal_ts=timestamps[i],
                    df=df,
                    signal_bar_idx=i,
                    high_col=high_col, low_col=low_col,
                    open_col=open_col, close_col=close_col,
                )
                trades.append(trade)

                # 4. Lock out further signals until this trade exits
                open_position_exit_bar = trade.exit_bar

        return BacktestResult(
            trades=trades,
            skipped_signals=skipped,
            bars_processed=len(df),
            signals_detected=signals_detected,
            start_timestamp=timestamps[0] if len(df) else None,
            end_timestamp=timestamps[-1] if len(df) else None,
            symbol=self.contract.symbol,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_inputs(self, df, high_col, low_col, open_col, close_col):
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("df must have a DatetimeIndex.")
        if df.index.tz is None:
            raise ValueError("df.index must be tz-aware.")
        for col in (high_col, low_col, open_col, close_col):
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

    def _should_skip(
        self,
        signal: PerfectConfluence,
        signal_ts: datetime,
        open_position_exit_bar: Optional[int],
        current_bar_idx: int,
        total_bars: int,
        skip_calendar: Optional[SkipCalendar],
    ) -> Optional[SkipReason]:
        """Determine whether a signal should be skipped and return the reason.
        Returns None if the signal should be traded.
        """
        # Rule 1: one trade at a time
        if open_position_exit_bar is not None:
            return SkipReason.POSITION_ALREADY_OPEN

        # Rule 2: skip calendar
        if skip_calendar is not None and not is_tradable_day(signal_ts, skip_calendar):
            return SkipReason.SKIP_CALENDAR_DATE

        # Rule 3: need at least a handful of forward bars to simulate the trade.
        # If we're at the very end of the dataset, skip.
        min_forward_bars = 2
        if current_bar_idx + min_forward_bars >= total_bars:
            return SkipReason.INSUFFICIENT_FORWARD_BARS

        return None

    def _execute_trade(
        self,
        signal: PerfectConfluence,
        signal_ts: datetime,
        df: pd.DataFrame,
        signal_bar_idx: int,
        high_col: str,
        low_col: str,
        open_col: str,
        close_col: str,
    ) -> Trade:
        """Open and simulate a trade from a confluence signal."""
        setup = setup_from_confluence(
            signal,
            contract=self.contract,
            signal_timestamp=signal_ts,
            qty=self.quantity,
            sl_usd=self.sl_usd,
            tp_usd=self.tp_usd,
            be_trigger_usd=self.be_trigger_usd,
        )

        # All bars AFTER the signal bar, available for trade management
        bars_after = df.iloc[signal_bar_idx + 1:].copy()

        return simulate_trade(
            setup=setup,
            bars_after=bars_after,
            high_col=high_col,
            low_col=low_col,
            open_col=open_col,
            close_col=close_col,
        )
