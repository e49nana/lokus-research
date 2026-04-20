"""
TORB backtest engine for Lokus Phase 2a.

Orchestrates TORB signal detection + execution with:
  - SL distance = ATR(14, M15) × sl_atr_mult (default 1.5), dynamic per trade
  - No TP (Wang 2019 style, time-stop only)
  - No break-even logic (reduces rule surface for replication)
  - Exit at 15:30 ET force_flat (Phase 1a convention for propfirm safety)
  - Max 1 position at a time
  - Same commission / slippage conventions as Phase 1a trade_simulator

Reuses:
  - Trade, Direction, ExitReason dataclasses from src.execution.trade_simulator
  - ContractSpec from src.utils.contracts
  - ATR utilities from src.utils.atr
  - TORBSignal detector from src.signals.torb

Does NOT reuse the Phase 1a BacktestEngine directly because:
  - Phase 1a engine assumes fixed $ SL / $ TP / BE from Contract config
  - TORB needs per-trade ATR-scaled SL, no TP, no BE
  - Keeping engines separate preserves Phase 1a integrity (tagged v0.1.0)

Usage
-----
    from src.utils.contracts import MES
    from src.backtest.engine_torb import TORBBacktestEngine

    engine = TORBBacktestEngine(
        contract=MES,
        sl_atr_mult=1.5,
        atr_period=14,
    )
    result = engine.run(df_m1, atr_series_m15)
    print(result.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time
from enum import Enum
from typing import List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.execution.trade_simulator import (
    Trade,
    Direction,
    ExitReason,
    DEFAULT_QTY,
    COMMISSION_PER_CONTRACT_PER_SIDE,
    ENTRY_SLIPPAGE_TICKS,
    SL_SLIPPAGE_TICKS,
)
from src.signals.torb import (
    TORBSignal,
    TORBDirection,
    detect_torb_signals,
)
from src.utils.atr import atr_at_timestamp
from src.utils.contracts import ContractSpec


NY_TZ = ZoneInfo("America/New_York")


# ---------------------------------------------------------------------------
# Skip reasons (for audit)
# ---------------------------------------------------------------------------

class SkipReason(str, Enum):
    ATR_UNAVAILABLE = "atr_unavailable"       # no ATR value computed yet
    POSITION_ALREADY_OPEN = "position_already_open"
    INSUFFICIENT_FORWARD_BARS = "insufficient_forward_bars"
    PAST_CUTOFF_AT_SIGNAL = "past_cutoff_at_signal"  # signal after 15:30 ET


@dataclass
class SkippedSignal:
    bar_index: int
    timestamp: pd.Timestamp
    direction: TORBDirection
    reason: SkipReason


# ---------------------------------------------------------------------------
# Result bundle (compatible with Phase 1a BacktestResult interface)
# ---------------------------------------------------------------------------

@dataclass
class TORBBacktestResult:
    """Bundle produced by TORBBacktestEngine.run().

    API mirrors BacktestResult for ease of downstream reuse
    (trades_df, n_trades, summary).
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
        counts: dict[str, int] = {}
        for s in self.skipped_signals:
            counts[s.reason.value] = counts.get(s.reason.value, 0) + 1
        return counts

    def trades_df(self) -> pd.DataFrame:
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
        n = self.n_trades
        if n == 0:
            return (
                f"TORBBacktestResult [{self.symbol}]: "
                f"{self.bars_processed} bars, {self.signals_detected} signals, "
                f"0 trades. Skipped: {self.skipped_breakdown()}"
            )
        df = self.trades_df()
        total = df["net_pnl_usd"].sum()
        winners = (df["net_pnl_usd"] > 0).sum()
        losers = (df["net_pnl_usd"] < 0).sum()
        scratches = n - winners - losers
        wr = winners / n if n else 0.0
        avg_w = df.loc[df["net_pnl_usd"] > 0, "net_pnl_usd"].mean() if winners else 0.0
        avg_l = df.loc[df["net_pnl_usd"] < 0, "net_pnl_usd"].mean() if losers else 0.0
        exits = df["exit_reason"].value_counts().to_dict()
        return "\n".join([
            f"TORBBacktestResult [{self.symbol}]",
            f"  Period         : {self.start_timestamp} → {self.end_timestamp}",
            f"  Bars           : {self.bars_processed}",
            f"  Signals        : {self.signals_detected} detected, "
            f"{self.n_skipped} skipped, {n} traded",
            f"  Skip breakdown : {self.skipped_breakdown()}",
            f"  Trades         : {n} ({winners}W / {losers}L / {scratches}S)",
            f"  Win rate       : {wr:.1%}",
            f"  Avg win / loss : ${avg_w:,.2f} / ${avg_l:,.2f}",
            f"  Total net P&L  : ${total:,.2f}",
            f"  Exit reasons   : {exits}",
        ])


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

@dataclass
class TORBBacktestEngine:
    """TORB backtest orchestrator with ATR-based dynamic SL.

    Parameters
    ----------
    contract : ContractSpec
    probe_time_minutes : passed to detect_torb_signals (default 1, Wang optimal US)
    sl_atr_mult : SL distance = ATR × this (default 1.5, Crabel classique)
    force_flat_hour, force_flat_minute : EOD exit cutoff (default 15:30 ET)
    quantity : contracts per trade (default 5 micros, Phase 1a cohérent)
    """
    contract: ContractSpec
    probe_time_minutes: int = 1
    sl_atr_mult: float = 1.5
    force_flat_hour: int = 15
    force_flat_minute: int = 30
    quantity: int = DEFAULT_QTY

    def run(
        self,
        df_m1: pd.DataFrame,
        atr_series: pd.Series,
        high_col: str = "high",
        low_col: str = "low",
        open_col: str = "open",
        close_col: str = "close",
    ) -> TORBBacktestResult:
        """Run TORB backtest over a prepared M1 OHLCV frame.

        Parameters
        ----------
        df_m1 : tz-aware DatetimeIndex, columns open/high/low/close/volume.
        atr_series : tz-aware Series of ATR values — typically computed on
                     M15 resampled data. Used at signal timestamp to size SL.
        """
        self._validate(df_m1, atr_series, high_col, low_col, open_col, close_col)

        # 1. Detect TORB signals
        signals = detect_torb_signals(
            df_m1,
            probe_time_minutes=self.probe_time_minutes,
            monitoring_cutoff_hour=self.force_flat_hour,
            monitoring_cutoff_minute=self.force_flat_minute,
        )

        trades: List[Trade] = []
        skipped: List[SkippedSignal] = []
        n_detected = len(signals)

        # Precompute arrays for fast inner loop
        highs = df_m1[high_col].to_numpy()
        lows = df_m1[low_col].to_numpy()
        opens = df_m1[open_col].to_numpy()
        closes = df_m1[close_col].to_numpy()
        timestamps = list(df_m1.index)
        n_bars = len(df_m1)

        # "Max 1 position" gate
        open_exit_bar: Optional[int] = None

        for sig in signals:
            i = sig.bar_index

            # Release the lock if past exit of previous trade
            if open_exit_bar is not None and i > open_exit_bar:
                open_exit_bar = None

            # Skip: position already open
            if open_exit_bar is not None:
                skipped.append(SkippedSignal(
                    bar_index=i, timestamp=sig.timestamp,
                    direction=sig.direction,
                    reason=SkipReason.POSITION_ALREADY_OPEN,
                ))
                continue

            # Skip: need at least some forward bars
            if i + 2 >= n_bars:
                skipped.append(SkippedSignal(
                    bar_index=i, timestamp=sig.timestamp,
                    direction=sig.direction,
                    reason=SkipReason.INSUFFICIENT_FORWARD_BARS,
                ))
                continue

            # Skip: ATR not available at signal time
            atr_val = atr_at_timestamp(atr_series, sig.timestamp)
            if np.isnan(atr_val) or atr_val <= 0:
                skipped.append(SkippedSignal(
                    bar_index=i, timestamp=sig.timestamp,
                    direction=sig.direction,
                    reason=SkipReason.ATR_UNAVAILABLE,
                ))
                continue

            # Skip: signal is past cutoff (shouldn't happen because detector
            # already filters, but defensive)
            ny_ts = sig.timestamp.tz_convert(NY_TZ) if sig.timestamp.tzinfo else sig.timestamp
            cutoff = time(self.force_flat_hour, self.force_flat_minute)
            if ny_ts.time() >= cutoff:
                skipped.append(SkippedSignal(
                    bar_index=i, timestamp=sig.timestamp,
                    direction=sig.direction,
                    reason=SkipReason.PAST_CUTOFF_AT_SIGNAL,
                ))
                continue

            # Execute the trade
            trade = self._execute_trade(
                sig=sig,
                atr_val=atr_val,
                df_m1=df_m1,
                highs=highs, lows=lows,
                opens=opens, closes=closes,
                timestamps=timestamps,
            )
            trades.append(trade)
            open_exit_bar = trade.exit_bar

        return TORBBacktestResult(
            trades=trades,
            skipped_signals=skipped,
            bars_processed=n_bars,
            signals_detected=n_detected,
            start_timestamp=timestamps[0] if n_bars else None,
            end_timestamp=timestamps[-1] if n_bars else None,
            symbol=self.contract.symbol,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate(self, df, atr, hc, lc, oc, cc):
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("df must have a DatetimeIndex")
        if df.index.tz is None:
            raise ValueError("df.index must be tz-aware")
        for col in (hc, lc, oc, cc):
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")
        if not isinstance(atr.index, pd.DatetimeIndex):
            raise ValueError("atr_series must have a DatetimeIndex")
        if atr.index.tz is None:
            raise ValueError("atr_series.index must be tz-aware")

    def _execute_trade(
        self,
        sig: TORBSignal,
        atr_val: float,
        df_m1: pd.DataFrame,
        highs: np.ndarray,
        lows: np.ndarray,
        opens: np.ndarray,
        closes: np.ndarray,
        timestamps: list,
    ) -> Trade:
        """Simulate trade from TORB signal using ATR-scaled SL, no TP."""
        contract = self.contract
        qty = self.quantity
        sign = 1 if sig.direction == TORBDirection.LONG else -1
        direction = Direction.LONG if sig.direction == TORBDirection.LONG else Direction.SHORT

        signal_bar_idx = sig.bar_index
        entry_close = closes[signal_bar_idx]

        # Entry slippage: 1 tick against us
        entry_slip = ENTRY_SLIPPAGE_TICKS * contract.tick_size * sign
        entry_price = contract.round_to_tick(entry_close + entry_slip)

        # SL distance = ATR × mult (ATR is in price points)
        sl_points = atr_val * self.sl_atr_mult
        sl_price_initial = contract.round_to_tick(entry_price - sign * sl_points)

        # No TP, no BE for TORB
        tp_price = float("nan")
        be_trigger_price = float("nan")

        entry_bar = signal_bar_idx
        entry_timestamp = sig.timestamp

        # Walk forward bars AFTER signal bar
        exit_bar_offset: Optional[int] = None
        exit_reason: Optional[ExitReason] = None
        exit_price: Optional[float] = None

        n_bars = len(df_m1)
        cutoff = time(self.force_flat_hour, self.force_flat_minute)

        for j_rel in range(1, n_bars - signal_bar_idx):
            j_abs = signal_bar_idx + j_rel

            bar_high = highs[j_abs]
            bar_low = lows[j_abs]
            bar_open = opens[j_abs]
            bar_ts = timestamps[j_abs]

            # Time stop: if bar timestamp ≥ 15:30 ET → exit at bar open
            ny_ts = bar_ts.tz_convert(NY_TZ) if bar_ts.tzinfo else bar_ts
            if ny_ts.time() >= cutoff:
                exit_reason = ExitReason.TIME_STOP
                raw = bar_open - sign * SL_SLIPPAGE_TICKS * contract.tick_size
                exit_price = contract.round_to_tick(raw)
                exit_bar_offset = j_rel
                break

            # SL check intra-bar
            if direction == Direction.LONG:
                sl_hit = bar_low <= sl_price_initial
            else:
                sl_hit = bar_high >= sl_price_initial

            if sl_hit:
                exit_reason = ExitReason.SL
                raw = sl_price_initial - sign * SL_SLIPPAGE_TICKS * contract.tick_size
                exit_price = contract.round_to_tick(raw)
                exit_bar_offset = j_rel
                break

        # If we ran out of bars without hitting SL or cutoff
        if exit_bar_offset is None:
            exit_reason = ExitReason.END_OF_DATA
            last_idx = n_bars - 1
            raw = closes[last_idx] - sign * SL_SLIPPAGE_TICKS * contract.tick_size
            exit_price = contract.round_to_tick(raw)
            exit_bar_offset = (n_bars - 1) - signal_bar_idx

        exit_bar = signal_bar_idx + exit_bar_offset
        exit_timestamp = timestamps[exit_bar]

        # Duration in minutes
        duration = (exit_timestamp - entry_timestamp).total_seconds() / 60.0

        # PnL decomposition
        # Gross PnL = (exit - entry) * sign * point_value * qty
        price_move = (exit_price - entry_price) * sign
        gross_pnl = price_move * contract.point_value_usd * qty

        # Slippage cost = 2 slippages × 1 tick × tick_value × qty
        # (entry 1 tick + exit 1 tick for both TIME_STOP and SL)
        slippage_ticks = ENTRY_SLIPPAGE_TICKS + SL_SLIPPAGE_TICKS
        slippage_cost = slippage_ticks * contract.tick_value_usd * qty

        # Commission: round-trip
        commission = 2 * qty * COMMISSION_PER_CONTRACT_PER_SIDE

        # Net = gross - (we don't double count slippage because it's already
        # baked into entry_price and exit_price). Commission is the only
        # additional subtraction.
        net_pnl = gross_pnl - commission

        return Trade(
            signal_bar=signal_bar_idx,
            entry_bar=entry_bar,
            exit_bar=exit_bar,
            direction=direction,
            quantity=qty,
            symbol=contract.symbol,
            entry_price=entry_price,
            sl_price_initial=sl_price_initial,
            tp_price=tp_price,
            be_trigger_price=be_trigger_price,
            exit_price=exit_price,
            be_armed=False,
            exit_reason=exit_reason,
            entry_timestamp=entry_timestamp,
            exit_timestamp=exit_timestamp,
            duration_minutes=int(duration),
            gross_pnl_usd=float(gross_pnl),
            slippage_cost_usd=float(slippage_cost),
            commission_usd=float(commission),
            net_pnl_usd=float(net_pnl),
        )
