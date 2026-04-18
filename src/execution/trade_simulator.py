"""
Trade simulator for Lokus v1 Phase 1a.

Takes a Perfect Confluence signal and the subsequent OHLC bars, returns a
completed Trade with realistic PnL after commissions and slippage.

Execution spec (from Phase 1a, locked by user answers):
  - Entry            : close of the signal bar + 1 tick slippage against us
  - SL               : $200 loss distance; placed as stop-market, 1 tick slip
  - TP               : $500 gain distance; placed as limit, 0 tick slip
  - Break-even       : when unrealized PnL reaches +$150, SL is lifted to
                       entry price. Any subsequent touch of entry then
                       closes the trade at scratch (PnL ≈ $0).
  - Time stop        : 15:55 ET forces a market close at open of the 15:56
                       ET bar (or next available bar).
  - Intra-bar tie    : if SL and TP are both inside a bar's [low, high] range,
                       SL is considered touched first (pessimistic).
  - Commissions      : $0.74 broker + $0.37 exchange per contract per side.
                       On 5 micros round-trip: ~$11.10.
  - Qty              : 5 micros.

This module does not orchestrate "one trade at a time". It simulates a
single trade from entry signal to exit. The orchestration is the backtest
engine's job (step 9).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.utils.contracts import ContractSpec
from src.utils.time_utils import is_past_flat_time, NY_TZ


# ---------------------------------------------------------------------------
# Constants locked by Phase 1a spec
# ---------------------------------------------------------------------------

DEFAULT_QTY = 5                          # micros per trade
DEFAULT_SL_USD = 200.0
DEFAULT_TP_USD = 500.0
DEFAULT_BE_TRIGGER_USD = 150.0

# Commissions per contract per side
BROKER_COMMISSION_USD = 0.74
EXCHANGE_FEE_USD = 0.37
COMMISSION_PER_CONTRACT_PER_SIDE = BROKER_COMMISSION_USD + EXCHANGE_FEE_USD

# Slippage in ticks
ENTRY_SLIPPAGE_TICKS = 1
SL_SLIPPAGE_TICKS = 1
TP_SLIPPAGE_TICKS = 0                   # TP is a limit order


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Direction(str, Enum):
    LONG = "long"
    SHORT = "short"

    @property
    def sign(self) -> int:
        return 1 if self == Direction.LONG else -1


class ExitReason(str, Enum):
    TP = "tp"
    SL = "sl"
    BREAK_EVEN = "break_even"
    TIME_STOP = "time_stop"
    END_OF_DATA = "end_of_data"      # ran out of bars before a real exit


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class TradeSetup:
    """Everything needed to open a trade from a signal.

    Produced by the caller (confluence detector + sizing rules) and passed
    to simulate_trade(). Keeping this as its own type makes the simulator
    signature clean.
    """
    signal_bar: int
    signal_timestamp: datetime
    entry_close: float                   # close of the signal bar
    direction: Direction
    contract: ContractSpec
    quantity: int = DEFAULT_QTY
    sl_usd: float = DEFAULT_SL_USD
    tp_usd: float = DEFAULT_TP_USD
    be_trigger_usd: float = DEFAULT_BE_TRIGGER_USD


@dataclass
class Trade:
    """Result of a simulated trade."""
    # Setup info (copied from TradeSetup for convenience)
    signal_bar: int
    entry_bar: int                       # bar at which position was actually opened
    exit_bar: int
    direction: Direction
    quantity: int
    symbol: str

    # Prices
    entry_price: float                   # after entry slippage
    sl_price_initial: float
    tp_price: float
    be_trigger_price: float
    exit_price: float                    # after exit slippage

    # Flags
    be_armed: bool                       # True if BE trigger was hit before exit

    # Reason and timing
    exit_reason: ExitReason
    entry_timestamp: datetime
    exit_timestamp: datetime
    duration_minutes: int

    # PnL
    gross_pnl_usd: float                 # pre-commission, pre-entry-slippage
    slippage_cost_usd: float             # total slippage cost on entry + exit
    commission_usd: float                # round-trip commission
    net_pnl_usd: float                   # final USD P&L

    @property
    def pnl_r(self) -> float:
        """PnL expressed in units of initial risk R.
        R = SL distance in USD (positive magnitude).
        """
        # Initial risk = abs(entry - SL) * point_value * qty
        # But simpler: risk was set to sl_usd by construction.
        # This is the setup's sl_usd, which we don't carry explicitly.
        # Re-derive from prices to be safe.
        # (Unused for now — placeholder)
        return self.net_pnl_usd  # caller may compute /R externally


# ---------------------------------------------------------------------------
# Core simulator
# ---------------------------------------------------------------------------

def simulate_trade(
    setup: TradeSetup,
    bars_after: pd.DataFrame,
    high_col: str = "high",
    low_col: str = "low",
    open_col: str = "open",
    close_col: str = "close",
    timestamp_col: Optional[str] = None,
) -> Trade:
    """Simulate a single trade from setup through exit.

    Args:
        setup: The TradeSetup describing what to open.
        bars_after: DataFrame of bars STRICTLY AFTER the signal bar, sorted
            ascending in time. Index 0 is the first bar where the entry and
            subsequent management happens.
            Must contain open/high/low/close columns.
            Timestamps are read from timestamp_col or from the index if it
            is a tz-aware DatetimeIndex.
        high_col, low_col, open_col, close_col: column names.
        timestamp_col: optional; if None, we use bars_after.index if it's a
            tz-aware DatetimeIndex.

    Returns:
        Trade with all fields populated.

    Raises:
        ValueError: bars_after is empty, or no tz-aware timestamp available.
    """
    if len(bars_after) == 0:
        raise ValueError(
            "bars_after is empty — cannot simulate a trade with no subsequent bars."
        )

    # Resolve timestamp column
    if timestamp_col is not None:
        timestamps = list(bars_after[timestamp_col])
    else:
        if not isinstance(bars_after.index, pd.DatetimeIndex):
            raise ValueError(
                "bars_after must have a tz-aware DatetimeIndex or you must "
                "pass timestamp_col."
            )
        if bars_after.index.tz is None:
            raise ValueError("bars_after.index must be tz-aware.")
        timestamps = list(bars_after.index.to_pydatetime())

    # Derive prices from setup
    contract = setup.contract
    qty = setup.quantity
    sign = setup.direction.sign

    # Entry slippage: 1 tick against us
    entry_slip = ENTRY_SLIPPAGE_TICKS * contract.tick_size * sign
    entry_price = contract.round_to_tick(setup.entry_close + entry_slip)

    # SL / TP / BE distances in points
    sl_pts = contract.dollars_to_points(setup.sl_usd, qty)
    tp_pts = contract.dollars_to_points(setup.tp_usd, qty)
    be_pts = contract.dollars_to_points(setup.be_trigger_usd, qty)

    # Initial SL/TP/BE prices
    sl_price_initial = contract.round_to_tick(entry_price - sign * sl_pts)
    tp_price = contract.round_to_tick(entry_price + sign * tp_pts)
    be_trigger_price = contract.round_to_tick(entry_price + sign * be_pts)

    # The entry bar index in the caller's sequence is setup.signal_bar + 1;
    # in bars_after it is index 0. But the trade is "opened" on the signal bar
    # close — so entry_bar in the original frame is setup.signal_bar.
    # entry_bar here is recorded as setup.signal_bar for clarity.
    entry_bar = setup.signal_bar
    entry_timestamp = setup.signal_timestamp

    highs = bars_after[high_col].to_numpy()
    lows = bars_after[low_col].to_numpy()
    opens = bars_after[open_col].to_numpy()
    closes = bars_after[close_col].to_numpy()

    # Walking state
    current_sl = sl_price_initial
    be_armed = False
    exit_reason: Optional[ExitReason] = None
    exit_price: Optional[float] = None
    exit_bar_offset: Optional[int] = None

    for j in range(len(bars_after)):
        bar_high = highs[j]
        bar_low = lows[j]
        bar_open = opens[j]
        bar_ts = timestamps[j]

        # -- Time stop check FIRST —------------------------------------
        # If this bar is at/past flat time, force exit at its open.
        if is_past_flat_time(bar_ts):
            exit_reason = ExitReason.TIME_STOP
            exit_price = bar_open
            # 1 tick slippage on the market exit
            exit_price = contract.round_to_tick(exit_price - sign * SL_SLIPPAGE_TICKS * contract.tick_size)
            exit_bar_offset = j
            break

        # -- SL / TP intra-bar logic -----------------------------------
        # Determine if TP and/or SL were touched inside this bar's range.
        if setup.direction == Direction.LONG:
            tp_hit = bar_high >= tp_price
            sl_hit = bar_low <= current_sl
        else:  # SHORT
            tp_hit = bar_low <= tp_price
            sl_hit = bar_high >= current_sl

        if tp_hit and sl_hit:
            # Pessimistic: SL first per Q3 answer
            exit_reason = ExitReason.SL if not be_armed else ExitReason.BREAK_EVEN
            exit_price = current_sl - sign * SL_SLIPPAGE_TICKS * contract.tick_size
            exit_price = contract.round_to_tick(exit_price)
            exit_bar_offset = j
            break

        if sl_hit:
            exit_reason = ExitReason.SL if not be_armed else ExitReason.BREAK_EVEN
            exit_price = current_sl - sign * SL_SLIPPAGE_TICKS * contract.tick_size
            exit_price = contract.round_to_tick(exit_price)
            exit_bar_offset = j
            break

        if tp_hit:
            exit_reason = ExitReason.TP
            exit_price = tp_price  # 0 tick slippage on limit fill
            exit_bar_offset = j
            break

        # -- BE arming check (after SL/TP checks so we don't arm on the
        #    same bar we'd exit on) ------------------------------------
        if not be_armed:
            if setup.direction == Direction.LONG:
                be_hit = bar_high >= be_trigger_price
            else:
                be_hit = bar_low <= be_trigger_price
            if be_hit:
                be_armed = True
                current_sl = entry_price   # lift SL to entry for break-even

    # If we ran out of bars without exiting
    if exit_reason is None:
        exit_reason = ExitReason.END_OF_DATA
        exit_price = closes[-1]
        exit_bar_offset = len(bars_after) - 1

    exit_timestamp = timestamps[exit_bar_offset]
    exit_bar = entry_bar + 1 + exit_bar_offset
    duration_minutes = int((exit_timestamp - entry_timestamp).total_seconds() / 60)

    # -- P&L accounting ------------------------------------------------
    # Gross = points moved * point_value * qty, signed by direction
    points_moved = (exit_price - entry_price) * sign
    gross_pnl = points_moved * contract.point_value_usd * qty

    # Commission: round-trip
    commission = 2 * COMMISSION_PER_CONTRACT_PER_SIDE * qty

    # Slippage cost: already baked into entry_price and exit_price above.
    # For reporting, compute how much the slippage cost us.
    entry_theoretical = setup.entry_close
    exit_theoretical = _theoretical_exit_price(
        exit_reason, tp_price, current_sl, closes[-1], bar_open=opens[exit_bar_offset],
    )
    slippage_cost_usd = (
        abs(entry_price - entry_theoretical) * contract.point_value_usd * qty
        + abs(exit_price - exit_theoretical) * contract.point_value_usd * qty
    )

    net_pnl = gross_pnl - commission

    return Trade(
        signal_bar=setup.signal_bar,
        entry_bar=entry_bar,
        exit_bar=exit_bar,
        direction=setup.direction,
        quantity=qty,
        symbol=contract.symbol,
        entry_price=entry_price,
        sl_price_initial=sl_price_initial,
        tp_price=tp_price,
        be_trigger_price=be_trigger_price,
        exit_price=exit_price,
        be_armed=be_armed,
        exit_reason=exit_reason,
        entry_timestamp=entry_timestamp,
        exit_timestamp=exit_timestamp,
        duration_minutes=duration_minutes,
        gross_pnl_usd=gross_pnl,
        slippage_cost_usd=slippage_cost_usd,
        commission_usd=commission,
        net_pnl_usd=net_pnl,
    )


def _theoretical_exit_price(
    exit_reason: ExitReason,
    tp_price: float,
    current_sl: float,
    last_close: float,
    bar_open: float,
) -> float:
    """Price we would have exited at with zero slippage, for reporting."""
    if exit_reason == ExitReason.TP:
        return tp_price
    if exit_reason in (ExitReason.SL, ExitReason.BREAK_EVEN):
        return current_sl
    if exit_reason == ExitReason.TIME_STOP:
        return bar_open
    if exit_reason == ExitReason.END_OF_DATA:
        return last_close
    raise ValueError(f"Unknown exit_reason: {exit_reason}")


# ---------------------------------------------------------------------------
# Helper: build a TradeSetup from a PerfectConfluence signal
# ---------------------------------------------------------------------------

def setup_from_confluence(
    confluence,
    contract: ContractSpec,
    signal_timestamp: datetime,
    qty: int = DEFAULT_QTY,
    sl_usd: float = DEFAULT_SL_USD,
    tp_usd: float = DEFAULT_TP_USD,
    be_trigger_usd: float = DEFAULT_BE_TRIGGER_USD,
) -> TradeSetup:
    """Convenience: build a TradeSetup from a PerfectConfluence signal.

    Maps the confluence direction (bullish/bearish) to Long/Short and
    uses the trigger_close from the confluence as the entry reference.
    """
    from src.signals.confluence import ConfluenceDirection

    direction = (
        Direction.LONG if confluence.direction == ConfluenceDirection.BULLISH
        else Direction.SHORT
    )
    return TradeSetup(
        signal_bar=confluence.bar_index,
        signal_timestamp=signal_timestamp,
        entry_close=confluence.trigger_close,
        direction=direction,
        contract=contract,
        quantity=qty,
        sl_usd=sl_usd,
        tp_usd=tp_usd,
        be_trigger_usd=be_trigger_usd,
    )
