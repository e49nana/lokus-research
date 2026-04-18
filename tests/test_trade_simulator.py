"""Unit tests for src.execution.trade_simulator.

For each exit path (TP, SL, BE-then-scratch, time stop, end of data), we
test both LONG and SHORT directions on a hand-crafted bar sequence.

Conventions used to keep assertions readable:
  - Instrument: MES (tick_size=0.25, point_value=$5)
  - Qty: 5 micros
  - SL: $200 → 8 points
  - TP: $500 → 20 points
  - BE trigger: $150 → 6 points
"""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.utils.contracts import MES, MNQ, MYM
from src.execution.trade_simulator import (
    Direction,
    ExitReason,
    TradeSetup,
    Trade,
    simulate_trade,
    setup_from_confluence,
    COMMISSION_PER_CONTRACT_PER_SIDE,
    DEFAULT_QTY,
)


NY = ZoneInfo("America/New_York")


# ===========================================================================
# Helpers
# ===========================================================================

def _bars(starts_at: datetime, data: list[dict]) -> pd.DataFrame:
    """Build a bars DataFrame with a tz-aware 1-min DatetimeIndex.

    data is a list of dicts like [{'open':..., 'high':..., 'low':..., 'close':...}, ...]
    """
    idx = pd.DatetimeIndex(
        [starts_at + timedelta(minutes=15 * i) for i in range(len(data))],
        tz=NY,
    )
    return pd.DataFrame(data, index=idx)


def _long_setup(entry_close: float = 5000.0, contract=MES) -> TradeSetup:
    return TradeSetup(
        signal_bar=10,
        signal_timestamp=datetime(2026, 4, 15, 10, 0, tzinfo=NY),
        entry_close=entry_close,
        direction=Direction.LONG,
        contract=contract,
    )


def _short_setup(entry_close: float = 5000.0, contract=MES) -> TradeSetup:
    return TradeSetup(
        signal_bar=10,
        signal_timestamp=datetime(2026, 4, 15, 10, 0, tzinfo=NY),
        entry_close=entry_close,
        direction=Direction.SHORT,
        contract=contract,
    )


# ===========================================================================
# Entry prices & slippage
# ===========================================================================

class TestEntryPrice:

    def test_long_entry_slipped_up_one_tick(self):
        setup = _long_setup(entry_close=5000.00)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [{"open": 5000.25, "high": 5005.0, "low": 4999.0, "close": 5003.0}] * 3,
        )
        trade = simulate_trade(setup, bars)
        # 1 tick slippage against us for LONG entry → entry = 5000.00 + 0.25
        assert trade.entry_price == pytest.approx(5000.25)

    def test_short_entry_slipped_down_one_tick(self):
        setup = _short_setup(entry_close=5000.00)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [{"open": 4999.75, "high": 5005.0, "low": 4995.0, "close": 4997.0}] * 3,
        )
        trade = simulate_trade(setup, bars)
        # SHORT entry slippage moves price DOWN → entry = 5000 - 0.25
        assert trade.entry_price == pytest.approx(4999.75)


# ===========================================================================
# TP exits
# ===========================================================================

class TestTPExit:

    def test_long_tp_hit(self):
        # Entry at 5000.25 after slippage. TP = entry + 20 pts = 5020.25
        # Bar 1: high reaches 5021 → TP filled at 5020.25 (limit, no slip)
        setup = _long_setup(entry_close=5000.0)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 5001.0, "high": 5021.0, "low": 5000.5, "close": 5020.5},
            ],
        )
        trade = simulate_trade(setup, bars)

        assert trade.exit_reason == ExitReason.TP
        assert trade.exit_price == pytest.approx(5020.25)
        # Gross: (5020.25 - 5000.25) * $5 * 5 = 20 * 25 = $500
        assert trade.gross_pnl_usd == pytest.approx(500.0)
        # Commission: 2 * $1.11 * 5 = $11.10
        assert trade.commission_usd == pytest.approx(11.1)
        # Net: 500 - 11.10 = 488.90
        assert trade.net_pnl_usd == pytest.approx(488.9)

    def test_short_tp_hit(self):
        setup = _short_setup(entry_close=5000.0)
        # Entry after slip: 4999.75. TP = 4999.75 - 20 = 4979.75
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 4998.0, "high": 4999.0, "low": 4979.0, "close": 4980.0},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert trade.exit_reason == ExitReason.TP
        assert trade.exit_price == pytest.approx(4979.75)
        assert trade.gross_pnl_usd == pytest.approx(500.0)
        assert trade.net_pnl_usd == pytest.approx(488.9)


# ===========================================================================
# SL exits
# ===========================================================================

class TestSLExit:

    def test_long_sl_hit(self):
        # Entry 5000.25, SL = entry - 8 = 4992.25
        # After SL slippage (-1 tick for long): actual exit = 4992.00
        setup = _long_setup(entry_close=5000.0)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 4998.0, "high": 4999.0, "low": 4990.0, "close": 4991.0},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert trade.exit_reason == ExitReason.SL
        assert trade.exit_price == pytest.approx(4992.00)
        # Gross: (4992.00 - 5000.25) * $5 * 5 = -8.25 * 25 = -206.25
        assert trade.gross_pnl_usd == pytest.approx(-206.25)
        # Net: -206.25 - 11.10 = -217.35
        assert trade.net_pnl_usd == pytest.approx(-217.35)

    def test_short_sl_hit(self):
        setup = _short_setup(entry_close=5000.0)
        # Entry 4999.75. SL = 4999.75 + 8 = 5007.75. After slip: 5008.00.
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 5001.0, "high": 5009.0, "low": 5000.0, "close": 5008.5},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert trade.exit_reason == ExitReason.SL
        assert trade.exit_price == pytest.approx(5008.00)
        assert trade.gross_pnl_usd == pytest.approx(-206.25)
        assert trade.net_pnl_usd == pytest.approx(-217.35)


# ===========================================================================
# Intra-bar tie-breaker: SL first (pessimistic)
# ===========================================================================

class TestSLTPInSameBar:

    def test_long_sl_wins_over_tp(self):
        # Entry 5000.25. SL=4992.25, TP=5020.25. Bar has high=5025, low=4990
        # Both hit. SL must win per Q3 answer (a).
        setup = _long_setup(entry_close=5000.0)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 5000.5, "high": 5025.0, "low": 4990.0, "close": 5020.0},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert trade.exit_reason == ExitReason.SL
        assert trade.net_pnl_usd < 0

    def test_short_sl_wins_over_tp(self):
        setup = _short_setup(entry_close=5000.0)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 5000.0, "high": 5010.0, "low": 4978.0, "close": 4980.0},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert trade.exit_reason == ExitReason.SL
        assert trade.net_pnl_usd < 0


# ===========================================================================
# Break-even logic
# ===========================================================================

class TestBreakEven:

    def test_long_be_armed_then_scratch(self):
        # Entry 5000.25. BE trigger = entry + 6 = 5006.25.
        # SL initially at 4992.25, will be lifted to entry=5000.25 once BE
        # triggered.
        # Bar 1: reaches 5007 but comes back to 4995 close. Should arm BE
        # (high=5007 >= 5006.25) then, WAIT: we check SL/TP BEFORE BE.
        # If bar_low=4995 <= sl=4992.25? No, 4995 > 4992.25. So not SL.
        # If bar_high=5007 >= tp=5020.25? No. So no exit this bar.
        # But the bar DOES trigger BE (high >= 5006.25). After BE: SL = 5000.25.
        # Bar 2: price drops. low=4995 < 5000.25 → exit at BE price (5000.25)
        # minus 1 tick slippage = 5000.00
        setup = _long_setup(entry_close=5000.0)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 5001.0, "high": 5007.0, "low": 5000.5, "close": 5005.0},
                {"open": 5004.0, "high": 5005.0, "low": 4995.0, "close": 4998.0},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert trade.be_armed
        assert trade.exit_reason == ExitReason.BREAK_EVEN
        # Exit price: entry 5000.25 - 1 tick slip = 5000.00
        assert trade.exit_price == pytest.approx(5000.00)
        # Gross: (5000.00 - 5000.25) * 5 * 5 = -0.25 * 25 = -6.25
        assert trade.gross_pnl_usd == pytest.approx(-6.25)
        # Net: -6.25 - 11.10 = -17.35 (near break-even after fees)
        assert trade.net_pnl_usd == pytest.approx(-17.35)

    def test_be_not_armed_if_never_triggered(self):
        # Bar never reaches BE trigger. be_armed stays False.
        setup = _long_setup(entry_close=5000.0)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 5001.0, "high": 5002.0, "low": 4995.0, "close": 4998.0},
                {"open": 4998.0, "high": 4999.0, "low": 4990.0, "close": 4991.0},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert not trade.be_armed
        assert trade.exit_reason == ExitReason.SL

    def test_be_armed_then_tp_still_hits(self):
        # BE armed, then TP reached without touching BE-lifted SL.
        # Should exit at TP, not BE.
        setup = _long_setup(entry_close=5000.0)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 5001.0, "high": 5007.0, "low": 5001.0, "close": 5006.5},  # BE arm
                {"open": 5007.0, "high": 5025.0, "low": 5002.0, "close": 5024.0},  # TP hit
            ],
        )
        trade = simulate_trade(setup, bars)
        # BE was armed on bar 1; bar 2 hits TP (5020.25). low=5002 > 5000.25 so
        # no BE-SL hit. TP wins.
        assert trade.be_armed
        assert trade.exit_reason == ExitReason.TP


# ===========================================================================
# Time stop
# ===========================================================================

class TestTimeStop:

    def test_time_stop_forces_exit_at_1555(self):
        # Entry at 15:40, bar at 15:55 → time stop
        entry_time = datetime(2026, 4, 15, 15, 40, tzinfo=NY)
        setup = TradeSetup(
            signal_bar=10,
            signal_timestamp=entry_time,
            entry_close=5000.0,
            direction=Direction.LONG,
            contract=MES,
        )
        # Next bar is 15:55 (= flat time)
        bars_index = pd.DatetimeIndex(
            [entry_time + timedelta(minutes=15)], tz=NY
        )
        bars = pd.DataFrame(
            {"open": [5003.0], "high": [5005.0], "low": [5001.0], "close": [5004.0]},
            index=bars_index,
        )
        trade = simulate_trade(setup, bars)
        assert trade.exit_reason == ExitReason.TIME_STOP
        # Exit at bar open (5003.0) minus 1 tick slippage = 5002.75
        assert trade.exit_price == pytest.approx(5002.75)


# ===========================================================================
# End of data
# ===========================================================================

class TestEndOfData:

    def test_runs_out_of_bars_without_sl_tp(self):
        # Bar doesn't trigger anything; only one bar available
        setup = _long_setup(entry_close=5000.0)
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 5001.0, "high": 5005.0, "low": 4995.0, "close": 5003.0},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert trade.exit_reason == ExitReason.END_OF_DATA
        # Exit at last close
        assert trade.exit_price == pytest.approx(5003.0)


# ===========================================================================
# Different instruments
# ===========================================================================

class TestInstrumentDifferences:

    def test_mnq_tp_distance_is_50_points(self):
        # MNQ: $500 TP / ($2/pt * 5) = 50 pts
        setup = _long_setup(entry_close=15000.0, contract=MNQ)
        # Entry 15000.25 after slip. TP = 15050.25.
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 15001.0, "high": 15051.0, "low": 15000.0, "close": 15050.5},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert trade.exit_reason == ExitReason.TP
        assert trade.net_pnl_usd == pytest.approx(488.9)

    def test_mym_tp_distance_is_200_points(self):
        # MYM: $500 TP / ($0.5/pt * 5) = 200 pts. tick_size=1.0.
        setup = _long_setup(entry_close=38000.0, contract=MYM)
        # Entry 38001 after 1-tick slip. TP = 38201.
        bars = _bars(
            setup.signal_timestamp + timedelta(minutes=15),
            [
                {"open": 38010.0, "high": 38202.0, "low": 38000.0, "close": 38200.0},
            ],
        )
        trade = simulate_trade(setup, bars)
        assert trade.exit_reason == ExitReason.TP
        # Commission on MYM: 2 * $1.11 * 5 = $11.10 (same as other instruments)
        assert trade.net_pnl_usd == pytest.approx(488.9)


# ===========================================================================
# setup_from_confluence helper
# ===========================================================================

class TestSetupFromConfluence:

    def test_bullish_confluence_to_long_setup(self):
        from src.signals.confluence import PerfectConfluence, ConfluenceDirection

        sig = PerfectConfluence(
            bar_index=42,
            direction=ConfluenceDirection.BULLISH,
            msb_bar=40, bos_bar=41, touch_bar=42,
            ob_top=5005.0, ob_bottom=5003.0, trigger_close=5001.0,
        )
        ts = datetime(2026, 4, 15, 10, 30, tzinfo=NY)
        setup = setup_from_confluence(sig, MES, signal_timestamp=ts)

        assert setup.direction == Direction.LONG
        assert setup.signal_bar == 42
        assert setup.entry_close == 5001.0
        assert setup.quantity == 5

    def test_bearish_confluence_to_short_setup(self):
        from src.signals.confluence import PerfectConfluence, ConfluenceDirection

        sig = PerfectConfluence(
            bar_index=42,
            direction=ConfluenceDirection.BEARISH,
            msb_bar=40, bos_bar=41, touch_bar=42,
            ob_top=5005.0, ob_bottom=5003.0, trigger_close=5001.0,
        )
        ts = datetime(2026, 4, 15, 10, 30, tzinfo=NY)
        setup = setup_from_confluence(sig, MES, signal_timestamp=ts)

        assert setup.direction == Direction.SHORT


# ===========================================================================
# Validation
# ===========================================================================

class TestValidation:

    def test_empty_bars_raises(self):
        setup = _long_setup()
        empty = pd.DataFrame(
            {"open": [], "high": [], "low": [], "close": []},
            index=pd.DatetimeIndex([], tz=NY),
        )
        with pytest.raises(ValueError, match="empty"):
            simulate_trade(setup, empty)

    def test_naive_index_raises(self):
        setup = _long_setup()
        naive = pd.DataFrame(
            {"open": [5001.0], "high": [5005.0], "low": [4999.0], "close": [5003.0]},
            index=pd.DatetimeIndex(["2026-04-15 10:15"]),  # no tz
        )
        with pytest.raises(ValueError, match="tz-aware"):
            simulate_trade(setup, naive)
