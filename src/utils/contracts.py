"""
Contract specifications for CME micro futures.

All numbers verified against CME specs as of April 2026:
  - Micro E-mini S&P 500 (MES)
  - Micro E-mini Nasdaq-100 (MNQ)
  - Micro E-mini Dow (MYM)

Sources :
  - https://www.cmegroup.com/markets/equities/sp/e-mini-sandp500.contractSpecs.html
  - https://www.cmegroup.com/markets/equities/nasdaq/e-mini-nasdaq-100.contractSpecs.html
  - https://www.cmegroup.com/markets/equities/dow-jones/e-mini-dow.contractSpecs.html

The spec object is a frozen dataclass: mutating it raises at runtime.
This prevents accidental modification during a backtest run.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ContractSpec:
    """Immutable specification of a single futures contract.

    Attributes:
        symbol: short identifier, e.g. "MES".
        name: human-readable name.
        tick_size: minimum price increment in price points.
            MES/MNQ: 0.25 pt ; MYM: 1.00 pt.
        tick_value_usd: USD value of one tick for ONE contract.
            MES: $1.25, MNQ: $0.50, MYM: $0.50.
        exchange: CME venue (CME, GLOBEX, etc.). For info only.
    """
    symbol: str
    name: str
    tick_size: float
    tick_value_usd: float
    exchange: str

    @property
    def point_value_usd(self) -> float:
        """USD value of ONE POINT of price movement for ONE contract.

        Example: MES has tick_size=0.25 and tick_value=$1.25,
        so one full point = 4 ticks = $5.00.
        """
        return self.tick_value_usd / self.tick_size

    def dollars_to_points(self, dollars: float, num_contracts: int) -> float:
        """Convert a dollar amount to the equivalent price-point distance,
        given a number of contracts.

        Example: on MNQ, $200 with 5 contracts =
          $200 / ($2/pt * 5 contracts) = 20 points.

        Raises:
            ValueError: if num_contracts <= 0.
        """
        if num_contracts <= 0:
            raise ValueError(f"num_contracts must be > 0, got {num_contracts}")
        return dollars / (self.point_value_usd * num_contracts)

    def points_to_dollars(self, points: float, num_contracts: int) -> float:
        """Convert a price-point distance to the equivalent dollar P&L
        for a given number of contracts.
        """
        if num_contracts <= 0:
            raise ValueError(f"num_contracts must be > 0, got {num_contracts}")
        return points * self.point_value_usd * num_contracts

    def dollars_to_ticks(self, dollars: float, num_contracts: int) -> float:
        """Convert dollars to the equivalent tick count."""
        if num_contracts <= 0:
            raise ValueError(f"num_contracts must be > 0, got {num_contracts}")
        return dollars / (self.tick_value_usd * num_contracts)

    def round_to_tick(self, price: float) -> float:
        """Round an arbitrary price to the nearest valid tick increment.

        Necessary for SL/TP placement: on MES you cannot submit a stop at
        5000.13 — the broker will reject or round for you.
        """
        return round(price / self.tick_size) * self.tick_size


# ---------------------------------------------------------------------------
# Canonical instances
# ---------------------------------------------------------------------------

MES = ContractSpec(
    symbol="MES",
    name="Micro E-mini S&P 500",
    tick_size=0.25,
    tick_value_usd=1.25,
    exchange="CME",
)

MNQ = ContractSpec(
    symbol="MNQ",
    name="Micro E-mini Nasdaq-100",
    tick_size=0.25,
    tick_value_usd=0.50,
    exchange="CME",
)

MYM = ContractSpec(
    symbol="MYM",
    name="Micro E-mini Dow",
    tick_size=1.00,
    tick_value_usd=0.50,
    exchange="CBOT",
)


# Lookup map for when symbol comes from data
CONTRACTS: Dict[str, ContractSpec] = {
    "MES": MES,
    "MNQ": MNQ,
    "MYM": MYM,
}


def get_contract(symbol: str) -> ContractSpec:
    """Get contract spec by symbol. Raises KeyError on unknown symbol."""
    symbol = symbol.upper().strip()
    if symbol not in CONTRACTS:
        available = ", ".join(CONTRACTS.keys())
        raise KeyError(
            f"Unknown contract symbol {symbol!r}. Available: {available}"
        )
    return CONTRACTS[symbol]
