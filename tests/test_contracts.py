"""Unit tests for src.utils.contracts.

These tests verify that dollar/point/tick conversions for MES, MNQ, MYM
produce the exact values we expect from the Phase 1a spec.
If any test fails, downstream backtest results are meaningless.
"""

import pytest
from src.utils.contracts import (
    ContractSpec,
    MES,
    MNQ,
    MYM,
    CONTRACTS,
    get_contract,
)


class TestContractProperties:
    """Verify the static properties of the canonical contract instances."""

    def test_mes_point_value(self):
        # tick 0.25 * 4 = 1 point, tick_value $1.25 * 4 = $5.00 per point
        assert MES.point_value_usd == pytest.approx(5.00)

    def test_mnq_point_value(self):
        # tick 0.25 * 4 = 1 point, tick_value $0.50 * 4 = $2.00 per point
        assert MNQ.point_value_usd == pytest.approx(2.00)

    def test_mym_point_value(self):
        # tick 1.00 * 1 = 1 point, tick_value $0.50 * 1 = $0.50 per point
        assert MYM.point_value_usd == pytest.approx(0.50)


class TestDollarsToPoints:
    """Verify $200 SL on 5 micros produces the point distances from the spec."""

    def test_mes_200usd_5contracts_equals_8_points(self):
        # $200 / ($5/pt * 5) = 8 pts
        assert MES.dollars_to_points(200, 5) == pytest.approx(8.0)

    def test_mnq_200usd_5contracts_equals_20_points(self):
        # $200 / ($2/pt * 5) = 20 pts
        assert MNQ.dollars_to_points(200, 5) == pytest.approx(20.0)

    def test_mym_200usd_5contracts_equals_80_points(self):
        # $200 / ($0.5/pt * 5) = 80 pts
        assert MYM.dollars_to_points(200, 5) == pytest.approx(80.0)

    def test_mes_500usd_5contracts_equals_20_points(self):
        # TP at $500 on MES
        assert MES.dollars_to_points(500, 5) == pytest.approx(20.0)

    def test_mnq_150usd_5contracts_equals_15_points(self):
        # BE trigger on MNQ
        assert MNQ.dollars_to_points(150, 5) == pytest.approx(15.0)


class TestPointsToDollars:
    """Inverse conversion round-trip."""

    def test_round_trip_mes(self):
        # Go $ -> pts -> $ and get back the original
        pts = MES.dollars_to_points(200, 5)
        usd = MES.points_to_dollars(pts, 5)
        assert usd == pytest.approx(200.0)

    def test_round_trip_mnq(self):
        pts = MNQ.dollars_to_points(500, 5)
        usd = MNQ.points_to_dollars(pts, 5)
        assert usd == pytest.approx(500.0)

    def test_mes_1_point_5_contracts_equals_25_dollars(self):
        # Sanity: 1 pt on MES with 5 contracts = $25
        assert MES.points_to_dollars(1.0, 5) == pytest.approx(25.0)


class TestDollarsToTicks:
    """Tick conversions used for slippage modeling."""

    def test_mes_200usd_5contracts_in_ticks(self):
        # $200 / ($1.25 * 5) = 32 ticks
        assert MES.dollars_to_ticks(200, 5) == pytest.approx(32.0)

    def test_mnq_200usd_5contracts_in_ticks(self):
        # $200 / ($0.50 * 5) = 80 ticks
        assert MNQ.dollars_to_ticks(200, 5) == pytest.approx(80.0)

    def test_mym_200usd_5contracts_in_ticks(self):
        # $200 / ($0.50 * 5) = 80 ticks (same count as MNQ because same tick_value)
        assert MYM.dollars_to_ticks(200, 5) == pytest.approx(80.0)


class TestRoundToTick:
    """Validate SL/TP price rounding to valid tick increments."""

    def test_mes_round_to_quarter(self):
        assert MES.round_to_tick(5000.13) == pytest.approx(5000.25)
        assert MES.round_to_tick(5000.12) == pytest.approx(5000.00)

    def test_mnq_round_to_quarter(self):
        # Same quarter-tick as MES
        assert MNQ.round_to_tick(15432.87) == pytest.approx(15432.75)

    def test_mym_round_to_integer(self):
        # MYM ticks are integer points
        assert MYM.round_to_tick(38524.4) == pytest.approx(38524.0)
        assert MYM.round_to_tick(38524.6) == pytest.approx(38525.0)

    def test_already_valid_price_unchanged(self):
        assert MES.round_to_tick(5000.25) == pytest.approx(5000.25)


class TestValidation:
    """Defensive checks on invalid inputs."""

    def test_zero_contracts_raises(self):
        with pytest.raises(ValueError, match="num_contracts"):
            MES.dollars_to_points(200, 0)

    def test_negative_contracts_raises(self):
        with pytest.raises(ValueError):
            MNQ.points_to_dollars(10, -1)

    def test_immutability(self):
        # Frozen dataclass must reject attribute mutation
        with pytest.raises(Exception):  # dataclasses.FrozenInstanceError
            MES.tick_size = 0.5


class TestGetContract:
    """The lookup helper used when symbol arrives as a string from data."""

    def test_lookup_mes(self):
        assert get_contract("MES") is MES

    def test_lookup_case_insensitive(self):
        assert get_contract("mes") is MES
        assert get_contract("  Mnq  ") is MNQ

    def test_unknown_symbol_raises(self):
        with pytest.raises(KeyError, match="Unknown contract"):
            get_contract("ES")  # full-size ES not supported in phase 1a

    def test_all_canonicals_in_map(self):
        assert set(CONTRACTS.keys()) == {"MES", "MNQ", "MYM"}
