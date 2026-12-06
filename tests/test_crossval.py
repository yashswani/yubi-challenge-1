"""Tests for crossval.py accuracy reporting and violation detection."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from yubi_bond.crossval import CrossValReport, cross_validate
from yubi_bond.models import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    MarketData,
    StubType,
    TermSheet,
    YieldCompounding,
)


def _sample_pairs() -> list[tuple[TermSheet, MarketData]]:
    ts1 = TermSheet(
        issue_date=date(2020, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI,
        day_count=DayCount.THIRTY_360_US,
        bdc=BusinessDayConvention.UNADJUSTED,
        eom=False,
        stub_type=StubType.SHORT_FIRST,
        face_value=Decimal("100"),
    )
    ts2 = TermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        coupon_rate=Decimal("0"),
        frequency=Frequency.ZERO,
        day_count=DayCount.ACT_365F,
        bdc=BusinessDayConvention.UNADJUSTED,
        eom=False,
        stub_type=StubType.SHORT_FIRST,
        face_value=Decimal("100"),
    )
    return [
        (
            ts1,
            MarketData(
                settlement_date=date(2021, 3, 19),
                yield_rate=Decimal("0.05"),
                compounding=YieldCompounding.SEMI_ANNUAL,
            ),
        ),
        (
            ts1,
            MarketData(
                settlement_date=date(2021, 3, 19),
                clean_price=Decimal("101.25"),
                compounding=YieldCompounding.SEMI_ANNUAL,
            ),
        ),
        (
            ts2,
            MarketData(
                settlement_date=date(2025, 1, 15),
                yield_rate=Decimal("0.04"),
                compounding=YieldCompounding.CONTINUOUS,
            ),
        ),
    ]


class TestCrossValidation:
    def test_cross_validate_passes_and_populates_report(self) -> None:
        rep = cross_validate(_sample_pairs(), chunk_size=2)
        assert isinstance(rep, CrossValReport)
        assert rep.count_compared == 3
        assert rep.count_fallback == 0
        assert rep.violations == 0
        assert rep.passed is True
        assert rep.passed_price and rep.passed_yield
        assert rep.passed_macaulay and rep.passed_mod_dur
        assert rep.passed_convexity and rep.passed_dv01
        assert rep.worst_record_id is not None

    def test_deliberate_tolerance_violation_detected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("yubi_bond.numerics.FASTPATH_PRICE_TOL", 1e-20)
        rep = cross_validate(_sample_pairs())
        assert rep.passed_price is False
        assert rep.passed is False
        assert rep.violations > 0
