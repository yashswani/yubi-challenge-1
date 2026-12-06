"""Tests for domain model validation, immutability, equality, and hashing."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import date, datetime
from decimal import Decimal

import pytest

from yubi_bond.calendars import HolidayCalendar
from yubi_bond.errors import (
    BondEngineError,
    CalendarError,
    InvalidMarketDataError,
    InvalidTermSheetError,
)
from yubi_bond.models import (
    BusinessDayConvention,
    CashFlow,
    CashFlowKind,
    DayCount,
    Frequency,
    MarketData,
    PricingResult,
    Quote,
    StubType,
    TermSheet,
    YieldCompounding,
)


def _make_term_sheet(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2030, 1, 15),
        "coupon_rate": Decimal("0.05"),
        "frequency": Frequency.SEMI,
        "day_count": DayCount.ACT_ACT_ICMA,
        "bdc": BusinessDayConvention.MODIFIED_FOLLOWING,
        "eom": True,
        "stub_type": StubType.SHORT_FIRST,
        "face_value": Decimal("100"),
    }
    defaults.update(overrides)
    return TermSheet(**defaults)  # type: ignore[arg-type]


class TestValidConstruction:
    def test_valid_coupon_bond_defaults(self) -> None:
        ts = _make_term_sheet()
        assert ts.redemption == Decimal("100")
        assert ts.calendar == HolidayCalendar()
        assert ts.amortization_schedule is None

    def test_valid_zero_coupon_bond(self) -> None:
        ts = _make_term_sheet(
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
        )
        assert ts.frequency is Frequency.ZERO
        assert ts.coupon_rate == Decimal("0")

    def test_valid_amortizing_bond_and_custom_calendar(self) -> None:
        cal = HolidayCalendar(
            holidays=frozenset({date(2026, 1, 1), date(2026, 12, 25)}),
            weekend_days=frozenset({4, 5}),
        )
        amort = (
            (date(2027, 1, 15), Decimal("25")),
            (date(2030, 1, 15), Decimal("75")),
        )
        ts = _make_term_sheet(calendar=cal, amortization_schedule=amort)
        assert ts.calendar == cal
        assert ts.amortization_schedule == amort

    def test_valid_market_data_price_and_yield(self) -> None:
        md_price = MarketData(
            settlement_date=date(2026, 3, 2),
            clean_price=Decimal("99.25"),
        )
        assert md_price.clean_price == Decimal("99.25")
        assert md_price.yield_rate is None
        assert Quote is MarketData

        md_neg_yield = Quote(
            settlement_date=date(2026, 3, 2),
            yield_rate=Decimal("-0.0025"),
            compounding=YieldCompounding.CONTINUOUS,
        )
        assert md_neg_yield.yield_rate == Decimal("-0.0025")
        assert md_neg_yield.compounding is YieldCompounding.CONTINUOUS

    def test_valid_cash_flow_and_pricing_result(self) -> None:
        cf = CashFlow(
            date=date(2026, 7, 15),
            amount=Decimal("2.5"),
            kind=CashFlowKind.COUPON,
        )
        assert cf.kind is CashFlowKind.COUPON

        res = PricingResult(
            clean_price=Decimal("101.25"),
            dirty_price=Decimal("102.00"),
            accrued=Decimal("0.75"),
            yield_rate=Decimal("0.047"),
            macaulay_duration=Decimal("4.35"),
            modified_duration=Decimal("4.25"),
            convexity=Decimal("21.4"),
            dv01=Decimal("0.04335"),
            yield_elasticity=Decimal("-0.19975"),
        )
        assert res.dv01 == Decimal("0.04335")


class TestTermSheetValidation:
    @pytest.mark.parametrize(
        "maturity",
        [date(2025, 1, 15), date(2024, 12, 31)],
    )
    def test_rejects_maturity_not_after_issue(self, maturity: date) -> None:
        with pytest.raises(InvalidTermSheetError, match="maturity_date"):
            _make_term_sheet(maturity_date=maturity)

    def test_rejects_datetime_instead_of_date(self) -> None:
        with pytest.raises(InvalidTermSheetError, match="datetime.date"):
            _make_term_sheet(issue_date=datetime(2025, 1, 15, 9, 0))

    @pytest.mark.parametrize(
        "bad_coupon",
        [
            Decimal("-0.0001"),
            Decimal("NaN"),
            Decimal("Infinity"),
            Decimal("-Infinity"),
            0.05,
            5,
            "0.05",
        ],
    )
    def test_rejects_invalid_coupon_rate(self, bad_coupon: object) -> None:
        with pytest.raises(InvalidTermSheetError):
            _make_term_sheet(coupon_rate=bad_coupon)

    def test_rejects_zero_frequency_with_nonzero_coupon(self) -> None:
        with pytest.raises(InvalidTermSheetError, match="Frequency.ZERO"):
            _make_term_sheet(frequency=Frequency.ZERO, coupon_rate=Decimal("0.03"))

    @pytest.mark.parametrize(
        "bad_face",
        [Decimal("0"), Decimal("-100"), Decimal("NaN"), Decimal("Inf"), 100.0, 100],
    )
    def test_rejects_invalid_face_value(self, bad_face: object) -> None:
        with pytest.raises(InvalidTermSheetError):
            _make_term_sheet(face_value=bad_face)

    @pytest.mark.parametrize(
        "bad_redemption",
        [Decimal("0"), Decimal("-1"), Decimal("NaN"), 100.0],
    )
    def test_rejects_invalid_redemption(self, bad_redemption: object) -> None:
        with pytest.raises(InvalidTermSheetError):
            _make_term_sheet(redemption=bad_redemption)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"frequency": 2},
            {"day_count": "ACT_360"},
            {"bdc": "FOLLOWING"},
            {"stub_type": "SHORT_FIRST"},
            {"eom": 1},
            {"calendar": "TARGET"},
        ],
    )
    def test_rejects_invalid_enums_and_flags(self, overrides: dict[str, object]) -> None:
        with pytest.raises(InvalidTermSheetError):
            _make_term_sheet(**overrides)

    @pytest.mark.parametrize(
        "bad_amort",
        [
            [(date(2027, 1, 15), Decimal("50"))],
            (),
            ((date(2025, 1, 15), Decimal("50")),),
            ((date(2031, 1, 15), Decimal("50")),),
            (
                (date(2028, 1, 15), Decimal("50")),
                (date(2028, 1, 15), Decimal("50")),
            ),
            (
                (date(2028, 1, 15), Decimal("50")),
                (date(2027, 1, 15), Decimal("50")),
            ),
            ((date(2027, 1, 15), Decimal("0")),),
            ((date(2027, 1, 15), 50.0),),
        ],
    )
    def test_rejects_invalid_amortization_schedule(self, bad_amort: object) -> None:
        with pytest.raises(InvalidTermSheetError):
            _make_term_sheet(amortization_schedule=bad_amort)


class TestMarketDataCashFlowCalendarAndResultValidation:
    def test_market_data_requires_exactly_one_quote(self) -> None:
        with pytest.raises(InvalidMarketDataError):
            MarketData(settlement_date=date(2026, 3, 2))
        with pytest.raises(InvalidMarketDataError):
            MarketData(
                settlement_date=date(2026, 3, 2),
                clean_price=Decimal("100"),
                yield_rate=Decimal("0.05"),
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"settlement_date": datetime(2026, 3, 2), "clean_price": Decimal("100")},
            {"settlement_date": date(2026, 3, 2), "clean_price": Decimal("0")},
            {"settlement_date": date(2026, 3, 2), "clean_price": Decimal("-5")},
            {"settlement_date": date(2026, 3, 2), "clean_price": 100.0},
            {"settlement_date": date(2026, 3, 2), "clean_price": Decimal("NaN")},
            {"settlement_date": date(2026, 3, 2), "yield_rate": 0.05},
            {"settlement_date": date(2026, 3, 2), "yield_rate": Decimal("Infinity")},
            {
                "settlement_date": date(2026, 3, 2),
                "yield_rate": Decimal("0.05"),
                "compounding": "SEMI_ANNUAL",
            },
        ],
    )
    def test_market_data_rejects_invalid_fields(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(InvalidMarketDataError):
            MarketData(**kwargs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"date": datetime(2026, 7, 15), "amount": Decimal("2.5"), "kind": CashFlowKind.COUPON},
            {"date": date(2026, 7, 15), "amount": Decimal("-1"), "kind": CashFlowKind.COUPON},
            {"date": date(2026, 7, 15), "amount": 2.5, "kind": CashFlowKind.COUPON},
            {"date": date(2026, 7, 15), "amount": Decimal("NaN"), "kind": CashFlowKind.COUPON},
            {"date": date(2026, 7, 15), "amount": Decimal("2.5"), "kind": "COUPON"},
        ],
    )
    def test_cash_flow_rejects_invalid_fields(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(InvalidTermSheetError):
            CashFlow(**kwargs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"holidays": {date(2026, 1, 1)}},
            {"holidays": frozenset({datetime(2026, 1, 1)})},
            {"weekend_days": {5, 6}},
            {"weekend_days": frozenset({7})},
            {"weekend_days": frozenset({-1})},
            {"weekend_days": frozenset({True})},
            {"weekend_days": frozenset(range(7))},
        ],
    )
    def test_calendar_rejects_invalid_fields(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(CalendarError):
            HolidayCalendar(**kwargs)  # type: ignore[arg-type]

    def test_pricing_result_rejects_float_and_non_finite(self) -> None:
        with pytest.raises(BondEngineError):
            PricingResult(
                clean_price=100.0,  # type: ignore[arg-type]
                dirty_price=Decimal("100"),
                accrued=Decimal("0"),
                yield_rate=Decimal("0.05"),
            )
        with pytest.raises(BondEngineError):
            PricingResult(
                clean_price=Decimal("100"),
                dirty_price=Decimal("100"),
                accrued=Decimal("0"),
                yield_rate=Decimal("0.05"),
                dv01=Decimal("NaN"),
            )


class TestImmutabilityAndHashStability:
    def test_models_are_frozen_and_slotted(self) -> None:
        ts = _make_term_sheet()
        md = MarketData(settlement_date=date(2026, 3, 2), yield_rate=Decimal("0.05"))
        cf = CashFlow(date=date(2026, 7, 15), amount=Decimal("2.5"), kind=CashFlowKind.COUPON)
        cal = HolidayCalendar()
        res = PricingResult(
            clean_price=Decimal("100"),
            dirty_price=Decimal("100"),
            accrued=Decimal("0"),
            yield_rate=Decimal("0.05"),
        )

        for obj in (ts, md, cf, cal, res):
            assert not hasattr(obj, "__dict__")

        with pytest.raises(FrozenInstanceError):
            ts.coupon_rate = Decimal("0.06")  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            md.yield_rate = Decimal("0.06")  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            cf.amount = Decimal("3")  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            cal.holidays = frozenset()  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            res.clean_price = Decimal("99")  # type: ignore[misc]

    def test_equality_and_hash_stability(self) -> None:
        ts_a = _make_term_sheet(
            calendar=HolidayCalendar(holidays=frozenset({date(2026, 1, 1)}))
        )
        ts_b = _make_term_sheet(
            calendar=HolidayCalendar(holidays=frozenset({date(2026, 1, 1)}))
        )
        ts_c = _make_term_sheet(coupon_rate=Decimal("0.06"))

        assert ts_a == ts_b
        assert hash(ts_a) == hash(ts_b)
        assert ts_a != ts_c
        assert len({ts_a, ts_b, ts_c}) == 2

        md_a = MarketData(settlement_date=date(2026, 3, 2), clean_price=Decimal("100.0"))
        md_b = MarketData(settlement_date=date(2026, 3, 2), clean_price=Decimal("100.0"))
        assert md_a == md_b
        assert hash(md_a) == hash(md_b)
        assert {md_a: "ok"}[md_b] == "ok"
