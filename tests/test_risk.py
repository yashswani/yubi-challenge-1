"""Known-value, analytical vs. effective, boundary, and Hypothesis tests for risk.py."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import assert_ambient_context_invariant
from yubi_bond.calendars import HolidayCalendar
from yubi_bond.daycount import day_count_fraction
from yubi_bond.errors import InvalidMarketDataError
from yubi_bond.models import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    MarketData,
    StubType,
    TermSheet,
    YieldCompounding,
)
from yubi_bond.numerics import decimal_context
from yubi_bond.pricing import (
    discount_terms,
    price_bond,
    price_from_market_data,
    price_from_yield,
)
from yubi_bond.risk import (
    RiskMeasures,
    convexity,
    dv01,
    effective_duration_convexity,
    macaulay_duration,
    modified_duration,
    risk_from_yield,
)


def _ts(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "issue_date": date(2020, 1, 15),
        "maturity_date": date(2030, 1, 15),
        "coupon_rate": Decimal("0.05"),
        "frequency": Frequency.ANNUAL,
        "day_count": DayCount.THIRTY_360_US,
        "bdc": BusinessDayConvention.UNADJUSTED,
        "eom": False,
        "stub_type": StubType.SHORT_FIRST,
        "face_value": Decimal("100"),
    }
    defaults.update(overrides)
    return TermSheet(**defaults)  # type: ignore[arg-type]


class TestKnownRiskValues:
    def test_ten_year_five_pct_annual_bond_by_hand(self) -> None:
        # 10-year 5% annual bond, settled at issue 2020-01-15, yield 5% annual:
        # P = 100.
        # Macaulay = (1+y)/y * (1 - (1+y)^-10) = 21 * (1 - 1/1.05^10) ≈ 8.1078.
        # ModDur = Macaulay / 1.05 ≈ 7.7217.
        # DV01 = ModDur * 100 * 0.0001 ≈ 0.077217.
        ts = _ts()
        sett = date(2020, 1, 15)
        y = Decimal("0.05")
        rm = risk_from_yield(ts, sett, y, YieldCompounding.ANNUAL)

        assert isinstance(rm, RiskMeasures)
        assert abs(rm.dirty_price - Decimal("100")) < Decimal("1e-40")
        assert abs(rm.macaulay_duration - Decimal("8.1078")) < Decimal("1e-4")
        assert abs(rm.modified_duration - Decimal("7.7217")) < Decimal("1e-4")

        with decimal_context():
            b = Decimal("1.05")
            mac_exact = Decimal("21") * (Decimal("1") - b ** (-10))
            mod_exact = mac_exact / b
            # Convexity = (sum_{k=1}^{10} 5*k*(k+1)/1.05^(k+2) + 100*10*11/1.05^12) / 100
            conv_exact = (
                sum(
                    (
                        Decimal("5") * Decimal(k) * Decimal(k + 1) * (b ** (-(k + 2)))
                        for k in range(1, 11)
                    ),
                    Decimal("0"),
                )
                + Decimal("100") * Decimal(10) * Decimal(11) * (b ** (-12))
            ) / Decimal("100")
            dv01_exact = mod_exact * Decimal("100") * Decimal("0.0001")

            assert abs(rm.macaulay_duration - mac_exact) < Decimal("1e-40")
            assert abs(rm.modified_duration - mod_exact) < Decimal("1e-40")
            assert abs(rm.convexity - conv_exact) < Decimal("1e-40")
            assert abs(rm.dv01 - dv01_exact) < Decimal("1e-40")

    def test_five_year_zero_coupon_annual_and_continuous(self) -> None:
        # 2025-01-15 to 2030-01-14 is 5 * 365 = 1825 days -> ACT/365F t = 5 exactly.
        # Annual compounding, y = 5%:
        #   Macaulay = 5; ModDur = 5/1.05 ≈ 4.7619; Convexity = 5*6/1.05^2 = 30/1.1025 ≈ 27.211.
        # Continuous compounding, y = 5%:
        #   Macaulay = ModDur = 5; Convexity = 5^2 = 25.
        ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 14),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
        )
        sett = date(2025, 1, 15)
        y = Decimal("0.05")

        rm_ann = risk_from_yield(ts, sett, y, YieldCompounding.ANNUAL)
        assert rm_ann.macaulay_duration == Decimal("5")
        assert abs(rm_ann.modified_duration - Decimal("4.7619")) < Decimal("1e-4")
        assert abs(rm_ann.convexity - Decimal("27.211")) < Decimal("1e-3")
        with decimal_context():
            assert abs(rm_ann.modified_duration - Decimal("5") / Decimal("1.05")) < Decimal(
                "1e-40"
            )
            assert abs(rm_ann.convexity - Decimal("30") / Decimal("1.1025")) < Decimal(
                "1e-40"
            )

        rm_cont = risk_from_yield(ts, sett, y, YieldCompounding.CONTINUOUS)
        assert rm_cont.macaulay_duration == Decimal("5")
        assert rm_cont.modified_duration == Decimal("5")
        assert rm_cont.convexity == Decimal("25")

    def test_opt_in_with_risk_wiring_on_price_bond_and_wrappers(self) -> None:
        ts = _ts()
        md = MarketData(
            settlement_date=date(2020, 1, 15),
            yield_rate=Decimal("0.05"),
            compounding=YieldCompounding.ANNUAL,
        )
        res_default = price_from_market_data(ts, md)
        assert res_default.macaulay_duration is None
        assert res_default.modified_duration is None
        assert res_default.convexity is None
        assert res_default.dv01 is None
        assert res_default.yield_elasticity is None

        res_with_risk = price_from_market_data(ts, md, with_risk=True)
        res_bond_risk = price_bond(ts, md, with_risk=True)
        assert res_with_risk == res_bond_risk
        assert res_with_risk.macaulay_duration == macaulay_duration(
            ts, md, Decimal("0.05")
        )
        assert res_with_risk.modified_duration == modified_duration(
            ts, md, Decimal("0.05")
        )
        assert res_with_risk.convexity == convexity(ts, md, Decimal("0.05"))
        assert res_with_risk.dv01 == dv01(ts, md, Decimal("0.05"))
        with decimal_context():
            assert res_with_risk.yield_elasticity == (
                -res_with_risk.modified_duration * Decimal("0.05")
            )


class TestRiskBoundariesAndAdversarial:
    def test_amortizing_roll_gap_one_day_and_100y(self) -> None:
        # Amortizing bond
        amort_ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_rate=Decimal("0.08"),
            face_value=Decimal("1000"),
            amortization_schedule=(
                (date(2026, 1, 15), Decimal("400")),
                (date(2027, 1, 15), Decimal("600")),
            ),
        )
        rm_amort = risk_from_yield(
            amort_ts, date(2025, 1, 15), Decimal("0.05"), YieldCompounding.ANNUAL
        )
        assert rm_amort.modified_duration > Decimal("0")
        assert rm_amort.convexity > Decimal("0")
        assert rm_amort.dv01 > Decimal("0")

        # Holiday roll gap: single flow with exponent 0 -> durations/convexity/dv01 == 0
        gap_ts = _ts(
            issue_date=date(2025, 7, 31),
            maturity_date=date(2026, 1, 31),  # Saturday -> pay_date Mon 2026-02-02
            frequency=Frequency.SEMI,
            eom=True,
            bdc=BusinessDayConvention.FOLLOWING,
            calendar=HolidayCalendar(),
        )
        rm_gap = risk_from_yield(
            gap_ts, date(2026, 2, 1), Decimal("0.05"), YieldCompounding.SEMI_ANNUAL
        )
        assert rm_gap.macaulay_duration == Decimal("0")
        assert rm_gap.modified_duration == Decimal("0")
        assert rm_gap.convexity == Decimal("0")
        assert rm_gap.dv01 == Decimal("0")

        # 1-day-to-maturity and 100-year bonds
        one_day = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count=DayCount.ACT_365F,
        )
        rm_1d = risk_from_yield(
            one_day, date(2026, 1, 14), Decimal("0.05"), YieldCompounding.ANNUAL
        )
        assert rm_1d.dv01 > Decimal("0")

        long_ts = _ts(issue_date=date(2000, 1, 15), maturity_date=date(2100, 1, 15))
        rm_100 = risk_from_yield(
            long_ts, date(2025, 1, 15), Decimal("0.05"), YieldCompounding.ANNUAL
        )
        assert rm_100.modified_duration > Decimal("10")
        assert rm_100.convexity > Decimal("100")

    def test_ambient_context_and_rejections(self) -> None:
        ts = _ts()
        sett = date(2021, 5, 10)
        y = Decimal("0.045")
        assert_ambient_context_invariant(
            risk_from_yield, ts, sett, y, YieldCompounding.ANNUAL
        )
        assert_ambient_context_invariant(
            effective_duration_convexity, ts, sett, y, YieldCompounding.ANNUAL
        )

        # Floats, non-finite, domain bound, bump crossing bound
        for bad_y in (0.05, Decimal("NaN"), Decimal("Infinity"), Decimal("-1")):
            with pytest.raises(InvalidMarketDataError):
                risk_from_yield(ts, sett, bad_y, YieldCompounding.ANNUAL)  # type: ignore[arg-type]

        with pytest.raises(InvalidMarketDataError):
            effective_duration_convexity(
                ts, sett, Decimal("-0.99995"), YieldCompounding.ANNUAL, bump=Decimal("0.0001")
            )
        with pytest.raises(InvalidMarketDataError):
            effective_duration_convexity(
                ts, sett, Decimal("0.05"), YieldCompounding.ANNUAL, bump=Decimal("0")
            )
        with pytest.raises(InvalidMarketDataError):
            risk_from_yield(ts, datetime(2021, 5, 10), y, YieldCompounding.ANNUAL)


@st.composite
def _risk_case_strategy(draw: st.DrawStrategy) -> tuple[TermSheet, date, YieldCompounding]:
    issue = draw(st.dates(min_value=date(2015, 1, 1), max_value=date(2030, 12, 31)))
    tenor_days = draw(st.integers(min_value=30, max_value=365 * 15))
    maturity = issue + timedelta(days=tenor_days)
    freq = draw(st.sampled_from(list(Frequency)))
    coupon = (
        Decimal("0")
        if freq is Frequency.ZERO
        else draw(st.decimals(min_value="0.005", max_value="0.15", places=4))
    )
    dc = draw(st.sampled_from(list(DayCount)))
    stub = draw(st.sampled_from(list(StubType)))
    eom = draw(st.booleans())
    face = draw(st.decimals(min_value="50", max_value="1000", places=2))
    ts = TermSheet(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        bdc=BusinessDayConvention.UNADJUSTED,
        eom=eom,
        stub_type=stub,
        face_value=face,
    )
    offset = draw(st.integers(min_value=0, max_value=tenor_days - 1))
    sett = issue + timedelta(days=offset)
    comp = draw(st.sampled_from(list(YieldCompounding)))
    return ts, sett, comp


class TestRiskProperties:
    @given(
        case=_risk_case_strategy(),
        y=st.decimals(min_value="-0.20", max_value="0.50", places=4),
    )
    @settings(max_examples=75, deadline=None)
    def test_risk_invariants_and_effective_parity(
        self,
        case: tuple[TermSheet, date, YieldCompounding],
        y: Decimal,
    ) -> None:
        ts, sett, comp = case
        rm = risk_from_yield(ts, sett, y, comp)
        priced = price_from_yield(ts, sett, y, comp)

        # Shared code path: dirty_price is bit-identical
        assert rm.dirty_price == priced.dirty_price

        # Determinism & finiteness
        assert rm == risk_from_yield(ts, sett, y, comp)
        for val in (
            rm.macaulay_duration,
            rm.modified_duration,
            rm.convexity,
            rm.dv01,
            rm.dirty_price,
        ):
            assert type(val) is Decimal
            assert val.is_finite()

        # Invariant 10 sign laws
        assert rm.modified_duration > Decimal("0")
        assert rm.convexity >= Decimal("0")
        assert rm.dv01 > Decimal("0")

        # Macaulay lies between first and last discount times of remaining flows.
        with decimal_context():
            dt = discount_terms(ts, sett, comp)
            t_first = dt.exponents[0] / dt.mm
            t_last_flow = dt.exponents[-1] / dt.mm
            assert t_first <= rm.macaulay_duration <= t_last_flow
        t_last = day_count_fraction(sett, ts.maturity_date, DayCount.ACT_365F) + Decimal("1")

        # Under rule (a) and y >= 0, base = 1 + y/m >= 1 so ModDur <= Macaulay.
        if y >= Decimal("0"):
            assert rm.modified_duration <= rm.macaulay_duration

        # Central-difference effective duration & convexity vs analytical:
        # For h = 1e-4, truncation error is |(1/6) P'''(xi)/P| h^2 for duration
        # and |(1/12) P''''(xi)/P| h^2 for convexity. With T <= 16 yrs and
        # min_base >= 1 + (-0.20 - 1e-4)/1 >= 0.7999, (T+3)^4 / min_base^4 * h^2 < 5e-3.
        h = Decimal("0.0001")
        eff_dur, eff_conv = effective_duration_convexity(ts, sett, y, comp, bump=h)
        min_base = Decimal("0.75")
        t_bound = t_last + Decimal("3")
        with decimal_context():
            dur_bound = (t_bound**3) / (Decimal("6") * min_base**3) * (h**2) * Decimal("2")
            conv_bound = (t_bound**4) / (Decimal("12") * min_base**4) * (h**2) * Decimal("2")
            assert abs(eff_dur - rm.modified_duration) <= dur_bound
            assert abs(eff_conv - rm.convexity) <= conv_bound

            # Second-order Taylor expansion check for small dy = 1e-4:
            # |P(y+dy) - P(y)*(1 - ModDur*dy + Conv*dy^2/2)| <= C * dy^3 * P(y)
            # where Lagrange remainder C <= (t_bound^3 / (6 * min_base^3)) * (P(y-dy)/P(y)).
            dy = Decimal("0.0001")
            p_dy = price_from_yield(ts, sett, y + dy, comp).dirty_price
            p_neg_dy = price_from_yield(ts, sett, y - dy, comp).dirty_price
            taylor2 = rm.dirty_price * (
                Decimal("1")
                - rm.modified_duration * dy
                + rm.convexity * (dy**2) / Decimal("2")
            )
            c_bound = (t_bound**3) / (Decimal("6") * min_base**3) * (p_neg_dy / rm.dirty_price)
            assert abs(p_dy - taylor2) <= c_bound * (dy**3) * rm.dirty_price
