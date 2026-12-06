"""Known-value, boundary, adversarial, and Hypothesis tests for pricing.py."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import assert_ambient_context_invariant
from yubi_bond.calendars import HolidayCalendar
from yubi_bond.daycount import day_count_fraction
from yubi_bond.errors import InvalidMarketDataError, SolverConvergenceError
from yubi_bond.fastpath import FastStatus, evaluate_fast_batch, prepare_bond
from yubi_bond.models import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    MarketData,
    PricingResult,
    StubType,
    TermSheet,
    YieldCompounding,
)
from yubi_bond.numerics import ROUND_TRIP_PRICE_TOL, decimal_context
from yubi_bond.pricing import (
    MAX_YIELD_UPPER_CAP,
    accrued_interest,
    discount_terms,
    present_value,
    price_bond,
    price_from_market_data,
    price_from_yield,
    quantize_result,
    solve_yield,
    yield_from_clean_price,
    yield_from_dirty_price,
)
from yubi_bond.schedule import generate_schedule, remaining_periods


def _ts(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2027, 1, 15),
        "coupon_rate": Decimal("0.05"),
        "frequency": Frequency.SEMI,
        "day_count": DayCount.THIRTY_360_US,
        "bdc": BusinessDayConvention.UNADJUSTED,
        "eom": False,
        "stub_type": StubType.SHORT_FIRST,
        "face_value": Decimal("100"),
    }
    defaults.update(overrides)
    return TermSheet(**defaults)  # type: ignore[arg-type]


class TestKnownPricingValues:
    def test_two_year_five_pct_at_six_pct_yield_by_hand(self) -> None:
        # 2-year 5% semiannual bond, issued/settled 2025-01-15, maturing 2027-01-15, yield 6%:
        # Coupons: 2.5 at k=1,2,3; final flow 102.5 at k=4.
        # price = 2.5*(1/1.03 + 1/1.03^2 + 1/1.03^3 + 1/1.03^4) + 100/1.03^4 ≈ 98.14145.
        ts = _ts()
        res = price_from_yield(
            ts, date(2025, 1, 15), Decimal("0.06"), YieldCompounding.SEMI_ANNUAL
        )
        assert res.accrued == Decimal("0")
        assert res.clean_price == res.dirty_price
        assert abs(res.clean_price - Decimal("98.1414")) < Decimal("1e-4")

        with decimal_context():
            b = Decimal("1.03")
            hand_exact = (
                Decimal("2.5") * (b**-1 + b**-2 + b**-3 + b**-4)
                + Decimal("100") * (b**-4)
            )
            assert abs(res.clean_price - hand_exact) < Decimal("1e-40")

    def test_par_bond_on_coupon_date_is_100(self) -> None:
        ts = _ts(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2025, 1, 15),
            coupon_rate=Decimal("0.06"),
            day_count=DayCount.ACT_ACT_ICMA,
        )
        for sett in (date(2020, 1, 15), date(2022, 7, 15), date(2024, 1, 15)):
            res = price_from_yield(ts, sett, Decimal("0.06"), YieldCompounding.PERIODIC)
            assert res.accrued == Decimal("0")
            assert abs(res.clean_price - Decimal("100")) < Decimal("1e-40")
            assert res.dirty_price == res.clean_price + res.accrued

    def test_zero_coupon_bond_periodic_and_continuous(self) -> None:
        # 2025-01-15 to 2026-01-15 (365 actual days -> t = 1.0 under ACT/365F).
        ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
            face_value=Decimal("100"),
            redemption=Decimal("100"),
        )
        y = Decimal("0.05")
        res_semi = price_from_yield(
            ts, date(2025, 1, 15), y, YieldCompounding.SEMI_ANNUAL
        )
        assert res_semi.accrued == Decimal("0")
        assert res_semi.clean_price == res_semi.dirty_price
        with decimal_context():
            t = Decimal(365) / Decimal(365)
            expected_semi = Decimal("100") / (Decimal("1") + y / Decimal(2)) ** (
                Decimal(2) * t
            )
            assert abs(res_semi.clean_price - expected_semi) < Decimal("1e-40")

        res_cont = price_from_yield(
            ts, date(2025, 1, 15), y, YieldCompounding.CONTINUOUS
        )
        with decimal_context():
            expected_cont = Decimal("100") * (-y * Decimal("1")).exp()
            assert abs(res_cont.clean_price - expected_cont) < Decimal("1e-40")

    def test_accrued_interest_mid_period_by_hand(self) -> None:
        # 6% semiannual bond, face 100, 30/360 US, period [2025-01-15, 2025-07-15].
        # Settled 2025-03-15: 30*(3-1) + (15-15) = 60 days -> 100 * 0.06 * 60/360 = 1.00.
        ts = _ts(coupon_rate=Decimal("0.06"), day_count=DayCount.THIRTY_360_US)
        acc = accrued_interest(ts, date(2025, 3, 15))
        with decimal_context():
            assert abs(acc - Decimal("1")) < Decimal("1e-40")

    def test_other_compounding_conventions_rule_b(self) -> None:
        # Semiannual bond priced with ANNUAL (m=1 != 2) uses ACT/365F pay_date times.
        ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI,
        )
        sett = date(2025, 1, 15)
        y = Decimal("0.05")
        res = price_from_yield(ts, sett, y, YieldCompounding.ANNUAL)
        with decimal_context():
            t1 = Decimal((date(2025, 7, 15) - sett).days) / Decimal(365)
            t2 = Decimal((date(2026, 1, 15) - sett).days) / Decimal(365)
            expected_dirty = (
                Decimal("3") * (Decimal("1") + y) ** (-t1)
                + Decimal("103") * (Decimal("1") + y) ** (-t2)
            )
            assert abs(res.dirty_price - expected_dirty) < Decimal("1e-40")

    def test_microsoft_excel_price_documented_example(self) -> None:
        # Microsoft Excel PRICE documentation example:
        # settlement=2008-02-15, maturity=2017-11-15, rate=5.75%, yield=6.50%,
        # redemption=100, frequency=2 (semiannual), basis=0 (THIRTY_360_US).
        # Period [2007-11-15, 2008-05-15]: A = 90, DSC = 90, E = 180 => w = 0.5, N = 20.
        # Documented Excel PRICE output: 94.63436162.
        ts = _ts(
            issue_date=date(2007, 11, 15),
            maturity_date=date(2017, 11, 15),
            coupon_rate=Decimal("0.0575"),
            frequency=Frequency.SEMI,
            day_count=DayCount.THIRTY_360_US,
            bdc=BusinessDayConvention.UNADJUSTED,
            eom=False,
            stub_type=StubType.SHORT_FIRST,
            face_value=Decimal("100"),
            redemption=Decimal("100"),
        )
        res = price_from_yield(
            ts, date(2008, 2, 15), Decimal("0.065"), YieldCompounding.SEMI_ANNUAL
        )
        assert abs(res.clean_price - Decimal("94.63436162")) < Decimal("1e-6")

    def test_microsoft_excel_oddf_examples_reference_and_fast(self) -> None:
        # 1. Microsoft ODDFPRICE basis=1 example:
        #    issue=2008-10-15, first=2009-03-01, mat=2021-03-01, sett=2008-11-11,
        #    rate=7.85%, yield=6.25%, freq=2, ACT_ACT_ICMA.
        #    Quasi-period [2008-09-01, 2009-03-01] has E=181, DFC=137, A=27, DSC=110, N=25.
        #    Documented Excel ODDFPRICE output: 113.597717.
        ts_b1 = _ts(
            issue_date=date(2008, 10, 15),
            maturity_date=date(2021, 3, 1),
            coupon_rate=Decimal("0.0785"),
            frequency=Frequency.SEMI,
            day_count=DayCount.ACT_ACT_ICMA,
            stub_type=StubType.SHORT_FIRST,
        )
        sett = date(2008, 11, 11)
        res_b1 = price_from_yield(ts_b1, sett, Decimal("0.0625"), YieldCompounding.SEMI_ANNUAL)
        assert abs(res_b1.clean_price - Decimal("113.597717")) < Decimal("1e-6")

        # 2. Microsoft ODDFYIELD basis=0 short-first stub (THIRTY_360_US, rate=5.75%):
        #    E=180, DFC=136 (10-15..03-01), A=26 (10-15..11-11), DSC=110 (11-11..03-01), N=25.
        #    first_cf = 2.875 * 136/180 = 2.1722222222, accrued = 2.875 * 26/180 = 0.4152777778
        #    At y=7.72%: dirty = 100/1.0386^(24+110/180) + (2.875*136/180)/1.0386^(110/180)
        #                        + sum_{k=2..25} 2.875/1.0386^(k-1+110/180) = 84.9473281462...
        #    clean = 84.5320503685...; clean=84.50 solves yield=0.077245541598 (MS doc: 0.0772).
        ts_b0_short = _ts(
            issue_date=date(2008, 10, 15),
            maturity_date=date(2021, 3, 1),
            coupon_rate=Decimal("0.0575"),
            frequency=Frequency.SEMI,
            day_count=DayCount.THIRTY_360_US,
            stub_type=StubType.SHORT_FIRST,
        )
        res_short_p = price_from_yield(
            ts_b0_short, sett, Decimal("0.0772"), YieldCompounding.SEMI_ANNUAL
        )
        assert abs(res_short_p.accrued - Decimal("0.4152777778")) < Decimal("1e-9")
        assert abs(res_short_p.clean_price - Decimal("84.5320503685")) < Decimal("1e-9")
        assert abs(res_short_p.dirty_price - Decimal("84.9473281462")) < Decimal("1e-9")

        res_short_y = yield_from_clean_price(
            ts_b0_short, sett, Decimal("84.50"), YieldCompounding.SEMI_ANNUAL
        )
        assert abs(res_short_y - Decimal("0.077245541598")) < Decimal("1e-11")
        assert abs(res_short_y - Decimal("0.0772")) < Decimal("5e-5")

        # 3. Long first stub basis=0 (issue=2008-06-15, first=2009-03-01, LONG_FIRST):
        #    E=180, DFC=days30360(2008-06-15, 2009-03-01)=256, A=146, DSC=110, N=25.
        #    first_cf = 2.875 * 256/180 = 4.0888888889, accrued = 2.875 * 146/180 = 2.3319444444.
        #    At y=7.72%: clean = 84.4881985328, dirty = 86.8201429772.
        ts_b0_long = _ts(
            issue_date=date(2008, 6, 15),
            maturity_date=date(2021, 3, 1),
            coupon_rate=Decimal("0.0575"),
            frequency=Frequency.SEMI,
            day_count=DayCount.THIRTY_360_US,
            stub_type=StubType.LONG_FIRST,
        )
        res_long_p = price_from_yield(
            ts_b0_long, sett, Decimal("0.0772"), YieldCompounding.SEMI_ANNUAL
        )
        assert abs(res_long_p.accrued - Decimal("2.3319444444")) < Decimal("1e-9")
        assert abs(res_long_p.clean_price - Decimal("84.4881985328")) < Decimal("1e-9")
        assert abs(res_long_p.dirty_price - Decimal("86.8201429772")) < Decimal("1e-9")

        # Verify vectorized fast path matches reference to < 1e-9 across all four ODDF solves.
        pbs = [
            prepare_bond(ts_b1, sett, YieldCompounding.SEMI_ANNUAL),
            prepare_bond(ts_b0_short, sett, YieldCompounding.SEMI_ANNUAL),
            prepare_bond(ts_b0_short, sett, YieldCompounding.SEMI_ANNUAL),
            prepare_bond(ts_b0_long, sett, YieldCompounding.SEMI_ANNUAL),
        ]
        fouts = evaluate_fast_batch(
            pbs,
            [0.0625, 0.0772, None, 0.0772],
            [None, None, 84.50, None],
            [False, False, False, False],
            chunk_size=4,
            demand_specs=[None, None, None, None],
        )
        assert all(o.status is FastStatus.OK for o in fouts)
        assert abs(fouts[0].clean_price - 113.5977174741) < 1e-8
        assert abs(fouts[1].clean_price - 84.5320503685) < 1e-8
        assert abs(fouts[2].yield_rate - 0.077245541598) < 1e-10
        assert abs(fouts[3].clean_price - 84.4881985328) < 1e-8

    def test_first_period_exponent_bounds_and_clamps(self) -> None:
        # 30/360-family regular and stub bonds must satisfy 0 <= e_first <= full_period_exp,
        # including coupon/issue start, mid-stub, PRECEDING cross-period, and FOLLOWING gap.
        # On ACT_365F, a 184-day period [2024-07-15, 2025-01-15] settled on 2024-07-16
        # has 183 remaining days (2 * 183/365 = 366/365 > 1) and must clamp to 1.
        bounds_cases = [
            (
                _ts(
                    issue_date=date(2008, 10, 15),
                    maturity_date=date(2021, 3, 1),
                    day_count=DayCount.THIRTY_360_US,
                    stub_type=StubType.SHORT_FIRST,
                ),
                (date(2008, 10, 15), date(2008, 11, 11)),
            ),
            (
                _ts(
                    issue_date=date(2008, 6, 15),
                    maturity_date=date(2021, 3, 1),
                    day_count=DayCount.THIRTY_360_US,
                    stub_type=StubType.LONG_FIRST,
                ),
                (date(2008, 6, 15), date(2008, 11, 11)),
            ),
            (
                _ts(
                    issue_date=date(2020, 1, 15),
                    maturity_date=date(2025, 1, 15),
                    day_count=DayCount.THIRTY_E_360_ISDA,
                ),
                (date(2020, 1, 15), date(2022, 3, 1)),
            ),
        ]
        for ts, setts in bounds_cases:
            sched = generate_schedule(ts)
            for sett in setts:
                first_rem = remaining_periods(sched, sett)[0]
                dt = discount_terms(ts, sett, YieldCompounding.PERIODIC)
                with decimal_context():
                    full_exp = Decimal(ts.frequency.value) * day_count_fraction(
                        first_rem.accrual_start,
                        first_rem.accrual_end,
                        ts.day_count,
                        maturity=ts.maturity_date,
                        eom=ts.eom,
                    )
                    assert Decimal("0") <= dt.exponents[0] <= full_exp
                    if sett == first_rem.accrual_start:
                        assert dt.exponents[0] == full_exp

        # Gap settlement after accrual_end (2026-01-31 Sat -> FOLLOWING 2026-02-02) clamps to 0
        ts_gap = _ts(
            issue_date=date(2025, 7, 31),
            maturity_date=date(2027, 7, 31),
            day_count=DayCount.THIRTY_360_US,
            eom=True,
            bdc=BusinessDayConvention.FOLLOWING,
        )
        dt_gap = discount_terms(ts_gap, date(2026, 2, 1), YieldCompounding.PERIODIC)
        assert dt_gap.exponents[0] == Decimal("0")

        # 2024-07-15..2025-01-15 ACT_365F settled 2024-07-16 (183 days left):
        # 2 * 183/365 = 366/365 > 1 -> clamped to 1.
        ts_184 = _ts(
            issue_date=date(2024, 7, 15),
            maturity_date=date(2026, 7, 15),
            day_count=DayCount.ACT_365F,
        )
        dt_183 = discount_terms(ts_184, date(2024, 7, 16), YieldCompounding.PERIODIC)
        assert dt_183.exponents[0] == Decimal("1")

    def test_regular_30_360_accrued_fraction_plus_w_equals_one(self) -> None:
        # Under the SIFMA/Excel PRICE convention for regular 30/360 periods,
        # accrued/coupon + first_exponent == A/E + DSC/E == 1 exactly in Decimal.
        cases = [
            (
                DayCount.THIRTY_360_US,
                date(2007, 11, 15),
                date(2017, 11, 15),
                date(2008, 2, 15),
                False,
            ),
            (
                DayCount.THIRTY_360_US,
                date(2020, 1, 15),
                date(2025, 1, 15),
                date(2022, 3, 1),
                False,
            ),
            (
                DayCount.THIRTY_360_US,
                date(2020, 1, 15),
                date(2025, 1, 15),
                date(2022, 1, 15),
                False,
            ),
            (
                DayCount.THIRTY_360_US,
                date(2024, 2, 29),
                date(2026, 2, 28),
                date(2024, 5, 30),
                True,
            ),
            (
                DayCount.THIRTY_E_360,
                date(2020, 1, 15),
                date(2025, 1, 15),
                date(2022, 3, 31),
                False,
            ),
            (
                DayCount.THIRTY_E_360_ISDA,
                date(2020, 1, 15),
                date(2025, 1, 15),
                date(2022, 3, 31),
                False,
            ),
        ]
        for dc, issue, mat, sett, eom in cases:
            ts = _ts(
                issue_date=issue,
                maturity_date=mat,
                coupon_rate=Decimal("0.06"),
                frequency=Frequency.SEMI,
                day_count=dc,
                eom=eom,
            )
            sched = generate_schedule(ts)
            first_rem = remaining_periods(sched, sett)[0]
            dt = discount_terms(ts, sett, YieldCompounding.SEMI_ANNUAL)
            with decimal_context():
                acc_frac = dt.accrued / first_rem.coupon_amount
                assert acc_frac + dt.exponents[0] == Decimal("1")

    def test_par_bond_on_coupon_date_still_100_across_day_counts(self) -> None:
        # Regression guard: par bond identity on a coupon date stays exact (100)
        # under both ACT_ACT_ICMA and 30/360 SIFMA-adjusted conventions.
        for dc in (
            DayCount.ACT_ACT_ICMA,
            DayCount.THIRTY_360_US,
            DayCount.THIRTY_E_360,
            DayCount.THIRTY_E_360_ISDA,
        ):
            ts = _ts(
                issue_date=date(2020, 1, 15),
                maturity_date=date(2025, 1, 15),
                coupon_rate=Decimal("0.06"),
                day_count=dc,
            )
            for sett in (date(2020, 1, 15), date(2022, 7, 15), date(2024, 1, 15)):
                res = price_from_yield(ts, sett, Decimal("0.06"), YieldCompounding.PERIODIC)
                assert res.accrued == Decimal("0")
                assert abs(res.clean_price - Decimal("100")) < Decimal("1e-40")

    def test_act_act_and_act_fixed_stubs_unchanged_versus_old_icma_formula(self) -> None:
        # Metamorphic check: ACT_ACT_ICMA, ACT_ACT_ISDA, plus ACT_360 and ACT_365F
        # stub periods match an independent implementation of the pre-fix ICMA formula.
        cases = [
            (
                _ts(
                    issue_date=date(2020, 1, 15),
                    maturity_date=date(2025, 1, 15),
                    coupon_rate=Decimal("0.06"),
                    day_count=DayCount.ACT_ACT_ICMA,
                ),
                date(2022, 3, 1),
            ),
            (
                _ts(
                    issue_date=date(2020, 1, 15),
                    maturity_date=date(2025, 1, 15),
                    coupon_rate=Decimal("0.06"),
                    day_count=DayCount.ACT_ACT_ISDA,
                ),
                date(2022, 3, 1),
            ),
            (
                _ts(
                    issue_date=date(2024, 3, 1),
                    maturity_date=date(2026, 7, 15),
                    coupon_rate=Decimal("0.05"),
                    day_count=DayCount.ACT_ACT_ISDA,
                    stub_type=StubType.SHORT_FIRST,
                ),
                date(2024, 4, 10),
            ),
            (
                _ts(
                    issue_date=date(2008, 10, 15),
                    maturity_date=date(2021, 3, 1),
                    coupon_rate=Decimal("0.0575"),
                    day_count=DayCount.ACT_360,
                    stub_type=StubType.SHORT_FIRST,
                ),
                date(2008, 11, 11),
            ),
            (
                _ts(
                    issue_date=date(2008, 6, 15),
                    maturity_date=date(2021, 3, 1),
                    coupon_rate=Decimal("0.0575"),
                    day_count=DayCount.ACT_365F,
                    stub_type=StubType.LONG_FIRST,
                ),
                date(2008, 11, 11),
            ),
            (
                _ts(
                    issue_date=date(2024, 1, 15),
                    maturity_date=date(2024, 10, 1),
                    coupon_rate=Decimal("0.05"),
                    day_count=DayCount.ACT_365F,
                    stub_type=StubType.SHORT_LAST,
                ),
                date(2024, 8, 10),
            ),
            (
                _ts(
                    issue_date=date(2020, 1, 15),
                    maturity_date=date(2025, 1, 15),
                    coupon_rate=Decimal("0.045"),
                    frequency=Frequency.QUARTERLY,
                    day_count=DayCount.ACT_ACT_ISDA,
                ),
                date(2023, 11, 2),
            ),
            (
                _ts(
                    issue_date=date(2025, 7, 31),
                    maturity_date=date(2027, 7, 31),
                    coupon_rate=Decimal("0.06"),
                    day_count=DayCount.ACT_ACT_ISDA,
                    eom=True,
                    bdc=BusinessDayConvention.FOLLOWING,
                ),
                date(2026, 2, 1),
            ),
        ]
        y = Decimal("0.0525")
        for ts, sett in cases:
            res = price_from_yield(ts, sett, y, YieldCompounding.PERIODIC)
            sched = generate_schedule(ts)
            rem = remaining_periods(sched, sett)
            m = Decimal(ts.frequency.value)
            with decimal_context():
                old_exps: list[Decimal] = []
                prev = Decimal("0")
                for idx, period in enumerate(rem):
                    if idx == 0:
                        if sett >= period.accrual_end:
                            e = Decimal("0")
                        elif (
                            sett == period.accrual_start
                            and period.accrual_start == period.ref_start
                            and period.accrual_end == period.ref_end
                        ):
                            e = Decimal("1")
                        else:
                            e = m * day_count_fraction(
                                sett,
                                period.accrual_end,
                                DayCount.ACT_ACT_ICMA,
                                ref_start=period.ref_start,
                                ref_end=period.ref_end,
                                frequency=ts.frequency,
                                eom=ts.eom,
                            )
                    else:
                        if (
                            period.accrual_start == period.ref_start
                            and period.accrual_end == period.ref_end
                        ):
                            step = Decimal("1")
                        else:
                            step = m * day_count_fraction(
                                period.accrual_start,
                                period.accrual_end,
                                DayCount.ACT_ACT_ICMA,
                                ref_start=period.ref_start,
                                ref_end=period.ref_end,
                                frequency=ts.frequency,
                                eom=ts.eom,
                            )
                        e = prev + step
                    prev = e
                    old_exps.append(e)

                old_dirty = sum(
                    (p.coupon_amount + p.principal_amount) * (Decimal("1") + y / m) ** (-e)
                    for p, e in zip(rem, old_exps, strict=True)
                )
                assert abs(res.dirty_price - old_dirty) == Decimal("0")
                assert res.accrued == accrued_interest(ts, sett)
                assert res.clean_price == res.dirty_price - res.accrued


class TestBoundariesAndDispatch:
    def test_one_day_to_maturity_and_final_pay_date_boundary(self) -> None:
        ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
            coupon_rate=Decimal("0.05"),
            day_count=DayCount.ACT_365F,
        )
        res = price_from_yield(
            ts, date(2026, 1, 14), Decimal("0.04"), YieldCompounding.SEMI_ANNUAL
        )
        assert res.clean_price.is_finite()
        with decimal_context():
            assert res.dirty_price == res.clean_price + res.accrued

        solved = yield_from_clean_price(
            ts, date(2026, 1, 14), res.clean_price, YieldCompounding.SEMI_ANNUAL
        )
        assert abs(solved - Decimal("0.04")) < Decimal("1e-10")

        # Settlement exactly on final pay_date -> InvalidMarketDataError
        with pytest.raises(InvalidMarketDataError, match="final pay_date"):
            accrued_interest(ts, date(2026, 1, 15))
        with pytest.raises(InvalidMarketDataError, match="final pay_date"):
            price_from_yield(
                ts, date(2026, 1, 15), Decimal("0.04"), YieldCompounding.SEMI_ANNUAL
            )

    def test_holiday_roll_gap_accrued_and_pricing(self) -> None:
        # 2026-01-31 is Saturday; FOLLOWING moves interim pay_date to Mon 2026-02-02.
        # Settlement on Sun 2026-02-01 is past accrual_end (2026-01-31) before
        # pay_date (2026-02-02).
        ts = _ts(
            issue_date=date(2025, 7, 31),
            maturity_date=date(2027, 7, 31),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI,
            eom=True,
            bdc=BusinessDayConvention.FOLLOWING,
            calendar=HolidayCalendar(),
        )
        sched = generate_schedule(ts)
        gap_date = date(2026, 2, 1)
        assert accrued_interest(ts, gap_date) == sched.periods[0].coupon_amount
        res = price_from_yield(ts, gap_date, Decimal("0.05"), YieldCompounding.PERIODIC)
        assert res.accrued == sched.periods[0].coupon_amount
        with decimal_context():
            assert res.clean_price == res.dirty_price - res.accrued

    def test_zero_negative_extreme_yield_long_and_amortizing(self) -> None:
        ts = _ts()
        sett = date(2025, 1, 15)
        sched = generate_schedule(ts)
        # Zero yield -> dirty == sum of remaining cash flows
        res_zero = price_from_yield(ts, sett, Decimal("0"), YieldCompounding.PERIODIC)
        total_flows = sum(
            (p.coupon_amount + p.principal_amount for p in sched.periods), Decimal("0")
        )
        assert res_zero.dirty_price == total_flows

        # Negative yield (-2%)
        res_neg = price_from_yield(ts, sett, Decimal("-0.02"), YieldCompounding.PERIODIC)
        assert res_neg.clean_price > Decimal("100")
        ytm_neg = yield_from_clean_price(
            ts, sett, res_neg.clean_price, YieldCompounding.PERIODIC
        )
        assert abs(ytm_neg - Decimal("-0.02")) < Decimal("1e-11")

        # Extremely high yield (5000% = 50.0)
        res_hi = price_from_yield(ts, sett, Decimal("50"), YieldCompounding.PERIODIC)
        ytm_hi = yield_from_clean_price(
            ts, sett, res_hi.clean_price, YieldCompounding.PERIODIC
        )
        assert abs(ytm_hi - Decimal("50")) < Decimal("1e-11")

        # 100-year bond
        long_ts = _ts(
            issue_date=date(2000, 1, 15),
            maturity_date=date(2100, 1, 15),
            coupon_rate=Decimal("0.05"),
        )
        res_100y = price_from_yield(
            long_ts, date(2025, 1, 15), Decimal("0.06"), YieldCompounding.PERIODIC
        )
        ytm_100y = yield_from_clean_price(
            long_ts, date(2025, 1, 15), res_100y.clean_price, YieldCompounding.PERIODIC
        )
        assert abs(ytm_100y - Decimal("0.06")) < Decimal("1e-11")

        # Amortizing bond
        amort_ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            frequency=Frequency.ANNUAL,
            coupon_rate=Decimal("0.08"),
            face_value=Decimal("1000"),
            amortization_schedule=(
                (date(2026, 1, 15), Decimal("400")),
                (date(2027, 1, 15), Decimal("600")),
            ),
        )
        res_amort = price_from_yield(
            amort_ts, date(2025, 1, 15), Decimal("0.05"), YieldCompounding.PERIODIC
        )
        ytm_amort = yield_from_clean_price(
            amort_ts, date(2025, 1, 15), res_amort.clean_price, YieldCompounding.PERIODIC
        )
        assert abs(ytm_amort - Decimal("0.05")) < Decimal("1e-11")

    def test_market_data_dispatch_and_quantize_result(self) -> None:
        ts = _ts()
        md_yield = MarketData(
            settlement_date=date(2025, 3, 15),
            yield_rate=Decimal("0.06"),
            compounding=YieldCompounding.SEMI_ANNUAL,
        )
        res_y = price_from_market_data(ts, md_yield)
        md_price = MarketData(
            settlement_date=date(2025, 3, 15),
            clean_price=res_y.clean_price,
            compounding=YieldCompounding.SEMI_ANNUAL,
        )
        res_p = price_from_market_data(ts, md_price)
        assert abs(res_p.yield_rate - Decimal("0.06")) < Decimal("1e-11")
        with decimal_context():
            assert res_p.dirty_price == res_p.clean_price + res_p.accrued

        q = quantize_result(res_y)
        assert isinstance(q, PricingResult)
        assert q.clean_price == q.clean_price.quantize(Decimal("0.00000001"))

    def test_solver_convergence_error_carries_bracket(self) -> None:
        ts = _ts()
        with pytest.raises(SolverConvergenceError, match="last bracket="):
            yield_from_dirty_price(
                ts,
                date(2025, 1, 15),
                Decimal("98.5"),
                YieldCompounding.SEMI_ANNUAL,
                max_iterations=2,
            )

    def test_solver_extremes_five_year_bond(self) -> None:
        # STEP 0a: 6% semiannual 5-year bond at extreme yields and prices
        ts = _ts(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2025, 1, 15),
            coupon_rate=Decimal("0.06"),
        )
        sett = date(2020, 1, 15)
        comp = YieldCompounding.SEMI_ANNUAL
        sched = generate_schedule(ts)
        undisc = sum(
            (p.coupon_amount + p.principal_amount for p in sched.periods), Decimal("0")
        )

        # Yield 5000% round-trips within ROUND_TRIP_PRICE_TOL
        p_5000 = price_from_yield(ts, sett, Decimal("50"), comp).clean_price
        y_5000 = yield_from_clean_price(ts, sett, p_5000, comp)
        assert abs(y_5000 - Decimal("50")) < Decimal("1e-11")
        assert (
            abs(price_from_yield(ts, sett, y_5000, comp).clean_price - p_5000)
            <= ROUND_TRIP_PRICE_TOL
        )

        # Clean price 0.01 -> ~60000% (y=600)
        y_penny = yield_from_clean_price(ts, sett, Decimal("0.01"), comp)
        assert abs(y_penny - Decimal("600")) < Decimal("1e-10")
        assert (
            abs(price_from_yield(ts, sett, y_penny, comp).clean_price - Decimal("0.01"))
            <= ROUND_TRIP_PRICE_TOL
        )

        # Clean price 250 -> negative yield above -2
        y_250 = yield_from_clean_price(ts, sett, Decimal("250"), comp)
        assert Decimal("-2") < y_250 < Decimal("0")
        assert (
            abs(price_from_yield(ts, sett, y_250, comp).clean_price - Decimal("250"))
            <= ROUND_TRIP_PRICE_TOL
        )

        # Price above undiscounted sum -> negative yield
        y_above = yield_from_clean_price(ts, sett, undisc + Decimal("10"), comp)
        assert y_above < Decimal("0")
        assert (
            abs(
                price_from_yield(ts, sett, y_above, comp).clean_price
                - (undisc + Decimal("10"))
            )
            <= ROUND_TRIP_PRICE_TOL
        )

        # Exact undiscounted sum -> yield 0 within solver tolerance
        y_zero = yield_from_clean_price(ts, sett, undisc, comp)
        assert abs(y_zero) < Decimal("1e-11")

    def test_ambient_context_invariance_pricing(self) -> None:
        ts = _ts(
            issue_date=date(2020, 2, 10),
            maturity_date=date(2025, 1, 15),
            coupon_rate=Decimal("0.06"),
            day_count=DayCount.ACT_ACT_ICMA,
        )
        sett = date(2021, 3, 19)
        comp = YieldCompounding.SEMI_ANNUAL
        sched = generate_schedule(ts)
        flows = sched.to_cash_flows()

        assert_ambient_context_invariant(accrued_interest, ts, sett)
        res = assert_ambient_context_invariant(
            price_from_yield, ts, sett, Decimal("0.0475"), comp
        )
        assert_ambient_context_invariant(
            yield_from_dirty_price, ts, sett, res.dirty_price, comp
        )
        assert_ambient_context_invariant(
            yield_from_clean_price, ts, sett, res.clean_price, comp
        )
        assert_ambient_context_invariant(
            solve_yield, ts, sett, res.clean_price, comp
        )
        md_y = MarketData(
            settlement_date=sett, yield_rate=Decimal("0.0475"), compounding=comp
        )
        md_p = MarketData(
            settlement_date=sett, clean_price=res.clean_price, compounding=comp
        )
        assert_ambient_context_invariant(price_from_market_data, ts, md_y)
        assert_ambient_context_invariant(price_from_market_data, ts, md_p)
        assert_ambient_context_invariant(price_bond, ts, md_y)
        assert_ambient_context_invariant(price_bond, ts, md_y, with_risk=True)
        assert_ambient_context_invariant(quantize_result, res)
        assert_ambient_context_invariant(
            present_value, flows, sett, Decimal("0.0475"), comp, ts
        )


class TestAdversarialRejections:
    def test_rejects_floats_non_finite_and_invalid_bounds(self) -> None:
        ts = _ts()
        sett = date(2025, 1, 15)

        for bad_yield in (0.05, 5, Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
            with pytest.raises(InvalidMarketDataError):
                price_from_yield(ts, sett, bad_yield, YieldCompounding.SEMI_ANNUAL)  # type: ignore[arg-type]

        # Yield at/below divergence bound (-m for periodic, -1 for annual)
        with pytest.raises(InvalidMarketDataError):
            price_from_yield(ts, sett, Decimal("-2"), YieldCompounding.SEMI_ANNUAL)
        with pytest.raises(InvalidMarketDataError):
            price_from_yield(ts, sett, Decimal("-2.5"), YieldCompounding.SEMI_ANNUAL)
        with pytest.raises(InvalidMarketDataError):
            price_from_yield(ts, sett, Decimal("-1"), YieldCompounding.ANNUAL)

        # Non-positive / float / non-finite prices
        for bad_price in (
            Decimal("0"),
            Decimal("-10"),
            100.0,
            Decimal("NaN"),
            Decimal("Infinity"),
        ):
            with pytest.raises(InvalidMarketDataError):
                yield_from_clean_price(
                    ts, sett, bad_price, YieldCompounding.SEMI_ANNUAL  # type: ignore[arg-type]
                )
            with pytest.raises(InvalidMarketDataError):
                yield_from_dirty_price(
                    ts, sett, bad_price, YieldCompounding.SEMI_ANNUAL  # type: ignore[arg-type]
                )

        # Unattainable prices (above lower-bound price or below upper-cap price)
        too_high = Decimal("1e12")
        with pytest.raises(InvalidMarketDataError):
            yield_from_clean_price(ts, sett, too_high, YieldCompounding.SEMI_ANNUAL)

        too_low = price_from_yield(
            ts, sett, MAX_YIELD_UPPER_CAP, YieldCompounding.SEMI_ANNUAL
        ).dirty_price / Decimal("2")
        with pytest.raises(InvalidMarketDataError):
            yield_from_dirty_price(ts, sett, too_low, YieldCompounding.SEMI_ANNUAL)

        # Settlement before issue / on or after maturity / datetime
        with pytest.raises(InvalidMarketDataError):
            accrued_interest(ts, date(2025, 1, 14))
        with pytest.raises(InvalidMarketDataError):
            accrued_interest(ts, date(2027, 1, 16))
        with pytest.raises(InvalidMarketDataError):
            accrued_interest(ts, datetime(2025, 6, 1))


@st.composite
def _pricing_case_strategy(draw: st.DrawStrategy) -> tuple[TermSheet, date, YieldCompounding]:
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


class TestPricingProperties:
    @given(
        case=_pricing_case_strategy(),
        y1=st.decimals(min_value="-0.20", max_value="1.50", places=4),
        dy=st.decimals(min_value="0.0001", max_value="0.50", places=4),
    )
    @settings(max_examples=120, deadline=None)
    def test_monotonicity_round_trip_and_identities(
        self,
        case: tuple[TermSheet, date, YieldCompounding],
        y1: Decimal,
        dy: Decimal,
    ) -> None:
        ts, sett, comp = case
        y2 = y1 + dy

        res1 = price_from_yield(ts, sett, y1, comp)
        res2 = price_from_yield(ts, sett, y2, comp)

        # Determinism & finiteness
        assert res1 == price_from_yield(ts, sett, y1, comp)
        for val in (res1.clean_price, res1.dirty_price, res1.accrued, res1.yield_rate):
            assert type(val) is Decimal
            assert val.is_finite()

        # Exact dirty == clean + accrued and accrued bounds
        with decimal_context():
            assert res1.dirty_price == res1.clean_price + res1.accrued
        sched = generate_schedule(ts)
        first_rem = remaining_periods(sched, sett)[0]
        assert Decimal("0") <= res1.accrued <= first_rem.coupon_amount

        # Strict monotonicity in yield
        assert res2.dirty_price < res1.dirty_price
        assert res2.clean_price < res1.clean_price

        # Round-trip price -> yield -> price within ROUND_TRIP_PRICE_TOL
        if res1.clean_price > Decimal("0"):
            solved_y = yield_from_clean_price(ts, sett, res1.clean_price, comp)
            re_priced = price_from_yield(ts, sett, solved_y, comp)
            assert abs(re_priced.clean_price - res1.clean_price) <= ROUND_TRIP_PRICE_TOL
            assert abs(re_priced.dirty_price - res1.dirty_price) <= ROUND_TRIP_PRICE_TOL
