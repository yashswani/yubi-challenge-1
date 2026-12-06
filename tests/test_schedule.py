"""Unit, EOM, Hypothesis property, and adversarial tests for schedule generation."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bond.calendars import HolidayCalendar
from yubi_bond.daycount import day_count_days
from yubi_bond.errors import CalendarError, InvalidMarketDataError, InvalidTermSheetError
from yubi_bond.models import (
    BusinessDayConvention,
    CashFlowKind,
    DayCount,
    Frequency,
    StubType,
    TermSheet,
)
from yubi_bond.numerics import decimal_context
from yubi_bond.schedule import (
    MAX_SCHEDULE_PERIODS,
    AccrualPeriod,
    Schedule,
    _generate_schedule_uncached,
    accrual_period_containing,
    generate_schedule,
    remaining_periods,
)


def _ts(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "issue_date": date(2020, 1, 15),
        "maturity_date": date(2025, 1, 15),
        "coupon_rate": Decimal("0.06"),
        "frequency": Frequency.SEMI,
        "day_count": DayCount.THIRTY_360_US,
        "bdc": BusinessDayConvention.UNADJUSTED,
        "eom": False,
        "stub_type": StubType.SHORT_FIRST,
        "face_value": Decimal("100"),
    }
    defaults.update(overrides)
    return TermSheet(**defaults)  # type: ignore[arg-type]


class TestKnownSchedules:
    def test_five_year_semiannual_par_schedule(self) -> None:
        # 5-year 6% semiannual bond issued 2020-01-15 maturing 2025-01-15:
        # 10 regular 6-month periods; under 30/360 US each period has 180/360 = 0.5 yr,
        # coupon = 100 * 0.06 * 0.5 = 3.00 per period; principal = 100 on 2025-01-15.
        ts = _ts()
        sched = generate_schedule(ts)
        assert len(sched) == 10
        assert sched.periods[0].accrual_start == date(2020, 1, 15)
        assert sched.periods[0].accrual_end == date(2020, 7, 15)
        assert sched.periods[-1].accrual_end == date(2025, 1, 15)

        for idx, p in enumerate(sched.periods):
            assert p.ref_start == p.accrual_start
            assert p.ref_end == p.accrual_end
            assert p.outstanding_principal == Decimal("100")
            assert p.coupon_amount == Decimal("3")
            expected_principal = Decimal("100") if idx == 9 else Decimal("0")
            assert p.principal_amount == expected_principal

        flows = sched.to_cash_flows()
        assert len(flows) == 11  # 10 coupons + 1 principal
        assert flows[-2].kind is CashFlowKind.COUPON
        assert flows[-1].kind is CashFlowKind.PRINCIPAL
        assert flows[-1].amount == Decimal("100")

    def test_short_first_and_long_first_stubs(self) -> None:
        # Issue 2020-02-10, maturity 2025-01-15, semiannual, 6%, 30/360 US:
        # Backward grid from 2025-01-15: ..., 2021-01-15, 2020-07-15, 2020-01-15 (< issue).
        # SHORT_FIRST: 10 periods; period 0 is [2020-02-10, 2020-07-15] (155 days),
        # ref=[2020-01-15, 2020-07-15], coupon = 100 * 0.06 * 155 / 360 = 31/12.
        short_ts = _ts(issue_date=date(2020, 2, 10), stub_type=StubType.SHORT_FIRST)
        short_sched = generate_schedule(short_ts)
        assert len(short_sched) == 10
        p0 = short_sched.periods[0]
        assert p0.accrual_start == date(2020, 2, 10)
        assert p0.accrual_end == date(2020, 7, 15)
        assert p0.ref_start == date(2020, 1, 15)
        assert p0.ref_end == date(2020, 7, 15)
        with decimal_context():
            expected_short = (
                Decimal("100") * Decimal("0.06") * (Decimal(155) / Decimal(360))
            )
            assert p0.coupon_amount == expected_short

        # LONG_FIRST: 9 periods; period 0 merges stub with [2020-07-15, 2021-01-15] ->
        # [2020-02-10, 2021-01-15] (335 days in 30/360), ref=[2020-07-15, 2021-01-15].
        long_ts = _ts(issue_date=date(2020, 2, 10), stub_type=StubType.LONG_FIRST)
        long_sched = generate_schedule(long_ts)
        assert len(long_sched) == 9
        lp0 = long_sched.periods[0]
        assert lp0.accrual_start == date(2020, 2, 10)
        assert lp0.accrual_end == date(2021, 1, 15)
        assert lp0.ref_start == date(2020, 7, 15)
        assert lp0.ref_end == date(2021, 1, 15)
        with decimal_context():
            expected_long = (
                Decimal("100") * Decimal("0.06") * (Decimal(335) / Decimal(360))
            )
            assert lp0.coupon_amount == expected_long

    def test_short_last_and_long_last_stubs(self) -> None:
        # Issue 2020-01-15, maturity 2024-11-10, semiannual:
        # Forward grid from 2020-01-15: ..., 2024-01-15, 2024-07-15, 2025-01-15 (> maturity).
        # SHORT_LAST: 10 periods; last is [2024-07-15, 2024-11-10] (115 days in 30/360),
        # ref=[2024-07-15, 2025-01-15].
        short_last = generate_schedule(
            _ts(maturity_date=date(2024, 11, 10), stub_type=StubType.SHORT_LAST)
        )
        assert len(short_last) == 10
        sl_last = short_last.periods[-1]
        assert sl_last.accrual_start == date(2024, 7, 15)
        assert sl_last.accrual_end == date(2024, 11, 10)
        assert sl_last.ref_start == date(2024, 7, 15)
        assert sl_last.ref_end == date(2025, 1, 15)
        with decimal_context():
            expected_sl = (
                Decimal("100") * Decimal("0.06") * (Decimal(115) / Decimal(360))
            )
            assert sl_last.coupon_amount == expected_sl

        # LONG_LAST: 9 periods; last merges [2024-01-15, 2024-07-15] + [2024-07-15, 2024-11-10]
        # -> [2024-01-15, 2024-11-10] (295 days in 30/360), ref=[2024-01-15, 2024-07-15].
        long_last = generate_schedule(
            _ts(maturity_date=date(2024, 11, 10), stub_type=StubType.LONG_LAST)
        )
        assert len(long_last) == 9
        ll_last = long_last.periods[-1]
        assert ll_last.accrual_start == date(2024, 1, 15)
        assert ll_last.accrual_end == date(2024, 11, 10)
        assert ll_last.ref_start == date(2024, 1, 15)
        assert ll_last.ref_end == date(2024, 7, 15)
        with decimal_context():
            expected_ll = (
                Decimal("100") * Decimal("0.06") * (Decimal(295) / Decimal(360))
            )
            assert ll_last.coupon_amount == expected_ll

    def test_act_act_icma_short_and_long_first_stubs_by_hand(self) -> None:
        # 6% semiannual bond (face=100), issued 2020-02-10, maturing 2025-01-15, ACT/ACT ICMA.
        # Backward grid: ..., 2021-01-15, 2020-07-15, 2020-01-15 (< issue).
        # 2020 is a leap year (Feb has 29 days).
        # Quasi-period 1: [2020-01-15, 2020-07-15] = 16+29+31+30+31+30+15 = 182 days.
        # Stub span [2020-02-10, 2020-07-15] = 19+31+30+31+30+15 = 156 days.
        # Quasi-period 2: [2020-07-15, 2021-01-15] = 16+31+30+31+30+31+15 = 184 days.
        # (a) SHORT_FIRST:
        #   Period 0 coupon = 100 * 0.06 * (156 / (2 * 182)) = 6 * (156 / 364).
        # (b) Regular period [2020-07-15, 2021-01-15]:
        #   Coupon = 100 * 0.06 * (184 / (2 * 184)) = 100 * 0.06 / 2 = 3.
        short_sched = generate_schedule(
            _ts(
                issue_date=date(2020, 2, 10),
                maturity_date=date(2025, 1, 15),
                day_count=DayCount.ACT_ACT_ICMA,
                stub_type=StubType.SHORT_FIRST,
            )
        )
        p0 = short_sched.periods[0]
        assert p0.ref_start == date(2020, 1, 15)
        assert p0.ref_end == date(2020, 7, 15)
        with decimal_context():
            assert p0.coupon_amount == (
                Decimal("100") * Decimal("0.06") * (Decimal(156) / (Decimal(2) * Decimal(182)))
            )
            regular_expected = Decimal("100") * Decimal("0.06") / Decimal(2)
        for reg_period in short_sched.periods[1:]:
            assert reg_period.coupon_amount == regular_expected

        # LONG_FIRST merges [2020-02-10, 2020-07-15] + [2020-07-15, 2021-01-15],
        # with ref_start=2020-07-15, ref_end=2021-01-15:
        # Fraction = 156 / (2 * 182) + 184 / (2 * 184) = 156 / 364 + 0.5.
        long_sched = generate_schedule(
            _ts(
                issue_date=date(2020, 2, 10),
                maturity_date=date(2025, 1, 15),
                day_count=DayCount.ACT_ACT_ICMA,
                stub_type=StubType.LONG_FIRST,
            )
        )
        lp0 = long_sched.periods[0]
        assert lp0.ref_start == date(2020, 7, 15)
        assert lp0.ref_end == date(2021, 1, 15)
        with decimal_context():
            frac_long = Decimal(156) / (Decimal(2) * Decimal(182)) + Decimal(184) / (
                Decimal(2) * Decimal(184)
            )
            assert lp0.coupon_amount == Decimal("100") * Decimal("0.06") * frac_long
        for reg_period in long_sched.periods[1:]:
            assert reg_period.coupon_amount == regular_expected

    def test_zero_coupon_bond(self) -> None:
        ts = _ts(
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
            face_value=Decimal("1000"),
            redemption=Decimal("100"),
        )
        sched = generate_schedule(ts)
        assert len(sched) == 1
        p = sched.periods[0]
        assert p.coupon_amount == Decimal("0")
        assert p.principal_amount == Decimal("1000")
        flows = sched.to_cash_flows()
        assert len(flows) == 1
        assert flows[0].kind is CashFlowKind.PRINCIPAL
        assert flows[0].amount == Decimal("1000")
        assert flows[0].date == date(2025, 1, 15)

    def test_monthly_bond(self) -> None:
        # 1-year monthly bond, 12% coupon, face=100, 30/360 US: 12 periods, 30/360 = 1/12 yr each.
        ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
            coupon_rate=Decimal("0.12"),
            frequency=Frequency.MONTHLY,
        )
        sched = generate_schedule(ts)
        assert len(sched) == 12
        with decimal_context():
            expected_coupon = Decimal("100") * Decimal("0.12") * (Decimal(30) / Decimal(360))
        for p in sched.periods:
            assert p.coupon_amount == expected_coupon

    def test_amortizing_bond_and_inconsistent_rejection(self) -> None:
        # 2-year annual bond, face=1000, redemption=100 -> target principal = 1000.
        # Amortizes 400 on 2026-01-15 and 600 on 2027-01-15, coupon=10%, ACT/365F.
        # Year 1 (2025-01-15..2026-01-15, 365 days): outstanding 1000 -> coupon 100.
        # Year 2 (2026-01-15..2027-01-15, 365 days): outstanding 600 -> coupon 60.
        amort = (
            (date(2026, 1, 15), Decimal("400")),
            (date(2027, 1, 15), Decimal("600")),
        )
        ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_rate=Decimal("0.10"),
            frequency=Frequency.ANNUAL,
            day_count=DayCount.ACT_365F,
            face_value=Decimal("1000"),
            amortization_schedule=amort,
        )
        sched = generate_schedule(ts)
        assert len(sched) == 2
        assert sched.periods[0].outstanding_principal == Decimal("1000")
        assert sched.periods[0].coupon_amount == Decimal("100")
        assert sched.periods[0].principal_amount == Decimal("400")
        assert sched.periods[1].outstanding_principal == Decimal("600")
        assert sched.periods[1].coupon_amount == Decimal("60")
        assert sched.periods[1].principal_amount == Decimal("600")

        # Misaligned amortization date rejected
        bad_date_ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            frequency=Frequency.ANNUAL,
            face_value=Decimal("1000"),
            amortization_schedule=(
                (date(2026, 2, 1), Decimal("400")),
                (date(2027, 1, 15), Decimal("600")),
            ),
        )
        with pytest.raises(InvalidTermSheetError, match="align"):
            generate_schedule(bad_date_ts)

        # Sum != face * redemption / 100 rejected
        bad_sum_ts = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            frequency=Frequency.ANNUAL,
            face_value=Decimal("1000"),
            amortization_schedule=(
                (date(2026, 1, 15), Decimal("400")),
                (date(2027, 1, 15), Decimal("500")),
            ),
        )
        with pytest.raises(InvalidTermSheetError, match="Amortization schedule sum"):
            generate_schedule(bad_sum_ts)


class TestEOMAndHolidayAdjustments:
    @pytest.mark.parametrize(
        ("issue", "maturity", "freq", "expected_eom_true", "expected_eom_false"),
        [
            # Anchor 2024-02-29 (leap Feb month-end) forward monthly to 2024-05-31:
            # EOM=True preserves month-end -> Feb 29, Mar 31, Apr 30, May 31.
            # EOM=False keeps anchor day 29 -> Feb 29, Mar 29, Apr 29, May 29, then stub May 31.
            (
                date(2024, 2, 29),
                date(2024, 5, 31),
                Frequency.MONTHLY,
                [date(2024, 2, 29), date(2024, 3, 31), date(2024, 4, 30), date(2024, 5, 31)],
                [
                    date(2024, 2, 29),
                    date(2024, 3, 29),
                    date(2024, 4, 29),
                    date(2024, 5, 29),
                    date(2024, 5, 31),
                ],
            ),
            # Anchor 2023-11-30 (month-end) forward quarterly to 2024-05-31:
            # EOM=True: 2023-11-30 -> 2024-02-29 -> 2024-05-31 (exact grid).
            # EOM=False keeps day 30: 2024-02-29 -> 2024-05-30 -> stub 2024-05-31.
            (
                date(2023, 11, 30),
                date(2024, 5, 31),
                Frequency.QUARTERLY,
                [date(2023, 11, 30), date(2024, 2, 29), date(2024, 5, 31)],
                [date(2023, 11, 30), date(2024, 2, 29), date(2024, 5, 30), date(2024, 5, 31)],
            ),
        ],
    )
    def test_eom_chains_aug_nov_feb(
        self,
        issue: date,
        maturity: date,
        freq: Frequency,
        expected_eom_true: list[date],
        expected_eom_false: list[date],
    ) -> None:
        sched_true = generate_schedule(
            _ts(
                issue_date=issue,
                maturity_date=maturity,
                frequency=freq,
                eom=True,
                stub_type=StubType.SHORT_LAST,
            )
        )
        dates_true = [sched_true.periods[0].accrual_start] + [
            p.accrual_end for p in sched_true.periods
        ]
        assert dates_true == expected_eom_true

        sched_false = generate_schedule(
            _ts(
                issue_date=issue,
                maturity_date=maturity,
                frequency=freq,
                eom=False,
                stub_type=StubType.SHORT_LAST,
            )
        )
        dates_false = [sched_false.periods[0].accrual_start] + [
            p.accrual_end for p in sched_false.periods
        ]
        assert dates_false == expected_eom_false

    def test_jan31_and_jan30_no_drift(self) -> None:
        # Jan 31 forward monthly with EOM=True: Jan 31 -> Feb 28 -> Mar 31 -> Apr 30 -> May 31.
        sched_eom = generate_schedule(
            _ts(
                issue_date=date(2025, 1, 31),
                maturity_date=date(2025, 5, 31),
                frequency=Frequency.MONTHLY,
                eom=True,
                stub_type=StubType.SHORT_LAST,
            )
        )
        assert [p.accrual_end for p in sched_eom.periods] == [
            date(2025, 2, 28),
            date(2025, 3, 31),
            date(2025, 4, 30),
            date(2025, 5, 31),
        ]

        # Jan 30 forward monthly with EOM=False: Jan 30 -> Feb 28 -> Mar 30 -> Apr 30 -> May 30
        # (never permanently drifts to the 28th!).
        sched_no_eom = generate_schedule(
            _ts(
                issue_date=date(2025, 1, 30),
                maturity_date=date(2025, 5, 30),
                frequency=Frequency.MONTHLY,
                eom=False,
                stub_type=StubType.SHORT_LAST,
            )
        )
        assert [p.accrual_end for p in sched_no_eom.periods] == [
            date(2025, 2, 28),
            date(2025, 3, 30),
            date(2025, 4, 30),
            date(2025, 5, 30),
        ]

        # Extending maturity further keeps earlier dates identical (index k independent of length).
        sched_longer = generate_schedule(
            _ts(
                issue_date=date(2025, 1, 30),
                maturity_date=date(2025, 8, 30),
                frequency=Frequency.MONTHLY,
                eom=False,
                stub_type=StubType.SHORT_LAST,
            )
        )
        assert [p.accrual_end for p in sched_longer.periods[:4]] == [
            p.accrual_end for p in sched_no_eom.periods
        ]

    def test_feb28_vs_feb29_anchor_eom_difference(self) -> None:
        # Anchor 2023-02-28 (non-leap Feb end) forward semiannual to 2024-08-31:
        # EOM=True: 2023-02-28 -> 2023-08-31 -> 2024-02-29 -> 2024-08-31 (3 regular periods).
        # EOM=False: 2023-02-28 -> 2023-08-28 -> 2024-02-28 -> 2024-08-28 -> stub to 2024-08-31.
        s_true = generate_schedule(
            _ts(
                issue_date=date(2023, 2, 28),
                maturity_date=date(2024, 8, 31),
                frequency=Frequency.SEMI,
                eom=True,
                stub_type=StubType.SHORT_LAST,
            )
        )
        s_false = generate_schedule(
            _ts(
                issue_date=date(2023, 2, 28),
                maturity_date=date(2024, 8, 31),
                frequency=Frequency.SEMI,
                eom=False,
                stub_type=StubType.SHORT_LAST,
            )
        )
        assert [p.accrual_end for p in s_true.periods] == [
            date(2023, 8, 31),
            date(2024, 2, 29),
            date(2024, 8, 31),
        ]
        assert [p.accrual_end for p in s_false.periods] == [
            date(2023, 8, 28),
            date(2024, 2, 28),
            date(2024, 8, 28),
            date(2024, 8, 31),
        ]

    def test_holiday_and_weekend_pay_date_adjustments(self) -> None:
        # 2026-01-31 is Saturday; 2026-07-31 is Friday (let's mark 2026-07-31 a holiday).
        cal = HolidayCalendar(holidays=frozenset({date(2026, 7, 31)}))

        # FOLLOWING moves Sat 2026-01-31 -> Mon 2026-02-02, Fri 2026-07-31 -> Mon 2026-08-03.
        foll = generate_schedule(
            _ts(
                issue_date=date(2025, 7, 31),
                maturity_date=date(2026, 7, 31),
                frequency=Frequency.SEMI,
                eom=True,
                bdc=BusinessDayConvention.FOLLOWING,
                calendar=cal,
            )
        )
        assert [p.pay_date for p in foll.periods] == [date(2026, 2, 2), date(2026, 8, 3)]
        # Accrual dates remain unadjusted!
        assert [p.accrual_end for p in foll.periods] == [date(2026, 1, 31), date(2026, 7, 31)]

        # MODIFIED_FOLLOWING rolls backward when FOLLOWING crosses month-end!
        mod_foll = generate_schedule(
            _ts(
                issue_date=date(2025, 7, 31),
                maturity_date=date(2026, 7, 31),
                frequency=Frequency.SEMI,
                eom=True,
                bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
                calendar=cal,
            )
        )
        assert [p.pay_date for p in mod_foll.periods] == [date(2026, 1, 30), date(2026, 7, 30)]

        # PRECEDING moves backward too.
        prec = generate_schedule(
            _ts(
                issue_date=date(2025, 7, 31),
                maturity_date=date(2026, 7, 31),
                frequency=Frequency.SEMI,
                eom=True,
                bdc=BusinessDayConvention.PRECEDING,
                calendar=cal,
            )
        )
        assert [p.pay_date for p in prec.periods] == [date(2026, 1, 30), date(2026, 7, 30)]


class TestSettlementHelpers:
    def test_remaining_periods_and_accrual_period_containing(self) -> None:
        sched = generate_schedule(_ts())
        # Coupon dates: 2020-07-15, 2021-01-15, ..., 2025-01-15.
        # On 2020-07-15 (exact coupon pay_date): flow ON settlement belongs to seller -> 9 left.
        rem_on_cpn = remaining_periods(sched, date(2020, 7, 15))
        assert len(rem_on_cpn) == 9
        assert rem_on_cpn[0].pay_date == date(2021, 1, 15)

        # accrual_period_containing on 2020-07-15 returns the NEW period starting 2020-07-15.
        cur = accrual_period_containing(sched, date(2020, 7, 15))
        assert isinstance(cur, AccrualPeriod)
        assert cur.accrual_start == date(2020, 7, 15)
        assert cur.accrual_end == date(2021, 1, 15)

        # On issue_date: first period
        first = accrual_period_containing(sched, date(2020, 1, 15))
        assert first == sched.periods[0]

        # On maturity_date: None
        assert accrual_period_containing(sched, date(2025, 1, 15)) is None

        # Outside [issue, maturity] raises InvalidMarketDataError
        with pytest.raises(InvalidMarketDataError):
            accrual_period_containing(sched, date(2020, 1, 14))
        with pytest.raises(InvalidMarketDataError):
            accrual_period_containing(sched, date(2025, 1, 16))
        with pytest.raises(InvalidMarketDataError):
            accrual_period_containing(sched, datetime(2021, 1, 15))  # type: ignore[arg-type]
        with pytest.raises(InvalidMarketDataError):
            remaining_periods(sched, datetime(2021, 1, 15))  # type: ignore[arg-type]
        with pytest.raises(InvalidMarketDataError):
            accrual_period_containing(Schedule(periods=()), date(2021, 1, 15))


class TestScheduleAdversarial:
    def test_leap_day_issue_and_one_day_bond(self) -> None:
        leap_ts = _ts(
            issue_date=date(2024, 2, 29),
            maturity_date=date(2028, 2, 29),
            frequency=Frequency.ANNUAL,
            eom=True,
        )
        leap_sched = generate_schedule(leap_ts)
        assert [p.accrual_end for p in leap_sched.periods] == [
            date(2025, 2, 28),
            date(2026, 2, 28),
            date(2027, 2, 28),
            date(2028, 2, 29),
        ]

        one_day_ts = _ts(
            issue_date=date(2025, 6, 10),
            maturity_date=date(2025, 6, 11),
            frequency=Frequency.SEMI,
            day_count=DayCount.ACT_365F,
        )
        one_day = generate_schedule(one_day_ts)
        assert len(one_day) == 1
        assert one_day.periods[0].accrual_start == date(2025, 6, 10)
        assert one_day.periods[0].accrual_end == date(2025, 6, 11)

    def test_maturity_adjacent_holidays_and_hundred_year_bond(self) -> None:
        # Maturity 2025-12-31 with Dec 31 and Jan 1 holidays -> FOLLOWING moves pay_date to Jan 2
        cal = HolidayCalendar(holidays=frozenset({date(2025, 12, 31), date(2026, 1, 1)}))
        ts = _ts(
            issue_date=date(2024, 12, 31),
            maturity_date=date(2025, 12, 31),
            frequency=Frequency.ANNUAL,
            bdc=BusinessDayConvention.FOLLOWING,
            calendar=cal,
        )
        sched = generate_schedule(ts)
        assert sched.periods[-1].accrual_end == date(2025, 12, 31)
        assert sched.periods[-1].pay_date == date(2026, 1, 2)

        # 100-year monthly bond (1200 periods < 5000 limit) succeeds
        century_ts = _ts(
            issue_date=date(2000, 1, 15),
            maturity_date=date(2100, 1, 15),
            frequency=Frequency.MONTHLY,
        )
        century_sched = generate_schedule(century_ts)
        assert len(century_sched) == 1200

    def test_5000_period_guard_and_all_weekend_calendar(self) -> None:
        # 500 years * 12 = 6000 > MAX_SCHEDULE_PERIODS (5000)
        too_long = _ts(
            issue_date=date(2000, 1, 15),
            maturity_date=date(2500, 1, 15),
            frequency=Frequency.MONTHLY,
        )
        assert MAX_SCHEDULE_PERIODS == 5000
        with pytest.raises(InvalidTermSheetError, match="5000"):
            generate_schedule(too_long)

        # All-day blocked calendar raises CalendarError during schedule generation
        blocked = frozenset(date(2025, 1, 15) + timedelta(days=i) for i in range(400))
        blocked_ts = _ts(
            issue_date=date(2024, 1, 15),
            maturity_date=date(2025, 1, 15),
            frequency=Frequency.ANNUAL,
            bdc=BusinessDayConvention.FOLLOWING,
            calendar=HolidayCalendar(holidays=blocked),
        )
        with pytest.raises(CalendarError):
            generate_schedule(blocked_ts)


@st.composite
def _term_sheet_strategy(draw: st.DrawStrategy) -> TermSheet:
    issue = draw(st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31)))
    tenor_days = draw(st.integers(min_value=1, max_value=365 * 20))
    maturity = issue + timedelta(days=tenor_days)
    freq = draw(st.sampled_from(list(Frequency)))
    coupon = (
        Decimal("0")
        if freq is Frequency.ZERO
        else draw(st.decimals(min_value="0", max_value="0.20", places=4))
    )
    dc = draw(st.sampled_from(list(DayCount)))
    bdc = draw(st.sampled_from(list(BusinessDayConvention)))
    eom = draw(st.booleans())
    stub = draw(st.sampled_from(list(StubType)))
    face = draw(st.decimals(min_value="10", max_value="10000", places=2))
    redemption = draw(st.sampled_from([Decimal("100"), Decimal("102.5"), Decimal("98")]))
    return TermSheet(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        bdc=bdc,
        eom=eom,
        stub_type=stub,
        face_value=face,
        redemption=redemption,
    )


class TestScheduleProperties:
    @given(ts=_term_sheet_strategy())
    @settings(max_examples=150)
    def test_schedule_structural_invariants_and_determinism(self, ts: TermSheet) -> None:
        sched1 = generate_schedule(ts)
        sched2 = generate_schedule(ts)
        uncached = _generate_schedule_uncached(ts)

        assert sched1 == sched2 == uncached
        assert len(sched1) >= 1
        assert sched1.periods[0].accrual_start == ts.issue_date
        assert sched1.periods[-1].accrual_end == ts.maturity_date

        total_principal = Decimal("0")
        for idx, period in enumerate(sched1.periods):
            assert period.accrual_start < period.accrual_end
            assert period.coupon_amount >= Decimal("0")
            assert period.principal_amount >= Decimal("0")
            total_principal += period.principal_amount
            if idx > 0:
                prev = sched1.periods[idx - 1]
                assert prev.accrual_end == period.accrual_start
                assert prev.pay_date <= period.pay_date

        expected_principal = ts.face_value * ts.redemption / Decimal("100")
        assert total_principal == expected_principal

    @given(
        issue=st.dates(min_value=date(2015, 1, 1), max_value=date(2030, 12, 28)).filter(
            lambda d: d.day <= 27
        ),
        periods_count=st.integers(min_value=1, max_value=10),
        freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI, Frequency.QUARTERLY]),
        rate=st.decimals(min_value="0.01", max_value="0.15", places=4),
        face=st.decimals(min_value="100", max_value="10000", places=2),
    )
    @settings(max_examples=100)
    def test_thirty_360_regular_coupon_equals_face_rate_over_freq(
        self,
        issue: date,
        periods_count: int,
        freq: Frequency,
        rate: Decimal,
        face: Decimal,
    ) -> None:
        months = (12 // freq.value) * periods_count
        total_months = (issue.year * 12 + (issue.month - 1)) + months
        y, zm = divmod(total_months, 12)
        maturity = date(y, zm + 1, issue.day)
        ts = _ts(
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=rate,
            frequency=freq,
            day_count=DayCount.THIRTY_360_US,
            face_value=face,
            eom=False,
        )
        sched = generate_schedule(ts)
        assert len(sched) == periods_count
        with decimal_context():
            expected = face * rate / Decimal(freq.value)
        for p in sched.periods:
            assert day_count_days(p.accrual_start, p.accrual_end, DayCount.THIRTY_360_US) == (
                360 // freq.value
            )
            assert p.coupon_amount == expected
