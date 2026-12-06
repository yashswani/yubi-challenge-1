"""Unit, adversarial, and Hypothesis property tests for HolidayCalendar."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bond.calendars import MAX_ADJUSTMENT_DAYS, HolidayCalendar
from yubi_bond.errors import CalendarError
from yubi_bond.models import BusinessDayConvention

_DATES = st.dates(min_value=date(1950, 1, 1), max_value=date(2050, 12, 31))


def _local_holiday_calendar(anchor: date, offsets: list[int]) -> HolidayCalendar:
    """Build a calendar with holidays near ``anchor`` while keeping >=1 bday in month."""
    holidays = frozenset(
        anchor + timedelta(days=off)
        for off in offsets
        if date.min <= anchor + timedelta(days=off) <= date.max
    )
    return HolidayCalendar(holidays=holidays)


class TestCalendarBasics:
    def test_weekend_holiday_and_business_day_checks(self) -> None:
        cal = HolidayCalendar(holidays=frozenset({date(2026, 1, 1), date(2026, 12, 25)}))
        assert cal.is_weekend(date(2026, 1, 3)) is True  # Saturday
        assert cal.is_weekend(date(2026, 1, 4)) is True  # Sunday
        assert cal.is_weekend(date(2026, 1, 1)) is False  # Thursday
        assert cal.is_holiday(date(2026, 1, 1)) is True
        assert cal.is_holiday(date(2026, 1, 2)) is False
        assert cal.is_business_day(date(2026, 1, 1)) is False
        assert cal.is_business_day(date(2026, 1, 2)) is True
        assert cal.is_business_day(date(2026, 1, 3)) is False

    def test_custom_weekend_rule(self) -> None:
        # Friday (4) + Saturday (5) weekend, Sunday (6) is a business day.
        cal = HolidayCalendar(weekend_days=frozenset({4, 5}))
        assert cal.is_weekend(date(2026, 1, 2)) is True  # Friday
        assert cal.is_weekend(date(2026, 1, 3)) is True  # Saturday
        assert cal.is_business_day(date(2026, 1, 4)) is True  # Sunday

        # 7-day calendar with no weekends.
        no_wknd = HolidayCalendar(weekend_days=frozenset())
        assert no_wknd.is_business_day(date(2026, 1, 3)) is True
        assert no_wknd.is_business_day(date(2026, 1, 4)) is True

    def test_adjust_conventions(self) -> None:
        # 2026-01-31 is Saturday; 2026-02-02 is Monday; 2026-01-30 is Friday.
        sat_month_end = date(2026, 1, 31)
        cal = HolidayCalendar(holidays=frozenset({date(2026, 1, 1)}))

        assert cal.adjust(sat_month_end, BusinessDayConvention.UNADJUSTED) == sat_month_end
        assert cal.adjust(sat_month_end, BusinessDayConvention.FOLLOWING) == date(2026, 2, 2)
        assert cal.adjust(sat_month_end, BusinessDayConvention.PRECEDING) == date(2026, 1, 30)
        assert cal.adjust(sat_month_end, BusinessDayConvention.MODIFIED_FOLLOWING) == date(
            2026, 1, 30
        )

        # Mid-month Saturday 2026-01-10: MODIFIED_FOLLOWING rolls forward to Monday 2026-01-12.
        mid_sat = date(2026, 1, 10)
        assert cal.adjust(mid_sat, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 12)

        # Year-end boundary with Jan 1 holiday: 2025-12-31 Wed (bday), 2026-01-01 Thu (holiday).
        assert cal.adjust(date(2026, 1, 1), BusinessDayConvention.FOLLOWING) == date(2026, 1, 2)
        assert cal.adjust(date(2026, 1, 1), BusinessDayConvention.PRECEDING) == date(2025, 12, 31)

    def test_add_business_days(self) -> None:
        cal = HolidayCalendar(holidays=frozenset({date(2026, 1, 1)}))
        # Wed 2025-12-31 + 1 bday skips Thu 2026-01-01 (holiday) -> Fri 2026-01-02
        assert cal.add_business_days(date(2025, 12, 31), 1) == date(2026, 1, 2)
        # +2 bdays skips Sat/Sun -> Mon 2026-01-05
        assert cal.add_business_days(date(2025, 12, 31), 2) == date(2026, 1, 5)
        # Negative offset back to Wed 2025-12-31
        assert cal.add_business_days(date(2026, 1, 5), -2) == date(2025, 12, 31)
        # Zero offset returns date unchanged
        assert cal.add_business_days(date(2026, 1, 3), 0) == date(2026, 1, 3)


class TestCalendarAdversarial:
    def test_all_weekend_calendar_rejected(self) -> None:
        with pytest.raises(CalendarError, match="all 7 days"):
            HolidayCalendar(weekend_days=frozenset(range(7)))

    def test_infinite_loop_guard_raises_calendar_error(self) -> None:
        start = date(2026, 1, 1)
        # Block MAX_ADJUSTMENT_DAYS + 10 consecutive days with holidays.
        blocked = frozenset(start + timedelta(days=i) for i in range(MAX_ADJUSTMENT_DAYS + 10))
        cal = HolidayCalendar(holidays=blocked)

        with pytest.raises(CalendarError, match="No business day found"):
            cal.adjust(start, BusinessDayConvention.FOLLOWING)
        with pytest.raises(CalendarError, match="No business day found"):
            cal.add_business_days(start, 1)

    def test_leap_day_and_century_dates(self) -> None:
        cal = HolidayCalendar(holidays=frozenset({date(2024, 2, 29)}))
        # 2024-02-29 is Thursday (holiday); FOLLOWING crosses to 2024-03-01,
        # so MODIFIED_FOLLOWING rolls back to 2024-02-28.
        assert cal.adjust(date(2024, 2, 29), BusinessDayConvention.FOLLOWING) == date(2024, 3, 1)
        assert cal.adjust(date(2024, 2, 29), BusinessDayConvention.MODIFIED_FOLLOWING) == date(
            2024, 2, 28
        )
        # 1900-02-28 (Wed, 1900 not leap year) and 2000-02-29 (Tue, 2000 leap year)
        plain = HolidayCalendar()
        assert plain.is_business_day(date(1900, 2, 28)) is True
        assert plain.is_business_day(date(2000, 2, 29)) is True

    def test_invalid_inputs_rejected(self) -> None:
        cal = HolidayCalendar()
        with pytest.raises(CalendarError):
            cal.is_business_day(datetime(2026, 1, 15))
        with pytest.raises(CalendarError):
            cal.adjust(date(2026, 1, 15), "FOLLOWING")  # type: ignore[arg-type]
        with pytest.raises(CalendarError):
            cal.add_business_days(date(2026, 1, 15), True)
        with pytest.raises(CalendarError):
            cal.add_business_days(date.max, 1)


class TestCalendarProperties:
    @given(
        d=_DATES,
        offsets=st.lists(st.integers(min_value=-5, max_value=5), max_size=4),
        conv=st.sampled_from(
            [
                BusinessDayConvention.FOLLOWING,
                BusinessDayConvention.PRECEDING,
                BusinessDayConvention.MODIFIED_FOLLOWING,
            ]
        ),
    )
    @settings(max_examples=200)
    def test_adjust_invariants(
        self,
        d: date,
        offsets: list[int],
        conv: BusinessDayConvention,
    ) -> None:
        cal = _local_holiday_calendar(d, offsets)
        adj = cal.adjust(d, conv)

        # Adjusted date is always a business day and idempotent.
        assert cal.is_business_day(adj)
        assert cal.adjust(adj, conv) == adj

        if conv is BusinessDayConvention.FOLLOWING:
            assert adj >= d
        elif conv is BusinessDayConvention.PRECEDING:
            assert adj <= d
        elif conv is BusinessDayConvention.MODIFIED_FOLLOWING:
            # With at most 5 holidays around d and standard Sat/Sun weekends,
            # every calendar month contains business days so MODIFIED_FOLLOWING
            # stays in the same month as d.
            assert (adj.year, adj.month) == (d.year, d.month)

    @given(
        d=_DATES,
        n=st.integers(min_value=-20, max_value=20),
        offsets=st.lists(st.integers(min_value=-10, max_value=10), max_size=5),
    )
    @settings(max_examples=150)
    def test_add_business_days_round_trip(
        self,
        d: date,
        n: int,
        offsets: list[int],
    ) -> None:
        cal = _local_holiday_calendar(d, offsets)
        bday = cal.adjust(d, BusinessDayConvention.FOLLOWING)
        shifted = cal.add_business_days(bday, n)
        assert cal.is_business_day(shifted)
        assert cal.add_business_days(shifted, -n) == bday
