"""Known-value, adversarial, and Hypothesis property tests for day-count conventions."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bond.daycount import day_count_days, day_count_fraction
from yubi_bond.errors import InvalidMarketDataError
from yubi_bond.models import DayCount, Frequency
from yubi_bond.numerics import decimal_context

_DATES = st.dates(min_value=date(1950, 1, 1), max_value=date(2050, 12, 31))
_DELTAS = st.integers(min_value=0, max_value=3650)

_ALL_CONVENTIONS = list(DayCount)
_THIRTY_CONVENTIONS = [
    DayCount.THIRTY_360_US,
    DayCount.THIRTY_E_360,
    DayCount.THIRTY_E_360_ISDA,
]


def _dcf_with_defaults(
    start: date,
    end: date,
    conv: DayCount,
) -> Decimal:
    """Invoke ``day_count_fraction`` supplying canonical reference parameters."""
    if conv is DayCount.THIRTY_E_360_ISDA:
        return day_count_fraction(start, end, conv, maturity=date(2099, 12, 31))
    if conv is DayCount.ACT_ACT_ICMA:
        return day_count_fraction(
            start,
            end,
            conv,
            ref_start=date(2020, 1, 15),
            ref_end=date(2020, 7, 15),
            frequency=Frequency.SEMI,
        )
    return day_count_fraction(start, end, conv)


class TestKnownValues:
    def test_act_360_and_act_365f(self) -> None:
        # 2025-01-15 to 2025-07-15: 16 + 28 + 31 + 30 + 31 + 30 + 15 = 181 days.
        start = date(2025, 1, 15)
        end = date(2025, 7, 15)
        with decimal_context():
            expected_360 = Decimal(181) / Decimal(360)
            expected_365 = Decimal(181) / Decimal(365)

        assert day_count_days(start, end, DayCount.ACT_360) == 181
        assert day_count_fraction(start, end, DayCount.ACT_360) == expected_360
        assert day_count_fraction(start, end, DayCount.ACT_365F) == expected_365

        # Leap year 2024: 2024-01-01 to 2025-01-01 has 366 actual days.
        with decimal_context():
            expected_leap_365f = Decimal(366) / Decimal(365)
        assert (
            day_count_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCount.ACT_365F)
            == expected_leap_365f
        )

    def test_thirty_360_us_feb_end_cases(self) -> None:
        # Non-leap Feb 28 to Mar 31: Feb 28 is last day of Feb -> d1=30; d2=31 -> 30.
        # Days = 30*(3-2) + (30-30) = 30 => 30/360 = 1/12.
        with decimal_context():
            one_twelfth = Decimal(30) / Decimal(360)
        assert day_count_days(date(2023, 2, 28), date(2023, 3, 31), DayCount.THIRTY_360_US) == 30
        assert (
            day_count_fraction(date(2023, 2, 28), date(2023, 3, 31), DayCount.THIRTY_360_US)
            == one_twelfth
        )

        # Leap Feb 29 to Mar 31: Feb 29 is last day of Feb -> d1=30; d2=31 -> 30.
        # Days = 30 => 30/360 = 1/12.
        assert day_count_days(date(2024, 2, 29), date(2024, 3, 31), DayCount.THIRTY_360_US) == 30
        assert (
            day_count_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCount.THIRTY_360_US)
            == one_twelfth
        )

        # Leap year Feb 28 (NOT last day of Feb) to Mar 31: d1=28, d2=31 -> 30 + (31-28) = 33.
        with decimal_context():
            expected_33 = Decimal(33) / Decimal(360)
        assert (
            day_count_fraction(date(2024, 2, 28), date(2024, 3, 31), DayCount.THIRTY_360_US)
            == expected_33
        )

        # Non-leap Feb 28 to leap Feb 29: both last day of Feb -> d1=30, d2=30 => 360/360 = 1.
        assert (
            day_count_fraction(date(2023, 2, 28), date(2024, 2, 29), DayCount.THIRTY_360_US)
            == Decimal("1")
        )

        # eom=False disables Feb EOM rule: 2023-02-28 to 2023-03-31 -> d1=28, d2=31 => 33/360.
        assert (
            day_count_fraction(
                date(2023, 2, 28), date(2023, 3, 31), DayCount.THIRTY_360_US, eom=False
            )
            == expected_33
        )

    def test_thirty_e_360_vs_us_on_31st(self) -> None:
        # 2025-03-15 to 2025-03-31:
        # US: d1=15 (<30), so d2 stays 31 => 31 - 15 = 16 days.
        # 30E/360: d2=31 always becomes 30 => 30 - 15 = 15 days.
        s = date(2025, 3, 15)
        e = date(2025, 3, 31)
        with decimal_context():
            expected_us = Decimal(16) / Decimal(360)
            expected_euro = Decimal(15) / Decimal(360)
        assert day_count_fraction(s, e, DayCount.THIRTY_360_US) == expected_us
        assert day_count_fraction(s, e, DayCount.THIRTY_E_360) == expected_euro

        # 2025-01-29 to 2025-03-31:
        # US: 30*(3-1) + (31-29) = 62 days; 30E/360: 30*(3-1) + (30-29) = 61 days.
        assert day_count_days(date(2025, 1, 29), date(2025, 3, 31), DayCount.THIRTY_360_US) == 62
        assert day_count_days(date(2025, 1, 29), date(2025, 3, 31), DayCount.THIRTY_E_360) == 61

    def test_thirty_e_360_isda_maturity_feb_exception(self) -> None:
        # 2023-01-31 to 2023-02-28: d1=31->30.
        # Not maturity: d2=Feb28->30 => 30*(2-1) + (30-30) = 30 days.
        # At maturity: d2=Feb28 stays 28 => 30*(2-1) + (28-30) = 28 days.
        s = date(2023, 1, 31)
        e = date(2023, 2, 28)
        with decimal_context():
            expected_non_mat = Decimal(30) / Decimal(360)
            expected_mat = Decimal(28) / Decimal(360)
        assert (
            day_count_fraction(s, e, DayCount.THIRTY_E_360_ISDA, maturity=date(2025, 2, 28))
            == expected_non_mat
        )
        assert (
            day_count_fraction(s, e, DayCount.THIRTY_E_360_ISDA, maturity=e) == expected_mat
        )

    def test_act_act_isda_across_leap_boundary(self) -> None:
        # 2023-07-01 to 2024-07-01:
        # 2023 (non-leap): Jul 1..Dec 31 inclusive = 31+31+30+31+30+31 = 184 days / 365
        # 2024 (leap):     Jan 1..Jun 30 inclusive = 31+29+31+30+31+30 = 182 days / 366
        with decimal_context():
            expected = Decimal(184) / Decimal(365) + Decimal(182) / Decimal(366)
        actual = day_count_fraction(
            date(2023, 7, 1), date(2024, 7, 1), DayCount.ACT_ACT_ISDA
        )
        assert actual == expected

    def test_act_act_icma_regular_and_stubs(self) -> None:
        # Regular semiannual period 2025-01-15 to 2025-07-15 (181 days): 181/(2*181) = 0.5
        assert day_count_fraction(
            date(2025, 1, 15),
            date(2025, 7, 15),
            DayCount.ACT_ACT_ICMA,
            ref_start=date(2025, 1, 15),
            ref_end=date(2025, 7, 15),
            frequency=Frequency.SEMI,
        ) == Decimal("0.5")

        # Short first stub: 2025-03-01 to 2025-07-15 (31+30+31+30+14 = 136 days)
        # Quasi-period is [2025-01-15, 2025-07-15] (181 days).
        with decimal_context():
            expected_short = Decimal(136) / (Decimal(2) * Decimal(181))
        # Passing quasi-period directly:
        assert (
            day_count_fraction(
                date(2025, 3, 1),
                date(2025, 7, 15),
                DayCount.ACT_ACT_ICMA,
                ref_start=date(2025, 1, 15),
                ref_end=date(2025, 7, 15),
                frequency=Frequency.SEMI,
            )
            == expected_short
        )
        # Passing short stub dates directly also resolves to the same quasi-period:
        assert (
            day_count_fraction(
                date(2025, 3, 1),
                date(2025, 7, 15),
                DayCount.ACT_ACT_ICMA,
                ref_start=date(2025, 3, 1),
                ref_end=date(2025, 7, 15),
                frequency=Frequency.SEMI,
            )
            == expected_short
        )

        # Long first stub: 2024-11-15 to 2025-07-15 (frequency=SEMI).
        # Splits into [2024-11-15, 2025-01-15] (61 days in [2024-07-15, 2025-01-15] = 184 days)
        # and [2025-01-15, 2025-07-15] (181 days in [2025-01-15, 2025-07-15] = 181 days).
        with decimal_context():
            expected_long_first = Decimal(61) / (Decimal(2) * Decimal(184)) + Decimal("0.5")
        assert (
            day_count_fraction(
                date(2024, 11, 15),
                date(2025, 7, 15),
                DayCount.ACT_ACT_ICMA,
                ref_start=date(2024, 11, 15),
                ref_end=date(2025, 7, 15),
                frequency=Frequency.SEMI,
            )
            == expected_long_first
        )

        # Long last stub: 2025-01-15 to 2025-09-15 with regular first quasi-period
        # [2025-01-15, 2025-07-15] -> 0.5 + 62 / (2 * 184).
        with decimal_context():
            expected_long_last = Decimal("0.5") + Decimal(62) / (Decimal(2) * Decimal(184))
        assert (
            day_count_fraction(
                date(2025, 1, 15),
                date(2025, 9, 15),
                DayCount.ACT_ACT_ICMA,
                ref_start=date(2025, 1, 15),
                ref_end=date(2025, 7, 15),
                frequency=Frequency.SEMI,
            )
            == expected_long_last
        )

    def test_act_act_icma_backward_quasi_chain_eom_feb_stub(self) -> None:
        # Odd front stub ending on leap-Feb EOM 2024-02-29 with SEMI, eom=True:
        # Backward quasi-period chain from 2024-02-29 (eom=True):
        #   q3 = [2023-08-31, 2024-02-29] (full 182 days -> 0.5)
        #   q2 = [2023-02-28, 2023-08-31] (full 184 days -> 0.5)
        #   q1 = [2022-08-31, 2023-02-28] (181 days; overlap [2023-01-15, 2023-02-28] = 44 days)
        # If backward stepping ignored eom=True (eom=False), q1 would use 2022-08-28 (184 days).
        # Exact fraction = 44 / (2 * 181) + 0.5 + 0.5 = 44 / 362 + 1.
        with decimal_context():
            expected = Decimal(44) / Decimal(362) + Decimal("1")
        actual = day_count_fraction(
            date(2023, 1, 15),
            date(2024, 2, 29),
            DayCount.ACT_ACT_ICMA,
            ref_start=date(2023, 1, 15),
            ref_end=date(2024, 2, 29),
            frequency=Frequency.SEMI,
            eom=True,
        )
        assert actual == expected


class TestValidationAndAdversarial:
    @pytest.mark.parametrize("conv", _ALL_CONVENTIONS)
    def test_start_equals_end_is_zero_and_end_before_start_raises(
        self, conv: DayCount
    ) -> None:
        d = date(2025, 6, 15)
        assert _dcf_with_defaults(d, d, conv) == Decimal("0")
        with pytest.raises(InvalidMarketDataError, match="precede"):
            _dcf_with_defaults(d, d - timedelta(days=1), conv)

    def test_missing_context_and_bad_types_raise(self) -> None:
        with pytest.raises(InvalidMarketDataError, match="maturity"):
            day_count_fraction(date(2025, 1, 1), date(2025, 7, 1), DayCount.THIRTY_E_360_ISDA)
        with pytest.raises(InvalidMarketDataError, match="ref_start"):
            day_count_fraction(
                date(2025, 1, 1),
                date(2025, 7, 1),
                DayCount.ACT_ACT_ICMA,
                frequency=Frequency.SEMI,
            )
        with pytest.raises(InvalidMarketDataError, match="Frequency"):
            day_count_fraction(
                date(2025, 1, 1),
                date(2025, 7, 1),
                DayCount.ACT_ACT_ICMA,
                ref_start=date(2025, 1, 1),
                ref_end=date(2025, 7, 1),
                frequency=Frequency.ZERO,
            )
        with pytest.raises(InvalidMarketDataError):
            day_count_fraction(
                datetime(2025, 1, 1), date(2025, 7, 1), DayCount.ACT_360
            )
        with pytest.raises(InvalidMarketDataError, match="maturity"):
            day_count_days(date(2025, 1, 1), date(2025, 7, 1), DayCount.THIRTY_E_360_ISDA)

    def test_century_leap_year_and_dec31_boundaries(self) -> None:
        # 1900 is NOT a leap year (365 days); 2000 IS a leap year (366 days).
        assert (
            day_count_fraction(date(1900, 1, 1), date(1901, 1, 1), DayCount.ACT_ACT_ISDA)
            == Decimal("1")
        )
        assert (
            day_count_fraction(date(2000, 1, 1), date(2001, 1, 1), DayCount.ACT_ACT_ISDA)
            == Decimal("1")
        )
        assert day_count_days(date(1900, 1, 1), date(1901, 1, 1), DayCount.ACT_365F) == 365
        assert day_count_days(date(2000, 1, 1), date(2001, 1, 1), DayCount.ACT_365F) == 366

        # 1900-02-28 IS last day of Feb in 30/360 US -> 30 days to 1900-03-31.
        assert (
            day_count_days(date(1900, 2, 28), date(1900, 3, 31), DayCount.THIRTY_360_US) == 30
        )

        # Dec 31 -> Jan 1 year boundary across non-leap (2023) vs leap (2024) year.
        with decimal_context():
            assert day_count_fraction(
                date(2023, 12, 31), date(2024, 1, 1), DayCount.ACT_ACT_ISDA
            ) == Decimal(1) / Decimal(365)
            assert day_count_fraction(
                date(2024, 12, 31), date(2025, 1, 1), DayCount.ACT_ACT_ISDA
            ) == Decimal(1) / Decimal(366)

    @pytest.mark.parametrize("conv", _ALL_CONVENTIONS)
    def test_very_long_100_year_span(self, conv: DayCount) -> None:
        res = _dcf_with_defaults(date(1950, 1, 15), date(2050, 1, 15), conv)
        assert isinstance(res, Decimal)
        assert res.is_finite()
        if conv in (
            DayCount.THIRTY_360_US,
            DayCount.THIRTY_E_360,
            DayCount.THIRTY_E_360_ISDA,
            DayCount.ACT_ACT_ISDA,
            DayCount.ACT_ACT_ICMA,
        ):
            assert res == Decimal("100")


class TestDayCountProperties:
    @given(start=_DATES, delta=_DELTAS, conv=st.sampled_from(_ALL_CONVENTIONS))
    @settings(max_examples=200)
    def test_non_negative_finite_and_zero_diagonal(
        self, start: date, delta: int, conv: DayCount
    ) -> None:
        end = start + timedelta(days=delta)
        res = _dcf_with_defaults(start, end, conv)
        assert type(res) is Decimal
        assert res.is_finite()
        assert res >= Decimal("0")
        assert _dcf_with_defaults(start, start, conv) == Decimal("0")

    @given(
        a=_DATES,
        d1=st.integers(min_value=0, max_value=1500),
        d2=st.integers(min_value=0, max_value=1500),
        conv=st.sampled_from([DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA]),
    )
    @settings(max_examples=200)
    def test_additivity_for_actual_conventions(
        self, a: date, d1: int, d2: int, conv: DayCount
    ) -> None:
        b = a + timedelta(days=d1)
        c = b + timedelta(days=d2)
        with decimal_context():
            lhs = _dcf_with_defaults(a, c, conv)
            rhs = _dcf_with_defaults(a, b, conv) + _dcf_with_defaults(b, c, conv)
            # Non-terminating base-10 fractions (1/360, 1/365, 1/366) can differ by
            # a few ULPs at the 50th significant digit when summed separately.
            assert abs(lhs - rhs) <= Decimal("1e-47")
        assert day_count_days(a, c, conv) == day_count_days(a, b, conv) + day_count_days(
            b, c, conv
        )

    @given(
        a=_DATES,
        d1=st.integers(min_value=0, max_value=1500),
        d2=st.integers(min_value=0, max_value=1500),
        conv=st.sampled_from(_THIRTY_CONVENTIONS),
    )
    @settings(max_examples=200)
    def test_thirty_360_monotone_non_decreasing(
        self, a: date, d1: int, d2: int, conv: DayCount
    ) -> None:
        b = a + timedelta(days=d1)
        c = b + timedelta(days=d2)
        assert _dcf_with_defaults(a, b, conv) <= _dcf_with_defaults(a, c, conv)
