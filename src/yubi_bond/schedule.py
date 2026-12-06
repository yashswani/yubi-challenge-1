"""Deterministic cash-flow schedule generation.

Generates fixed-income accrual periods and cash flows with anchor-based month
arithmetic (preventing day-of-month drift), end-of-month (EOM) preservation,
``SHORT_FIRST`` / ``LONG_FIRST`` / ``SHORT_LAST`` / ``LONG_LAST`` stub handling,
injected business-day calendar adjustments, and optional amortization.

Design Conventions
------------------
- **Unadjusted accrual vs. adjusted payment dates**: ``AccrualPeriod.accrual_start``
  and ``accrual_end`` are kept *unadjusted* so coupon amounts and day-count
  fractions reflect contractual nominal accrual periods without calendar-shift
  distortion, while ``pay_date`` is adjusted per ``TermSheet.bdc`` and
  ``TermSheet.calendar`` (clamped to be non-decreasing across periods).
- **Ex-coupon settlement convention**: :func:`remaining_periods` treats cash
  flows whose ``pay_date == settlement_date`` as belonging to the seller,
  retaining only periods with ``pay_date > settlement_date``.
- **Amortization principal policy**: Total principal repaid across the life of
  a bond must equal ``face_value * redemption / Decimal("100")``. When
  ``amortization_schedule`` is provided, each amortization date must align with
  a scheduled period's ``accrual_end``, coupon is accrued on the period's
  ``outstanding_principal``, and the sum of amortization amounts must equal
  ``face_value * redemption / Decimal("100")``.
- **Bounded LRU cache**: :func:`generate_schedule` caches results in a bounded
  ``functools.lru_cache(maxsize=8192)`` keyed on the frozen, hashable
  ``TermSheet``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
from typing import Final

from yubi_bond.daycount import _day_count_fraction_in_ctx, _last_day_of_month
from yubi_bond.errors import InvalidMarketDataError, InvalidTermSheetError
from yubi_bond.models import (
    CashFlow,
    CashFlowKind,
    Frequency,
    StubType,
    TermSheet,
)
from yubi_bond.numerics import decimal_context

MAX_SCHEDULE_PERIODS: Final[int] = 5000
SCHEDULE_CACHE_MAXSIZE: Final[int] = 8192


def _require_date(value: object, *, field_name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise InvalidMarketDataError(
            f"{field_name} must be a datetime.date, got {type(value).__name__}"
        )
    return value


def _is_month_end(dt: date) -> bool:
    return dt.day == _last_day_of_month(dt.year, dt.month)


def _shift_from_anchor(
    anchor: date,
    step_index: int,
    months_per_period: int,
    *,
    eom: bool,
    anchor_is_eom: bool | None = None,
) -> date:
    """Compute ``anchor + step_index * months_per_period`` months without drift.

    Always computes from ``anchor`` rather than from an intermediate date so
    clamping in short months (e.g. Jan 30 -> Feb 28) never causes permanent
    day-of-month drift on subsequent dates (Mar 30).
    """
    total_months = (anchor.year * 12 + (anchor.month - 1)) + step_index * months_per_period
    year, zero_month = divmod(total_months, 12)
    month = zero_month + 1
    if year < 1 or year > 9999:
        raise InvalidTermSheetError(
            f"Schedule date year {year} out of supported range 1..9999"
        )
    last_day = _last_day_of_month(year, month)
    use_eom = (
        anchor_is_eom
        if anchor_is_eom is not None
        else (eom and _is_month_end(anchor))
    )
    day = last_day if use_eom else min(anchor.day, last_day)
    return date(year, month, day)


@dataclass(frozen=True, slots=True)
class AccrualPeriod:
    """Single contractual accrual and payment period.

    Attributes:
        accrual_start: Unadjusted period accrual start date.
        accrual_end: Unadjusted period accrual end date.
        pay_date: Business-day adjusted cash-flow payment date (non-decreasing
            across periods).
        ref_start: Notional regular period start boundary for ``ACT_ACT_ICMA``.
        ref_end: Notional regular period end boundary for ``ACT_ACT_ICMA``.
        outstanding_principal: Principal balance on which this period's coupon
            accrues.
        coupon_amount: Unquantized ``Decimal`` coupon paid on ``pay_date``.
        principal_amount: Unquantized ``Decimal`` principal paid on ``pay_date``
            (``0`` for non-amortizing periods prior to maturity).
    """

    accrual_start: date
    accrual_end: date
    pay_date: date
    ref_start: date
    ref_end: date
    outstanding_principal: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal


@dataclass(frozen=True, slots=True)
class Schedule:
    """Immutable cash-flow schedule composed of ordered :class:`AccrualPeriod` items."""

    periods: tuple[AccrualPeriod, ...]

    def __len__(self) -> int:
        return len(self.periods)

    def __iter__(self) -> Iterator[AccrualPeriod]:
        return iter(self.periods)

    def to_cash_flows(self) -> tuple[CashFlow, ...]:
        """Expand periods into positive :class:`CashFlow` objects sorted by date.

        Zero-amount flows (e.g. zero-coupon periods or non-amortizing interim
        principal) are omitted. Flows sharing a ``pay_date`` are deterministically
        ordered with ``COUPON`` preceding ``PRINCIPAL``.
        """
        flows: list[CashFlow] = []
        for period in self.periods:
            if period.coupon_amount > Decimal("0"):
                flows.append(
                    CashFlow(
                        date=period.pay_date,
                        amount=period.coupon_amount,
                        kind=CashFlowKind.COUPON,
                    )
                )
            if period.principal_amount > Decimal("0"):
                flows.append(
                    CashFlow(
                        date=period.pay_date,
                        amount=period.principal_amount,
                        kind=CashFlowKind.PRINCIPAL,
                    )
                )
        flows.sort(key=lambda cf: (cf.date, 0 if cf.kind is CashFlowKind.COUPON else 1))
        return tuple(flows)


def _build_backward_unadjusted_periods(
    issue: date,
    maturity: date,
    months: int,
    *,
    eom: bool,
    long_stub: bool,
) -> list[tuple[date, date, date, date]]:
    """Build ``(accrual_start, accrual_end, ref_start, ref_end)`` backward from maturity."""
    anchor_eom = eom and _is_month_end(maturity)
    grid: list[date] = [maturity]
    step = 1
    while True:
        prev_dt = _shift_from_anchor(
            maturity, -step, months, eom=eom, anchor_is_eom=anchor_eom
        )
        grid.append(prev_dt)
        if prev_dt <= issue:
            break
        if step >= MAX_SCHEDULE_PERIODS:
            raise InvalidTermSheetError(
                f"Schedule exceeds maximum allowed {MAX_SCHEDULE_PERIODS} periods"
            )
        step += 1

    grid.reverse()
    # grid[0] <= issue < grid[1] < ... < grid[-1] == maturity
    if grid[0] == issue:
        if len(grid) - 1 > MAX_SCHEDULE_PERIODS:
            raise InvalidTermSheetError(
                f"Schedule exceeds maximum allowed {MAX_SCHEDULE_PERIODS} periods"
            )
        return [
            (grid[i], grid[i + 1], grid[i], grid[i + 1])
            for i in range(len(grid) - 1)
        ]

    # Front stub exists: grid[0] < issue < grid[1].
    if long_stub and len(grid) >= 3:
        # Merge front stub [issue, grid[1]] with adjacent regular [grid[1], grid[2]].
        # Notional reference period is [grid[1], grid[2]] (the regular quasi-period
        # at the end of the long stub from which ACT_ACT_ICMA steps backward).
        periods: list[tuple[date, date, date, date]] = [
            (issue, grid[2], grid[1], grid[2])
        ]
        for i in range(2, len(grid) - 1):
            periods.append((grid[i], grid[i + 1], grid[i], grid[i + 1]))
    else:
        # Short stub (or single stub-only period when len(grid) == 2):
        # notional regular period is [grid[0], grid[1]] from which stub is cut.
        periods = [(issue, grid[1], grid[0], grid[1])]
        for i in range(1, len(grid) - 1):
            periods.append((grid[i], grid[i + 1], grid[i], grid[i + 1]))

    if len(periods) > MAX_SCHEDULE_PERIODS:
        raise InvalidTermSheetError(
            f"Schedule exceeds maximum allowed {MAX_SCHEDULE_PERIODS} periods"
        )
    return periods


def _build_forward_unadjusted_periods(
    issue: date,
    maturity: date,
    months: int,
    *,
    eom: bool,
    long_stub: bool,
) -> list[tuple[date, date, date, date]]:
    """Build ``(accrual_start, accrual_end, ref_start, ref_end)`` forward from issue."""
    anchor_eom = eom and _is_month_end(issue)
    grid: list[date] = [issue]
    step = 1
    while True:
        next_dt = _shift_from_anchor(
            issue, step, months, eom=eom, anchor_is_eom=anchor_eom
        )
        grid.append(next_dt)
        if next_dt >= maturity:
            break
        if step >= MAX_SCHEDULE_PERIODS:
            raise InvalidTermSheetError(
                f"Schedule exceeds maximum allowed {MAX_SCHEDULE_PERIODS} periods"
            )
        step += 1

    # grid[0] == issue < ... < grid[-2] < maturity <= grid[-1]
    if grid[-1] == maturity:
        if len(grid) - 1 > MAX_SCHEDULE_PERIODS:
            raise InvalidTermSheetError(
                f"Schedule exceeds maximum allowed {MAX_SCHEDULE_PERIODS} periods"
            )
        return [
            (grid[i], grid[i + 1], grid[i], grid[i + 1])
            for i in range(len(grid) - 1)
        ]

    # Back stub exists: grid[-2] < maturity < grid[-1].
    if long_stub and len(grid) >= 3:
        # Merge [grid[-3], grid[-2]] with back stub [grid[-2], maturity].
        # Notional reference period is [grid[-3], grid[-2]] (the regular
        # quasi-period at the start of the long stub from which ACT_ACT_ICMA
        # steps forward).
        periods = [
            (grid[i], grid[i + 1], grid[i], grid[i + 1])
            for i in range(len(grid) - 3)
        ]
        periods.append((grid[-3], maturity, grid[-3], grid[-2]))
    else:
        periods = [
            (grid[i], grid[i + 1], grid[i], grid[i + 1])
            for i in range(len(grid) - 2)
        ]
        periods.append((grid[-2], maturity, grid[-2], grid[-1]))

    if len(periods) > MAX_SCHEDULE_PERIODS:
        raise InvalidTermSheetError(
            f"Schedule exceeds maximum allowed {MAX_SCHEDULE_PERIODS} periods"
        )
    return periods


def _resolve_principal_payments(
    term_sheet: TermSheet,
    period_ends: list[date],
) -> list[Decimal]:
    """Validate and map principal repayments onto scheduled period end dates."""
    target_total = term_sheet.face_value * term_sheet.redemption / Decimal("100")

    if term_sheet.amortization_schedule is None:
        principals = [Decimal("0")] * len(period_ends)
        principals[-1] = target_total
        return principals

    end_to_index = {dt: idx for idx, dt in enumerate(period_ends)}
    principals = [Decimal("0")] * len(period_ends)
    amort_total = Decimal("0")
    for amort_date, amort_amount in term_sheet.amortization_schedule:
        if amort_date not in end_to_index:
            raise InvalidTermSheetError(
                f"Amortization date {amort_date} does not align with any scheduled "
                "period accrual_end date"
            )
        idx = end_to_index[amort_date]
        principals[idx] += amort_amount
        amort_total += amort_amount

    if amort_total != target_total:
        raise InvalidTermSheetError(
            f"Amortization schedule sum ({amort_total}) does not equal "
            f"face_value * redemption / 100 ({target_total})"
        )
    return principals


def _generate_schedule_uncached(term_sheet: TermSheet) -> Schedule:
    """Pure uncached implementation of :func:`generate_schedule`."""
    with decimal_context():
        if term_sheet.frequency is Frequency.ZERO:
            pay_date = term_sheet.calendar.adjust(
                term_sheet.maturity_date, term_sheet.bdc
            )
            principals = _resolve_principal_payments(
                term_sheet, [term_sheet.maturity_date]
            )
            period = AccrualPeriod(
                accrual_start=term_sheet.issue_date,
                accrual_end=term_sheet.maturity_date,
                pay_date=pay_date,
                ref_start=term_sheet.issue_date,
                ref_end=term_sheet.maturity_date,
                outstanding_principal=term_sheet.face_value,
                coupon_amount=Decimal("0"),
                principal_amount=principals[0],
            )
            return Schedule(periods=(period,))

        months = 12 // term_sheet.frequency.value
        if term_sheet.stub_type in (StubType.SHORT_FIRST, StubType.LONG_FIRST):
            raw_periods = _build_backward_unadjusted_periods(
                term_sheet.issue_date,
                term_sheet.maturity_date,
                months,
                eom=term_sheet.eom,
                long_stub=(term_sheet.stub_type is StubType.LONG_FIRST),
            )
        else:
            raw_periods = _build_forward_unadjusted_periods(
                term_sheet.issue_date,
                term_sheet.maturity_date,
                months,
                eom=term_sheet.eom,
                long_stub=(term_sheet.stub_type is StubType.LONG_LAST),
            )

        period_ends = [p[1] for p in raw_periods]
        principals = _resolve_principal_payments(term_sheet, period_ends)

        built_periods: list[AccrualPeriod] = []
        outstanding = term_sheet.face_value
        prev_pay_date: date | None = None

        cal = term_sheet.calendar
        bdc = term_sheet.bdc
        dc = term_sheet.day_count
        freq = term_sheet.frequency
        mat = term_sheet.maturity_date
        eom = term_sheet.eom
        coupon_rate = term_sheet.coupon_rate
        has_amort = term_sheet.amortization_schedule is not None

        for idx, (acc_start, acc_end, ref_start, ref_end) in enumerate(raw_periods):
            pay_date = cal._adjust_valid(acc_end, bdc)
            if prev_pay_date is not None and pay_date < prev_pay_date:
                # Defensive guard: unreachable under monotone FOLLOWING, PRECEDING,
                # MODIFIED_FOLLOWING, or UNADJUSTED rules on non-decreasing dates,
                # kept so adjusted pay_date order stays structurally guaranteed.
                pay_date = prev_pay_date
            prev_pay_date = pay_date

            dcf = _day_count_fraction_in_ctx(
                acc_start,
                acc_end,
                dc,
                rs=ref_start,
                re=ref_end,
                frequency=freq,
                mat=mat,
                eom=eom,
            )
            coupon_amt = outstanding * coupon_rate * dcf
            principal_amt = principals[idx]

            built_periods.append(
                AccrualPeriod(
                    accrual_start=acc_start,
                    accrual_end=acc_end,
                    pay_date=pay_date,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    outstanding_principal=outstanding,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                )
            )
            if has_amort:
                outstanding -= principal_amt
                if outstanding < Decimal("0"):
                    outstanding = Decimal("0")

        return Schedule(periods=tuple(built_periods))


@lru_cache(maxsize=SCHEDULE_CACHE_MAXSIZE)
def _generate_schedule_cached(term_sheet: TermSheet) -> Schedule:
    """Bounded LRU-cached schedule builder keyed on frozen ``TermSheet``."""
    return _generate_schedule_uncached(term_sheet)


def generate_schedule(term_sheet: TermSheet) -> Schedule:
    """Generate the deterministic cash-flow :class:`Schedule` for ``term_sheet``.

    Results are memoized in a bounded ``functools.lru_cache`` (``maxsize=8192``)
    keyed on the immutable, hashable ``TermSheet``.
    """
    if not isinstance(term_sheet, TermSheet):
        raise InvalidTermSheetError(
            f"term_sheet must be a TermSheet, got {type(term_sheet).__name__}"
        )
    return _generate_schedule_cached(term_sheet)


def _remaining_periods_valid(
    schedule: Schedule,
    sett: date,
) -> tuple[AccrualPeriod, ...]:
    """Internal remaining_periods assuming validated ``Schedule`` and ``date``."""
    return tuple(p for p in schedule.periods if p.pay_date > sett)


def remaining_periods(
    schedule: Schedule,
    settlement_date: date,
) -> tuple[AccrualPeriod, ...]:
    """Return periods whose ``pay_date`` is strictly after ``settlement_date``.

    Follows the ex-coupon settlement convention: any cash flow whose
    ``pay_date == settlement_date`` belongs to the seller and is excluded.
    """
    if not isinstance(schedule, Schedule):
        raise InvalidMarketDataError(
            f"schedule must be a Schedule, got {type(schedule).__name__}"
        )
    sett = _require_date(settlement_date, field_name="settlement_date")
    return _remaining_periods_valid(schedule, sett)


def accrual_period_containing(
    schedule: Schedule,
    settlement_date: date,
) -> AccrualPeriod | None:
    """Return the period with ``accrual_start <= settlement_date < accrual_end``.

    Returns ``None`` when ``settlement_date == maturity_date``. Raises
    :class:`InvalidMarketDataError` when ``settlement_date`` lies strictly
    outside ``[issue_date, maturity_date]``.
    """
    if not isinstance(schedule, Schedule):
        raise InvalidMarketDataError(
            f"schedule must be a Schedule, got {type(schedule).__name__}"
        )
    if not schedule.periods:
        raise InvalidMarketDataError("schedule contains no accrual periods")
    sett = _require_date(settlement_date, field_name="settlement_date")

    issue_date = schedule.periods[0].accrual_start
    maturity_date = schedule.periods[-1].accrual_end
    if sett < issue_date or sett > maturity_date:
        raise InvalidMarketDataError(
            f"settlement_date ({sett}) lies outside bond life "
            f"[{issue_date}, {maturity_date}]"
        )
    if sett == maturity_date:
        return None
    for period in schedule.periods:
        if period.accrual_start <= sett < period.accrual_end:
            return period
    raise InvalidMarketDataError(
        f"No accrual period found containing settlement_date {sett}"
    )
