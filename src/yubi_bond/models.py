"""Core immutable domain models and conventions for the ``yubi_bond`` engine.

All data containers are frozen, slotted dataclasses with strict runtime
validation in ``__post_init__``. Naive floats are rejected wherever exact
``Decimal`` quantities are required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from enum import Enum, StrEnum

from yubi_bond.calendars import HolidayCalendar
from yubi_bond.errors import InvalidMarketDataError, InvalidTermSheetError
from yubi_bond.numerics import require_finite_decimal


class DayCount(StrEnum):
    """Supported day-count conventions."""

    ACT_360 = "ACT_360"
    ACT_365F = "ACT_365F"
    THIRTY_360_US = "THIRTY_360_US"
    THIRTY_E_360 = "THIRTY_E_360"
    THIRTY_E_360_ISDA = "THIRTY_E_360_ISDA"
    ACT_ACT_ISDA = "ACT_ACT_ISDA"
    ACT_ACT_ICMA = "ACT_ACT_ICMA"


class Frequency(int, Enum):
    """Coupon payment frequency per year."""

    ANNUAL = 1
    SEMI = 2
    QUARTERLY = 4
    MONTHLY = 12
    ZERO = 0


class BusinessDayConvention(StrEnum):
    """Business-day roll conventions for coupon and maturity dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class StubType(StrEnum):
    """Schedule stub placement conventions."""

    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class CashFlowKind(StrEnum):
    """Classification of a bond cash flow."""

    COUPON = "COUPON"
    PRINCIPAL = "PRINCIPAL"


class YieldCompounding(StrEnum):
    """Yield-to-maturity compounding conventions."""

    PERIODIC = "PERIODIC"
    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"
    QUARTERLY = "QUARTERLY"
    MONTHLY = "MONTHLY"
    CONTINUOUS = "CONTINUOUS"


def _require_date(
    value: object,
    *,
    field_name: str,
    error_cls: type[InvalidTermSheetError] | type[InvalidMarketDataError],
) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise error_cls(
            f"{field_name} must be a datetime.date, got {type(value).__name__}"
        )
    return value


@dataclass(frozen=True, slots=True)
class TermSheet:
    """Immutable fixed-income bond contract specification.

    Attributes:
        issue_date: Dated/issue date of the bond.
        maturity_date: Final scheduled maturity date (strictly after ``issue_date``).
        coupon_rate: Annualized coupon rate as a ``Decimal`` fraction
            (e.g. ``Decimal("0.05")`` for 5% p.a.). Must be finite and ``>= 0``.
        frequency: Coupon payment frequency per year.
        day_count: Day-count convention for accrual and periods.
        bdc: Business-day adjustment convention.
        eom: End-of-month schedule preservation flag.
        stub_type: Stub placement rule when tenor is not an integer number of periods.
        face_value: Contractual notional / face value (finite ``Decimal > 0``).
        redemption: Final redemption value per ``face_value`` basis (default ``100``).
        calendar: Injected immutable :class:`HolidayCalendar`.
        amortization_schedule: Optional immutable tuple of ``(date, Decimal)``
            principal repayment entries with strictly increasing dates in
            ``(issue_date, maturity_date]``.
    """

    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: Frequency
    day_count: DayCount
    bdc: BusinessDayConvention
    eom: bool
    stub_type: StubType
    face_value: Decimal
    redemption: Decimal = Decimal("100")
    calendar: HolidayCalendar = field(default_factory=HolidayCalendar)
    amortization_schedule: tuple[tuple[date, Decimal], ...] | None = None

    def __post_init__(self) -> None:
        issue = _require_date(
            self.issue_date, field_name="issue_date", error_cls=InvalidTermSheetError
        )
        maturity = _require_date(
            self.maturity_date,
            field_name="maturity_date",
            error_cls=InvalidTermSheetError,
        )
        if maturity <= issue:
            raise InvalidTermSheetError(
                f"maturity_date ({maturity}) must be strictly after issue_date ({issue})"
            )

        coupon = require_finite_decimal(
            self.coupon_rate,
            field_name="coupon_rate",
            error_cls=InvalidTermSheetError,
        )
        if coupon < Decimal("0"):
            raise InvalidTermSheetError(
                f"coupon_rate must be non-negative, got {coupon}"
            )

        if not isinstance(self.frequency, Frequency):
            raise InvalidTermSheetError(
                f"frequency must be a Frequency enum, got {type(self.frequency).__name__}"
            )
        if not isinstance(self.day_count, DayCount):
            raise InvalidTermSheetError(
                f"day_count must be a DayCount enum, got {type(self.day_count).__name__}"
            )
        if not isinstance(self.bdc, BusinessDayConvention):
            raise InvalidTermSheetError(
                "bdc must be a BusinessDayConvention enum, "
                f"got {type(self.bdc).__name__}"
            )
        if not isinstance(self.eom, bool):
            raise InvalidTermSheetError(
                f"eom must be a bool, got {type(self.eom).__name__}"
            )
        if not isinstance(self.stub_type, StubType):
            raise InvalidTermSheetError(
                f"stub_type must be a StubType enum, got {type(self.stub_type).__name__}"
            )

        if self.frequency is Frequency.ZERO and coupon != Decimal("0"):
            raise InvalidTermSheetError(
                "Frequency.ZERO bonds must have coupon_rate == Decimal('0'), "
                f"got {coupon}"
            )

        face = require_finite_decimal(
            self.face_value,
            field_name="face_value",
            error_cls=InvalidTermSheetError,
        )
        if face <= Decimal("0"):
            raise InvalidTermSheetError(
                f"face_value must be strictly positive, got {face}"
            )

        redemp = require_finite_decimal(
            self.redemption,
            field_name="redemption",
            error_cls=InvalidTermSheetError,
        )
        if redemp <= Decimal("0"):
            raise InvalidTermSheetError(
                f"redemption must be strictly positive, got {redemp}"
            )

        if not isinstance(self.calendar, HolidayCalendar):
            raise InvalidTermSheetError(
                "calendar must be a HolidayCalendar, "
                f"got {type(self.calendar).__name__}"
            )

        if self.amortization_schedule is not None:
            if not isinstance(self.amortization_schedule, tuple):
                raise InvalidTermSheetError(
                    "amortization_schedule must be a tuple of (date, Decimal) pairs, "
                    f"got {type(self.amortization_schedule).__name__}"
                )
            if len(self.amortization_schedule) == 0:
                raise InvalidTermSheetError(
                    "amortization_schedule cannot be empty when provided; use None instead"
                )
            prev_date: date | None = None
            for idx, entry in enumerate(self.amortization_schedule):
                if not isinstance(entry, tuple) or len(entry) != 2:
                    raise InvalidTermSheetError(
                        f"amortization_schedule[{idx}] must be a (date, Decimal) pair"
                    )
                amort_date, amort_amount = entry
                dt = _require_date(
                    amort_date,
                    field_name=f"amortization_schedule[{idx}].date",
                    error_cls=InvalidTermSheetError,
                )
                if dt <= issue or dt > maturity:
                    raise InvalidTermSheetError(
                        f"amortization_schedule[{idx}] date {dt} must lie in "
                        f"(issue_date={issue}, maturity_date={maturity}]"
                    )
                if prev_date is not None and dt <= prev_date:
                    raise InvalidTermSheetError(
                        "amortization_schedule dates must be strictly increasing: "
                        f"{prev_date} >= {dt}"
                    )
                amt = require_finite_decimal(
                    amort_amount,
                    field_name=f"amortization_schedule[{idx}].amount",
                    error_cls=InvalidTermSheetError,
                )
                if amt <= Decimal("0"):
                    raise InvalidTermSheetError(
                        f"amortization_schedule[{idx}] amount must be > 0, got {amt}"
                    )
                prev_date = dt


@dataclass(frozen=True, slots=True)
class MarketData:
    """Immutable market quote for pricing or yield solving.

    Exactly one of ``clean_price`` or ``yield_rate`` must be provided.
    """

    settlement_date: date
    clean_price: Decimal | None = None
    yield_rate: Decimal | None = None
    compounding: YieldCompounding = YieldCompounding.SEMI_ANNUAL

    def __post_init__(self) -> None:
        _require_date(
            self.settlement_date,
            field_name="settlement_date",
            error_cls=InvalidMarketDataError,
        )

        has_price = self.clean_price is not None
        has_yield = self.yield_rate is not None
        if has_price == has_yield:
            raise InvalidMarketDataError(
                "MarketData requires exactly one of clean_price or yield_rate"
            )

        if self.clean_price is not None:
            price = require_finite_decimal(
                self.clean_price,
                field_name="clean_price",
                error_cls=InvalidMarketDataError,
            )
            if price <= Decimal("0"):
                raise InvalidMarketDataError(
                    f"clean_price must be strictly positive, got {price}"
                )

        if self.yield_rate is not None:
            require_finite_decimal(
                self.yield_rate,
                field_name="yield_rate",
                error_cls=InvalidMarketDataError,
            )

        if not isinstance(self.compounding, YieldCompounding):
            raise InvalidMarketDataError(
                "compounding must be a YieldCompounding enum, "
                f"got {type(self.compounding).__name__}"
            )


Quote = MarketData


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single scheduled coupon or principal cash flow."""

    date: date
    amount: Decimal
    kind: CashFlowKind

    def __post_init__(self) -> None:
        _require_date(
            self.date, field_name="date", error_cls=InvalidTermSheetError
        )
        amt = require_finite_decimal(
            self.amount, field_name="amount", error_cls=InvalidTermSheetError
        )
        if amt < Decimal("0"):
            raise InvalidTermSheetError(
                f"CashFlow amount must be non-negative, got {amt}"
            )
        if not isinstance(self.kind, CashFlowKind):
            raise InvalidTermSheetError(
                f"kind must be a CashFlowKind enum, got {type(self.kind).__name__}"
            )


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Immutable valuation and optional risk output for a single bond.

    Note: ``yield_rate`` is used instead of ``yield`` because ``yield`` is a
    reserved keyword in Python.
    """

    clean_price: Decimal
    dirty_price: Decimal
    accrued: Decimal
    yield_rate: Decimal
    macaulay_duration: Decimal | None = None
    modified_duration: Decimal | None = None
    convexity: Decimal | None = None
    dv01: Decimal | None = None
    yield_elasticity: Decimal | None = None

    def __post_init__(self) -> None:
        require_finite_decimal(self.clean_price, field_name="clean_price")
        require_finite_decimal(self.dirty_price, field_name="dirty_price")
        require_finite_decimal(self.accrued, field_name="accrued")
        require_finite_decimal(self.yield_rate, field_name="yield_rate")

        for name in (
            "macaulay_duration",
            "modified_duration",
            "convexity",
            "dv01",
            "yield_elasticity",
        ):
            val = getattr(self, name)
            if val is not None:
                require_finite_decimal(val, field_name=name)
