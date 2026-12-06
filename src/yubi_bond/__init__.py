"""``yubi_bond``: Deterministic, high-precision fixed-income bond pricing engine."""

from __future__ import annotations

from yubi_bond.calendars import DEFAULT_WEEKEND_DAYS, HolidayCalendar
from yubi_bond.errors import (
    BondEngineError,
    CalendarError,
    InvalidMarketDataError,
    InvalidTermSheetError,
    SolverConvergenceError,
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
from yubi_bond.numerics import (
    DECIMAL_PRECISION,
    DECIMAL_ROUNDING,
    DEFAULT_OUTPUT_QUANTUM,
    FASTPATH_PRICE_TOL,
    FASTPATH_RISK_TOL,
    FASTPATH_YIELD_TOL,
    ROUND_TRIP_PRICE_TOL,
    SOLVER_YIELD_TOL,
    decimal_context,
    get_decimal_context,
    quantize_for_output,
)

__all__ = [
    "BondEngineError",
    "BusinessDayConvention",
    "CalendarError",
    "CashFlow",
    "CashFlowKind",
    "DECIMAL_PRECISION",
    "DECIMAL_ROUNDING",
    "DEFAULT_OUTPUT_QUANTUM",
    "DEFAULT_WEEKEND_DAYS",
    "DayCount",
    "FASTPATH_PRICE_TOL",
    "FASTPATH_RISK_TOL",
    "FASTPATH_YIELD_TOL",
    "Frequency",
    "HolidayCalendar",
    "InvalidMarketDataError",
    "InvalidTermSheetError",
    "MarketData",
    "PricingResult",
    "Quote",
    "ROUND_TRIP_PRICE_TOL",
    "SOLVER_YIELD_TOL",
    "SolverConvergenceError",
    "StubType",
    "TermSheet",
    "YieldCompounding",
    "decimal_context",
    "get_decimal_context",
    "quantize_for_output",
]
