"""Typed exception hierarchy for the ``yubi_bond`` pricing engine.

All domain, market-data, calendar, and numerical solver errors inherit from
:class:`BondEngineError` so callers can handle engine failures uniformly while
still distinguishing specific failure modes.
"""


class BondEngineError(Exception):
    """Base exception for all errors raised by the ``yubi_bond`` engine."""


class InvalidTermSheetError(BondEngineError):
    """Raised when a bond term sheet or cash-flow specification is invalid."""


class InvalidMarketDataError(BondEngineError):
    """Raised when market quote or settlement data is malformed or inconsistent."""


class SolverConvergenceError(BondEngineError):
    """Raised when an iterative numerical solver fails to bracket or converge."""


class CalendarError(BondEngineError):
    """Raised when a holiday calendar is invalid or date adjustment fails."""
