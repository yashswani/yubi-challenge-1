"""Numerical precision, Decimal context, and tolerance definitions.

This module is the single source of truth for:
- The 50-digit ``Decimal`` arithmetic context with ``ROUND_HALF_EVEN``.
- Output-boundary quantization via :func:`quantize_for_output`.
- Documented float tolerances separating the ``Decimal`` reference path from
  the vectorized NumPy fast path.

Rule: intermediate math MUST NOT quantize; rounding occurs strictly at output
boundaries.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import Final

from yubi_bond.errors import BondEngineError

DECIMAL_PRECISION: Final[int] = 50
DECIMAL_ROUNDING: Final[str] = ROUND_HALF_EVEN

# Output boundary default: 8 decimal places (sub-basis-point precision for
# institutional clean/dirty prices and yields).
DEFAULT_OUTPUT_QUANTUM: Final[Decimal] = Decimal("0.00000001")

# Stopping tolerances for the Decimal yield solver. Bracket width must shrink
# below SOLVER_YIELD_TOL and price residual below SOLVER_PRICE_TOL * max(1, target).
SOLVER_YIELD_TOL: Final[Decimal] = Decimal("1e-30")
SOLVER_PRICE_TOL: Final[Decimal] = Decimal("1e-30")

# Maximum acceptable |price(yield(P)) - P| round-trip discrepancy in the
# 50-digit Decimal reference pricer, accounting for high-duration dP/dy scaling.
ROUND_TRIP_PRICE_TOL: Final[Decimal] = Decimal("1e-10")

# Vectorized NumPy fast-path tolerances relative to the Decimal reference.
# Tightened from initial heuristic bounds (1e-8 / 1e-7) using 20,000-bond
# cross-validation (price_rel <= 1.904e-14, duration_rel <= 7.156e-15,
# convexity_rel <= 9.486e-15, dv01_rel <= 1.972e-14) and Hypothesis stress
# fuzzing across 100-year monthly bonds, 5000% yields, negative yields, and
# tiny prices (0 counterexamples > 1e-11 across core measures; max observed
# price_rel=3.137e-12, yield_abs=1.116e-12, duration_rel=9.009e-15,
# convexity_rel=1.770e-14, dv01_rel=3.137e-12):
# - Relative tolerances cover price, Macaulay/modified duration, convexity, and DV01.
# - Yield uses an absolute tolerance because yields pass through zero.
# - Chained demand elasticity/percentage response amplifies price tolerance by |eps|;
#   the 500-case random probe produced max_abs=1.618e-11 on a 20.5y price-quoted
#   continuous zero-coupon bond (y=0.9252, eps=-2.6, dy=-0.0070), so
#   FASTPATH_DEMAND_PCT_TOL is set to ~10x that bound (2e-10).
FASTPATH_PRICE_REL_TOL: Final[float] = 1e-11
FASTPATH_YIELD_TOL: Final[float] = 1e-11
FASTPATH_DURATION_REL_TOL: Final[float] = 1e-11
FASTPATH_CONVEXITY_REL_TOL: Final[float] = 1e-11
FASTPATH_DV01_REL_TOL: Final[float] = 1e-11
FASTPATH_DEMAND_PCT_TOL: Final[float] = 2e-10

# Legacy coarse absolute bounds retained for backward compatibility with callers
# checking absolute discrepancies on ~100 par bonds.
FASTPATH_PRICE_TOL: Final[float] = 1e-8
FASTPATH_RISK_TOL: Final[float] = 1e-7


def get_decimal_context() -> Context:
    """Return a fresh 50-digit ``ROUND_HALF_EVEN`` Decimal context."""
    return Context(prec=DECIMAL_PRECISION, rounding=DECIMAL_ROUNDING)


@contextmanager
def decimal_context() -> Iterator[Context]:
    """Activate an isolated 50-digit ``ROUND_HALF_EVEN`` Decimal context."""
    with localcontext(get_decimal_context()) as ctx:
        yield ctx


def require_finite_decimal(
    value: object,
    *,
    field_name: str = "value",
    error_cls: type[BondEngineError] = BondEngineError,
) -> Decimal:
    """Validate that ``value`` is a finite ``Decimal`` (never a naive ``float``)."""
    if type(value) is not Decimal and not isinstance(value, Decimal):
        raise error_cls(
            f"{field_name} must be a Decimal, got {type(value).__name__}"
        )
    if not value.is_finite():
        raise error_cls(f"{field_name} must be finite, got {value!r}")
    return value


def quantize_for_output(
    value: Decimal,
    quantum: Decimal = DEFAULT_OUTPUT_QUANTUM,
    *,
    rounding: str = DECIMAL_ROUNDING,
) -> Decimal:
    """Quantize a finite ``Decimal`` strictly at an output boundary.

    Args:
        value: Unquantized ``Decimal`` computed under full precision.
        quantum: Positive finite quantization step (default ``1e-8``).
        rounding: ``decimal`` rounding mode (default ``ROUND_HALF_EVEN``).

    Returns:
        Quantized ``Decimal`` value.
    """
    val = require_finite_decimal(value, field_name="value")
    q = require_finite_decimal(quantum, field_name="quantum")
    if q <= Decimal("0"):
        raise BondEngineError(f"quantum must be positive, got {q!r}")
    with decimal_context():
        return val.quantize(q, rounding=rounding)
