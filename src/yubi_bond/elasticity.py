"""Price-yield elasticity and parametric bond demand-elasticity models.

Mathematical Definitions
------------------------
1. **Yield Elasticity of Price**:

   - **Dirty basis**: ``eps_Py = (dP_dirty / P_dirty) / (dy / y) = -ModDur * y``
     (exactly ``0`` when ``y == 0``).
   - **Clean basis**: since accrued interest ``A`` does not depend on yield
     ``y``, ``dP_clean / dy = dP_dirty / dy = -ModDur * P_dirty``. Therefore

     ``eps_Py_clean = (dP_clean / P_clean) / (dy / y) = -ModDur * (P_dirty / P_clean) * y``.

     When ``accrued == 0``, ``P_dirty == P_clean`` and both bases coincide.

2. **Parametric Demand Curves (on CLEAN prices)**:

   - **Isoelastic demand**: ``Q(P) = Q0 * (P / P0) ** eps`` (requires
     ``P, P0, Q0 > 0`` and ``eps < 0`` for a normal downward-sloping bond),
     with constant point elasticity ``(dQ / Q) / (dP / P) = eps``.
   - **Linear demand**: ``Q(P) = a - b * P`` (requires ``P > 0``, ``b > 0``,
     and ``Q(P) > 0``), with point elasticity ``eps(P) = -b * P / Q(P)``.
   - **Arc elasticity (midpoint formula)** between ``(P1, Q1)`` and ``(P2, Q2)``:
     ``((Q2 - Q1) / (Q1 + Q2)) * ((P1 + P2) / (P2 - P1))``.

3. **Closed-Form Isoelastic OLS Estimation**:

   Regresses ``ln(Q_i)`` on ``ln(P_i)`` in 50-digit ``Decimal`` arithmetic.
   When quantities are constant (``S_yy == 0`` and ``S_xx > 0``), the slope
   is exact ``Decimal("0")`` and ``r_squared`` is defined as ``Decimal("1")``
   (zero residual variance / exact horizontal fit).

4. **Yield-Shock Demand Response**:

   Exact repricing across ``y -> y + dy`` with isoelastic demand law
   ``Q1 / Q0 - 1 = (P1 / P0)^eps - 1`` and chained elasticity
   ``eps_Qy = eps_demand * eps_Py_clean``. Because ``eps_demand < 0`` and
   ``eps_Py_clean < 0`` for positive yields, ``eps_Qy > 0``: an increase in
   yield lowers bond price, which increases quantity demanded by price-elastic
   investors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from yubi_bond.errors import BondEngineError, InvalidMarketDataError
from yubi_bond.models import TermSheet, YieldCompounding
from yubi_bond.numerics import decimal_context, require_finite_decimal
from yubi_bond.pricing import (
    _D0,
    _D1,
    _discount_terms_in_ctx,
    _eval_discount_terms_one_pass,
    _require_compounding,
    _require_date,
    _require_term_sheet,
    _resolve_compounding_frequency,
    _risk_from_discount_terms_in_ctx,
    _validate_yield_domain,
)


@dataclass(frozen=True, slots=True)
class DemandCurveParams:
    """Parameters for the isoelastic bond demand curve ``Q(P) = Q0 * (P / P0) ** eps``."""

    reference_price: Decimal
    reference_quantity: Decimal
    elasticity: Decimal

    def __post_init__(self) -> None:
        p0 = require_finite_decimal(
            self.reference_price,
            field_name="reference_price",
            error_cls=InvalidMarketDataError,
        )
        q0 = require_finite_decimal(
            self.reference_quantity,
            field_name="reference_quantity",
            error_cls=InvalidMarketDataError,
        )
        eps = require_finite_decimal(
            self.elasticity,
            field_name="elasticity",
            error_cls=InvalidMarketDataError,
        )
        if p0 <= Decimal("0"):
            raise InvalidMarketDataError(
                f"reference_price must be strictly positive, got {p0}"
            )
        if q0 <= Decimal("0"):
            raise InvalidMarketDataError(
                f"reference_quantity must be strictly positive, got {q0}"
            )
        if eps >= Decimal("0"):
            raise InvalidMarketDataError(
                f"elasticity must be strictly negative for a normal good, got {eps}"
            )


@dataclass(frozen=True, slots=True)
class IsoelasticFitResult:
    """Closed-form OLS fit of ``ln(Q) = intercept + elasticity * ln(P)``."""

    elasticity: Decimal
    intercept: Decimal
    r_squared: Decimal
    n: int

    def __post_init__(self) -> None:
        require_finite_decimal(
            self.elasticity, field_name="elasticity", error_cls=BondEngineError
        )
        require_finite_decimal(
            self.intercept, field_name="intercept", error_cls=BondEngineError
        )
        require_finite_decimal(
            self.r_squared, field_name="r_squared", error_cls=BondEngineError
        )
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 2:
            raise BondEngineError(f"n must be an int >= 2, got {self.n!r}")


@dataclass(frozen=True, slots=True)
class YieldShockDemandResult:
    """Exact clean-price repricing and demand response under a parallel yield shift."""

    old_yield: Decimal
    new_yield: Decimal
    old_clean_price: Decimal
    new_clean_price: Decimal
    pct_price_change: Decimal
    pct_quantity_change: Decimal
    eps_py_clean: Decimal
    eps_qy: Decimal

    def __post_init__(self) -> None:
        for name in (
            "old_yield",
            "new_yield",
            "old_clean_price",
            "new_clean_price",
            "pct_price_change",
            "pct_quantity_change",
            "eps_py_clean",
            "eps_qy",
        ):
            require_finite_decimal(
                getattr(self, name), field_name=name, error_cls=BondEngineError
            )


def yield_elasticity_of_price(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    compounding: YieldCompounding,
    basis: str = "dirty",
) -> Decimal:
    """Compute yield elasticity of price ``(dP/P)/(dy/y)`` on ``'dirty'`` or ``'clean'`` basis."""
    if basis not in ("dirty", "clean"):
        raise InvalidMarketDataError(
            f"basis must be 'dirty' or 'clean', got {basis!r}"
        )

    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    y = _validate_yield_domain(yield_rate, comp, comp_freq)

    with decimal_context():
        dt = _discount_terms_in_ctx(ts, sett, comp)
        dirty, _mac, mod_dur, _conv, _ = _risk_from_discount_terms_in_ctx(dt, y)
        if dirty <= _D0:
            raise InvalidMarketDataError(
                f"Dirty price must be strictly positive to compute risk, got {dirty}"
            )
        if basis == "dirty":
            return _D0 if y == _D0 else -mod_dur * y

        clean_price = dirty - dt.accrued
        if clean_price <= _D0:
            raise InvalidMarketDataError(
                f"clean_price must be strictly positive for clean-basis elasticity, "
                f"got {clean_price}"
            )
        if y == _D0:
            return _D0
        return -mod_dur * (dirty / clean_price) * y


def evaluate_isoelastic_demand(
    price: Decimal,
    reference_price: Decimal,
    reference_quantity: Decimal,
    elasticity: Decimal,
) -> Decimal:
    """Evaluate isoelastic demand ``Q(P) = Q0 * (P / P0)^eps`` on clean price ``P``."""
    p = require_finite_decimal(
        price, field_name="price", error_cls=InvalidMarketDataError
    )
    if p <= Decimal("0"):
        raise InvalidMarketDataError(f"price must be strictly positive, got {p}")
    params = DemandCurveParams(
        reference_price=reference_price,
        reference_quantity=reference_quantity,
        elasticity=elasticity,
    )
    with decimal_context():
        return params.reference_quantity * (
            (p / params.reference_price) ** params.elasticity
        )


def isoelastic_point_elasticity(elasticity: Decimal) -> Decimal:
    """Return constant point elasticity ``eps`` for an isoelastic demand curve."""
    eps = require_finite_decimal(
        elasticity, field_name="elasticity", error_cls=InvalidMarketDataError
    )
    if eps >= Decimal("0"):
        raise InvalidMarketDataError(
            f"elasticity must be strictly negative for a normal good, got {eps}"
        )
    return eps


def demand_quantity(
    price: Decimal,
    params: DemandCurveParams,
) -> Decimal:
    """Evaluate parametric demand ``Q(P) = Q_0 * (P / P_0)^eps`` from :class:`DemandCurveParams`."""
    if not isinstance(params, DemandCurveParams):
        raise InvalidMarketDataError(
            f"params must be a DemandCurveParams, got {type(params).__name__}"
        )
    return evaluate_isoelastic_demand(
        price,
        params.reference_price,
        params.reference_quantity,
        params.elasticity,
    )


def evaluate_linear_demand(
    price: Decimal,
    intercept: Decimal,
    slope: Decimal,
) -> Decimal:
    """Evaluate linear demand ``Q(P) = a - b * P`` requiring ``P, b, Q > 0``."""
    p = require_finite_decimal(
        price, field_name="price", error_cls=InvalidMarketDataError
    )
    a = require_finite_decimal(
        intercept, field_name="intercept", error_cls=InvalidMarketDataError
    )
    b = require_finite_decimal(
        slope, field_name="slope", error_cls=InvalidMarketDataError
    )
    if p <= Decimal("0"):
        raise InvalidMarketDataError(f"price must be strictly positive, got {p}")
    if b <= Decimal("0"):
        raise InvalidMarketDataError(f"slope b must be strictly positive, got {b}")
    with decimal_context():
        q = a - b * p
    if q <= Decimal("0"):
        raise InvalidMarketDataError(
            f"linear demand Q(P) = a - b*P must be strictly positive, got {q}"
        )
    return q


def linear_point_elasticity(
    price: Decimal,
    intercept: Decimal,
    slope: Decimal,
) -> Decimal:
    """Compute point elasticity ``-b * P / Q(P)`` for linear demand ``Q(P) = a - b * P``."""
    q = evaluate_linear_demand(price, intercept, slope)
    with decimal_context():
        return -slope * price / q


def arc_elasticity(
    price_1: Decimal,
    quantity_1: Decimal,
    price_2: Decimal,
    quantity_2: Decimal,
) -> Decimal:
    """Compute midpoint arc elasticity between two ``(price, quantity)`` points."""
    p1 = require_finite_decimal(
        price_1, field_name="price_1", error_cls=InvalidMarketDataError
    )
    q1 = require_finite_decimal(
        quantity_1, field_name="quantity_1", error_cls=InvalidMarketDataError
    )
    p2 = require_finite_decimal(
        price_2, field_name="price_2", error_cls=InvalidMarketDataError
    )
    q2 = require_finite_decimal(
        quantity_2, field_name="quantity_2", error_cls=InvalidMarketDataError
    )
    for name, val in (
        ("price_1", p1),
        ("quantity_1", q1),
        ("price_2", p2),
        ("quantity_2", q2),
    ):
        if val <= Decimal("0"):
            raise InvalidMarketDataError(f"{name} must be strictly positive, got {val}")
    if p1 == p2:
        raise InvalidMarketDataError(
            "price_1 and price_2 must differ for arc_elasticity"
        )
    with decimal_context():
        return ((q2 - q1) / (q1 + q2)) * ((p1 + p2) / (p2 - p1))


def fit_isoelastic_demand(
    prices: Sequence[Decimal],
    quantities: Sequence[Decimal],
) -> IsoelasticFitResult:
    """Fit ``ln(Q) = intercept + elasticity * ln(P)`` via closed-form OLS in Decimal."""
    if isinstance(prices, (str, bytes)) or isinstance(quantities, (str, bytes)):
        raise InvalidMarketDataError("prices and quantities must be sequences of Decimal")
    if len(prices) != len(quantities):
        raise InvalidMarketDataError(
            f"prices length ({len(prices)}) must match quantities length ({len(quantities)})"
        )
    n = len(prices)
    if n < 2:
        raise InvalidMarketDataError(
            f"At least 2 observations are required to fit demand, got {n}"
        )

    validated_p: list[Decimal] = []
    validated_q: list[Decimal] = []
    for idx, (raw_p, raw_q) in enumerate(zip(prices, quantities, strict=True)):
        p = require_finite_decimal(
            raw_p, field_name=f"prices[{idx}]", error_cls=InvalidMarketDataError
        )
        q = require_finite_decimal(
            raw_q, field_name=f"quantities[{idx}]", error_cls=InvalidMarketDataError
        )
        if p <= Decimal("0"):
            raise InvalidMarketDataError(
                f"prices[{idx}] must be strictly positive, got {p}"
            )
        if q <= Decimal("0"):
            raise InvalidMarketDataError(
                f"quantities[{idx}] must be strictly positive, got {q}"
            )
        validated_p.append(p)
        validated_q.append(q)

    with decimal_context():
        if all(q == validated_q[0] for q in validated_q):
            # Constant quantities: slope is identically 0 and residual variance is 0.
            elasticity = Decimal("0")
            intercept = validated_q[0].ln()
            r_squared = Decimal("1")
        else:
            xs = [p.ln() for p in validated_p]
            ys = [q.ln() for q in validated_q]
            n_dec = Decimal(n)
            x_mean = sum(xs, Decimal("0")) / n_dec
            y_mean = sum(ys, Decimal("0")) / n_dec

            s_xx = sum(((x - x_mean) ** 2 for x in xs), Decimal("0"))
            if s_xx == Decimal("0"):
                raise InvalidMarketDataError(
                    "Zero price variance: cannot fit isoelastic demand when all prices are equal"
                )

            s_xy = sum(
                ((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True)),
                Decimal("0"),
            )
            s_yy = sum(((y - y_mean) ** 2 for y in ys), Decimal("0"))

            elasticity = s_xy / s_xx
            intercept = y_mean - elasticity * x_mean
            r_squared = (s_xy * s_xy) / (s_xx * s_yy)

    return IsoelasticFitResult(
        elasticity=elasticity,
        intercept=intercept,
        r_squared=r_squared,
        n=n,
    )


def demand_response_to_yield_shift(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    yield_shift: Decimal,
    compounding: YieldCompounding,
    demand_elasticity: Decimal,
) -> YieldShockDemandResult:
    """Compute exact clean-price and isoelastic demand changes under a yield shift."""
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    y = _validate_yield_domain(yield_rate, comp, comp_freq)
    dy = require_finite_decimal(
        yield_shift, field_name="yield_shift", error_cls=InvalidMarketDataError
    )
    eps = isoelastic_point_elasticity(demand_elasticity)

    with decimal_context():
        new_y = _validate_yield_domain(y + dy, comp, comp_freq)
        dt = _discount_terms_in_ctx(ts, sett, comp)

        dirty0, _mac0, mod_dur0, _conv0, _ = _risk_from_discount_terms_in_ctx(dt, y)
        p0 = dirty0 - dt.accrued

        dirty1, _d1_1, _d2_1, _mac1 = _eval_discount_terms_one_pass(
            dt, new_y, compute_second_order=False
        )
        p1 = dirty1 - dt.accrued

        if p0 <= _D0 or p1 <= _D0:
            raise InvalidMarketDataError(
                f"Clean prices must be strictly positive for demand response, got {p0}, {p1}"
            )
        if dirty0 <= _D0:
            raise InvalidMarketDataError(
                f"Dirty price must be strictly positive to compute risk, got {dirty0}"
            )

        eps_py_clean = _D0 if y == _D0 else -mod_dur0 * (dirty0 / p0) * y
        pct_price_change = (p1 - p0) / p0
        pct_quantity_change = ((p1 / p0) ** eps) - _D1
        eps_qy = eps * eps_py_clean

    return YieldShockDemandResult(
        old_yield=y,
        new_yield=new_y,
        old_clean_price=p0,
        new_clean_price=p1,
        pct_price_change=pct_price_change,
        pct_quantity_change=pct_quantity_change,
        eps_py_clean=eps_py_clean,
        eps_qy=eps_qy,
    )
