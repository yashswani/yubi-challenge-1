"""Analytical and effective fixed-income interest-rate risk sensitivities.

All risk measures are computed from the dirty price ``P(y)`` in exact 50-digit
``Decimal`` arithmetic via :func:`yubi_bond.pricing._discounted_flows` in a
single pass over remaining cash flows so price and risk never diverge.

Analytical Formulas
-------------------
Rule (a) — Periodic compounding at coupon frequency ``m`` (with ICMA exponents
``e_k``):

- ``P = sum CF_k * (1 + y / m)^(-e_k)``
- ``dP / dy = -sum CF_k * (e_k / m) * (1 + y / m)^(-e_k - 1)``
- ``d2P / dy2 = sum CF_k * (e_k * (e_k + 1) / m^2) * (1 + y / m)^(-e_k - 2)``
- ``Macaulay = (sum (e_k / m) * PV_k) / P``
- ``ModDur = -(1 / P) * (dP / dy)``
- ``Convexity = (1 / P) * (d2P / dy2)``

Rule (b) — Other periodic ``m`` (with ``t_k = ACT/365F``):

- ``P = sum CF_k * (1 + y / m)^(-m * t_k)``
- ``dP / dy = -sum CF_k * t_k * (1 + y / m)^(-m * t_k - 1)``
- ``d2P / dy2 = sum CF_k * (t_k * (m * t_k + 1) / m) * (1 + y / m)^(-m * t_k - 2)``
- ``Macaulay = (sum t_k * PV_k) / P``

Rule (b) — Continuous compounding (``DF_k = exp(-y * t_k)``):

- ``dP / dy = -sum t_k * PV_k``
- ``d2P / dy2 = sum t_k^2 * PV_k``
- ``Macaulay == ModDur = (sum t_k * PV_k) / P``

Dollar Value of a Basis Point (``DV01``):

- ``DV01 = ModDur * P * 0.0001`` (expressed in the term sheet's ``face_value``
  currency units).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from yubi_bond.errors import BondEngineError, InvalidMarketDataError
from yubi_bond.models import MarketData, TermSheet, YieldCompounding
from yubi_bond.numerics import decimal_context, require_finite_decimal
from yubi_bond.pricing import (
    _D0001,
    _discount_terms_in_ctx,
    _require_compounding,
    _require_date,
    _require_term_sheet,
    _resolve_compounding_frequency,
    _risk_from_discount_terms_in_ctx,
    _validate_yield_domain,
    price_from_yield,
)


@dataclass(frozen=True, slots=True)
class RiskMeasures:
    """Immutable analytical fixed-income risk sensitivities for a single bond."""

    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    dirty_price: Decimal

    def __post_init__(self) -> None:
        for name in (
            "macaulay_duration",
            "modified_duration",
            "convexity",
            "dv01",
            "dirty_price",
        ):
            require_finite_decimal(
                getattr(self, name),
                field_name=name,
                error_cls=BondEngineError,
            )


def risk_from_yield(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    compounding: YieldCompounding,
) -> RiskMeasures:
    """Compute Macaulay duration, modified duration, convexity, DV01, and dirty price."""
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    y = _validate_yield_domain(yield_rate, comp, comp_freq)

    with decimal_context():
        dt = _discount_terms_in_ctx(ts, sett, comp)
        dirty, mac, mod, conv, _y = _risk_from_discount_terms_in_ctx(dt, y)
        if dirty <= Decimal("0"):
            raise InvalidMarketDataError(
                f"Dirty price must be strictly positive to compute risk, got {dirty}"
            )
        dv01_val = mod * dirty * _D0001

    return RiskMeasures(
        macaulay_duration=mac,
        modified_duration=mod,
        convexity=conv,
        dv01=dv01_val,
        dirty_price=dirty,
    )


def effective_duration_convexity(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    compounding: YieldCompounding,
    bump: Decimal = Decimal("0.0001"),
) -> tuple[Decimal, Decimal]:
    """Compute central-difference effective duration and convexity via repricing.

    - ``eff_dur = (P(y - h) - P(y + h)) / (2 * P(y) * h)``
    - ``eff_conv = (P(y + h) + P(y - h) - 2 * P(y)) / (P(y) * h^2)``

    Raises :class:`InvalidMarketDataError` if ``bump <= 0``, non-finite, or if
    ``yield_rate - bump`` crosses the yield domain bound.
    """
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    y = _validate_yield_domain(yield_rate, comp, comp_freq)

    h = require_finite_decimal(
        bump,
        field_name="bump",
        error_cls=InvalidMarketDataError,
    )
    if h <= Decimal("0"):
        raise InvalidMarketDataError(f"bump must be strictly positive, got {h}")

    with decimal_context():
        y_dn = y - h
        y_up = y + h

    _validate_yield_domain(y_dn, comp, comp_freq)
    _validate_yield_domain(y_up, comp, comp_freq)

    p0 = price_from_yield(ts, sett, y, comp).dirty_price
    p_up = price_from_yield(ts, sett, y_up, comp).dirty_price
    p_dn = price_from_yield(ts, sett, y_dn, comp).dirty_price

    with decimal_context():
        eff_dur = (p_dn - p_up) / (Decimal("2") * p0 * h)
        eff_conv = (p_up + p_dn - Decimal("2") * p0) / (p0 * h * h)
    return eff_dur, eff_conv


def macaulay_duration(
    term_sheet: TermSheet,
    market_data: MarketData,
    yield_rate: Decimal,
) -> Decimal:
    """Compute Macaulay duration (in years) at ``yield_rate``."""
    return risk_from_yield(
        term_sheet,
        market_data.settlement_date,
        yield_rate,
        market_data.compounding,
    ).macaulay_duration


def modified_duration(
    term_sheet: TermSheet,
    market_data: MarketData,
    yield_rate: Decimal,
) -> Decimal:
    """Compute modified duration at ``yield_rate``."""
    return risk_from_yield(
        term_sheet,
        market_data.settlement_date,
        yield_rate,
        market_data.compounding,
    ).modified_duration


def convexity(
    term_sheet: TermSheet,
    market_data: MarketData,
    yield_rate: Decimal,
) -> Decimal:
    """Compute analytical bond convexity at ``yield_rate``."""
    return risk_from_yield(
        term_sheet,
        market_data.settlement_date,
        yield_rate,
        market_data.compounding,
    ).convexity


def dv01(
    term_sheet: TermSheet,
    market_data: MarketData,
    yield_rate: Decimal,
) -> Decimal:
    """Compute DV01 (price change per 1 bp decrease in yield)."""
    return risk_from_yield(
        term_sheet,
        market_data.settlement_date,
        yield_rate,
        market_data.compounding,
    ).dv01
