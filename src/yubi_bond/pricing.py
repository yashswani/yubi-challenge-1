"""High-precision ``Decimal`` reference bond pricer and yield-to-maturity solver.

All calculations run inside the isolated 50-digit ``ROUND_HALF_EVEN``
:func:`~yubi_bond.numerics.decimal_context` without intermediate quantization.
Quantization occurs strictly at output boundaries via :func:`quantize_result`.

YieldCompounding Mapping
------------------------
- ``PERIODIC``: Periodic compounding at the bond's coupon frequency ``m``
  (or ``m = 1`` annual effective for ``Frequency.ZERO``).
- ``ANNUAL``: Periodic ``m = 1`` compounding (``(1 + y)^(-t)``).
- ``SEMI_ANNUAL``: Periodic ``m = 2`` compounding.
- ``QUARTERLY``: Periodic ``m = 4`` compounding.
- ``MONTHLY``: Periodic ``m = 12`` compounding.
- ``CONTINUOUS``: Continuous compounding (``exp(-y * t)``).

Discounting Conventions
-----------------------
(a) **Periodic at coupon frequency (SIFMA / Excel PRICE, ODDFPRICE & ICMA convention)**:
    Applies when ``term_sheet.frequency != Frequency.ZERO`` and the compounding
    frequency ``m == term_sheet.frequency.value``. For remaining periods
    (``pay_date > settlement_date``, ex-coupon rule), exponents advance from
    unadjusted accrual dates:

    - When ``settlement_date >= first.accrual_end`` (holiday roll gap), ``e_first = 0``.
    - When ``term_sheet.day_count`` is in the 30/360 family (``THIRTY_360_US``,
      ``THIRTY_E_360``, ``THIRTY_E_360_ISDA``), for **both regular and stub**
      first periods: following Excel ``PRICE`` / ``ODDFPRICE`` / ``ODDFYIELD``
      (basis 0), ``e_first = m * dcf(settlement_date, first.accrual_end)`` under
      the bond's own day count, clamped to
      ``[0, m * dcf(first.accrual_start, first.accrual_end)]`` (the full
      nominal exponent of that period, keeping long stubs ``> 1`` intact while
      returning ``1`` on regular coupon-date settlements).
    - When ``first`` is a regular period and ``term_sheet.day_count`` is
      ``ACT_360`` or ``ACT_365F``:
      ``e_first = min(1, max(0, m * dcf(settlement_date, first.accrual_end)))``
      under the bond's own day count (stubs retain ``ACT_ACT_ICMA``; ``e_first = 1``
      on coupon dates).
    - Otherwise (``ACT_ACT_ICMA``, ``ACT_ACT_ISDA``, or ``ACT_360``/``ACT_365F``
      stub periods): ``e_first = m * ACT_ACT_ICMA(settlement_date, first.accrual_end)``
      (``1`` when regular and ``settlement_date == first.accrual_start``).
    - ``e_k = e_{k-1} + m * ACT_ACT_ICMA(period_k.accrual_start, period_k.accrual_end)``
      (subsequent regular periods advance by exact ``Decimal("1")``).
    - ``DF_k = (1 + y / m) ** (-e_k)``.

    Payment-date business-day adjustments do *not* shift the exponent ``e_k``,
    which preserves the exact par-bond identity (``coupon_rate == yield_rate``
    on a coupon date yields ``clean_price == 100``).

(b) **Other compounding conventions** (``CONTINUOUS``, or periodic ``m`` not
    equal to the coupon frequency):
    Uses ``t_k = ACT/365F(settlement_date, period_k.pay_date)``:

    - ``CONTINUOUS``: ``DF_k = exp(-y * t_k)``.
    - ``ANNUAL`` (``m=1``): ``DF_k = (1 + y) ** (-t_k)``.
    - Other periodic ``m``: ``DF_k = (1 + y / m) ** (-m * t_k)``.

(c) **Zero-coupon bonds** (``Frequency.ZERO``):
    Uses rule (b) over the single redemption cash flow at ``pay_date``, with
    ``PERIODIC`` mapped to ``m = 1``.

Yield Solver Stop Rule
----------------------
The safeguarded Newton solver stops as soon as either:

1. An exact 50-digit root is found (``dirty(y) - target_dirty == Decimal("0")``), or
2. Both ``bracket_width < SOLVER_YIELD_TOL (1e-30)`` AND
   ``|dirty(y) - target_dirty| <= SOLVER_PRICE_TOL * max(1, target_dirty)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, DecimalException
from typing import Final, Literal

from yubi_bond.daycount import _day_count_fraction_in_ctx
from yubi_bond.errors import (
    InvalidMarketDataError,
    InvalidTermSheetError,
    SolverConvergenceError,
)
from yubi_bond.models import (
    CashFlow,
    DayCount,
    Frequency,
    MarketData,
    PricingResult,
    TermSheet,
    YieldCompounding,
)
from yubi_bond.numerics import (
    DEFAULT_OUTPUT_QUANTUM,
    SOLVER_PRICE_TOL,
    SOLVER_YIELD_TOL,
    decimal_context,
    quantize_for_output,
    require_finite_decimal,
)
from yubi_bond.schedule import (
    AccrualPeriod,
    _remaining_periods_valid,
    generate_schedule,
)

MAX_SOLVER_ITERATIONS: Final[int] = 200
MAX_SOLVER_WORK_UNITS: Final[int] = 750_000
MAX_YIELD_UPPER_CAP: Final[Decimal] = Decimal("1000")
_D0: Final[Decimal] = Decimal("0")
_D1: Final[Decimal] = Decimal("1")
_D2: Final[Decimal] = Decimal("2")
_DHALF: Final[Decimal] = Decimal("0.5")
_D010: Final[Decimal] = Decimal("0.10")
_DNEG_99: Final[Decimal] = Decimal("-0.99")
_DNEG_2: Final[Decimal] = Decimal("-2")
_D0001: Final[Decimal] = Decimal("0.0001")
_FREQ_DEC: Final[dict[int, Decimal]] = {
    1: Decimal(1),
    2: Decimal(2),
    4: Decimal(4),
    12: Decimal(12),
}
_THIRTY_360_FAMILY_DAY_COUNTS: Final[frozenset[DayCount]] = frozenset({
    DayCount.THIRTY_360_US,
    DayCount.THIRTY_E_360,
    DayCount.THIRTY_E_360_ISDA,
})
_ACT_FIXED_FIRST_PERIOD_DAY_COUNTS: Final[frozenset[DayCount]] = frozenset({
    DayCount.ACT_360,
    DayCount.ACT_365F,
})


@dataclass(frozen=True, slots=True)
class DiscountTerms:
    """Unified immutable discounting representation for a bond at settlement.

    - ``kind == "POWER"``: ``DF_k = (1 + y / mm) ** (-exponents[k])``.
    - ``kind == "CONTINUOUS"``: ``DF_k = exp(-y * exponents[k])`` with ``mm = 1``.
    """

    cash_flows: tuple[Decimal, ...]
    exponents: tuple[Decimal, ...]
    mm: Decimal
    kind: Literal["POWER", "CONTINUOUS"]
    accrued: Decimal


def _require_date(value: object, *, field_name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise InvalidMarketDataError(
            f"{field_name} must be a datetime.date, got {type(value).__name__}"
        )
    return value


def _require_term_sheet(term_sheet: object) -> TermSheet:
    if not isinstance(term_sheet, TermSheet):
        raise InvalidTermSheetError(
            f"term_sheet must be a TermSheet, got {type(term_sheet).__name__}"
        )
    return term_sheet


def _require_compounding(compounding: object) -> YieldCompounding:
    if not isinstance(compounding, YieldCompounding):
        raise InvalidMarketDataError(
            "compounding must be a YieldCompounding enum, "
            f"got {type(compounding).__name__}"
        )
    return compounding


def _resolve_compounding_frequency(
    compounding: YieldCompounding,
    bond_frequency: Frequency,
) -> int | None:
    """Map ``YieldCompounding`` to integer periods/year, or ``None`` for continuous."""
    if compounding is YieldCompounding.CONTINUOUS:
        return None
    if compounding is YieldCompounding.PERIODIC:
        return 1 if bond_frequency is Frequency.ZERO else bond_frequency.value
    if compounding is YieldCompounding.ANNUAL:
        return 1
    if compounding is YieldCompounding.SEMI_ANNUAL:
        return 2
    if compounding is YieldCompounding.QUARTERLY:
        return 4
    if compounding is YieldCompounding.MONTHLY:
        return 12
    raise InvalidMarketDataError(f"Unsupported YieldCompounding: {compounding!r}")


def _validate_yield_domain(
    yield_rate: Decimal,
    compounding: YieldCompounding,
    comp_freq: int | None,
) -> Decimal:
    y = require_finite_decimal(
        yield_rate,
        field_name="yield_rate",
        error_cls=InvalidMarketDataError,
    )
    if comp_freq is not None:
        lower_bound = -Decimal(comp_freq)
        if y <= lower_bound:
            raise InvalidMarketDataError(
                f"yield_rate ({y}) must be strictly greater than {lower_bound} "
                f"for {compounding.value} compounding"
            )
    return y


def _validate_settlement_and_schedule(
    ts: TermSheet,
    sett: date,
) -> tuple[tuple[AccrualPeriod, ...], date]:
    schedule = generate_schedule(ts)
    final_pay_date = schedule.periods[-1].pay_date

    if sett < ts.issue_date:
        raise InvalidMarketDataError(
            f"settlement_date ({sett}) precedes issue_date ({ts.issue_date})"
        )
    if sett >= final_pay_date:
        raise InvalidMarketDataError(
            f"settlement_date ({sett}) must be strictly before final pay_date "
            f"({final_pay_date})"
        )
    rem = _remaining_periods_valid(schedule, sett)
    if not rem:
        raise InvalidMarketDataError(
            f"No remaining cash flows after settlement_date ({sett})"
        )
    return rem, final_pay_date


def _first_period_exponent_in_ctx(
    ts: TermSheet,
    period: AccrualPeriod,
    sett: date,
    m_dec: Decimal,
) -> Decimal:
    """Compute the first-period discounting exponent inside active ``decimal_context()``."""
    if sett >= period.accrual_end:
        return _D0
    is_regular = (
        period.accrual_start == period.ref_start
        and period.accrual_end == period.ref_end
    )
    if sett == period.accrual_start and is_regular:
        return _D1
    if ts.day_count in _THIRTY_360_FAMILY_DAY_COUNTS:
        dc_frac = _day_count_fraction_in_ctx(
            sett,
            period.accrual_end,
            ts.day_count,
            mat=ts.maturity_date,
            eom=ts.eom,
        )
        full_period_frac = _day_count_fraction_in_ctx(
            period.accrual_start,
            period.accrual_end,
            ts.day_count,
            mat=ts.maturity_date,
            eom=ts.eom,
        )
        full_period_exp = m_dec * full_period_frac
        # Clamp to [0, full_period_exp] rather than [0, 1] because long first/last
        # stubs have full_period_exp > 1 (e.g. 256/180 on an 8.5-month SEMI stub),
        # while settling before accrual_start via a PRECEDING roll cannot push the
        # first-period exponent past that period's total nominal duration.
        return min(full_period_exp, max(_D0, m_dec * dc_frac))
    if is_regular and ts.day_count in _ACT_FIXED_FIRST_PERIOD_DAY_COUNTS:
        dc_frac = _day_count_fraction_in_ctx(
            sett,
            period.accrual_end,
            ts.day_count,
            mat=ts.maturity_date,
            eom=ts.eom,
        )
        # Clamp to [0, 1] because m * day_count_fraction(sett, accrual_end)
        # can slightly exceed 1 on 181-184 day ACT/360 or ACT/365F periods or
        # when sett < accrual_start under a PRECEDING roll, and must stay >= 0
        # so exponents remain well-ordered into subsequent periods.
        return min(_D1, max(_D0, m_dec * dc_frac))
    icma_frac = _day_count_fraction_in_ctx(
        sett,
        period.accrual_end,
        DayCount.ACT_ACT_ICMA,
        rs=period.ref_start,
        re=period.ref_end,
        frequency=ts.frequency,
        mat=ts.maturity_date,
        eom=ts.eom,
    )
    return m_dec * icma_frac


def _build_discount_terms(
    term_sheet: TermSheet,
    settlement_date: date,
    rem_periods: tuple[AccrualPeriod, ...],
    compounding: YieldCompounding,
) -> tuple[list[tuple[Decimal, Decimal]], int | None]:
    """Return ``([(cf_amount, exponent_or_time), ...], comp_freq)``.

    Assumes caller has activated ``decimal_context()`` and validated inputs.
    """
    comp_freq = _resolve_compounding_frequency(compounding, term_sheet.frequency)
    use_icma_periodic = (
        comp_freq is not None
        and term_sheet.frequency is not Frequency.ZERO
        and comp_freq == term_sheet.frequency.value
    )

    terms: list[tuple[Decimal, Decimal]] = []
    if use_icma_periodic:
        assert comp_freq is not None
        m_dec = _FREQ_DEC.get(comp_freq) or Decimal(comp_freq)
        freq = term_sheet.frequency
        mat = term_sheet.maturity_date
        eom = term_sheet.eom
        prev_exp = _D0
        for idx, period in enumerate(rem_periods):
            if idx == 0:
                exp_k = _first_period_exponent_in_ctx(
                    term_sheet, period, settlement_date, m_dec
                )
            else:
                if (
                    period.accrual_start == period.ref_start
                    and period.accrual_end == period.ref_end
                ):
                    step_exp = _D1
                else:
                    icma_frac = _day_count_fraction_in_ctx(
                        period.accrual_start,
                        period.accrual_end,
                        DayCount.ACT_ACT_ICMA,
                        rs=period.ref_start,
                        re=period.ref_end,
                        frequency=freq,
                        mat=mat,
                        eom=eom,
                    )
                    step_exp = m_dec * icma_frac
                exp_k = prev_exp + step_exp
            prev_exp = exp_k
            cf_amt = period.coupon_amount + period.principal_amount
            terms.append((cf_amt, exp_k))
    else:
        for period in rem_periods:
            t_k = _day_count_fraction_in_ctx(
                settlement_date,
                period.pay_date,
                DayCount.ACT_365F,
            )
            cf_amt = period.coupon_amount + period.principal_amount
            terms.append((cf_amt, t_k))

    return terms, comp_freq


def _discount_terms_in_ctx(
    ts: TermSheet,
    sett: date,
    comp: YieldCompounding,
) -> DiscountTerms:
    """Build :class:`DiscountTerms` assuming validated args and active ``decimal_context()``."""
    rem, _final_pay_date = _validate_settlement_and_schedule(ts, sett)
    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    accrued = _accrued_from_remaining_in_ctx(ts, sett, rem)

    use_icma_periodic = (
        comp_freq is not None
        and ts.frequency is not Frequency.ZERO
        and comp_freq == ts.frequency.value
    )
    cfs: list[Decimal] = []
    exps: list[Decimal] = []

    if use_icma_periodic:
        assert comp_freq is not None
        m_dec = _FREQ_DEC.get(comp_freq) or Decimal(comp_freq)
        freq = ts.frequency
        mat = ts.maturity_date
        eom = ts.eom
        prev_exp = _D0
        for idx, period in enumerate(rem):
            if idx == 0:
                exp_k = _first_period_exponent_in_ctx(ts, period, sett, m_dec)
            else:
                if (
                    period.accrual_start == period.ref_start
                    and period.accrual_end == period.ref_end
                ):
                    step_exp = _D1
                else:
                    icma_frac = _day_count_fraction_in_ctx(
                        period.accrual_start,
                        period.accrual_end,
                        DayCount.ACT_ACT_ICMA,
                        rs=period.ref_start,
                        re=period.ref_end,
                        frequency=freq,
                        mat=mat,
                        eom=eom,
                    )
                    step_exp = m_dec * icma_frac
                exp_k = prev_exp + step_exp
            prev_exp = exp_k
            cfs.append(period.coupon_amount + period.principal_amount)
            exps.append(exp_k)
        return DiscountTerms(
            cash_flows=tuple(cfs),
            exponents=tuple(exps),
            mm=m_dec,
            kind="POWER",
            accrued=accrued,
        )

    if comp_freq is None:
        for period in rem:
            t_k = _day_count_fraction_in_ctx(sett, period.pay_date, DayCount.ACT_365F)
            cfs.append(period.coupon_amount + period.principal_amount)
            exps.append(t_k)
        return DiscountTerms(
            cash_flows=tuple(cfs),
            exponents=tuple(exps),
            mm=_D1,
            kind="CONTINUOUS",
            accrued=accrued,
        )

    m_dec = _FREQ_DEC.get(comp_freq) or Decimal(comp_freq)
    if comp_freq == 1:
        for period in rem:
            t_k = _day_count_fraction_in_ctx(sett, period.pay_date, DayCount.ACT_365F)
            cfs.append(period.coupon_amount + period.principal_amount)
            exps.append(t_k)
    else:
        for period in rem:
            t_k = _day_count_fraction_in_ctx(sett, period.pay_date, DayCount.ACT_365F)
            cfs.append(period.coupon_amount + period.principal_amount)
            exps.append(m_dec * t_k)

    return DiscountTerms(
        cash_flows=tuple(cfs),
        exponents=tuple(exps),
        mm=m_dec,
        kind="POWER",
        accrued=accrued,
    )


def discount_terms(
    term_sheet: TermSheet,
    settlement_date: date,
    compounding: YieldCompounding,
) -> DiscountTerms:
    """Build unified :class:`DiscountTerms` for ``term_sheet`` at ``settlement_date``."""
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    with decimal_context():
        return _discount_terms_in_ctx(ts, sett, comp)


def _eval_discount_terms_one_pass(
    dt: DiscountTerms,
    yield_rate: Decimal,
    *,
    compute_second_order: bool,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Evaluate ``(dirty, dP/dy, d2P/dy2, macaulay_num)`` in one pass over ``dt``."""
    dirty = Decimal("0")
    deriv1 = Decimal("0")
    deriv2 = Decimal("0")
    mac_num = Decimal("0")

    try:
        if dt.kind == "CONTINUOUS":
            for cf_amt, t_k in zip(dt.cash_flows, dt.exponents, strict=True):
                if cf_amt == Decimal("0"):
                    continue
                df = (-yield_rate * t_k).exp()
                pv = cf_amt * df
                dirty += pv
                t_pv = t_k * pv
                mac_num += t_pv
                deriv1 -= t_pv
                if compute_second_order:
                    deriv2 += t_k * t_pv
            return dirty, deriv1, deriv2, mac_num

        m_dec = dt.mm
        base = Decimal("1") + yield_rate / m_dec
        inv_m_base = Decimal("1") / (m_dec * base)
        inv_m2_base2 = inv_m_base * inv_m_base if compute_second_order else Decimal("0")
        for cf_amt, exp_k in zip(dt.cash_flows, dt.exponents, strict=True):
            if cf_amt == Decimal("0"):
                continue
            df = base ** (-exp_k)
            pv = cf_amt * df
            dirty += pv
            e_pv = exp_k * pv
            mac_num += e_pv / m_dec
            deriv1 -= e_pv * inv_m_base
            if compute_second_order:
                deriv2 += exp_k * (exp_k + Decimal("1")) * pv * inv_m2_base2
        return dirty, deriv1, deriv2, mac_num
    except DecimalException as exc:
        raise InvalidMarketDataError(
            f"Numerical overflow evaluating yield {yield_rate}: {exc}"
        ) from exc


def _eval_terms_one_pass(
    terms: list[tuple[Decimal, Decimal]],
    yield_rate: Decimal,
    comp_freq: int | None,
    use_icma_periodic: bool,
    *,
    compute_second_order: bool,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Compatibility wrapper converting raw term pairs into :class:`DiscountTerms`."""
    cfs = tuple(cf for cf, _ in terms)
    if comp_freq is None:
        dt = DiscountTerms(
            cash_flows=cfs,
            exponents=tuple(t for _, t in terms),
            mm=Decimal("1"),
            kind="CONTINUOUS",
            accrued=Decimal("0"),
        )
    else:
        m_dec = Decimal(comp_freq)
        exps = (
            tuple(t for _, t in terms)
            if (use_icma_periodic or comp_freq == 1)
            else tuple(m_dec * t for _, t in terms)
        )
        dt = DiscountTerms(
            cash_flows=cfs,
            exponents=exps,
            mm=m_dec,
            kind="POWER",
            accrued=Decimal("0"),
        )
    return _eval_discount_terms_one_pass(
        dt,
        yield_rate,
        compute_second_order=compute_second_order,
    )


def _eval_dirty_and_deriv(
    terms: list[tuple[Decimal, Decimal]],
    yield_rate: Decimal,
    comp_freq: int | None,
    use_icma_periodic: bool,
) -> tuple[Decimal, Decimal]:
    """Evaluate ``(dirty_price, d_dirty / d_yield)`` in active 50-digit context."""
    dirty, deriv1, _deriv2, _mac = _eval_terms_one_pass(
        terms,
        yield_rate,
        comp_freq,
        use_icma_periodic,
        compute_second_order=False,
    )
    return dirty, deriv1


def _risk_from_discount_terms_in_ctx(
    dt: DiscountTerms,
    y: Decimal,
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
    """Compute ``(dirty, mac_dur, mod_dur, convexity, y)`` inside active ``decimal_context()``."""
    dirty, d1, d2, mac_num = _eval_discount_terms_one_pass(
        dt,
        y,
        compute_second_order=True,
    )
    if dirty <= _D0:
        return dirty, _D0, _D0, _D0, y

    positive_terms = [
        (cf, exp)
        for cf, exp in zip(dt.cash_flows, dt.exponents, strict=True)
        if cf > _D0
    ]
    if len(positive_terms) == 1:
        # Cancel PV algebraically for single-flow bonds to avoid 1-ULP
        # multiply/divide rounding at digit 50.
        _, ee_only = positive_terms[0]
        if dt.kind == "CONTINUOUS":
            mac = ee_only
            mod = ee_only
            conv = ee_only * ee_only
        else:
            m_dec = dt.mm
            base = _D1 + y / m_dec
            mac = ee_only / m_dec
            mod = mac / base
            conv = (ee_only * (ee_only + _D1)) / (m_dec * m_dec * base * base)
        return dirty, mac, mod, conv, y

    return dirty, mac_num / dirty, -d1 / dirty, d2 / dirty, y


def _discounted_flows(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    compounding: YieldCompounding,
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
    """Validate inputs and compute ``(dirty, mac_dur, mod_dur, convexity, yield_rate)``."""
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    y = _validate_yield_domain(yield_rate, comp, comp_freq)

    with decimal_context():
        dt = _discount_terms_in_ctx(ts, sett, comp)
        return _risk_from_discount_terms_in_ctx(dt, y)


def _accrued_from_remaining_in_ctx(
    ts: TermSheet,
    sett: date,
    rem: tuple[AccrualPeriod, ...],
) -> Decimal:
    if ts.frequency is Frequency.ZERO:
        return _D0

    period = rem[0]
    if sett <= period.accrual_start:
        return _D0
    if sett >= period.accrual_end:
        return period.coupon_amount

    dcf = _day_count_fraction_in_ctx(
        period.accrual_start,
        sett,
        ts.day_count,
        rs=period.ref_start,
        re=period.ref_end,
        frequency=ts.frequency,
        mat=ts.maturity_date,
        eom=ts.eom,
    )
    return period.outstanding_principal * ts.coupon_rate * dcf


def _accrued_from_remaining(
    ts: TermSheet,
    sett: date,
    rem: tuple[AccrualPeriod, ...],
) -> Decimal:
    with decimal_context():
        return _accrued_from_remaining_in_ctx(ts, sett, rem)


def accrued_interest(
    term_sheet: TermSheet,
    settlement_date: date,
) -> Decimal:
    """Compute exact unquantized accrued interest as of ``settlement_date``.

    Uses the first schedule period with ``pay_date > settlement_date``:
    - Returns ``0`` if ``settlement_date <= period.accrual_start`` or ``Frequency.ZERO``.
    - Returns the full ``period.coupon_amount`` if ``settlement_date >= period.accrual_end``
      (holiday roll gap between ``accrual_end`` and adjusted ``pay_date``).
    - Raises :class:`InvalidMarketDataError` if ``settlement_date < issue_date`` or
      ``settlement_date >= final_pay_date``.
    """
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    rem, _final_pay_date = _validate_settlement_and_schedule(ts, sett)
    return _accrued_from_remaining(ts, sett, rem)


def price_from_yield(
    term_sheet: TermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    compounding: YieldCompounding,
) -> PricingResult:
    """Compute unquantized clean, dirty, and accrued values from ``yield_rate``."""
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    y = _validate_yield_domain(yield_rate, comp, comp_freq)

    with decimal_context():
        dt = _discount_terms_in_ctx(ts, sett, comp)
        dirty, _d1, _d2, _mac_num = _eval_discount_terms_one_pass(
            dt,
            y,
            compute_second_order=False,
        )
        clean = dirty - dt.accrued

    return PricingResult(
        clean_price=clean,
        dirty_price=dirty,
        accrued=dt.accrued,
        yield_rate=y,
    )


def _solve_yield_from_discount_terms_in_ctx(
    dt: DiscountTerms,
    ts: TermSheet,
    comp_freq: int | None,
    target: Decimal,
    max_iterations: int,
) -> Decimal:
    """Solve yield for ``target`` dirty price inside an active ``decimal_context()``."""
    active_exps = [
        exp for cf, exp in zip(dt.cash_flows, dt.exponents, strict=True) if cf != _D0
    ]
    if all(exp == _D0 for exp in active_exps):
        raise InvalidMarketDataError(
            "Remaining cash flows have zero time/exponent to payment; "
            "yield is not uniquely defined"
        )

    # Deterministic per-record solver work budget (zero wall-clock dependency):
    # measured ~0.015s/pass for 5,000 integer powers (weight 1), ~0.25s/pass for
    # Decimal.exp() (weight 15), and ~1.1s/pass for non-integer Decimal base**(-e)
    # (weight 40). Capping at 750,000 bounds every single-record solve under ~5s
    # while leaving 5,000-period integer-ICMA solves (~1.5s) completely unaffected.
    n_flows = len(active_exps)
    if dt.kind == "CONTINUOUS":
        unit_weight = 15
    elif any(exp != exp.to_integral_value() for exp in active_exps):
        # <=1500 flows (up to 100y monthly): ~0.025s/pass -> weight 5 allows ~132 passes (<3.5s)
        # >1500 flows (up to 5000-period DoS): ~1.1s/pass -> weight 65 caps at 2 passes (<3.5s)
        unit_weight = 5 if n_flows <= 1500 else 65
    else:
        unit_weight = 1
    pass_cost = unit_weight * max(n_flows, 1)
    work_used = 0

    def _eval_budgeted(y_val: Decimal) -> tuple[Decimal, Decimal]:
        nonlocal work_used
        work_used += pass_cost
        if work_used > MAX_SOLVER_WORK_UNITS:
            raise SolverConvergenceError(
                f"Yield solver work budget exceeded ({work_used} > {MAX_SOLVER_WORK_UNITS} "
                f"work units across {n_flows} cash flows)"
            )
        p_v, d1_v, _, _ = _eval_discount_terms_one_pass(
            dt, y_val, compute_second_order=False
        )
        return p_v, d1_v

    if comp_freq is not None:
        m_dec = _FREQ_DEC.get(comp_freq) or Decimal(comp_freq)
        lo_floor = _DNEG_99 * m_dec
        lo = max(-_DHALF, -_DHALF * m_dec)
        while True:
            p_lo, _ = _eval_budgeted(lo)
            f_lo = p_lo - target
            if f_lo >= _D0 or lo <= lo_floor:
                break
            lo = max(_DHALF * (lo - m_dec), lo_floor)
        if f_lo < _D0:
            raise InvalidMarketDataError(
                f"Target dirty_price ({target}) exceeds maximum attainable price "
                f"({p_lo}) at lower yield bound ({lo})"
            )
        if f_lo == _D0:
            return lo
    else:
        lo = _DNEG_2
        while True:
            p_lo, _ = _eval_budgeted(lo)
            if p_lo >= target:
                break
            if lo <= -MAX_YIELD_UPPER_CAP:
                raise InvalidMarketDataError(
                    f"Target dirty_price ({target}) exceeds maximum attainable "
                    f"price ({p_lo}) at lower yield bound ({lo})"
                )
            lo = max(lo * _D2, -MAX_YIELD_UPPER_CAP)

        f_lo = p_lo - target
        if f_lo < _D0:
            raise InvalidMarketDataError(
                f"Target dirty_price ({target}) exceeds maximum attainable price "
                f"({p_lo}) at lower yield bound ({lo})"
            )
        if f_lo == _D0:
            return lo

    hi = max(_D010, ts.coupon_rate * _D2)
    if comp_freq is not None and hi <= lo:
        hi = _D010
    while True:
        p_hi, _ = _eval_budgeted(hi)
        f_hi = p_hi - target
        if f_hi <= _D0:
            break
        if hi >= MAX_YIELD_UPPER_CAP:
            raise InvalidMarketDataError(
                f"Target dirty_price ({target}) is below minimum attainable "
                f"price ({p_hi}) at upper yield cap ({MAX_YIELD_UPPER_CAP})"
            )
        hi = min(hi * _D2, MAX_YIELD_UPPER_CAP)

    if f_hi == _D0:
        return hi

    price_tol = SOLVER_PRICE_TOL * max(_D1, target)
    y = (lo + hi) / _D2
    p_y, df_y = _eval_budgeted(y)
    f_y = p_y - target

    two_step_prev_width = hi - lo

    for iteration in range(1, max_iterations + 1):
        if f_y == _D0:
            return y
        if f_y > _D0:
            lo = y
        else:
            hi = y

        width = hi - lo
        if width < SOLVER_YIELD_TOL and abs(f_y) <= price_tol:
            return y

        # Safeguarded Newton step: bisect if derivative is non-negative,
        # candidate leaves open bracket (lo, hi), or bracket fails to shrink
        # by >= 2x over 2 iterations (prevents one-sided quadratic stalling).
        use_bisection = df_y >= _D0
        if not use_bisection:
            y_newton = y - f_y / df_y
            if (
                y_newton <= lo
                or y_newton >= hi
                or (iteration % 2 == 0 and width > _DHALF * two_step_prev_width)
            ):
                use_bisection = True
            else:
                y_next = y_newton
        if use_bisection:
            y_next = (lo + hi) / _D2

        if iteration % 2 == 0:
            two_step_prev_width = width

        y = y_next
        p_y, df_y = _eval_budgeted(y)
        f_y = p_y - target

    raise SolverConvergenceError(
        f"Yield solver exceeded {max_iterations} iterations; "
        f"last bracket=[{lo}, {hi}], width={hi - lo}, residual={f_y}"
    )


def yield_from_dirty_price(
    term_sheet: TermSheet,
    settlement_date: date,
    dirty_price: Decimal,
    compounding: YieldCompounding,
    *,
    max_iterations: int = MAX_SOLVER_ITERATIONS,
) -> Decimal:
    """Solve for yield-to-maturity matching ``dirty_price`` via safeguarded Newton."""
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    target = require_finite_decimal(
        dirty_price,
        field_name="dirty_price",
        error_cls=InvalidMarketDataError,
    )
    if target <= _D0:
        raise InvalidMarketDataError(
            f"dirty_price must be strictly positive, got {target}"
        )
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise InvalidMarketDataError(
            f"max_iterations must be a positive int, got {max_iterations!r}"
        )

    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    with decimal_context():
        dt = _discount_terms_in_ctx(ts, sett, comp)
        return _solve_yield_from_discount_terms_in_ctx(
            dt, ts, comp_freq, target, max_iterations
        )


def yield_from_clean_price(
    term_sheet: TermSheet,
    settlement_date: date,
    clean_price: Decimal,
    compounding: YieldCompounding,
    *,
    max_iterations: int = MAX_SOLVER_ITERATIONS,
) -> Decimal:
    """Solve for yield-to-maturity matching ``clean_price``."""
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    clean = require_finite_decimal(
        clean_price,
        field_name="clean_price",
        error_cls=InvalidMarketDataError,
    )
    if clean <= _D0:
        raise InvalidMarketDataError(
            f"clean_price must be strictly positive, got {clean}"
        )
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise InvalidMarketDataError(
            f"max_iterations must be a positive int, got {max_iterations!r}"
        )

    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    with decimal_context():
        dt = _discount_terms_in_ctx(ts, sett, comp)
        target_dirty = clean + dt.accrued
        return _solve_yield_from_discount_terms_in_ctx(
            dt, ts, comp_freq, target_dirty, max_iterations
        )


def price_from_market_data(
    term_sheet: TermSheet,
    market_data: MarketData,
    *,
    with_risk: bool = False,
) -> PricingResult:
    """Price a bond from either ``market_data.yield_rate`` or ``market_data.clean_price``.

    When ``with_risk=True``, populates ``macaulay_duration``, ``modified_duration``,
    ``convexity``, ``dv01``, and dirty-basis ``yield_elasticity``.
    """
    ts = _require_term_sheet(term_sheet)
    if not isinstance(market_data, MarketData):
        raise InvalidMarketDataError(
            f"market_data must be a MarketData, got {type(market_data).__name__}"
        )

    sett = market_data.settlement_date
    comp = market_data.compounding
    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)

    with decimal_context():
        if market_data.yield_rate is not None:
            y = _validate_yield_domain(market_data.yield_rate, comp, comp_freq)
            dt = _discount_terms_in_ctx(ts, sett, comp)
            if not with_risk:
                dirty, _, _, _ = _eval_discount_terms_one_pass(
                    dt, y, compute_second_order=False
                )
                return PricingResult(
                    clean_price=dirty - dt.accrued,
                    dirty_price=dirty,
                    accrued=dt.accrued,
                    yield_rate=y,
                )
            dirty, mac, mod, conv, _y = _risk_from_discount_terms_in_ctx(dt, y)
            if dirty <= _D0:
                raise InvalidMarketDataError(
                    f"Dirty price must be strictly positive to compute risk, got {dirty}"
                )
            dv01_val = mod * dirty * _D0001
            y_elas = _D0 if y == _D0 else -mod * y
            return PricingResult(
                clean_price=dirty - dt.accrued,
                dirty_price=dirty,
                accrued=dt.accrued,
                yield_rate=y,
                macaulay_duration=mac,
                modified_duration=mod,
                convexity=conv,
                dv01=dv01_val,
                yield_elasticity=y_elas,
            )

        assert market_data.clean_price is not None
        clean = market_data.clean_price
        if clean <= _D0:
            raise InvalidMarketDataError(
                f"clean_price must be strictly positive, got {clean}"
            )
        dt = _discount_terms_in_ctx(ts, sett, comp)
        target_dirty = clean + dt.accrued
        ytm = _solve_yield_from_discount_terms_in_ctx(
            dt, ts, comp_freq, target_dirty, MAX_SOLVER_ITERATIONS
        )
        if not with_risk:
            return PricingResult(
                clean_price=clean,
                dirty_price=target_dirty,
                accrued=dt.accrued,
                yield_rate=ytm,
            )

        rm_dirty, mac, mod, conv, _y = _risk_from_discount_terms_in_ctx(dt, ytm)
        if rm_dirty <= _D0:
            raise InvalidMarketDataError(
                f"Dirty price must be strictly positive to compute risk, got {rm_dirty}"
            )
        dv01_val = mod * rm_dirty * _D0001
        y_elas = _D0 if ytm == _D0 else -mod * ytm
        return PricingResult(
            clean_price=clean,
            dirty_price=target_dirty,
            accrued=dt.accrued,
            yield_rate=ytm,
            macaulay_duration=mac,
            modified_duration=mod,
            convexity=conv,
            dv01=dv01_val,
            yield_elasticity=y_elas,
        )


def quantize_result(
    result: PricingResult,
    quantum: Decimal = DEFAULT_OUTPUT_QUANTUM,
) -> PricingResult:
    """Quantize all fields of ``PricingResult`` strictly at an output boundary."""
    if not isinstance(result, PricingResult):
        raise InvalidMarketDataError(
            f"result must be a PricingResult, got {type(result).__name__}"
        )
    return PricingResult(
        clean_price=quantize_for_output(result.clean_price, quantum),
        dirty_price=quantize_for_output(result.dirty_price, quantum),
        accrued=quantize_for_output(result.accrued, quantum),
        yield_rate=quantize_for_output(result.yield_rate, quantum),
        macaulay_duration=(
            None
            if result.macaulay_duration is None
            else quantize_for_output(result.macaulay_duration, quantum)
        ),
        modified_duration=(
            None
            if result.modified_duration is None
            else quantize_for_output(result.modified_duration, quantum)
        ),
        convexity=(
            None
            if result.convexity is None
            else quantize_for_output(result.convexity, quantum)
        ),
        dv01=(
            None
            if result.dv01 is None
            else quantize_for_output(result.dv01, quantum)
        ),
        yield_elasticity=(
            None
            if result.yield_elasticity is None
            else quantize_for_output(result.yield_elasticity, quantum)
        ),
    )


def present_value(
    cash_flows: tuple[CashFlow, ...],
    settlement_date: date,
    yield_rate: Decimal,
    compounding: YieldCompounding,
    term_sheet: TermSheet,
) -> Decimal:
    """Compute dirty present value of ``cash_flows`` after ``settlement_date``."""
    ts = _require_term_sheet(term_sheet)
    sett = _require_date(settlement_date, field_name="settlement_date")
    comp = _require_compounding(compounding)
    comp_freq = _resolve_compounding_frequency(comp, ts.frequency)
    y = _validate_yield_domain(yield_rate, comp, comp_freq)

    with decimal_context():
        terms: list[tuple[Decimal, Decimal]] = []
        for cf in cash_flows:
            if cf.date > sett:
                t_k = _day_count_fraction_in_ctx(sett, cf.date, DayCount.ACT_365F)
                terms.append((cf.amount, t_k))
        if not terms:
            return _D0
        dirty, _ = _eval_dirty_and_deriv(terms, y, comp_freq, use_icma_periodic=False)
        return dirty


def solve_yield(
    term_sheet: TermSheet,
    settlement_date: date,
    target_clean_price: Decimal,
    compounding: YieldCompounding,
) -> Decimal:
    """Alias for :func:`yield_from_clean_price`."""
    return yield_from_clean_price(
        term_sheet,
        settlement_date,
        target_clean_price,
        compounding,
    )


def price_bond(
    term_sheet: TermSheet,
    market_data: MarketData,
    *,
    with_risk: bool = False,
    include_risk: bool | None = None,
) -> PricingResult:
    """Price a single bond using the ``Decimal`` reference path."""
    opt_in = with_risk if include_risk is None else include_risk
    return price_from_market_data(term_sheet, market_data, with_risk=opt_in)
