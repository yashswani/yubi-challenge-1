"""Day-count convention calculations in exact 50-digit ``Decimal`` arithmetic.

Supported Conventions
---------------------
- ``ACT_360`` (**Actual/360**, ISDA 2006 Section 4.16(e)):
  ``(end - start).days / 360``.
- ``ACT_365F`` (**Actual/365 (Fixed)**, ISDA 2006 Section 4.16(d)):
  ``(end - start).days / 365``.
- ``THIRTY_360_US`` (**30/360 Bond Basis / US**, ISDA 2006 Section 4.16(f) & SIA
  February EOM rules):
  With ``eom=True`` (default when ``eom is None``):
  1. If both ``start`` and ``end`` are the last day of February, ``d2 = 30``.
  2. If ``start`` is the last day of February, ``d1 = 30``.
  3. If ``d2 == 31`` and ``d1 >= 30``, ``d2 = 30``.
  4. If ``d1 == 31``, ``d1 = 30``.
  With ``eom=False``, steps 1-2 are omitted (pure ISDA 30/360 without Feb EOM).
  ``days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)``, fraction = ``days / 360``.
- ``THIRTY_E_360`` (**30E/360 Eurobond Basis**, ISDA 2006 Section 4.16(g)):
  ``d1 = 30`` if ``d1 == 31``; ``d2 = 30`` if ``d2 == 31``.
  ``days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)``, fraction = ``days / 360``.
- ``THIRTY_E_360_ISDA`` (**30E/360 (ISDA)**, ISDA 2006 Section 4.16(h)):
  Requires ``maturity``.
  ``d1 = 30`` if ``d1 == 31`` or ``start`` is the last day of February;
  ``d2 = 30`` if ``d2 == 31`` or (``end`` is the last day of February and ``end != maturity``).
  ``days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)``, fraction = ``days / 360``.
- ``ACT_ACT_ISDA`` (**Actual/Actual (ISDA)**, ISDA 2006 Section 4.16(b)):
  Splits ``[start, end)`` across calendar year boundaries:
  ``sum_y (days_in_year_y / (366 if is_leap(y) else 365))``.
- ``ACT_ACT_ICMA`` (**Actual/Actual (ICMA)**, ISDA 2006 Section 4.16(c) / ICMA Rule 251):
  Requires ``ref_start``, ``ref_end``, and non-zero ``frequency``.
  For a regular single quasi-coupon period ``[ref_start, ref_end]`` containing
  ``[start, end]``: ``days / (frequency * (ref_end - ref_start).days)``.
  For short or long stubs (or spans extending outside a single quasi-period),
  the interval is partitioned across consecutive quasi-coupon periods of
  ``12 // frequency`` months and the per-period ICMA fractions are summed.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Final

from yubi_bond.errors import InvalidMarketDataError
from yubi_bond.models import DayCount, Frequency
from yubi_bond.numerics import decimal_context

_DAYS_IN_MONTH: Final[tuple[int, ...]] = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_D0: Final[Decimal] = Decimal("0")
_D360: Final[Decimal] = Decimal(360)
_D365: Final[Decimal] = Decimal(365)
_D366: Final[Decimal] = Decimal(366)
_FREQ_DECIMALS: Final[dict[int, Decimal]] = {
    1: Decimal(1),
    2: Decimal(2),
    4: Decimal(4),
    12: Decimal(12),
}


def _require_date(value: object, *, field_name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise InvalidMarketDataError(
            f"{field_name} must be a datetime.date, got {type(value).__name__}"
        )
    return value


def _is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _last_day_of_month(year: int, month: int) -> int:
    if month == 2 and (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
        return 29
    return _DAYS_IN_MONTH[month]


def _is_last_day_of_feb(dt: date) -> bool:
    return dt.month == 2 and dt.day == _last_day_of_month(dt.year, 2)


def _is_month_end(dt: date) -> bool:
    return dt.day == _last_day_of_month(dt.year, dt.month)


def _add_months(dt: date, months: int, *, eom: bool) -> date:
    """Shift ``dt`` by ``months`` (positive or negative) preserving month-end if ``eom``."""
    total_months = (dt.year * 12 + (dt.month - 1)) + months
    year, zero_month = divmod(total_months, 12)
    month = zero_month + 1
    last_day = _last_day_of_month(year, month)
    day = last_day if (eom and _is_month_end(dt)) else min(dt.day, last_day)
    return date(year, month, day)


def _thirty_360_us_days(start: date, end: date, *, eom: bool) -> int:
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if eom:
        if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
            d2 = 30
        if _is_last_day_of_feb(start):
            d1 = 30

    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _thirty_e_360_days(start: date, end: date) -> int:
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if d1 == 31:
        d1 = 30
    if d2 == 31:
        d2 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _thirty_e_360_isda_days(start: date, end: date, maturity: date) -> int:
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if d1 == 31 or _is_last_day_of_feb(start):
        d1 = 30
    if d2 == 31 or (_is_last_day_of_feb(end) and end != maturity):
        d2 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _act_act_isda(start: date, end: date) -> Decimal:
    total = _D0
    for year in range(start.year, end.year + 1):
        seg_start = max(start, date(year, 1, 1))
        seg_end = min(end, date(year + 1, 1, 1))
        seg_days = (seg_end - seg_start).days
        if seg_days > 0:
            denom = _D366 if _is_leap_year(year) else _D365
            total += Decimal(seg_days) / denom
    return total


def _quasi_period_chain(
    start: date,
    end: date,
    ref_start: date,
    ref_end: date,
    months_per_period: int,
    *,
    eom: bool,
) -> list[tuple[date, date]]:
    """Build ordered quasi-coupon periods ``[(q_start, q_end), ...]`` covering ``[start, end]``."""
    is_single_quasi = (
        _add_months(ref_start, months_per_period, eom=eom) == ref_end
        or _add_months(ref_end, -months_per_period, eom=eom) == ref_start
    )

    if is_single_quasi:
        anchor_start, anchor_end = ref_start, ref_end
    else:
        # Stub reference period passed directly: align quasi-periods backward
        # from ref_end (standard ICMA Rule 251 convention for front stubs).
        anchor_end = ref_end
        anchor_start = _add_months(anchor_end, -months_per_period, eom=eom)

    periods: list[tuple[date, date]] = [(anchor_start, anchor_end)]

    cur_start = anchor_start
    while start < cur_start:
        prev_start = _add_months(cur_start, -months_per_period, eom=eom)
        periods.append((prev_start, cur_start))
        cur_start = prev_start

    periods.reverse()

    cur_end = anchor_end
    while end > cur_end:
        next_end = _add_months(cur_end, months_per_period, eom=eom)
        periods.append((cur_end, next_end))
        cur_end = next_end

    return periods


def _act_act_icma(
    start: date,
    end: date,
    ref_start: date,
    ref_end: date,
    frequency: Frequency,
    *,
    eom: bool | None,
) -> Decimal:
    freq_val = frequency.value
    months_per_period = 12 // freq_val

    if eom is None:
        inferred_eom = (
            _is_month_end(ref_start)
            and _is_month_end(ref_end)
            and _add_months(ref_start, months_per_period, eom=True) == ref_end
        )
        effective_eom = inferred_eom
    else:
        effective_eom = eom

    freq_dec = _FREQ_DECIMALS.get(freq_val) or Decimal(freq_val)
    if (
        start == ref_start
        and end == ref_end
        and (
            _add_months(ref_start, months_per_period, eom=effective_eom) == ref_end
            or _add_months(ref_end, -months_per_period, eom=effective_eom) == ref_start
        )
    ):
        return Decimal(1) / freq_dec

    quasi_periods = _quasi_period_chain(
        start,
        end,
        ref_start,
        ref_end,
        months_per_period,
        eom=effective_eom,
    )

    total = _D0
    for q_start, q_end in quasi_periods:
        ov_start = start if start > q_start else q_start
        ov_end = end if end < q_end else q_end
        if ov_end > ov_start:
            ov_days = (ov_end - ov_start).days
            ref_days = (q_end - q_start).days
            total += Decimal(ov_days) / (freq_dec * Decimal(ref_days))
    return total


def day_count_days(start: date, end: date, convention: DayCount) -> int:
    """Return the integer day count between ``start`` and ``end`` where meaningful.

    Defined for ``ACT_360``, ``ACT_365F``, ``ACT_ACT_ISDA``, ``ACT_ACT_ICMA``,
    ``THIRTY_360_US`` (with February EOM rules), and ``THIRTY_E_360``. Raises
    :class:`InvalidMarketDataError` for ``THIRTY_E_360_ISDA`` (which depends on
    ``maturity``) or invalid dates/conventions.
    """
    s = _require_date(start, field_name="start")
    e = _require_date(end, field_name="end")
    if not isinstance(convention, DayCount):
        raise InvalidMarketDataError(
            f"convention must be a DayCount enum, got {type(convention).__name__}"
        )
    if e < s:
        raise InvalidMarketDataError(
            f"end date ({e}) must not precede start date ({s})"
        )

    if convention in (
        DayCount.ACT_360,
        DayCount.ACT_365F,
        DayCount.ACT_ACT_ISDA,
        DayCount.ACT_ACT_ICMA,
    ):
        return (e - s).days
    if convention is DayCount.THIRTY_360_US:
        return _thirty_360_us_days(s, e, eom=True)
    if convention is DayCount.THIRTY_E_360:
        return _thirty_e_360_days(s, e)
    if convention is DayCount.THIRTY_E_360_ISDA:
        raise InvalidMarketDataError(
            "day_count_days is not defined for THIRTY_E_360_ISDA without maturity; "
            "use day_count_fraction(..., maturity=...) instead"
        )
    raise InvalidMarketDataError(f"Unsupported DayCount convention: {convention!r}")


def _day_count_fraction_in_ctx(
    s: date,
    e: date,
    convention: DayCount,
    *,
    rs: date | None = None,
    re: date | None = None,
    frequency: Frequency | None = None,
    mat: date | None = None,
    eom: bool | None = None,
) -> Decimal:
    """Internal day-count fraction assuming validated inputs and active ``decimal_context()``."""
    if s == e:
        return _D0
    if convention is DayCount.ACT_360:
        return Decimal((e - s).days) / _D360
    if convention is DayCount.ACT_365F:
        return Decimal((e - s).days) / _D365
    if convention is DayCount.THIRTY_360_US:
        use_eom = True if eom is None else eom
        return Decimal(_thirty_360_us_days(s, e, eom=use_eom)) / _D360
    if convention is DayCount.THIRTY_E_360:
        return Decimal(_thirty_e_360_days(s, e)) / _D360
    if convention is DayCount.THIRTY_E_360_ISDA:
        assert mat is not None
        return Decimal(_thirty_e_360_isda_days(s, e, mat)) / _D360
    if convention is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(s, e)
    if convention is DayCount.ACT_ACT_ICMA:
        assert rs is not None and re is not None and frequency is not None
        return _act_act_icma(s, e, rs, re, frequency, eom=eom)
    raise InvalidMarketDataError(f"Unsupported DayCount convention: {convention!r}")


def day_count_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: Frequency | None = None,
    maturity: date | None = None,
    eom: bool | None = None,
) -> Decimal:
    """Compute the year fraction between ``start`` and ``end`` under ``convention``.

    Args:
        start: Accrual period start date.
        end: Accrual period end date (must satisfy ``end >= start``).
        convention: Day-count convention from :class:`DayCount`.
        ref_start: Reference period start date (required for ``ACT_ACT_ICMA``).
        ref_end: Reference period end date (required for ``ACT_ACT_ICMA``).
        frequency: Coupon frequency (required and non-zero for ``ACT_ACT_ICMA``).
        maturity: Bond maturity date (required for ``THIRTY_E_360_ISDA``).
        eom: End-of-month flag (for ``THIRTY_360_US`` defaults to ``True`` when
            ``None``; for ``ACT_ACT_ICMA`` inferred if ``None``).

    Returns:
        Unquantized 50-digit ``Decimal`` year fraction.
    """
    s = _require_date(start, field_name="start")
    e = _require_date(end, field_name="end")
    if not isinstance(convention, DayCount):
        raise InvalidMarketDataError(
            f"convention must be a DayCount enum, got {type(convention).__name__}"
        )
    if e < s:
        raise InvalidMarketDataError(
            f"end date ({e}) must not precede start date ({s})"
        )
    if eom is not None and not isinstance(eom, bool):
        raise InvalidMarketDataError(
            f"eom must be a bool or None, got {type(eom).__name__}"
        )

    if convention is DayCount.THIRTY_E_360_ISDA:
        if maturity is None:
            raise InvalidMarketDataError(
                "THIRTY_E_360_ISDA requires maturity date to be provided"
            )
        mat = _require_date(maturity, field_name="maturity")
    else:
        mat = None

    if convention is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None:
            raise InvalidMarketDataError(
                "ACT_ACT_ICMA requires both ref_start and ref_end"
            )
        rs = _require_date(ref_start, field_name="ref_start")
        re = _require_date(ref_end, field_name="ref_end")
        if re <= rs:
            raise InvalidMarketDataError(
                f"ACT_ACT_ICMA requires ref_end ({re}) > ref_start ({rs})"
            )
        if not isinstance(frequency, Frequency) or frequency is Frequency.ZERO:
            raise InvalidMarketDataError(
                "ACT_ACT_ICMA requires a non-zero Frequency enum"
            )
    else:
        rs = None
        re = None

    if s == e:
        return _D0

    with decimal_context():
        return _day_count_fraction_in_ctx(
            s,
            e,
            convention,
            rs=rs,
            re=re,
            frequency=frequency,
            mat=mat,
            eom=eom,
        )
