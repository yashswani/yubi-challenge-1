"""Holiday calendar model and deterministic business-day adjustment logic.

Calendars store an injected immutable ``frozenset`` of holiday dates and a
configurable set of weekend weekdays (``0=Monday`` .. ``6=Sunday``). No country
or exchange calendars are hardcoded inside the engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

from yubi_bond.errors import CalendarError

if TYPE_CHECKING:
    from yubi_bond.models import BusinessDayConvention

DEFAULT_WEEKEND_DAYS: Final[frozenset[int]] = frozenset({5, 6})
MAX_ADJUSTMENT_DAYS: Final[int] = 370
_BDC_CLS: Any = None


def _get_bdc_cls() -> Any:
    global _BDC_CLS
    if _BDC_CLS is None:
        from yubi_bond.models import BusinessDayConvention

        _BDC_CLS = BusinessDayConvention
    return _BDC_CLS


def _validate_date(value: object, *, field_name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise CalendarError(
            f"{field_name} must be a datetime.date, got {type(value).__name__}"
        )
    return value


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    """Immutable, hashable holiday calendar injected into term sheets.

    Attributes:
        holidays: Immutable set of non-business holiday dates.
        weekend_days: Immutable set of integer weekdays (0=Mon .. 6=Sun)
            treated as weekends. Defaults to Saturday and Sunday ``{5, 6}``.
    """

    holidays: frozenset[date] = frozenset()
    weekend_days: frozenset[int] = DEFAULT_WEEKEND_DAYS

    def __post_init__(self) -> None:
        if not isinstance(self.holidays, frozenset):
            raise CalendarError(
                f"holidays must be a frozenset[date], got {type(self.holidays).__name__}"
            )
        for dt in self.holidays:
            _validate_date(dt, field_name="holiday date")

        if not isinstance(self.weekend_days, frozenset):
            raise CalendarError(
                "weekend_days must be a frozenset[int], "
                f"got {type(self.weekend_days).__name__}"
            )
        for weekday in self.weekend_days:
            if isinstance(weekday, bool) or not isinstance(weekday, int):
                raise CalendarError(
                    f"weekend day must be an int in 0..6, got {type(weekday).__name__}"
                )
            if weekday < 0 or weekday > 6:
                raise CalendarError(
                    f"weekend day must be in 0..6, got {weekday}"
                )
        if len(self.weekend_days) == 7:
            raise CalendarError("weekend_days cannot exclude all 7 days of the week")

    def _is_bday_valid(self, d: date) -> bool:
        return d.weekday() not in self.weekend_days and d not in self.holidays

    def is_weekend(self, dt: date) -> bool:
        """Return True if ``dt`` falls on a configured weekend day."""
        d = _validate_date(dt, field_name="dt")
        return d.weekday() in self.weekend_days

    def is_holiday(self, dt: date) -> bool:
        """Return True if ``dt`` is in the injected holiday set."""
        d = _validate_date(dt, field_name="dt")
        return d in self.holidays

    def is_business_day(self, dt: date) -> bool:
        """Return True if ``dt`` is neither a weekend nor a holiday."""
        d = _validate_date(dt, field_name="dt")
        return d.weekday() not in self.weekend_days and d not in self.holidays

    def _step_to_business_day(self, dt: date, direction: int) -> date:
        """Find the nearest business day starting from ``dt`` in ``direction`` (+/-1)."""
        if self._is_bday_valid(dt):
            return dt
        holidays = self.holidays
        weekend_days = self.weekend_days
        for step in range(1, MAX_ADJUSTMENT_DAYS + 1):
            try:
                candidate = dt + timedelta(days=direction * step)
            except OverflowError as exc:
                raise CalendarError(
                    f"Date overflow while searching for business day from {dt}"
                ) from exc
            if candidate.weekday() not in weekend_days and candidate not in holidays:
                return candidate
        raise CalendarError(
            f"No business day found within {MAX_ADJUSTMENT_DAYS} calendar days of {dt}"
        )

    def _adjust_valid(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust an already-validated ``date`` and ``BusinessDayConvention``."""
        bdc_cls = _get_bdc_cls()
        if convention is bdc_cls.UNADJUSTED:
            return d
        if not self.holidays and self.weekend_days == DEFAULT_WEEKEND_DAYS:
            wd = d.weekday()
            if wd < 5:
                return d
            if convention is bdc_cls.FOLLOWING:
                return d + timedelta(days=2 if wd == 5 else 1)
            if convention is bdc_cls.PRECEDING:
                return d - timedelta(days=1 if wd == 5 else 2)
            if convention is bdc_cls.MODIFIED_FOLLOWING:
                fwd = d + timedelta(days=2 if wd == 5 else 1)
                if fwd.month != d.month:
                    return d - timedelta(days=1 if wd == 5 else 2)
                return fwd
        if d.weekday() not in self.weekend_days and d not in self.holidays:
            return d
        if convention is bdc_cls.FOLLOWING:
            return self._step_to_business_day(d, 1)
        if convention is bdc_cls.PRECEDING:
            return self._step_to_business_day(d, -1)
        if convention is bdc_cls.MODIFIED_FOLLOWING:
            candidate = self._step_to_business_day(d, 1)
            if (candidate.year, candidate.month) != (d.year, d.month):
                return self._step_to_business_day(d, -1)
            return candidate
        raise CalendarError(f"Unsupported BusinessDayConvention: {convention!r}")

    def adjust(self, dt: date, convention: BusinessDayConvention) -> date:
        """Adjust ``dt`` according to ``convention`` and this calendar."""
        bdc_cls = _get_bdc_cls()
        d = _validate_date(dt, field_name="dt")
        if not isinstance(convention, bdc_cls):
            raise CalendarError(
                "convention must be a BusinessDayConvention, "
                f"got {type(convention).__name__}"
            )
        return self._adjust_valid(d, convention)

    def add_business_days(self, dt: date, offset: int) -> date:
        """Shift ``dt`` by ``offset`` business days (supports negative offsets)."""
        current = _validate_date(dt, field_name="dt")
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise CalendarError(
                f"offset must be an int, got {type(offset).__name__}"
            )
        if offset == 0:
            return current

        direction = 1 if offset > 0 else -1
        for _ in range(abs(offset)):
            try:
                next_cal_day = current + timedelta(days=direction)
            except OverflowError as exc:
                raise CalendarError(
                    f"Date overflow while advancing business days from {current}"
                ) from exc
            current = self._step_to_business_day(next_cal_day, direction)
        return current


_DEFAULT_CALENDAR: Final[HolidayCalendar] = HolidayCalendar()


@lru_cache(maxsize=512)
def _intern_non_default_calendar(
    holidays: frozenset[date],
    weekend_days: frozenset[int],
) -> HolidayCalendar:
    return HolidayCalendar(holidays=holidays, weekend_days=weekend_days)


def intern_calendar(
    holidays: frozenset[date] = frozenset(),
    weekend_days: frozenset[int] = DEFAULT_WEEKEND_DAYS,
) -> HolidayCalendar:
    """Return a shared canonical :class:`HolidayCalendar` instance."""
    if not holidays and weekend_days == DEFAULT_WEEKEND_DAYS:
        return _DEFAULT_CALENDAR
    return _intern_non_default_calendar(holidays, weekend_days)
