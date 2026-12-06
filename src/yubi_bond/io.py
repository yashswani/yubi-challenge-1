"""Strict streaming JSONL ingestion and deterministic quantized JSONL output.

In ``reference`` and ``verified`` modes, all numeric outputs are quantized at
the serialization boundary via ``ROUND_HALF_EVEN`` ``Decimal`` arithmetic,
guaranteeing byte-identical output across platforms and runs. In ``fast`` mode,
``float64`` values are formatted directly to match the reference schema within
the documented ``FASTPATH_*`` tolerances; byte equality against ``reference`` is
not guaranteed (solved yields can differ at the 12-dp output quantum scale, and
high-duration prices within ``FASTPATH_PRICE_REL_TOL``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Final, TextIO

from yubi_bond.calendars import DEFAULT_WEEKEND_DAYS, HolidayCalendar, intern_calendar
from yubi_bond.errors import (
    BondEngineError,
    CalendarError,
    InvalidMarketDataError,
    InvalidTermSheetError,
)
from yubi_bond.models import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    MarketData,
    PricingResult,
    StubType,
    TermSheet,
    YieldCompounding,
)
from yubi_bond.numerics import (
    DECIMAL_ROUNDING,
    decimal_context,
    quantize_for_output,
    require_finite_decimal,
)

if TYPE_CHECKING:
    from yubi_bond.engine import BatchResult, PricingJob

MAX_LINE_BYTES: Final[int] = 1024 * 1024  # 1 MiB
MAX_HOLIDAYS: Final[int] = 20_000
MAX_AMORTIZATION_ENTRIES: Final[int] = 5_000
MAX_ID_LENGTH: Final[int] = 128
MAX_DECIMAL_MAGNITUDE: Final[Decimal] = Decimal("1e18")
MAX_DECIMAL_DIGITS: Final[int] = 60
MAX_DECIMAL_EXPONENT: Final[int] = 60
MAX_TOKEN_LENGTH: Final[int] = 128

# Output-boundary quantization quanta (applied strictly during serialization).
PRICE_QUANTUM: Final[Decimal] = Decimal("0.0000000001")  # 10 dp
YIELD_QUANTUM: Final[Decimal] = Decimal("0.000000000001")  # 12 dp
DURATION_CONVEXITY_QUANTUM: Final[Decimal] = Decimal("0.00000001")  # 8 dp
DV01_QUANTUM: Final[Decimal] = Decimal("0.0000000001")  # 10 dp
ELASTICITY_QUANTUM: Final[Decimal] = Decimal("0.00000001")  # 8 dp

_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_TOP_KEYS: Final[frozenset[str]] = frozenset({"id", "term_sheet", "market", "demand"})
_TERM_SHEET_REQUIRED: Final[frozenset[str]] = frozenset(
    {
        "issue_date",
        "maturity_date",
        "coupon_rate",
        "frequency",
        "day_count",
        "bdc",
        "eom",
        "stub_type",
        "face_value",
    }
)
_TERM_SHEET_ALLOWED: Final[frozenset[str]] = _TERM_SHEET_REQUIRED | frozenset(
    {"redemption", "calendar", "amortization"}
)
_CALENDAR_ALLOWED: Final[frozenset[str]] = frozenset({"holidays", "weekend"})
_AMORT_KEYS: Final[frozenset[str]] = frozenset({"date", "amount"})
_MARKET_REQUIRED: Final[frozenset[str]] = frozenset({"settlement_date", "compounding"})
_MARKET_ALLOWED: Final[frozenset[str]] = _MARKET_REQUIRED | frozenset(
    {"clean_price", "yield_rate"}
)
_DEMAND_REQUIRED: Final[frozenset[str]] = frozenset({"elasticity", "yield_shift"})


@dataclass(frozen=True, slots=True)
class DemandSpec:
    """Validated demand-elasticity shock specification from an input record."""

    elasticity: Decimal
    yield_shift: Decimal


@dataclass(frozen=True, slots=True)
class BondRecord:
    """Validated, picklable input record ready for engine evaluation."""

    record_id: str
    line: int
    term_sheet: TermSheet
    market_data: MarketData
    demand: DemandSpec | None = None


@dataclass(frozen=True, slots=True)
class RecordParseError:
    """Structured parse/validation error for a single input line."""

    record_id: str | None
    line: int
    error_type: str
    message: str


def _validate_decimal_bounds(value: Decimal, *, field_name: str) -> Decimal:
    if not value.is_finite():
        raise InvalidMarketDataError(f"{field_name} must be finite, got {value!r}")
    tup = value.as_tuple()
    if len(tup.digits) > MAX_DECIMAL_DIGITS:
        raise InvalidMarketDataError(
            f"{field_name} exceeds {MAX_DECIMAL_DIGITS} significant digits"
        )
    exp = tup.exponent
    if not isinstance(exp, int) or abs(exp) > MAX_DECIMAL_EXPONENT:
        raise InvalidMarketDataError(
            f"{field_name} exponent {exp!r} exceeds limit +/-{MAX_DECIMAL_EXPONENT}"
        )
    if abs(value) > MAX_DECIMAL_MAGNITUDE:
        raise InvalidMarketDataError(
            f"{field_name} magnitude exceeds {MAX_DECIMAL_MAGNITUDE}"
        )
    return value


def _parse_json_float(token: str) -> Decimal:
    if len(token) > MAX_TOKEN_LENGTH:
        raise InvalidMarketDataError(
            f"Numeric token exceeds {MAX_TOKEN_LENGTH} characters"
        )
    try:
        dec = Decimal(token)
    except InvalidOperation as exc:
        raise InvalidMarketDataError(f"Invalid numeric literal {token!r}") from exc
    return _validate_decimal_bounds(dec, field_name="numeric_literal")


def _parse_json_int(token: str) -> int:
    if len(token) > MAX_TOKEN_LENGTH:
        raise InvalidMarketDataError(
            f"Integer token exceeds {MAX_TOKEN_LENGTH} characters"
        )
    return int(token)


def _reject_json_constant(token: str) -> Any:
    raise InvalidMarketDataError(f"Non-standard JSON constant {token!r} is forbidden")


def _ensure_no_surrogate(text: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidMarketDataError("Invalid lone surrogate codepoint in JSON string") from exc


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        _ensure_no_surrogate(key)
        if isinstance(val, str):
            _ensure_no_surrogate(val)
        if key in obj:
            raise InvalidMarketDataError(f"Duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _scan_surrogates_iter(root: Any) -> None:
    stack: list[Any] = [root]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            _ensure_no_surrogate(cur)
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str):
                    _ensure_no_surrogate(k)
                stack.append(v)


def _strict_json_loads(raw_line: str) -> Any:
    try:
        parsed = json.loads(
            raw_line,
            parse_float=_parse_json_float,
            parse_int=_parse_json_int,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except BondEngineError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise InvalidMarketDataError(f"Malformed or overly nested JSON: {exc}") from exc
    if "\\u" in raw_line or "\\U" in raw_line:
        _scan_surrogates_iter(parsed)
    return parsed


def _check_keys(
    obj: dict[str, Any],
    *,
    required: frozenset[str],
    allowed: frozenset[str],
    context: str,
) -> None:
    keys = set(obj.keys())
    missing = sorted(required - keys)
    if missing:
        raise InvalidMarketDataError(
            f"{context}: missing required field(s): {', '.join(missing)}"
        )
    unknown = sorted(keys - allowed)
    if unknown:
        raise InvalidMarketDataError(
            f"{context}: unknown field(s): {', '.join(unknown)}"
        )


def _parse_date_str(
    val: Any,
    *,
    field_name: str,
    error_cls: type[BondEngineError],
) -> date:
    if not isinstance(val, str):
        raise error_cls(f"{field_name} must be a 'YYYY-MM-DD' string, got {type(val).__name__}")
    if not _DATE_RE.match(val):
        raise error_cls(f"{field_name} must strictly match 'YYYY-MM-DD', got {val!r}")
    y_s, m_s, d_s = val.split("-")
    try:
        return date(int(y_s), int(m_s), int(d_s))
    except ValueError as exc:
        raise error_cls(f"{field_name} is not a valid calendar date ({val!r}): {exc}") from exc


def _parse_decimal_field(
    val: Any,
    *,
    field_name: str,
    error_cls: type[BondEngineError],
) -> Decimal:
    if isinstance(val, bool | float):
        raise error_cls(f"{field_name} must be a Decimal/number/string, got {type(val).__name__}")
    if isinstance(val, Decimal):
        dec = val
    elif isinstance(val, int):
        dec = Decimal(val)
    elif isinstance(val, str):
        stripped = val.strip()
        if not stripped or len(stripped) > MAX_TOKEN_LENGTH or stripped != val:
            raise error_cls(f"{field_name} invalid numeric string {val!r}")
        try:
            dec = Decimal(stripped)
        except InvalidOperation as exc:
            raise error_cls(f"{field_name} invalid Decimal string {val!r}") from exc
    else:
        raise error_cls(f"{field_name} must be a numeric value or string, got {type(val).__name__}")

    try:
        return _validate_decimal_bounds(dec, field_name=field_name)
    except InvalidMarketDataError as exc:
        if error_cls is InvalidMarketDataError:
            raise
        raise error_cls(str(exc)) from exc


def _parse_enum_by_name(
    val: Any,
    enum_cls: Any,
    *,
    field_name: str,
    error_cls: type[BondEngineError],
) -> Any:
    if not isinstance(val, str):
        raise error_cls(f"{field_name} must be a string enum name, got {type(val).__name__}")
    member = enum_cls.__members__.get(val)
    if member is None:
        raise error_cls(f"{field_name} has invalid value {val!r}")
    return member


def _parse_calendar(raw_cal: Any) -> HolidayCalendar:
    if not isinstance(raw_cal, dict):
        raise CalendarError(f"term_sheet.calendar must be an object, got {type(raw_cal).__name__}")
    _check_keys(
        raw_cal,
        required=frozenset(),
        allowed=_CALENDAR_ALLOWED,
        context="term_sheet.calendar",
    )

    holidays_set: set[date] = set()
    if "holidays" in raw_cal:
        raw_holidays = raw_cal["holidays"]
        if not isinstance(raw_holidays, list):
            raise CalendarError(
                f"term_sheet.calendar.holidays must be a list, got {type(raw_holidays).__name__}"
            )
        if len(raw_holidays) > MAX_HOLIDAYS:
            raise CalendarError(
                f"term_sheet.calendar.holidays exceeds limit of {MAX_HOLIDAYS} dates"
            )
        for idx, item in enumerate(raw_holidays):
            holidays_set.add(
                _parse_date_str(
                    item,
                    field_name=f"term_sheet.calendar.holidays[{idx}]",
                    error_cls=CalendarError,
                )
            )

    if "weekend" in raw_cal:
        raw_wknd = raw_cal["weekend"]
        if not isinstance(raw_wknd, list):
            raise CalendarError(
                f"term_sheet.calendar.weekend must be a list, got {type(raw_wknd).__name__}"
            )
        wknd_set: set[int] = set()
        for idx, wd in enumerate(raw_wknd):
            if isinstance(wd, bool) or not isinstance(wd, int):
                raise CalendarError(
                    f"term_sheet.calendar.weekend[{idx}] must be an int 0..6, "
                    f"got {type(wd).__name__}"
                )
            wknd_set.add(wd)
        weekend_days = frozenset(wknd_set)
    else:
        weekend_days = DEFAULT_WEEKEND_DAYS

    return intern_calendar(holidays=frozenset(holidays_set), weekend_days=weekend_days)


def _parse_amortization(raw_amort: Any) -> tuple[tuple[date, Decimal], ...] | None:
    if raw_amort is None:
        return None
    if not isinstance(raw_amort, list):
        raise InvalidTermSheetError(
            f"term_sheet.amortization must be a list, got {type(raw_amort).__name__}"
        )
    if len(raw_amort) == 0:
        raise InvalidTermSheetError("term_sheet.amortization cannot be empty")
    if len(raw_amort) > MAX_AMORTIZATION_ENTRIES:
        raise InvalidTermSheetError(
            f"term_sheet.amortization exceeds limit of {MAX_AMORTIZATION_ENTRIES} entries"
        )
    entries: list[tuple[date, Decimal]] = []
    for idx, item in enumerate(raw_amort):
        if not isinstance(item, dict):
            raise InvalidTermSheetError(
                f"term_sheet.amortization[{idx}] must be an object, got {type(item).__name__}"
            )
        _check_keys(
            item,
            required=_AMORT_KEYS,
            allowed=_AMORT_KEYS,
            context=f"term_sheet.amortization[{idx}]",
        )
        dt = _parse_date_str(
            item["date"],
            field_name=f"term_sheet.amortization[{idx}].date",
            error_cls=InvalidTermSheetError,
        )
        amt = _parse_decimal_field(
            item["amount"],
            field_name=f"term_sheet.amortization[{idx}].amount",
            error_cls=InvalidTermSheetError,
        )
        entries.append((dt, amt))
    return tuple(entries)


def _parse_term_sheet(raw_ts: Any) -> TermSheet:
    if not isinstance(raw_ts, dict):
        raise InvalidTermSheetError(f"term_sheet must be an object, got {type(raw_ts).__name__}")
    _check_keys(
        raw_ts,
        required=_TERM_SHEET_REQUIRED,
        allowed=_TERM_SHEET_ALLOWED,
        context="term_sheet",
    )

    issue_date = _parse_date_str(
        raw_ts["issue_date"], field_name="term_sheet.issue_date", error_cls=InvalidTermSheetError
    )
    maturity_date = _parse_date_str(
        raw_ts["maturity_date"],
        field_name="term_sheet.maturity_date",
        error_cls=InvalidTermSheetError,
    )
    coupon_rate = _parse_decimal_field(
        raw_ts["coupon_rate"],
        field_name="term_sheet.coupon_rate",
        error_cls=InvalidTermSheetError,
    )
    frequency = _parse_enum_by_name(
        raw_ts["frequency"],
        Frequency,
        field_name="term_sheet.frequency",
        error_cls=InvalidTermSheetError,
    )
    day_count = _parse_enum_by_name(
        raw_ts["day_count"],
        DayCount,
        field_name="term_sheet.day_count",
        error_cls=InvalidTermSheetError,
    )
    bdc = _parse_enum_by_name(
        raw_ts["bdc"],
        BusinessDayConvention,
        field_name="term_sheet.bdc",
        error_cls=InvalidTermSheetError,
    )
    eom = raw_ts["eom"]
    if not isinstance(eom, bool):
        raise InvalidTermSheetError(f"term_sheet.eom must be a bool, got {type(eom).__name__}")
    stub_type = _parse_enum_by_name(
        raw_ts["stub_type"],
        StubType,
        field_name="term_sheet.stub_type",
        error_cls=InvalidTermSheetError,
    )
    face_value = _parse_decimal_field(
        raw_ts["face_value"],
        field_name="term_sheet.face_value",
        error_cls=InvalidTermSheetError,
    )
    redemption = (
        _parse_decimal_field(
            raw_ts["redemption"],
            field_name="term_sheet.redemption",
            error_cls=InvalidTermSheetError,
        )
        if "redemption" in raw_ts
        else Decimal("100")
    )
    cal = _parse_calendar(raw_ts["calendar"]) if "calendar" in raw_ts else intern_calendar()
    amort = _parse_amortization(raw_ts["amortization"]) if "amortization" in raw_ts else None

    return TermSheet(
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=day_count,
        bdc=bdc,
        eom=eom,
        stub_type=stub_type,
        face_value=face_value,
        redemption=redemption,
        calendar=cal,
        amortization_schedule=amort,
    )


def _parse_market_data(raw_mkt: Any) -> MarketData:
    if not isinstance(raw_mkt, dict):
        raise InvalidMarketDataError(f"market must be an object, got {type(raw_mkt).__name__}")
    _check_keys(
        raw_mkt,
        required=_MARKET_REQUIRED,
        allowed=_MARKET_ALLOWED,
        context="market",
    )

    sett = _parse_date_str(
        raw_mkt["settlement_date"],
        field_name="market.settlement_date",
        error_cls=InvalidMarketDataError,
    )
    comp = _parse_enum_by_name(
        raw_mkt["compounding"],
        YieldCompounding,
        field_name="market.compounding",
        error_cls=InvalidMarketDataError,
    )

    raw_price = raw_mkt.get("clean_price")
    raw_yield = raw_mkt.get("yield_rate")
    has_price = raw_price is not None
    has_yield = raw_yield is not None
    if has_price == has_yield:
        raise InvalidMarketDataError(
            "market requires exactly one of clean_price or yield_rate"
        )

    clean_price = (
        _parse_decimal_field(
            raw_price, field_name="market.clean_price", error_cls=InvalidMarketDataError
        )
        if has_price
        else None
    )
    yield_rate = (
        _parse_decimal_field(
            raw_yield, field_name="market.yield_rate", error_cls=InvalidMarketDataError
        )
        if has_yield
        else None
    )

    return MarketData(
        settlement_date=sett,
        clean_price=clean_price,
        yield_rate=yield_rate,
        compounding=comp,
    )


def _parse_demand(raw_demand: Any) -> DemandSpec | None:
    if raw_demand is None:
        return None
    if not isinstance(raw_demand, dict):
        raise InvalidMarketDataError(f"demand must be an object, got {type(raw_demand).__name__}")
    _check_keys(
        raw_demand,
        required=_DEMAND_REQUIRED,
        allowed=_DEMAND_REQUIRED,
        context="demand",
    )
    eps = _parse_decimal_field(
        raw_demand["elasticity"],
        field_name="demand.elasticity",
        error_cls=InvalidMarketDataError,
    )
    if eps >= Decimal("0"):
        raise InvalidMarketDataError(
            f"demand.elasticity must be strictly negative, got {eps}"
        )
    shift = _parse_decimal_field(
        raw_demand["yield_shift"],
        field_name="demand.yield_shift",
        error_cls=InvalidMarketDataError,
    )
    return DemandSpec(elasticity=eps, yield_shift=shift)


def _extract_best_effort_id(obj: Any) -> str | None:
    if isinstance(obj, dict):
        raw_id = obj.get("id")
        if isinstance(raw_id, str) and 1 <= len(raw_id) <= MAX_ID_LENGTH:
            return raw_id
    return None


def parse_record(raw_line: str, *, line_number: int = 1) -> BondRecord:
    """Strictly parse and validate a single JSONL line into a :class:`BondRecord`."""
    if len(raw_line.encode("utf-8")) > MAX_LINE_BYTES:
        raise InvalidMarketDataError(
            f"line {line_number}: line exceeds {MAX_LINE_BYTES} byte limit"
        )
    obj = _strict_json_loads(raw_line)
    if not isinstance(obj, dict):
        raise InvalidMarketDataError(
            f"line {line_number}: record must be a JSON object, got {type(obj).__name__}"
        )

    rec_id = _extract_best_effort_id(obj)
    try:
        _check_keys(
            obj,
            required=frozenset({"id", "term_sheet", "market"}),
            allowed=_TOP_KEYS,
            context="record",
        )
        raw_id = obj["id"]
        if not isinstance(raw_id, str) or not raw_id:
            raise InvalidMarketDataError("id must be a non-empty string")
        if len(raw_id) > MAX_ID_LENGTH:
            raise InvalidMarketDataError(f"id exceeds {MAX_ID_LENGTH} character limit")

        term_sheet = _parse_term_sheet(obj["term_sheet"])
        market_data = _parse_market_data(obj["market"])
        demand = _parse_demand(obj["demand"]) if "demand" in obj else None
        return BondRecord(
            record_id=raw_id,
            line=line_number,
            term_sheet=term_sheet,
            market_data=market_data,
            demand=demand,
        )
    except BondEngineError as exc:
        id_tag = f" (id={rec_id})" if rec_id is not None else ""
        raise type(exc)(f"line {line_number}{id_tag}: {exc}") from exc


def _iter_binary_lines(stream: BinaryIO) -> Iterator[tuple[int, str | RecordParseError]]:
    line_num = 0
    while True:
        raw_bytes = stream.readline(MAX_LINE_BYTES + 1)
        if not raw_bytes:
            break
        line_num += 1
        if len(raw_bytes) > MAX_LINE_BYTES:
            # Consume remainder of oversized line so next line starts cleanly.
            while not raw_bytes.endswith(b"\n"):
                chunk = stream.readline(MAX_LINE_BYTES)
                if not chunk:
                    break
                raw_bytes = chunk
            yield (
                line_num,
                RecordParseError(
                    record_id=None,
                    line=line_num,
                    error_type="InvalidMarketDataError",
                    message=f"line {line_num}: line exceeds {MAX_LINE_BYTES} byte limit",
                ),
            )
            continue

        if line_num == 1 and raw_bytes.startswith(b"\xef\xbb\xbf"):
            raw_bytes = raw_bytes[3:]
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            yield (
                line_num,
                RecordParseError(
                    record_id=None,
                    line=line_num,
                    error_type="InvalidMarketDataError",
                    message=f"line {line_num}: invalid UTF-8 encoding: {exc}",
                ),
            )
            continue

        stripped = text.rstrip("\r\n")
        if not stripped.strip():
            continue
        yield line_num, stripped


def _iter_text_lines(stream: TextIO) -> Iterator[tuple[int, str | RecordParseError]]:
    line_num = 0
    while True:
        text = stream.readline()
        if not text:
            break
        line_num += 1
        if line_num == 1 and text.startswith("\ufeff"):
            text = text[1:]
        stripped = text.rstrip("\r\n")
        if not stripped.strip():
            continue
        if len(stripped.encode("utf-8")) > MAX_LINE_BYTES:
            yield (
                line_num,
                RecordParseError(
                    record_id=None,
                    line=line_num,
                    error_type="InvalidMarketDataError",
                    message=f"line {line_num}: line exceeds {MAX_LINE_BYTES} byte limit",
                ),
            )
            continue
        yield line_num, stripped


def _parse_stream_lines(
    raw_iter: Iterable[tuple[int, str | RecordParseError]],
) -> Iterator[BondRecord | RecordParseError]:
    for line_num, payload in raw_iter:
        if isinstance(payload, RecordParseError):
            yield payload
            continue
        rec_id: str | None = None
        try:
            obj = _strict_json_loads(payload)
            rec_id = _extract_best_effort_id(obj)
            if not isinstance(obj, dict):
                raise InvalidMarketDataError(
                    f"record must be a JSON object, got {type(obj).__name__}"
                )
            _check_keys(
                obj,
                required=frozenset({"id", "term_sheet", "market"}),
                allowed=_TOP_KEYS,
                context="record",
            )
            raw_id = obj["id"]
            if not isinstance(raw_id, str) or not raw_id:
                raise InvalidMarketDataError("id must be a non-empty string")
            if len(raw_id) > MAX_ID_LENGTH:
                raise InvalidMarketDataError(f"id exceeds {MAX_ID_LENGTH} character limit")

            term_sheet = _parse_term_sheet(obj["term_sheet"])
            market_data = _parse_market_data(obj["market"])
            demand = _parse_demand(obj["demand"]) if "demand" in obj else None
            yield BondRecord(
                record_id=raw_id,
                line=line_num,
                term_sheet=term_sheet,
                market_data=market_data,
                demand=demand,
            )
        except BondEngineError as exc:
            yield RecordParseError(
                record_id=rec_id,
                line=line_num,
                error_type=type(exc).__name__,
                message=str(exc),
            )


def iter_jsonl_records(
    source: Path | BinaryIO | TextIO,
) -> Iterator[BondRecord | RecordParseError]:
    """Stream and validate JSONL records from a file path or open stream."""
    if isinstance(source, Path):
        with source.open("rb") as fh:
            yield from _parse_stream_lines(_iter_binary_lines(fh))
        return

    if hasattr(source, "encoding"):
        yield from _parse_stream_lines(_iter_text_lines(source))  # type: ignore[arg-type]
    else:
        yield from _parse_stream_lines(_iter_binary_lines(source))  # type: ignore[arg-type]


def iter_raw_jsonl_chunks(
    source: Path,
    chunk_size: int,
) -> Iterator[list[tuple[int, str | RecordParseError]]]:
    """Yield fixed-size raw JSONL line chunks from ``source`` for parallel workers."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    with source.open("rb") as fh:
        chunk: list[tuple[int, str | RecordParseError]] = []
        for item in _iter_binary_lines(fh):
            chunk.append(item)
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk


def format_decimal(value: Decimal, quantum: Decimal) -> str:
    """Quantize ``value`` at the output boundary and format as fixed-point text."""
    return format(quantize_for_output(value, quantum), "f")


def _fmt_in_ctx(value: Decimal, quantum: Decimal) -> str:
    val = require_finite_decimal(value, field_name="value")
    return format(val.quantize(quantum, rounding=DECIMAL_ROUNDING), "f")


def _fmt_float_fixed(value: float, spec: str) -> str:
    """Format a float with fixed decimal places, avoiding negative zero."""
    return format(0.0 if value == 0.0 else value, spec)


def serialize_result_record(result: BatchResult) -> str:
    """Serialize a :class:`BatchResult` deterministically to a single JSON line."""
    if result.status == "error":
        payload: dict[str, Any] = {
            "id": result.record_id,
            "line": result.line,
            "status": "error",
            "error_type": result.error_type,
            "message": result.message,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    fast_out = getattr(result, "fast_output", None)
    if fast_out is not None:
        # Fast-mode direct float formatting matches reference within FASTPATH_*
        # tolerances (not guaranteed byte-identical to Decimal reference output).
        with_risk = getattr(result, "fast_include_risk", True)
        y_elas = (
            0.0
            if fast_out.yield_rate == 0.0
            else -fast_out.modified_duration * fast_out.yield_rate
        )
        payload = {
            "id": result.record_id,
            "status": "ok",
            "clean_price": _fmt_float_fixed(fast_out.clean_price, ".10f"),
            "dirty_price": _fmt_float_fixed(fast_out.dirty_price, ".10f"),
            "accrued": _fmt_float_fixed(fast_out.accrued, ".10f"),
            "yield_rate": _fmt_float_fixed(fast_out.yield_rate, ".12f"),
            "macaulay_duration": (
                _fmt_float_fixed(fast_out.macaulay_duration, ".8f") if with_risk else None
            ),
            "modified_duration": (
                _fmt_float_fixed(fast_out.modified_duration, ".8f") if with_risk else None
            ),
            "convexity": (
                _fmt_float_fixed(fast_out.convexity, ".8f") if with_risk else None
            ),
            "dv01": _fmt_float_fixed(fast_out.dv01, ".10f") if with_risk else None,
            "yield_elasticity": (
                _fmt_float_fixed(y_elas, ".8f") if with_risk else None
            ),
        }
        if fast_out.has_demand:
            payload["demand_response"] = {
                "old_yield": _fmt_float_fixed(fast_out.yield_rate, ".12f"),
                "new_yield": _fmt_float_fixed(fast_out.new_yield, ".12f"),
                "old_clean_price": _fmt_float_fixed(fast_out.old_clean_price, ".10f"),
                "new_clean_price": _fmt_float_fixed(fast_out.new_clean_price, ".10f"),
                "pct_price_change": _fmt_float_fixed(fast_out.pct_price_change, ".8f"),
                "pct_quantity_change": _fmt_float_fixed(fast_out.pct_quantity_change, ".8f"),
                "eps_py_clean": _fmt_float_fixed(fast_out.eps_py_clean, ".8f"),
                "eps_qy": _fmt_float_fixed(fast_out.eps_qy, ".8f"),
            }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    assert result.pricing is not None
    pr = result.pricing
    with decimal_context():
        payload = {
            "id": result.record_id,
            "status": "ok",
            "clean_price": _fmt_in_ctx(pr.clean_price, PRICE_QUANTUM),
            "dirty_price": _fmt_in_ctx(pr.dirty_price, PRICE_QUANTUM),
            "accrued": _fmt_in_ctx(pr.accrued, PRICE_QUANTUM),
            "yield_rate": _fmt_in_ctx(pr.yield_rate, YIELD_QUANTUM),
            "macaulay_duration": (
                None
                if pr.macaulay_duration is None
                else _fmt_in_ctx(pr.macaulay_duration, DURATION_CONVEXITY_QUANTUM)
            ),
            "modified_duration": (
                None
                if pr.modified_duration is None
                else _fmt_in_ctx(pr.modified_duration, DURATION_CONVEXITY_QUANTUM)
            ),
            "convexity": (
                None
                if pr.convexity is None
                else _fmt_in_ctx(pr.convexity, DURATION_CONVEXITY_QUANTUM)
            ),
            "dv01": None if pr.dv01 is None else _fmt_in_ctx(pr.dv01, DV01_QUANTUM),
            "yield_elasticity": (
                None
                if pr.yield_elasticity is None
                else _fmt_in_ctx(pr.yield_elasticity, ELASTICITY_QUANTUM)
            ),
        }
        if result.demand_response is not None:
            dr = result.demand_response
            payload["demand_response"] = {
                "old_yield": _fmt_in_ctx(dr.old_yield, YIELD_QUANTUM),
                "new_yield": _fmt_in_ctx(dr.new_yield, YIELD_QUANTUM),
                "old_clean_price": _fmt_in_ctx(dr.old_clean_price, PRICE_QUANTUM),
                "new_clean_price": _fmt_in_ctx(dr.new_clean_price, PRICE_QUANTUM),
                "pct_price_change": _fmt_in_ctx(dr.pct_price_change, ELASTICITY_QUANTUM),
                "pct_quantity_change": _fmt_in_ctx(dr.pct_quantity_change, ELASTICITY_QUANTUM),
                "eps_py_clean": _fmt_in_ctx(dr.eps_py_clean, ELASTICITY_QUANTUM),
                "eps_qy": _fmt_in_ctx(dr.eps_qy, ELASTICITY_QUANTUM),
            }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def write_jsonl_stream(
    dest: Path | TextIO | BinaryIO,
    results: Iterable[BatchResult],
) -> str:
    """Stream deterministic JSONL lines to ``dest`` and return the output SHA-256 hex digest."""
    import hashlib

    hasher = hashlib.sha256()

    def _emit_to_binary(fh: BinaryIO) -> None:
        for res in results:
            line_bytes = (serialize_result_record(res) + "\n").encode("utf-8")
            hasher.update(line_bytes)
            fh.write(line_bytes)

    if isinstance(dest, Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as fh:
            _emit_to_binary(fh)
        return hasher.hexdigest()

    if hasattr(dest, "encoding"):
        text_stream: TextIO = dest  # type: ignore[assignment]
        for res in results:
            line_text = serialize_result_record(res) + "\n"
            hasher.update(line_text.encode("utf-8"))
            text_stream.write(line_text)
        return hasher.hexdigest()

    _emit_to_binary(dest)  # type: ignore[arg-type]
    return hasher.hexdigest()


def load_jobs_jsonl(path: Path) -> tuple[PricingJob, ...]:
    """Load and strictly validate bond pricing jobs from a JSONL file."""
    from yubi_bond.engine import PricingJob

    jobs: list[PricingJob] = []
    for item in iter_jsonl_records(path):
        if isinstance(item, RecordParseError):
            raise InvalidMarketDataError(
                f"line {item.line}: {item.error_type}: {item.message}"
            )
        jobs.append(PricingJob(term_sheet=item.term_sheet, market_data=item.market_data))
    return tuple(jobs)


def load_jobs_csv(path: Path) -> tuple[PricingJob, ...]:
    """CSV ingestion is not implemented; JSONL is the supported format."""
    raise NotImplementedError("load_jobs_csv is not yet implemented")


def write_results_jsonl(path: Path, results: Sequence[PricingResult]) -> None:
    """Serialize pricing results deterministically to JSONL."""
    from yubi_bond.engine import BatchResult

    batch_items = [
        BatchResult(
            record_id=f"record-{idx}",
            line=idx + 1,
            status="ok",
            pricing=res,
        )
        for idx, res in enumerate(results)
    ]
    write_jsonl_stream(path, batch_items)


def write_results_csv(path: Path, results: Sequence[PricingResult]) -> None:
    """CSV output is not implemented; JSONL is the supported format."""
    raise NotImplementedError("write_results_csv is not yet implemented")
