"""Deterministic streaming batch pricing engine.

Orchestrates the per-record pipeline:
``validate -> generate_schedule -> price -> risk -> elasticity -> result``,
preserving input order and isolating per-record errors so a single malformed or
unattainable record never aborts the batch.

Execution Modes
---------------
- ``"reference"`` (default): 50-digit ``Decimal`` evaluation per record.
- ``"fast"``: Prepares and evaluates chunks in vectorized ``float64`` NumPy
  (:mod:`yubi_bond.fastpath`), routing any flagged record through the
  authoritative ``Decimal`` reference path. Fast-mode output equals reference
  output within the documented ``FASTPATH_*`` tolerances (not bit-identical);
  exact byte equality is guaranteed only for ``"reference"`` mode (and
  ``"verified"``, which emits authoritative ``"reference"`` results).
- ``"verified"``: Runs both ``fast`` and ``reference`` on every chunk, emits the
  authoritative ``reference`` result, and records any tolerance violation in a
  :class:`~yubi_bond.crossval.CrossValReport`.

Purity & Process-Pool Readiness
-------------------------------
All inputs (:class:`~yubi_bond.io.BondRecord`, :class:`PricingJob`) and outputs
(:class:`BatchResult`, :class:`BatchSummary`) are frozen, slotted, top-level
dataclasses that are safely picklable. Neither :func:`evaluate_record` nor
:func:`run_batch` holds open file handles or global mutable state (aside from
the pure bounded ``functools.lru_cache`` inside :mod:`yubi_bond.schedule` and
:mod:`yubi_bond.fastpath`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from yubi_bond.elasticity import YieldShockDemandResult, demand_response_to_yield_shift
from yubi_bond.errors import BondEngineError, InvalidMarketDataError
from yubi_bond.fastpath import (
    DEFAULT_CHUNK_SIZE,
    FastBondOutput,
    FastStatus,
    PreparedBond,
    evaluate_fast_batch,
    fast_output_to_demand_result,
    fast_output_to_pricing_result,
    prepare_bond,
)
from yubi_bond.io import BondRecord, RecordParseError
from yubi_bond.models import MarketData, PricingResult, TermSheet
from yubi_bond.pricing import price_from_market_data
from yubi_bond.schedule import generate_schedule

if TYPE_CHECKING:
    from yubi_bond.crossval import CrossValReport

EngineMode = Literal["reference", "fast", "verified"]


@dataclass(frozen=True, slots=True)
class PricingJob:
    """Paired contract and market quote for batch valuation."""

    term_sheet: TermSheet
    market_data: MarketData


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Deterministic per-record outcome produced by :func:`run_batch`."""

    record_id: str | None
    line: int
    status: Literal["ok", "error"]
    pricing: PricingResult | None = None
    demand_response: YieldShockDemandResult | None = None
    error_type: str | None = None
    message: str | None = None
    fast_output: FastBondOutput | None = field(default=None, repr=False, compare=False)
    fast_include_risk: bool = field(default=True, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class BatchSummary:
    """Aggregate outcome counts across a batch of :class:`BatchResult` items."""

    total: int
    ok_count: int
    error_count: int
    internal_error_count: int
    errors_by_type: dict[str, int]
    cross_val: CrossValReport | None = None


def _normalize_item(
    item: BondRecord | RecordParseError | PricingJob,
) -> BondRecord | RecordParseError | BatchResult:
    if isinstance(item, RecordParseError):
        return item
    if isinstance(item, PricingJob):
        return BondRecord(
            record_id="job",
            line=0,
            term_sheet=item.term_sheet,
            market_data=item.market_data,
        )
    if isinstance(item, BondRecord):
        return item
    return BatchResult(
        record_id=None,
        line=0,
        status="error",
        error_type="InvalidMarketDataError",
        message=f"Unsupported record type: {type(item).__name__}",
    )


def evaluate_record(
    item: BondRecord | RecordParseError | PricingJob,
    *,
    with_risk: bool = True,
) -> BatchResult:
    """Evaluate a single validated record via the Decimal reference path."""
    norm = _normalize_item(item)
    if isinstance(norm, BatchResult):
        return norm
    if isinstance(norm, RecordParseError):
        return BatchResult(
            record_id=norm.record_id,
            line=norm.line,
            status="error",
            error_type=norm.error_type,
            message=norm.message,
        )
    record = norm

    try:
        generate_schedule(record.term_sheet)
        pricing_res = price_from_market_data(
            record.term_sheet,
            record.market_data,
            with_risk=with_risk,
        )
        demand_res: YieldShockDemandResult | None = None
        if record.demand is not None:
            demand_res = demand_response_to_yield_shift(
                record.term_sheet,
                record.market_data.settlement_date,
                pricing_res.yield_rate,
                record.demand.yield_shift,
                record.market_data.compounding,
                record.demand.elasticity,
            )
        return BatchResult(
            record_id=record.record_id,
            line=record.line,
            status="ok",
            pricing=pricing_res,
            demand_response=demand_res,
        )
    except BondEngineError as exc:
        return BatchResult(
            record_id=record.record_id,
            line=record.line,
            status="error",
            error_type=type(exc).__name__,
            message=str(exc),
        )
    except Exception:
        return BatchResult(
            record_id=record.record_id,
            line=record.line,
            status="error",
            error_type="InternalError",
            message="Unexpected internal processing error",
        )


def _process_chunk_fast_or_verified(
    chunk: list[BondRecord | RecordParseError | PricingJob],
    *,
    mode: Literal["fast", "verified"],
    with_risk: bool,
    acc: object | None,
    materialize_decimal: bool = True,
) -> list[BatchResult]:
    """Process one chunk in ``fast`` or ``verified`` mode preserving input order."""
    from yubi_bond.crossval import CrossValAccumulator

    n = len(chunk)
    norm_items = [_normalize_item(item) for item in chunk]

    prepared: list[PreparedBond | None] = [None] * n
    yields: list[float | None] = [None] * n
    prices: list[float | None] = [None] * n
    has_demand: list[bool] = [False] * n
    demand_specs: list[tuple[float, float] | None] = [None] * n
    prep_valid: list[bool] = [False] * n

    for i, norm in enumerate(norm_items):
        if not isinstance(norm, BondRecord):
            continue
        ts = norm.term_sheet
        md = norm.market_data
        if norm.demand is not None:
            has_demand[i] = True
            demand_specs[i] = (
                float(norm.demand.elasticity),
                float(norm.demand.yield_shift),
            )
        yields[i] = float(md.yield_rate) if md.yield_rate is not None else None
        prices[i] = float(md.clean_price) if md.clean_price is not None else None
        try:
            prepared[i] = prepare_bond(ts, md.settlement_date, md.compounding)
            prep_valid[i] = True
        except BondEngineError:
            prepared[i] = None
            prep_valid[i] = False

    fast_outs = evaluate_fast_batch(
        prepared,
        yields,
        prices,
        has_demand,
        chunk_size=n,
        demand_specs=demand_specs,
    )

    out_results: list[BatchResult] = []
    for i, norm in enumerate(norm_items):
        fout = fast_outs[i]
        if mode == "fast":
            if isinstance(norm, BondRecord) and prep_valid[i] and fout.status is FastStatus.OK:
                try:
                    pr = (
                        fast_output_to_pricing_result(fout, with_risk=with_risk)
                        if materialize_decimal
                        else None
                    )
                    dr = fast_output_to_demand_result(fout) if materialize_decimal else None
                    out_results.append(
                        BatchResult(
                            record_id=norm.record_id,
                            line=norm.line,
                            status="ok",
                            pricing=pr,
                            demand_response=dr,
                            fast_output=fout,
                            fast_include_risk=with_risk,
                        )
                    )
                    continue
                except Exception:
                    out_results.append(
                        BatchResult(
                            record_id=norm.record_id,
                            line=norm.line,
                            status="error",
                            error_type="InternalError",
                            message="Unexpected internal processing error",
                        )
                    )
                    continue
            out_results.append(evaluate_record(chunk[i], with_risk=with_risk))
        else:
            ref_res = evaluate_record(chunk[i], with_risk=with_risk)
            if isinstance(acc, CrossValAccumulator):
                if isinstance(norm, BondRecord):
                    if ref_res.status == "ok" and ref_res.pricing is not None:
                        if prep_valid[i] and fout.status is FastStatus.OK:
                            acc.compare(
                                norm.record_id,
                                fout,
                                ref_res.pricing,
                                ref_demand=ref_res.demand_response,
                            )
                        else:
                            acc.record_fallback()
                    else:
                        acc.record_error()
                else:
                    acc.record_error()
            out_results.append(ref_res)

    return out_results


def run_batch(
    records_iterable: Iterable[BondRecord | RecordParseError | PricingJob],
    *,
    mode: EngineMode = "reference",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    with_risk: bool = True,
    cross_val_out: list[CrossValReport] | None = None,
    materialize_decimal: bool = True,
) -> Iterator[BatchResult]:
    """Stream deterministic :class:`BatchResult` objects preserving input order."""
    if mode not in ("reference", "fast", "verified"):
        raise InvalidMarketDataError(
            f"mode must be 'reference', 'fast', or 'verified', got {mode!r}"
        )
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise InvalidMarketDataError(
            f"chunk_size must be a positive int, got {chunk_size!r}"
        )

    if mode == "reference":
        for item in records_iterable:
            yield evaluate_record(item, with_risk=with_risk)
        return

    from yubi_bond.crossval import CrossValAccumulator

    acc = CrossValAccumulator() if mode == "verified" else None
    chunk: list[BondRecord | RecordParseError | PricingJob] = []

    for item in records_iterable:
        chunk.append(item)
        if len(chunk) >= chunk_size:
            yield from _process_chunk_fast_or_verified(
                chunk,
                mode=mode,
                with_risk=with_risk,
                acc=acc,
                materialize_decimal=materialize_decimal,
            )
            chunk.clear()

    if chunk:
        yield from _process_chunk_fast_or_verified(
            chunk,
            mode=mode,
            with_risk=with_risk,
            acc=acc,
            materialize_decimal=materialize_decimal,
        )

    if acc is not None and cross_val_out is not None:
        cross_val_out.append(acc.finalize())


def process_raw_chunk_for_worker(
    raw_items: list[tuple[int, str | RecordParseError]],
    *,
    mode: EngineMode,
    with_risk: bool,
) -> tuple[bytes, int, int, int, dict[str, int], object | None]:
    """Parse, evaluate, and serialize one fixed raw JSONL chunk inside a worker process."""
    from yubi_bond.crossval import CrossValAccumulator
    from yubi_bond.io import _parse_stream_lines, serialize_result_record

    parsed: list[BondRecord | RecordParseError | PricingJob] = list(
        _parse_stream_lines(raw_items)
    )
    chunk_acc = CrossValAccumulator() if mode == "verified" else None

    if mode == "reference":
        results = [evaluate_record(item, with_risk=with_risk) for item in parsed]
    else:
        results = _process_chunk_fast_or_verified(
            parsed,
            mode=mode,
            with_risk=with_risk,
            acc=chunk_acc,
            materialize_decimal=False,
        )

    ok_count = 0
    error_count = 0
    internal_error_count = 0
    errors_by_type: dict[str, int] = {}
    lines_out: list[str] = []

    for res in results:
        lines_out.append(serialize_result_record(res))
        if res.status == "ok":
            ok_count += 1
        else:
            error_count += 1
            err_type = res.error_type or "UnknownError"
            if err_type == "InternalError":
                internal_error_count += 1
            errors_by_type[err_type] = errors_by_type.get(err_type, 0) + 1

    payload_bytes = ("\n".join(lines_out) + "\n").encode("utf-8") if lines_out else b""
    return (
        payload_bytes,
        ok_count,
        error_count,
        internal_error_count,
        errors_by_type,
        chunk_acc,
    )


def batch_summary(
    results: Iterable[BatchResult],
    *,
    cross_val: CrossValReport | None = None,
) -> BatchSummary:
    """Compute aggregate ok/error counts and per-type error breakdown."""
    total = 0
    ok_count = 0
    error_count = 0
    internal_error_count = 0
    errors_by_type: dict[str, int] = {}

    for res in results:
        total += 1
        if res.status == "ok":
            ok_count += 1
        else:
            error_count += 1
            err_type = res.error_type or "UnknownError"
            if err_type == "InternalError":
                internal_error_count += 1
            errors_by_type[err_type] = errors_by_type.get(err_type, 0) + 1

    return BatchSummary(
        total=total,
        ok_count=ok_count,
        error_count=error_count,
        internal_error_count=internal_error_count,
        errors_by_type=errors_by_type,
        cross_val=cross_val,
    )
