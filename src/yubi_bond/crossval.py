"""Cross-validation harness comparing the NumPy fast path against the Decimal reference."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import yubi_bond.numerics as numerics
from yubi_bond.elasticity import YieldShockDemandResult, demand_response_to_yield_shift
from yubi_bond.errors import BondEngineError
from yubi_bond.fastpath import (
    DEFAULT_CHUNK_SIZE,
    FastBondOutput,
    FastStatus,
    PreparedBond,
    evaluate_fast_batch,
    prepare_bond,
)
from yubi_bond.io import BondRecord, RecordParseError
from yubi_bond.models import MarketData, PricingResult, TermSheet
from yubi_bond.pricing import price_from_market_data


@dataclass(frozen=True, slots=True)
class CrossValReport:
    """Aggregate accuracy and tolerance compliance report for fast vs. reference."""

    count_compared: int
    count_fallback: int
    max_abs_price_err: float
    max_rel_price_err: float
    max_abs_yield_err: float
    max_rel_yield_err: float
    max_abs_macaulay_err: float
    max_rel_macaulay_err: float
    max_abs_mod_dur_err: float
    max_rel_mod_dur_err: float
    max_abs_convexity_err: float
    max_rel_convexity_err: float
    max_abs_dv01_err: float
    max_rel_dv01_err: float
    worst_record_id: str | None
    passed_price: bool
    passed_yield: bool
    passed_macaulay: bool
    passed_mod_dur: bool
    passed_convexity: bool
    passed_dv01: bool
    passed: bool
    violations: int
    count_error: int = 0
    max_abs_demand_price_err: float = 0.0
    max_rel_demand_price_err: float = 0.0
    max_abs_demand_pct_err: float = 0.0
    max_rel_demand_pct_err: float = 0.0
    _demand_failed: bool = field(default=False, repr=False)
    passed_demand: bool = True


def _rel_err(abs_err: float, ref_val: float) -> float:
    denom = abs(ref_val)
    return abs_err if denom == 0.0 else abs_err / denom


@dataclass(slots=True)
class CrossValAccumulator:
    """Streaming O(1)-memory accumulator for building a :class:`CrossValReport`."""

    count_compared: int = 0
    count_fallback: int = 0
    count_error: int = 0
    max_abs_price_err: float = 0.0
    max_rel_price_err: float = 0.0
    max_abs_yield_err: float = 0.0
    max_rel_yield_err: float = 0.0
    max_abs_macaulay_err: float = 0.0
    max_rel_macaulay_err: float = 0.0
    max_abs_mod_dur_err: float = 0.0
    max_rel_mod_dur_err: float = 0.0
    max_abs_convexity_err: float = 0.0
    max_rel_convexity_err: float = 0.0
    max_abs_dv01_err: float = 0.0
    max_rel_dv01_err: float = 0.0
    worst_record_id: str | None = None
    _worst_norm_err: float = field(default=-1.0, repr=False)
    violations: int = 0
    max_abs_demand_price_err: float = 0.0
    max_rel_demand_price_err: float = 0.0
    max_abs_demand_pct_err: float = 0.0
    max_rel_demand_pct_err: float = 0.0
    _demand_failed: bool = field(default=False, repr=False)

    def record_fallback(self) -> None:
        """Increment the counter of valid ``ok`` records routed to reference fallback."""
        self.count_fallback += 1

    def record_error(self) -> None:
        """Increment the counter of invalid/error records excluded from comparison."""
        self.count_error += 1

    def merge(self, other: CrossValAccumulator) -> None:
        """Merge statistics from another accumulator preserving worst-record tie-breaking."""
        self.count_compared += other.count_compared
        self.count_fallback += other.count_fallback
        self.count_error += other.count_error
        self.violations += other.violations
        self.max_abs_price_err = max(self.max_abs_price_err, other.max_abs_price_err)
        self.max_rel_price_err = max(self.max_rel_price_err, other.max_rel_price_err)
        self.max_abs_yield_err = max(self.max_abs_yield_err, other.max_abs_yield_err)
        self.max_rel_yield_err = max(self.max_rel_yield_err, other.max_rel_yield_err)
        self.max_abs_macaulay_err = max(
            self.max_abs_macaulay_err, other.max_abs_macaulay_err
        )
        self.max_rel_macaulay_err = max(
            self.max_rel_macaulay_err, other.max_rel_macaulay_err
        )
        self.max_abs_mod_dur_err = max(self.max_abs_mod_dur_err, other.max_abs_mod_dur_err)
        self.max_rel_mod_dur_err = max(self.max_rel_mod_dur_err, other.max_rel_mod_dur_err)
        self.max_abs_convexity_err = max(
            self.max_abs_convexity_err, other.max_abs_convexity_err
        )
        self.max_rel_convexity_err = max(
            self.max_rel_convexity_err, other.max_rel_convexity_err
        )
        self.max_abs_dv01_err = max(self.max_abs_dv01_err, other.max_abs_dv01_err)
        self.max_rel_dv01_err = max(self.max_rel_dv01_err, other.max_rel_dv01_err)
        self.max_abs_demand_price_err = max(
            self.max_abs_demand_price_err, other.max_abs_demand_price_err
        )
        self.max_rel_demand_price_err = max(
            self.max_rel_demand_price_err, other.max_rel_demand_price_err
        )
        self.max_abs_demand_pct_err = max(
            self.max_abs_demand_pct_err, other.max_abs_demand_pct_err
        )
        self.max_rel_demand_pct_err = max(
            self.max_rel_demand_pct_err, other.max_rel_demand_pct_err
        )
        self._demand_failed = self._demand_failed or other._demand_failed
        if other._worst_norm_err > self._worst_norm_err:
            self._worst_norm_err = other._worst_norm_err
            self.worst_record_id = other.worst_record_id

    def compare(
        self,
        record_id: str | None,
        fast_out: FastBondOutput,
        ref_res: PricingResult,
        *,
        ref_demand: YieldShockDemandResult | None = None,
    ) -> None:
        """Compare one ``OK`` fast-path result against its authoritative Decimal result."""
        if fast_out.status is not FastStatus.OK:
            self.count_fallback += 1
            return

        self.count_compared += 1

        ref_clean = float(ref_res.clean_price)
        ref_dirty = float(ref_res.dirty_price)
        ref_yield = float(ref_res.yield_rate)

        err_clean = abs(fast_out.clean_price - ref_clean)
        err_dirty = abs(fast_out.dirty_price - ref_dirty)
        price_abs = max(err_clean, err_dirty)
        price_rel = max(_rel_err(err_clean, ref_clean), _rel_err(err_dirty, ref_dirty))

        yield_abs = abs(fast_out.yield_rate - ref_yield)
        yield_rel = _rel_err(yield_abs, ref_yield)

        self.max_abs_price_err = max(self.max_abs_price_err, price_abs)
        self.max_rel_price_err = max(self.max_rel_price_err, price_rel)
        self.max_abs_yield_err = max(self.max_abs_yield_err, yield_abs)
        self.max_rel_yield_err = max(self.max_rel_yield_err, yield_rel)

        price_tol = numerics.FASTPATH_PRICE_TOL
        price_rel_tol = numerics.FASTPATH_PRICE_REL_TOL
        yield_tol = numerics.FASTPATH_YIELD_TOL
        dur_rel_tol = numerics.FASTPATH_DURATION_REL_TOL
        conv_rel_tol = numerics.FASTPATH_CONVEXITY_REL_TOL
        dv01_rel_tol = numerics.FASTPATH_DV01_REL_TOL
        demand_pct_tol = numerics.FASTPATH_DEMAND_PCT_TOL
        risk_tol = numerics.FASTPATH_RISK_TOL

        record_violated = (
            price_rel > price_rel_tol
            or price_abs > price_tol
            or yield_abs > yield_tol
        )
        norm_err = max(
            price_rel / price_rel_tol if price_rel_tol > 0 else float("inf"),
            price_abs / price_tol if price_tol > 0 else float("inf"),
            yield_abs / yield_tol if yield_tol > 0 else float("inf"),
        )

        if ref_res.macaulay_duration is not None:
            ref_mac = float(ref_res.macaulay_duration)
            mac_abs = abs(fast_out.macaulay_duration - ref_mac)
            mac_rel = _rel_err(mac_abs, ref_mac)
            self.max_abs_macaulay_err = max(self.max_abs_macaulay_err, mac_abs)
            self.max_rel_macaulay_err = max(self.max_rel_macaulay_err, mac_rel)
            if mac_rel > dur_rel_tol or mac_abs > risk_tol:
                record_violated = True
            norm_err = max(
                norm_err,
                mac_rel / dur_rel_tol if dur_rel_tol > 0 else float("inf"),
            )

        if ref_res.modified_duration is not None:
            ref_mod = float(ref_res.modified_duration)
            mod_abs = abs(fast_out.modified_duration - ref_mod)
            mod_rel = _rel_err(mod_abs, ref_mod)
            self.max_abs_mod_dur_err = max(self.max_abs_mod_dur_err, mod_abs)
            self.max_rel_mod_dur_err = max(self.max_rel_mod_dur_err, mod_rel)
            if mod_rel > dur_rel_tol or mod_abs > risk_tol:
                record_violated = True
            norm_err = max(
                norm_err,
                mod_rel / dur_rel_tol if dur_rel_tol > 0 else float("inf"),
            )

        if ref_res.convexity is not None:
            ref_conv = float(ref_res.convexity)
            conv_abs = abs(fast_out.convexity - ref_conv)
            conv_rel = _rel_err(conv_abs, ref_conv)
            self.max_abs_convexity_err = max(self.max_abs_convexity_err, conv_abs)
            self.max_rel_convexity_err = max(self.max_rel_convexity_err, conv_rel)
            if conv_rel > conv_rel_tol or conv_abs > risk_tol:
                record_violated = True
            norm_err = max(
                norm_err,
                conv_rel / conv_rel_tol if conv_rel_tol > 0 else float("inf"),
            )

        if ref_res.dv01 is not None:
            ref_dv01 = float(ref_res.dv01)
            dv01_abs = abs(fast_out.dv01 - ref_dv01)
            dv01_rel = _rel_err(dv01_abs, ref_dv01)
            self.max_abs_dv01_err = max(self.max_abs_dv01_err, dv01_abs)
            self.max_rel_dv01_err = max(self.max_rel_dv01_err, dv01_rel)
            if dv01_rel > dv01_rel_tol or dv01_abs > risk_tol:
                record_violated = True
            norm_err = max(
                norm_err,
                dv01_rel / dv01_rel_tol if dv01_rel_tol > 0 else float("inf"),
            )

        if ref_demand is not None and fast_out.has_demand:
            ref_p1 = float(ref_demand.new_clean_price)
            p1_abs = abs(fast_out.new_clean_price - ref_p1)
            p1_rel = _rel_err(p1_abs, ref_p1)
            self.max_abs_demand_price_err = max(self.max_abs_demand_price_err, p1_abs)
            self.max_rel_demand_price_err = max(self.max_rel_demand_price_err, p1_rel)

            ny_abs = abs(fast_out.new_yield - float(ref_demand.new_yield))
            self.max_abs_yield_err = max(self.max_abs_yield_err, ny_abs)
            self.max_rel_yield_err = max(
                self.max_rel_yield_err, _rel_err(ny_abs, float(ref_demand.new_yield))
            )

            if p1_rel > price_rel_tol or p1_abs > price_tol or ny_abs > yield_tol:
                record_violated = True
                self._demand_failed = True

            for fast_val, ref_dec in (
                (fast_out.pct_price_change, ref_demand.pct_price_change),
                (fast_out.pct_quantity_change, ref_demand.pct_quantity_change),
                (fast_out.eps_py_clean, ref_demand.eps_py_clean),
                (fast_out.eps_qy, ref_demand.eps_qy),
            ):
                ref_f = float(ref_dec)
                pct_abs = abs(fast_val - ref_f)
                pct_rel = _rel_err(pct_abs, ref_f)
                self.max_abs_demand_pct_err = max(self.max_abs_demand_pct_err, pct_abs)
                self.max_rel_demand_pct_err = max(self.max_rel_demand_pct_err, pct_rel)
                if pct_abs > demand_pct_tol and pct_rel > demand_pct_tol:
                    record_violated = True
                    self._demand_failed = True
                norm_err = max(
                    norm_err,
                    min(pct_abs, pct_rel) / demand_pct_tol
                    if demand_pct_tol > 0
                    else float("inf"),
                )

        if record_violated:
            self.violations += 1

        if norm_err > self._worst_norm_err:
            self._worst_norm_err = norm_err
            self.worst_record_id = record_id

    def finalize(self) -> CrossValReport:
        """Build the immutable :class:`CrossValReport`."""
        price_tol = numerics.FASTPATH_PRICE_TOL
        price_rel_tol = numerics.FASTPATH_PRICE_REL_TOL
        yield_tol = numerics.FASTPATH_YIELD_TOL
        dur_rel_tol = numerics.FASTPATH_DURATION_REL_TOL
        conv_rel_tol = numerics.FASTPATH_CONVEXITY_REL_TOL
        dv01_rel_tol = numerics.FASTPATH_DV01_REL_TOL
        risk_tol = numerics.FASTPATH_RISK_TOL

        passed_price = (
            self.max_rel_price_err <= price_rel_tol
            and self.max_abs_price_err <= price_tol
        )
        passed_yield = self.max_abs_yield_err <= yield_tol
        passed_mac = (
            self.max_rel_macaulay_err <= dur_rel_tol
            and self.max_abs_macaulay_err <= risk_tol
        )
        passed_mod = (
            self.max_rel_mod_dur_err <= dur_rel_tol
            and self.max_abs_mod_dur_err <= risk_tol
        )
        passed_conv = (
            self.max_rel_convexity_err <= conv_rel_tol
            and self.max_abs_convexity_err <= risk_tol
        )
        passed_dv01 = (
            self.max_rel_dv01_err <= dv01_rel_tol
            and self.max_abs_dv01_err <= risk_tol
        )
        passed_demand = not self._demand_failed
        passed = (
            self.violations == 0
            and passed_price
            and passed_yield
            and passed_mac
            and passed_mod
            and passed_conv
            and passed_dv01
            and passed_demand
        )
        return CrossValReport(
            count_compared=self.count_compared,
            count_fallback=self.count_fallback,
            max_abs_price_err=self.max_abs_price_err,
            max_rel_price_err=self.max_rel_price_err,
            max_abs_yield_err=self.max_abs_yield_err,
            max_rel_yield_err=self.max_rel_yield_err,
            max_abs_macaulay_err=self.max_abs_macaulay_err,
            max_rel_macaulay_err=self.max_rel_macaulay_err,
            max_abs_mod_dur_err=self.max_abs_mod_dur_err,
            max_rel_mod_dur_err=self.max_rel_mod_dur_err,
            max_abs_convexity_err=self.max_abs_convexity_err,
            max_rel_convexity_err=self.max_rel_convexity_err,
            max_abs_dv01_err=self.max_abs_dv01_err,
            max_rel_dv01_err=self.max_rel_dv01_err,
            worst_record_id=self.worst_record_id,
            passed_price=passed_price,
            passed_yield=passed_yield,
            passed_macaulay=passed_mac,
            passed_mod_dur=passed_mod,
            passed_convexity=passed_conv,
            passed_dv01=passed_dv01,
            passed=passed,
            violations=self.violations,
            count_error=self.count_error,
            max_abs_demand_price_err=self.max_abs_demand_price_err,
            max_rel_demand_price_err=self.max_rel_demand_price_err,
            max_abs_demand_pct_err=self.max_abs_demand_pct_err,
            max_rel_demand_pct_err=self.max_rel_demand_pct_err,
            passed_demand=passed_demand,
        )


def cross_validate(
    records_or_bonds: Iterable[BondRecord | RecordParseError | tuple[TermSheet, MarketData]],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> CrossValReport:
    """Cross-validate fast-path valuation against the Decimal reference."""
    acc = CrossValAccumulator()
    chunk: list[
        tuple[str | None, TermSheet, MarketData, tuple[float, float] | None, object | None]
    ] = []

    def _flush() -> None:
        if not chunk:
            return
        prepared: list[PreparedBond | None] = []
        yields: list[float | None] = []
        prices: list[float | None] = []
        has_demand: list[bool] = []
        demand_specs: list[tuple[float, float] | None] = []
        ref_errors: set[int] = set()

        for i, (_, ts, md, dem_f, _dem_raw) in enumerate(chunk):
            try:
                prepared.append(prepare_bond(ts, md.settlement_date, md.compounding))
            except BondEngineError:
                prepared.append(None)
                ref_errors.add(i)
            yields.append(float(md.yield_rate) if md.yield_rate is not None else None)
            prices.append(float(md.clean_price) if md.clean_price is not None else None)
            has_demand.append(dem_f is not None)
            demand_specs.append(dem_f)

        fast_outs = evaluate_fast_batch(
            prepared,
            yields,
            prices,
            has_demand,
            chunk_size=len(chunk),
            demand_specs=demand_specs,
        )
        for i, ((rec_id, ts, md, _dem_f, dem_raw), fout) in enumerate(
            zip(chunk, fast_outs, strict=True)
        ):
            if i in ref_errors:
                acc.record_error()
                continue
            try:
                ref_res = price_from_market_data(ts, md, with_risk=True)
                ref_dem = None
                if dem_raw is not None:
                    ref_dem = demand_response_to_yield_shift(
                        ts,
                        md.settlement_date,
                        ref_res.yield_rate,
                        dem_raw.yield_shift,  # type: ignore[attr-defined]
                        md.compounding,
                        dem_raw.elasticity,  # type: ignore[attr-defined]
                    )
            except BondEngineError:
                acc.record_error()
                continue
            if fout.status is not FastStatus.OK:
                acc.record_fallback()
                continue
            acc.compare(rec_id, fout, ref_res, ref_demand=ref_dem)
        chunk.clear()

    for idx, item in enumerate(records_or_bonds):
        if isinstance(item, RecordParseError):
            acc.record_error()
            continue
        if isinstance(item, BondRecord):
            dem_f = (
                (float(item.demand.elasticity), float(item.demand.yield_shift))
                if item.demand is not None
                else None
            )
            chunk.append((item.record_id, item.term_sheet, item.market_data, dem_f, item.demand))
        else:
            ts, md = item
            chunk.append((f"bond-{idx}", ts, md, None, None))
        if len(chunk) >= chunk_size:
            _flush()
    _flush()

    return acc.finalize()
