"""Batch orchestration, error isolation, parity, and picklability tests for engine.py."""

from __future__ import annotations

import pickle
from datetime import date
from decimal import Decimal

import pytest

from conftest import assert_ambient_context_invariant
from yubi_bond.crossval import CrossValReport
from yubi_bond.elasticity import demand_response_to_yield_shift
from yubi_bond.engine import (
    BatchResult,
    batch_summary,
    evaluate_record,
    run_batch,
)
from yubi_bond.io import BondRecord, DemandSpec, RecordParseError
from yubi_bond.models import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    MarketData,
    StubType,
    TermSheet,
    YieldCompounding,
)
from yubi_bond.numerics import (
    FASTPATH_DEMAND_PCT_TOL,
    FASTPATH_DURATION_REL_TOL,
    FASTPATH_PRICE_REL_TOL,
    FASTPATH_PRICE_TOL,
    FASTPATH_RISK_TOL,
    FASTPATH_YIELD_TOL,
    ROUND_TRIP_PRICE_TOL,
)
from yubi_bond.pricing import price_from_market_data, price_from_yield


def _record(
    rec_id: str,
    *,
    settlement: date = date(2021, 3, 19),
    clean_price: Decimal | None = None,
    yield_rate: Decimal | None = Decimal("0.05"),
    demand: DemandSpec | None = None,
) -> BondRecord:
    ts = TermSheet(
        issue_date=date(2020, 1, 15),
        maturity_date=date(2025, 1, 15),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI,
        day_count=DayCount.THIRTY_360_US,
        bdc=BusinessDayConvention.UNADJUSTED,
        eom=False,
        stub_type=StubType.SHORT_FIRST,
        face_value=Decimal("100"),
    )
    md = MarketData(
        settlement_date=settlement,
        clean_price=clean_price,
        yield_rate=yield_rate,
        compounding=YieldCompounding.SEMI_ANNUAL,
    )
    return BondRecord(
        record_id=rec_id,
        line=1,
        term_sheet=ts,
        market_data=md,
        demand=demand,
    )


class TestBatchEngine:
    def test_error_isolation_order_preservation_and_internal_error(self) -> None:
        r1 = _record("OK-1", demand=DemandSpec(Decimal("-1.5"), Decimal("0.005")))
        bad_parse = RecordParseError(
            record_id="BAD-PARSE",
            line=2,
            error_type="InvalidMarketDataError",
            message="bad date",
        )
        bad_domain = _record("BAD-SETT", settlement=date(2030, 1, 1))
        r4 = _record("OK-2", clean_price=Decimal("101.25"), yield_rate=None)
        unexpected_obj: object = "not-a-record"

        results = list(run_batch([r1, bad_parse, bad_domain, unexpected_obj, r4]))  # type: ignore[list-item]
        assert [r.record_id for r in results] == ["OK-1", "BAD-PARSE", "BAD-SETT", None, "OK-2"]
        assert [r.status for r in results] == ["ok", "error", "error", "error", "ok"]
        assert results[1].error_type == "InvalidMarketDataError"
        assert results[2].error_type == "InvalidMarketDataError"

        summary = batch_summary(results)
        assert summary.total == 5
        assert summary.ok_count == 2
        assert summary.error_count == 3
        assert summary.internal_error_count == 0
        assert summary.errors_by_type == {"InvalidMarketDataError": 3}

    def test_unexpected_exception_caught_as_internal_error(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        r1 = _record("BOOM")

        def _explode(*args: object, **kwargs: object) -> object:
            raise RuntimeError("boom")

        monkeypatch.setattr("yubi_bond.engine.price_from_market_data", _explode)
        res = evaluate_record(r1)
        assert res.status == "error"
        assert res.error_type == "InternalError"
        assert res.message == "Unexpected internal processing error"

        summary = batch_summary([res])
        assert summary.internal_error_count == 1
        assert summary.errors_by_type == {"InternalError": 1}

    def test_exact_parity_with_library_and_clean_price_roundtrip(self) -> None:
        r_y = _record("Y", demand=DemandSpec(Decimal("-1.5"), Decimal("0.005")))
        r_p = _record("P", clean_price=Decimal("101.25"), yield_rate=None)

        results = list(run_batch([r_y, r_p], with_risk=True))
        assert results[0].pricing == price_from_market_data(
            r_y.term_sheet, r_y.market_data, with_risk=True
        )
        assert results[0].demand_response == demand_response_to_yield_shift(
            r_y.term_sheet,
            r_y.market_data.settlement_date,
            results[0].pricing.yield_rate,  # type: ignore[union-attr]
            Decimal("0.005"),
            r_y.market_data.compounding,
            Decimal("-1.5"),
        )
        assert results[1].pricing == price_from_market_data(
            r_p.term_sheet, r_p.market_data, with_risk=True
        )

        # Clean-price input round-trips within ROUND_TRIP_PRICE_TOL
        solved_y = results[1].pricing.yield_rate  # type: ignore[union-attr]
        repriced = price_from_yield(
            r_p.term_sheet,
            r_p.market_data.settlement_date,
            solved_y,
            r_p.market_data.compounding,
        )
        assert abs(repriced.clean_price - Decimal("101.25")) <= ROUND_TRIP_PRICE_TOL

    def test_determinism_ambient_context_and_picklability(self) -> None:
        records = [
            _record("A", demand=DemandSpec(Decimal("-1.2"), Decimal("0.002"))),
            _record("B", clean_price=Decimal("99.50"), yield_rate=None),
        ]

        def _run() -> list[BatchResult]:
            return list(run_batch(records, with_risk=True))

        res1 = _run()
        res2 = _run()
        assert res1 == res2

        ambient_res = assert_ambient_context_invariant(_run)
        assert ambient_res == res1

        # Inputs and outputs must be picklable for ProcessPoolExecutor use.
        for rec in records:
            assert pickle.loads(pickle.dumps(rec)) == rec
        for out in res1:
            assert pickle.loads(pickle.dumps(out)) == out

    def test_fast_and_verified_engine_modes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        r_y = _record("Y", demand=None)
        r_p = _record("P", clean_price=Decimal("101.25"), yield_rate=None)
        r_dem = _record("D", demand=DemandSpec(Decimal("-1.5"), Decimal("0.005")))
        r_dem_dom = _record(
            "D-DOM",
            yield_rate=Decimal("-1.5"),
            demand=DemandSpec(Decimal("-1.5"), Decimal("-0.6")),
        )
        r_bad = _record("BAD", settlement=date(2030, 1, 1))
        batch = [r_y, r_p, r_dem, r_dem_dom, r_bad]

        ref_outs = list(run_batch(batch, mode="reference"))
        fast_outs = list(run_batch(batch, mode="fast", chunk_size=2))
        cv_reports: list[CrossValReport] = []
        ver_outs = list(
            run_batch(batch, mode="verified", chunk_size=2, cross_val_out=cv_reports)
        )

        # Verified mode emits exact reference results
        assert ver_outs == ref_outs
        assert len(cv_reports) == 1
        assert cv_reports[0].passed is True
        assert cv_reports[0].count_compared == 3
        assert cv_reports[0].count_fallback == 0
        assert cv_reports[0].count_error == 2  # r_dem_dom (domain error) + r_bad (domain error)

        # Fast mode preserves order, error isolation, fast demand, domain fallback, and tolerances
        assert [r.record_id for r in fast_outs] == ["Y", "P", "D", "D-DOM", "BAD"]
        assert fast_outs[3] == ref_outs[3]
        assert fast_outs[3].status == "error"
        assert fast_outs[3].error_type == "InvalidMarketDataError"
        assert fast_outs[4] == ref_outs[4]

        for idx in (0, 1, 2):
            fp = fast_outs[idx].pricing
            rp = ref_outs[idx].pricing
            assert fp is not None and rp is not None
            assert (
                abs(float(fp.clean_price - rp.clean_price)) / abs(float(rp.clean_price))
                <= FASTPATH_PRICE_REL_TOL
            )
            assert abs(float(fp.clean_price - rp.clean_price)) <= FASTPATH_PRICE_TOL
            assert abs(float(fp.yield_rate - rp.yield_rate)) <= FASTPATH_YIELD_TOL
            assert (
                abs(float(fp.modified_duration - rp.modified_duration))  # type: ignore[operator]
                / abs(float(rp.modified_duration))  # type: ignore[arg-type]
                <= FASTPATH_DURATION_REL_TOL
            )
            assert abs(float(fp.modified_duration - rp.modified_duration)) <= FASTPATH_RISK_TOL  # type: ignore[operator]

        f_dem = fast_outs[2].demand_response
        r_dem_ref = ref_outs[2].demand_response
        assert f_dem is not None and r_dem_ref is not None
        assert (
            abs(float(f_dem.new_clean_price - r_dem_ref.new_clean_price))
            / abs(float(r_dem_ref.new_clean_price))
            <= FASTPATH_PRICE_REL_TOL
        )
        assert (
            abs(float(f_dem.pct_quantity_change - r_dem_ref.pct_quantity_change))
            <= FASTPATH_DEMAND_PCT_TOL
        )
        assert abs(float(f_dem.eps_qy - r_dem_ref.eps_qy)) <= FASTPATH_DEMAND_PCT_TOL

        # Monkeypatched tight tolerance triggers violation in verified mode
        monkeypatch.setattr("yubi_bond.numerics.FASTPATH_YIELD_TOL", 1e-20)
        bad_cv: list[CrossValReport] = []
        _ = list(run_batch([r_p], mode="verified", cross_val_out=bad_cv))
        assert bad_cv[0].passed is False
        assert bad_cv[0].violations == 1
