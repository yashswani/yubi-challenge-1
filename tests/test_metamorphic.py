"""Metamorphic property tests and mixed-composition fast-path regression checks."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bond.calendars import HolidayCalendar
from yubi_bond.cli import EXIT_OK
from yubi_bond.cli import main as cli_main
from yubi_bond.engine import run_batch
from yubi_bond.fastpath import (
    FastStatus,
    evaluate_fast_batch,
    prepare_bond,
    price_batch_vectorized,
)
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
    FASTPATH_CONVEXITY_REL_TOL,
    FASTPATH_DEMAND_PCT_TOL,
    FASTPATH_DURATION_REL_TOL,
    FASTPATH_DV01_REL_TOL,
    FASTPATH_PRICE_REL_TOL,
    FASTPATH_YIELD_TOL,
    ROUND_TRIP_PRICE_TOL,
    decimal_context,
)
from yubi_bond.pricing import accrued_interest, price_from_market_data, price_from_yield
from yubi_bond.schedule import generate_schedule


def _shift_years_28(dt: date) -> date:
    """Shift ``dt`` by +28 Gregorian years within 1901..2099 (exact weekday & leap cycle)."""
    return date(dt.year + 28, dt.month, dt.day)


def _rel_err(fast_v: float, ref_v: float) -> float:
    return abs(fast_v - ref_v) if ref_v == 0.0 else abs(fast_v - ref_v) / abs(ref_v)


@st.composite
def _gregorian_28y_case(draw: st.DrawStrategy) -> tuple[TermSheet, MarketData]:
    # Year bounds strictly inside [1901, 2099]: issue <= 2059, max tenor 10y, +28y <= 2097.
    # Throughout 1901..2099 every multiple of 4 is a leap year (2000 is divisible by 400),
    # so weekdays and leap days repeat identically every +28 years.
    issue = draw(st.dates(min_value=date(1901, 1, 1), max_value=date(2059, 12, 31)))
    tenor_days = draw(st.integers(min_value=60, max_value=365 * 10))
    maturity = issue + timedelta(days=tenor_days)
    freq = draw(st.sampled_from(list(Frequency)))
    coupon = (
        Decimal("0")
        if freq is Frequency.ZERO
        else draw(st.decimals(min_value="0.01", max_value="0.12", places=4))
    )
    hol_offsets = draw(
        st.lists(st.integers(min_value=0, max_value=tenor_days), min_size=0, max_size=4)
    )
    cal = HolidayCalendar(holidays=frozenset(issue + timedelta(days=o) for o in hol_offsets))
    ts = TermSheet(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=draw(st.sampled_from(list(DayCount))),
        bdc=draw(st.sampled_from(list(BusinessDayConvention))),
        eom=draw(st.booleans()),
        stub_type=draw(st.sampled_from(list(StubType))),
        face_value=Decimal("100"),
        calendar=cal,
    )
    offset = draw(st.integers(min_value=0, max_value=max(0, tenor_days - 10)))
    sett = issue + timedelta(days=offset)
    comp = draw(st.sampled_from(list(YieldCompounding)))
    y = draw(st.decimals(min_value="-0.10", max_value="0.25", places=4))
    md = MarketData(settlement_date=sett, yield_rate=y, compounding=comp)
    return ts, md


class TestMetamorphicRelations:
    @given(case=_gregorian_28y_case())
    @settings(max_examples=40, deadline=None)
    def test_28_year_calendar_shift_invariance(
        self,
        case: tuple[TermSheet, MarketData],
    ) -> None:
        """Within 1901..2099, shifting all dates by +28y preserves exact outputs."""
        ts, md = case
        shifted_cal = HolidayCalendar(
            holidays=frozenset(_shift_years_28(h) for h in ts.calendar.holidays),
            weekend_days=ts.calendar.weekend_days,
        )
        ts_28 = TermSheet(
            issue_date=_shift_years_28(ts.issue_date),
            maturity_date=_shift_years_28(ts.maturity_date),
            coupon_rate=ts.coupon_rate,
            frequency=ts.frequency,
            day_count=ts.day_count,
            bdc=ts.bdc,
            eom=ts.eom,
            stub_type=ts.stub_type,
            face_value=ts.face_value,
            calendar=shifted_cal,
        )
        sett_28 = _shift_years_28(md.settlement_date)
        md_28 = MarketData(
            settlement_date=sett_28,
            yield_rate=md.yield_rate,
            compounding=md.compounding,
        )

        s1 = generate_schedule(ts)
        s2 = generate_schedule(ts_28)
        assert [
            (
                (p.accrual_start - ts.issue_date).days,
                (p.accrual_end - ts.issue_date).days,
                (p.pay_date - ts.issue_date).days,
                p.coupon_amount,
                p.principal_amount,
            )
            for p in s1.periods
        ] == [
            (
                (p.accrual_start - ts_28.issue_date).days,
                (p.accrual_end - ts_28.issue_date).days,
                (p.pay_date - ts_28.issue_date).days,
                p.coupon_amount,
                p.principal_amount,
            )
            for p in s2.periods
        ]

        if md.settlement_date < s1.periods[-1].pay_date:
            assert accrued_interest(ts, md.settlement_date) == accrued_interest(ts_28, sett_28)
            r1 = price_from_market_data(ts, md, with_risk=True)
            r2 = price_from_market_data(ts_28, md_28, with_risk=True)
            assert r1 == r2

    @given(
        c1=st.decimals(min_value="0.01", max_value="0.10", places=4),
        c2=st.decimals(min_value="0.01", max_value="0.10", places=4),
        y=st.decimals(min_value="-0.05", max_value="0.20", places=4),
        freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI, Frequency.QUARTERLY]),
        dc=st.sampled_from(list(DayCount)),
        comp=st.sampled_from(list(YieldCompounding)),
    )
    @settings(max_examples=30, deadline=None)
    def test_cash_flow_linearity(
        self,
        c1: Decimal,
        c2: Decimal,
        y: Decimal,
        freq: Frequency,
        dc: DayCount,
        comp: YieldCompounding,
    ) -> None:
        """dirty(c1 + c2) - dirty(0) == (dirty(c1) - dirty(0)) + (dirty(c2) - dirty(0))."""
        def _dirty(cpn: Decimal) -> Decimal:
            ts = TermSheet(
                issue_date=date(2020, 1, 15),
                maturity_date=date(2028, 7, 15),
                coupon_rate=cpn,
                frequency=freq,
                day_count=dc,
                bdc=BusinessDayConvention.FOLLOWING,
                eom=False,
                stub_type=StubType.SHORT_FIRST,
                face_value=Decimal("100"),
            )
            return price_from_yield(ts, date(2022, 4, 10), y, comp).dirty_price

        with decimal_context():
            d0 = _dirty(Decimal("0"))
            lhs = _dirty(c1 + c2) - d0
            rhs = (_dirty(c1) - d0) + (_dirty(c2) - d0)
            assert abs(lhs - rhs) <= Decimal("1e-40")

    @given(
        scale=st.decimals(min_value="0.5", max_value="1000", places=2),
        y=st.decimals(min_value="-0.05", max_value="0.20", places=4),
        freq=st.sampled_from(list(Frequency)),
        dc=st.sampled_from(list(DayCount)),
        comp=st.sampled_from(list(YieldCompounding)),
        by_price=st.booleans(),
    )
    @settings(max_examples=35, deadline=None)
    def test_face_value_scaling_invariance(
        self,
        scale: Decimal,
        y: Decimal,
        freq: Frequency,
        dc: DayCount,
        comp: YieldCompounding,
        by_price: bool,
    ) -> None:
        """Scaling face_value by k scales prices, accrued, cash flows, DV01 by k;
        yields, Macaulay duration, modified duration, and convexity stay invariant.
        """
        cpn = Decimal("0") if freq is Frequency.ZERO else Decimal("0.06")
        ts1 = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_rate=cpn,
            frequency=freq,
            day_count=dc,
            bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
            eom=False,
            stub_type=StubType.SHORT_FIRST,
            face_value=Decimal("100"),
        )
        with decimal_context():
            face_k = Decimal("100") * scale
        ts_k = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2027, 1, 15),
            coupon_rate=cpn,
            frequency=freq,
            day_count=dc,
            bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
            eom=False,
            stub_type=StubType.SHORT_FIRST,
            face_value=face_k,
        )
        sett = date(2022, 5, 3)

        if by_price:
            p1 = price_from_yield(ts1, sett, y, comp).clean_price
            with decimal_context():
                pk = p1 * scale
            md1 = MarketData(settlement_date=sett, clean_price=p1, compounding=comp)
            md_k = MarketData(settlement_date=sett, clean_price=pk, compounding=comp)
            tol_scale = ROUND_TRIP_PRICE_TOL
        else:
            md1 = MarketData(settlement_date=sett, yield_rate=y, compounding=comp)
            md_k = MarketData(settlement_date=sett, yield_rate=y, compounding=comp)
            tol_scale = Decimal("1e-40")

        r1 = price_from_market_data(ts1, md1, with_risk=True)
        r_k = price_from_market_data(ts_k, md_k, with_risk=True)
        with decimal_context():
            assert abs(r_k.clean_price - r1.clean_price * scale) <= tol_scale * scale
            assert abs(r_k.dirty_price - r1.dirty_price * scale) <= tol_scale * scale
            assert abs(r_k.accrued - r1.accrued * scale) <= Decimal("1e-45") * scale
            assert r1.dv01 is not None and r_k.dv01 is not None
            assert abs(r_k.dv01 - r1.dv01 * scale) <= tol_scale * scale
            assert abs(r_k.yield_rate - r1.yield_rate) <= (
                Decimal("1e-25") if by_price else Decimal("0")
            )
            assert r1.macaulay_duration is not None and r_k.macaulay_duration is not None
            assert r1.modified_duration is not None and r_k.modified_duration is not None
            assert r1.convexity is not None and r_k.convexity is not None
            inv_tol = Decimal("1e-24") if by_price else Decimal("1e-45")
            assert abs(r_k.macaulay_duration - r1.macaulay_duration) <= inv_tol
            assert abs(r_k.modified_duration - r1.modified_duration) <= inv_tol
            assert abs(r_k.convexity - r1.convexity) <= inv_tol

    def test_input_encoding_invariance(self, tmp_path: Path) -> None:
        """Reordered keys, whitespace, JSON numbers vs strings, and CRLF vs LF
        must produce byte-identical CLI outputs for both reference and fast engines.
        """
        canonical = (
            '{"id":"ENC-1","term_sheet":{"issue_date":"2020-01-15","maturity_date":"2026-01-15",'
            '"coupon_rate":"0.055","frequency":"SEMI","day_count":"THIRTY_360_US",'
            '"bdc":"MODIFIED_FOLLOWING","eom":false,"stub_type":"SHORT_FIRST","face_value":"100"},'
            '"market":{"settlement_date":"2022-04-01","yield_rate":"0.0425",'
            '"compounding":"SEMI_ANNUAL"},"demand":{"elasticity":"-1.5","yield_shift":"0.0025"}}\n'
        )
        reordered_numbers_ws = (
            '  { "demand" : { "yield_shift" : 0.0025 , "elasticity" : -1.5 } , '
            '"market" : { "compounding" : "SEMI_ANNUAL" , "yield_rate" : 0.0425 , '
            '"settlement_date" : "2022-04-01" } , "term_sheet" : { "face_value" : 100 , '
            '"stub_type" : "SHORT_FIRST" , "eom" : false , "bdc" : "MODIFIED_FOLLOWING" , '
            '"day_count" : "THIRTY_360_US" , "frequency" : "SEMI" , "coupon_rate" : 0.055 , '
            '"maturity_date" : "2026-01-15" , "issue_date" : "2020-01-15" } , '
            '"id" : "ENC-1" }  \r\n'
        )
        in_a = tmp_path / "a.jsonl"
        in_b = tmp_path / "b.jsonl"
        in_a.write_bytes(canonical.encode("utf-8"))
        in_b.write_bytes(reordered_numbers_ws.encode("utf-8"))

        for engine in ("reference", "fast"):
            out_a = tmp_path / f"{engine}_a.jsonl"
            out_b = tmp_path / f"{engine}_b.jsonl"
            assert (
                cli_main(["--input", str(in_a), "--output", str(out_a), "--engine", engine])
                == EXIT_OK
            )
            assert (
                cli_main(["--input", str(in_b), "--output", str(out_b), "--engine", engine])
                == EXIT_OK
            )
            assert out_a.read_bytes() == out_b.read_bytes()
            assert json.loads(out_a.read_text(encoding="utf-8"))["status"] == "ok"

    @given(
        freq=st.sampled_from(
            [Frequency.ANNUAL, Frequency.SEMI, Frequency.QUARTERLY, Frequency.ZERO]
        ),
        dc=st.sampled_from(list(DayCount)),
        comp=st.sampled_from(list(YieldCompounding)),
        y=st.decimals(min_value="-0.10", max_value="0.35", places=4),
        tenor_years=st.integers(min_value=1, max_value=20),
    )
    @settings(max_examples=30, deadline=None)
    def test_cross_engine_price_yield_roundtrip(
        self,
        freq: Frequency,
        dc: DayCount,
        comp: YieldCompounding,
        y: Decimal,
        tenor_years: int,
    ) -> None:
        """Reference and fast agree on price-quoted solves and re-price cleanly."""
        issue = date(2020, 1, 15)
        mat = date(2020 + tenor_years, 1, 15)
        ts = TermSheet(
            issue_date=issue,
            maturity_date=mat,
            coupon_rate=Decimal("0") if freq is Frequency.ZERO else Decimal("0.055"),
            frequency=freq,
            day_count=dc,
            bdc=BusinessDayConvention.UNADJUSTED,
            eom=False,
            stub_type=StubType.SHORT_FIRST,
            face_value=Decimal("100"),
        )
        sett = date(2020, 6, 1)
        clean_p = price_from_yield(ts, sett, y, comp).clean_price
        md = MarketData(settlement_date=sett, clean_price=clean_p, compounding=comp)

        ref_res = price_from_market_data(ts, md, with_risk=True)
        fast_res = price_batch_vectorized([ts], [md], include_risk=True)[0]

        assert _rel_err(float(fast_res.clean_price), float(ref_res.clean_price)) <= (
            FASTPATH_PRICE_REL_TOL
        )
        assert abs(float(fast_res.yield_rate - ref_res.yield_rate)) <= FASTPATH_YIELD_TOL
        assert fast_res.modified_duration is not None and ref_res.modified_duration is not None
        assert fast_res.convexity is not None and ref_res.convexity is not None
        assert fast_res.dv01 is not None and ref_res.dv01 is not None
        assert (
            _rel_err(float(fast_res.modified_duration), float(ref_res.modified_duration))
            <= FASTPATH_DURATION_REL_TOL
        )
        assert (
            _rel_err(float(fast_res.convexity), float(ref_res.convexity))
            <= FASTPATH_CONVEXITY_REL_TOL
        )
        assert _rel_err(float(fast_res.dv01), float(ref_res.dv01)) <= FASTPATH_DV01_REL_TOL

        ref_re = price_from_yield(ts, sett, ref_res.yield_rate, comp).clean_price
        fast_re = price_from_yield(ts, sett, fast_res.yield_rate, comp).clean_price
        assert abs(ref_re - clean_p) <= ROUND_TRIP_PRICE_TOL
        # Float64 solver yield accuracy (~1e-12) scales by D_mod * P (~300 on long bonds),
        # so fast re-pricing sits well inside 1e-9 * max(1, P) even when slightly > 1e-10.
        fast_rt_tol = max(ROUND_TRIP_PRICE_TOL, Decimal("1e-9") * max(Decimal("1"), abs(clean_p)))
        assert abs(fast_re - clean_p) <= fast_rt_tol


@st.composite
def _mixed_well_behaved_item(
    draw: st.DrawStrategy,
) -> tuple[TermSheet, MarketData, tuple[Decimal, Decimal] | None]:
    kind = draw(
        st.sampled_from(["zero", "one_day", "amort", "regular", "century_monthly"])
    )
    issue = date(2000, 1, 15)
    amort = None
    if kind == "zero":
        freq = Frequency.ZERO
        mat = date(2007, 1, 15)
        sett = date(2002, 5, 1)
        cpn = Decimal("0")
    elif kind == "one_day":
        freq = Frequency.SEMI
        mat = date(2003, 1, 15)
        sett = date(2003, 1, 14)
        cpn = Decimal("0.05")
    elif kind == "amort":
        freq = Frequency.ANNUAL
        mat = date(2004, 1, 15)
        sett = date(2001, 3, 1)
        cpn = Decimal("0.06")
        amort = (
            (date(2001, 1, 15), Decimal("25")),
            (date(2002, 1, 15), Decimal("25")),
            (date(2003, 1, 15), Decimal("25")),
            (date(2004, 1, 15), Decimal("25")),
        )
    elif kind == "century_monthly":
        freq = Frequency.MONTHLY
        mat = date(2100, 1, 15)
        sett = date(2005, 6, 1)
        cpn = Decimal("0.06")
    else:
        freq = draw(
            st.sampled_from(
                [Frequency.ANNUAL, Frequency.SEMI, Frequency.QUARTERLY, Frequency.MONTHLY]
            )
        )
        yrs = draw(st.integers(min_value=2, max_value=15))
        mat = date(2000 + yrs, 1, 15)
        sett = date(2001, 2, 10)
        cpn = Decimal("0.055")

    dc = (
        DayCount.ACT_ACT_ICMA
        if kind == "century_monthly"
        else draw(st.sampled_from(list(DayCount)))
    )
    ts = TermSheet(
        issue_date=issue,
        maturity_date=mat,
        coupon_rate=cpn,
        frequency=freq,
        day_count=dc,
        bdc=BusinessDayConvention.UNADJUSTED,
        eom=False,
        stub_type=StubType.SHORT_FIRST,
        face_value=Decimal("100"),
        amortization_schedule=amort,
    )
    comp = (
        YieldCompounding.MONTHLY
        if kind == "century_monthly"
        else draw(st.sampled_from(list(YieldCompounding)))
    )
    y = draw(st.decimals(min_value="-0.05", max_value="0.20", places=4))
    # For century_monthly, comp matches MONTHLY so schedule/exponents are regular
    if draw(st.booleans()) and kind != "one_day":
        p = price_from_yield(ts, sett, y, comp).clean_price
        md = MarketData(settlement_date=sett, clean_price=p, compounding=comp)
    else:
        md = MarketData(settlement_date=sett, yield_rate=y, compounding=comp)

    dem = None
    if draw(st.booleans()) and kind != "one_day":
        dem = (Decimal("-1.5"), Decimal("0.0025"))
    return ts, md, dem


@pytest.mark.slow
class TestMixedCompositionBatchProperty:
    @pytest.mark.filterwarnings("error")
    @given(items=st.lists(_mixed_well_behaved_item(), min_size=2, max_size=6))
    @settings(max_examples=12, deadline=None)
    def test_mixed_batch_zero_fallbacks_composition_independent_no_warnings(
        self,
        items: list[tuple[TermSheet, MarketData, tuple[Decimal, Decimal] | None]],
    ) -> None:
        """Randomly mix POWER/CONTINUOUS, single-flow, 100y monthly, amortizing,
        price/yield quotes, and demand blocks: verify zero exceptions, zero numpy
        warnings, exact permutation/chunk invariance, and zero fallbacks on well-behaved batches.
        """
        prep = [prepare_bond(ts, md.settlement_date, md.compounding) for ts, md, _ in items]
        ys = [float(md.yield_rate) if md.yield_rate is not None else None for _, md, _ in items]
        ps = [float(md.clean_price) if md.clean_price is not None else None for _, md, _ in items]
        hd = [d is not None for _, _, d in items]
        ds = [(float(d[0]), float(d[1])) if d is not None else None for _, _, d in items]

        outs = evaluate_fast_batch(prep, ys, ps, hd, chunk_size=4096, demand_specs=ds)
        assert all(o.status is FastStatus.OK for o in outs)

        # Verify finiteness & reference parity
        from yubi_bond.elasticity import demand_response_to_yield_shift

        for (ts, md, dem), fout in zip(items, outs, strict=True):
            for val in (
                fout.clean_price,
                fout.dirty_price,
                fout.accrued,
                fout.yield_rate,
                fout.macaulay_duration,
                fout.modified_duration,
                fout.convexity,
                fout.dv01,
            ):
                assert math.isfinite(val)
            ref = price_from_market_data(ts, md, with_risk=True)
            assert _rel_err(fout.clean_price, float(ref.clean_price)) <= FASTPATH_PRICE_REL_TOL
            assert abs(fout.yield_rate - float(ref.yield_rate)) <= FASTPATH_YIELD_TOL
            assert fout.modified_duration is not None and ref.modified_duration is not None
            assert fout.convexity is not None and ref.convexity is not None
            assert fout.dv01 is not None and ref.dv01 is not None
            assert (
                _rel_err(fout.modified_duration, float(ref.modified_duration))
                <= FASTPATH_DURATION_REL_TOL
            )
            assert _rel_err(fout.convexity, float(ref.convexity)) <= FASTPATH_CONVEXITY_REL_TOL
            assert _rel_err(fout.dv01, float(ref.dv01)) <= FASTPATH_DV01_REL_TOL
            if dem is not None:
                rd = demand_response_to_yield_shift(
                    ts, md.settlement_date, ref.yield_rate, dem[1], md.compounding, dem[0]
                )
                assert fout.new_clean_price is not None
                assert (
                    _rel_err(fout.new_clean_price, float(rd.new_clean_price))
                    <= FASTPATH_PRICE_REL_TOL
                )
                assert fout.pct_price_change is not None
                assert fout.pct_quantity_change is not None
                assert fout.eps_py_clean is not None
                assert fout.eps_qy is not None
                for fv, rv in (
                    (fout.pct_price_change, float(rd.pct_price_change)),
                    (fout.pct_quantity_change, float(rd.pct_quantity_change)),
                    (fout.eps_py_clean, float(rd.eps_py_clean)),
                    (fout.eps_qy, float(rd.eps_qy)),
                ):
                    assert min(abs(fv - rv), _rel_err(fv, rv)) <= FASTPATH_DEMAND_PCT_TOL

        # Batch-composition independence: solo, shuffled, and smaller chunk sizes
        solo = [
            evaluate_fast_batch(
                [prep[i]], [ys[i]], [ps[i]], [hd[i]], demand_specs=[ds[i]]
            )[0]
            for i in range(len(items))
        ]
        assert list(outs) == solo
        assert evaluate_fast_batch(prep, ys, ps, hd, chunk_size=2, demand_specs=ds) == outs
        rev = list(reversed(range(len(items))))
        shuf = evaluate_fast_batch(
            [prep[i] for i in rev],
            [ys[i] for i in rev],
            [ps[i] for i in rev],
            [hd[i] for i in rev],
            demand_specs=[ds[i] for i in rev],
        )
        assert list(reversed(shuf)) == list(outs)

        # Engine fast mode with demand also has zero fallbacks
        from yubi_bond.io import BondRecord, DemandSpec

        recs = [
            BondRecord(
                record_id=f"M-{i}",
                line=i + 1,
                term_sheet=ts,
                market_data=md,
                demand=DemandSpec(d[0], d[1]) if d is not None else None,
            )
            for i, (ts, md, d) in enumerate(items)
        ]
        cv_out = []
        _ = list(run_batch(recs, mode="verified", chunk_size=3, cross_val_out=cv_out))
        assert cv_out[0].count_fallback == 0
        assert cv_out[0].passed is True
