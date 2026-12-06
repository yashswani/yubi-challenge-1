"""Known-value, adversarial, batch-independence, and Hypothesis tests for fastpath.py."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import yubi_bond.numerics as numerics
from yubi_bond.elasticity import demand_response_to_yield_shift
from yubi_bond.fastpath import (
    FastStatus,
    discount_factors_vectorized,
    evaluate_fast_batch,
    fast_output_to_demand_result,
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
from yubi_bond.numerics import decimal_context
from yubi_bond.pricing import price_from_market_data, price_from_yield


def _ts(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2027, 1, 15),
        "coupon_rate": Decimal("0.05"),
        "frequency": Frequency.SEMI,
        "day_count": DayCount.THIRTY_360_US,
        "bdc": BusinessDayConvention.UNADJUSTED,
        "eom": False,
        "stub_type": StubType.SHORT_FIRST,
        "face_value": Decimal("100"),
    }
    defaults.update(overrides)
    return TermSheet(**defaults)  # type: ignore[arg-type]


class TestKnownFastPathValues:
    def test_two_year_five_pct_and_ten_year_annual_by_hand(self) -> None:
        # 2-year 5% semiannual at 6% -> ~98.1414507986
        ts2 = _ts()
        md2 = MarketData(
            settlement_date=date(2025, 1, 15),
            yield_rate=Decimal("0.06"),
            compounding=YieldCompounding.SEMI_ANNUAL,
        )
        res2 = price_batch_vectorized([ts2], [md2])[0]
        with decimal_context():
            b = Decimal("1.03")
            hand_p = (
                Decimal("2.5") * (b**-1 + b**-2 + b**-3 + b**-4)
                + Decimal("100") * (b**-4)
            )
            assert abs(res2.clean_price - hand_p) < Decimal("1e-9")

        # 10-year 5% annual at 5% -> Macaulay = 21*(1 - 1.05^-10) ≈ 8.1078216756
        ts10 = _ts(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2030, 1, 15),
            frequency=Frequency.ANNUAL,
        )
        md10 = MarketData(
            settlement_date=date(2020, 1, 15),
            yield_rate=Decimal("0.05"),
            compounding=YieldCompounding.ANNUAL,
        )
        res10 = price_batch_vectorized([ts10], [md10])[0]
        with decimal_context():
            hand_mac = Decimal("21") * (Decimal("1") - Decimal("1.05") ** (-10))
            assert res10.macaulay_duration is not None
            assert abs(res10.macaulay_duration - hand_mac) < Decimal("1e-9")

    def test_zero_coupon_annual_and_continuous_values(self) -> None:
        ts_z = _ts(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 14),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
        )
        md_ann = MarketData(
            settlement_date=date(2025, 1, 15),
            yield_rate=Decimal("0.05"),
            compounding=YieldCompounding.ANNUAL,
        )
        md_cont = MarketData(
            settlement_date=date(2025, 1, 15),
            yield_rate=Decimal("0.05"),
            compounding=YieldCompounding.CONTINUOUS,
        )
        r_ann, r_cont = price_batch_vectorized([ts_z, ts_z], [md_ann, md_cont])
        assert r_ann.macaulay_duration == Decimal("5")
        assert abs(r_ann.modified_duration - Decimal("5") / Decimal("1.05")) < Decimal("1e-9")  # type: ignore[operator]
        assert abs(r_ann.convexity - Decimal("30") / Decimal("1.1025")) < Decimal("1e-9")  # type: ignore[operator]
        assert r_cont.macaulay_duration == Decimal("5")
        assert r_cont.modified_duration == Decimal("5")
        assert r_cont.convexity == Decimal("25")

        df_vec = discount_factors_vectorized(
            np.array([5.0]), np.array([0.05]), np.array([1], dtype=np.int64)
        )
        assert abs(float(df_vec[0]) - 1.05**-5) < 1e-12


class TestFastPathSafetyAndIndependence:
    @pytest.mark.filterwarnings("error")
    def test_adversarial_extremes_never_nonfinite_or_warn(self) -> None:
        ts5 = _ts(issue_date=date(2020, 1, 15), maturity_date=date(2025, 1, 15))
        ts100 = _ts(
            issue_date=date(2000, 1, 15),
            maturity_date=date(2100, 1, 15),
            frequency=Frequency.MONTHLY,
        )
        sett5 = date(2020, 1, 15)
        sett100 = date(2025, 1, 15)

        cases = [
            (
                ts5,
                MarketData(
                    settlement_date=sett5,
                    yield_rate=Decimal("50"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            ),
            (
                ts5,
                MarketData(
                    settlement_date=sett5,
                    clean_price=Decimal("0.01"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            ),
            (
                ts5,
                MarketData(
                    settlement_date=sett5,
                    yield_rate=Decimal("-1.9999999"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            ),
            (
                ts5,
                MarketData(
                    settlement_date=sett5,
                    yield_rate=Decimal("-0.25"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            ),
            (
                ts100,
                MarketData(
                    settlement_date=sett100,
                    yield_rate=Decimal("0.05"),
                    compounding=YieldCompounding.MONTHLY,
                ),
            ),
            (
                ts100,
                MarketData(
                    settlement_date=sett100,
                    yield_rate=Decimal("50"),
                    compounding=YieldCompounding.MONTHLY,
                ),
            ),
        ]
        prepared = [prepare_bond(ts, md.settlement_date, md.compounding) for ts, md in cases]
        yields = [float(md.yield_rate) if md.yield_rate is not None else None for _, md in cases]
        prices = [float(md.clean_price) if md.clean_price is not None else None for _, md in cases]
        outs = evaluate_fast_batch(prepared, yields, prices, [False] * len(cases))

        for (ts, md), fout in zip(cases, outs, strict=True):
            if fout.status is FastStatus.OK:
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
                p_rel = abs(fout.dirty_price - float(ref.dirty_price)) / abs(
                    float(ref.dirty_price)
                )
                assert p_rel <= numerics.FASTPATH_PRICE_REL_TOL
                assert (
                    abs(fout.yield_rate - float(ref.yield_rate))
                    <= numerics.FASTPATH_YIELD_TOL
                )
                mac_rel = abs(fout.macaulay_duration - float(ref.macaulay_duration)) / abs(  # type: ignore[arg-type]
                    float(ref.macaulay_duration)  # type: ignore[arg-type]
                )
                mod_rel = abs(fout.modified_duration - float(ref.modified_duration)) / abs(  # type: ignore[arg-type]
                    float(ref.modified_duration)  # type: ignore[arg-type]
                )
                conv_rel = abs(fout.convexity - float(ref.convexity)) / abs(  # type: ignore[arg-type]
                    float(ref.convexity)  # type: ignore[arg-type]
                )
                dv01_rel = abs(fout.dv01 - float(ref.dv01)) / abs(float(ref.dv01))  # type: ignore[arg-type]
                assert mac_rel <= numerics.FASTPATH_DURATION_REL_TOL
                assert mod_rel <= numerics.FASTPATH_DURATION_REL_TOL
                assert conv_rel <= numerics.FASTPATH_CONVEXITY_REL_TOL
                assert dv01_rel <= numerics.FASTPATH_DV01_REL_TOL
            else:
                # Flagged bonds resolve cleanly via reference
                ref = price_from_market_data(ts, md, with_risk=True)
                assert ref.dirty_price.is_finite()

    def test_batch_composition_independence_and_determinism(self) -> None:
        portfolio = [
            (
                _ts(
                    issue_date=date(2020, 1, 15),
                    maturity_date=date(2025, 1, 15),
                    frequency=Frequency.SEMI,
                ),
                MarketData(
                    settlement_date=date(2021, 3, 19),
                    yield_rate=Decimal("0.055"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            ),
            (
                _ts(
                    issue_date=date(2020, 1, 15),
                    maturity_date=date(2030, 1, 15),
                    frequency=Frequency.ANNUAL,
                ),
                MarketData(
                    settlement_date=date(2022, 6, 1),
                    clean_price=Decimal("101.25"),
                    compounding=YieldCompounding.ANNUAL,
                ),
            ),
            (
                _ts(
                    issue_date=date(2024, 1, 15),
                    maturity_date=date(2029, 1, 15),
                    frequency=Frequency.QUARTERLY,
                ),
                MarketData(
                    settlement_date=date(2025, 4, 10),
                    yield_rate=Decimal("0.042"),
                    compounding=YieldCompounding.CONTINUOUS,
                ),
            ),
            (
                _ts(
                    issue_date=date(2025, 1, 15),
                    maturity_date=date(2028, 1, 15),
                    coupon_rate=Decimal("0"),
                    frequency=Frequency.ZERO,
                    day_count=DayCount.ACT_365F,
                ),
                MarketData(
                    settlement_date=date(2025, 6, 1),
                    clean_price=Decimal("88.50"),
                    compounding=YieldCompounding.CONTINUOUS,
                ),
            ),
            (
                _ts(
                    issue_date=date(2025, 1, 15),
                    maturity_date=date(2028, 1, 15),
                    coupon_rate=Decimal("0"),
                    frequency=Frequency.ZERO,
                    day_count=DayCount.ACT_365F,
                ),
                MarketData(
                    settlement_date=date(2025, 6, 1),
                    yield_rate=Decimal("0.048"),
                    compounding=YieldCompounding.CONTINUOUS,
                ),
            ),
            (
                _ts(
                    issue_date=date(2023, 1, 15),
                    maturity_date=date(2026, 1, 15),
                    frequency=Frequency.SEMI,
                ),
                MarketData(
                    settlement_date=date(2024, 3, 1),
                    clean_price=Decimal("102.00"),
                    compounding=YieldCompounding.CONTINUOUS,
                ),
            ),
            (
                _ts(
                    issue_date=date(2022, 1, 15),
                    maturity_date=date(2027, 1, 15),
                    frequency=Frequency.MONTHLY,
                ),
                MarketData(
                    settlement_date=date(2023, 8, 1),
                    clean_price=Decimal("99.10"),
                    compounding=YieldCompounding.MONTHLY,
                ),
            ),
        ]
        prepared = [prepare_bond(ts, md.settlement_date, md.compounding) for ts, md in portfolio]
        yields = [
            float(md.yield_rate) if md.yield_rate is not None else None
            for _, md in portfolio
        ]
        prices = [
            float(md.clean_price) if md.clean_price is not None else None
            for _, md in portfolio
        ]
        dem = [False] * len(portfolio)

        solo_outs = [
            evaluate_fast_batch([prepared[i]], [yields[i]], [prices[i]], [False])[0]
            for i in range(len(portfolio))
        ]
        batch_outs = evaluate_fast_batch(prepared, yields, prices, dem, chunk_size=4096)
        assert list(batch_outs) == solo_outs

        # Determinism across repeated runs and chunk sizes
        assert batch_outs == evaluate_fast_batch(prepared, yields, prices, dem, chunk_size=4096)
        for cs in (1, 2, 3):
            assert evaluate_fast_batch(prepared, yields, prices, dem, chunk_size=cs) == batch_outs

        # Shuffled order gives bit-identical per-bond results
        order = [3, 0, 4, 1, 2]
        shuf_outs = evaluate_fast_batch(
            [prepared[i] for i in order],
            [yields[i] for i in order],
            [prices[i] for i in order],
            [False] * len(order),
        )
        for pos, orig_idx in enumerate(order):
            assert shuf_outs[pos] == solo_outs[orig_idx]

        # Cache cleared vs populated
        prepare_bond.cache_clear()
        assert price_batch_vectorized(
            [ts for ts, _ in portfolio], [md for _, md in portfolio]
        ) == price_batch_vectorized(
            [ts for ts, _ in portfolio], [md for _, md in portfolio]
        )

    def test_fallback_statuses_triggered_cleanly(self) -> None:
        ts = _ts()
        pb = prepare_bond(ts, date(2025, 1, 15), YieldCompounding.SEMI_ANNUAL)

        # Demand -> FALLBACK_UNSUPPORTED
        out_dem = evaluate_fast_batch([pb], [0.05], [None], [True])[0]
        assert out_dem.status is FastStatus.FALLBACK_UNSUPPORTED

        # Near domain bound (-1.9999999 for m=2) -> FALLBACK_DOMAIN
        out_dom = evaluate_fast_batch([pb], [-1.9999999], [None], [False])[0]
        assert out_dom.status is FastStatus.FALLBACK_DOMAIN

        # Unattainable price -> FALLBACK_UNATTAINABLE
        out_unatt = evaluate_fast_batch([pb], [None], [1e12], [False])[0]
        assert out_unatt.status is FastStatus.FALLBACK_UNATTAINABLE

        # NaN input -> FALLBACK_NONFINITE
        out_nan = evaluate_fast_batch([pb], [float("nan")], [None], [False])[0]
        assert out_nan.status is FastStatus.FALLBACK_NONFINITE

        # Vectorized demand succeeds on valid shift and flags domain-crossing shift
        out_dem_ok, out_dem_dom = evaluate_fast_batch(
            [pb, pb],
            [0.05, -1.5],
            [None, None],
            [True, True],
            demand_specs=[(-1.5, 0.005), (-1.5, -0.6)],
        )
        assert out_dem_ok.status is FastStatus.OK
        assert out_dem_ok.has_demand is True
        dem_dec = fast_output_to_demand_result(out_dem_ok)
        ref_dem = demand_response_to_yield_shift(
            ts,
            date(2025, 1, 15),
            Decimal("0.05"),
            Decimal("0.005"),
            YieldCompounding.SEMI_ANNUAL,
            Decimal("-1.5"),
        )
        assert dem_dec is not None
        assert (
            abs(float(dem_dec.new_clean_price - ref_dem.new_clean_price))
            / abs(float(ref_dem.new_clean_price))
            <= numerics.FASTPATH_PRICE_REL_TOL
        )
        assert (
            abs(float(dem_dec.pct_quantity_change - ref_dem.pct_quantity_change))
            <= numerics.FASTPATH_DEMAND_PCT_TOL
        )
        assert out_dem_dom.status is FastStatus.FALLBACK_DOMAIN


@st.composite
def _fast_fuzz_strategy(
    draw: st.DrawStrategy,
) -> tuple[TermSheet, MarketData, tuple[Decimal, Decimal] | None]:
    issue = draw(st.dates(min_value=date(2005, 1, 1), max_value=date(2028, 12, 31)))
    tenor_days = draw(st.integers(min_value=60, max_value=365 * 40))
    maturity = issue + timedelta(days=tenor_days)
    freq = draw(st.sampled_from(list(Frequency)))
    coupon = (
        Decimal("0")
        if freq is Frequency.ZERO
        else draw(st.decimals(min_value="0.01", max_value="0.12", places=4))
    )
    ts = TermSheet(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=draw(st.sampled_from(list(DayCount))),
        bdc=BusinessDayConvention.UNADJUSTED,
        eom=draw(st.booleans()),
        stub_type=draw(st.sampled_from(list(StubType))),
        face_value=Decimal("100"),
    )
    offset = draw(st.integers(min_value=0, max_value=tenor_days - 2))
    sett = issue + timedelta(days=offset)
    comp = draw(st.sampled_from(list(YieldCompounding)))
    y = draw(st.decimals(min_value="-0.25", max_value="0.50", places=4))
    use_price = draw(st.booleans())
    if use_price:
        p = price_from_yield(ts, sett, y, comp).clean_price
        if p <= Decimal("0"):
            md = MarketData(settlement_date=sett, yield_rate=y, compounding=comp)
        else:
            md = MarketData(settlement_date=sett, clean_price=p, compounding=comp)
    else:
        md = MarketData(settlement_date=sett, yield_rate=y, compounding=comp)

    dem: tuple[Decimal, Decimal] | None = None
    if draw(st.booleans()):
        eps = draw(st.decimals(min_value="-3.0", max_value="-0.5", places=1))
        shift = draw(st.decimals(min_value="-0.01", max_value="0.01", places=4))
        dem = (eps, shift)
    return ts, md, dem


def _rel_err(fast_v: float, ref_v: float) -> float:
    return abs(fast_v - ref_v) if ref_v == 0.0 else abs(fast_v - ref_v) / abs(ref_v)


@pytest.mark.slow
class TestFastPathFuzzParity:
    # Parity across 50 derandomized Hypothesis examples within tightened tolerances.
    @given(items=st.lists(_fast_fuzz_strategy(), min_size=1, max_size=5))
    @settings(max_examples=50, deadline=None)
    def test_fast_matches_decimal_reference_within_tolerances(
        self,
        items: list[tuple[TermSheet, MarketData, tuple[Decimal, Decimal] | None]],
    ) -> None:
        prep = [prepare_bond(ts, md.settlement_date, md.compounding) for ts, md, _ in items]
        ys = [float(md.yield_rate) if md.yield_rate is not None else None for _, md, _ in items]
        ps = [float(md.clean_price) if md.clean_price is not None else None for _, md, _ in items]
        hd = [dem is not None for _, _, dem in items]
        ds = [(float(dem[0]), float(dem[1])) if dem is not None else None for _, _, dem in items]
        outs = evaluate_fast_batch(prep, ys, ps, hd, demand_specs=ds)

        for (ts, md, dem), fout in zip(items, outs, strict=True):
            if fout.status is not FastStatus.OK:
                continue
            ref_res = price_from_market_data(ts, md, with_risk=True)
            assert _rel_err(fout.clean_price, float(ref_res.clean_price)) <= (
                numerics.FASTPATH_PRICE_REL_TOL
            )
            assert _rel_err(fout.dirty_price, float(ref_res.dirty_price)) <= (
                numerics.FASTPATH_PRICE_REL_TOL
            )
            assert abs(fout.yield_rate - float(ref_res.yield_rate)) <= numerics.FASTPATH_YIELD_TOL
            assert _rel_err(fout.macaulay_duration, float(ref_res.macaulay_duration)) <= (  # type: ignore[arg-type]
                numerics.FASTPATH_DURATION_REL_TOL
            )
            assert _rel_err(fout.modified_duration, float(ref_res.modified_duration)) <= (  # type: ignore[arg-type]
                numerics.FASTPATH_DURATION_REL_TOL
            )
            assert _rel_err(fout.convexity, float(ref_res.convexity)) <= (  # type: ignore[arg-type]
                numerics.FASTPATH_CONVEXITY_REL_TOL
            )
            assert _rel_err(fout.dv01, float(ref_res.dv01)) <= numerics.FASTPATH_DV01_REL_TOL  # type: ignore[arg-type]

            if dem is not None:
                ref_dem = demand_response_to_yield_shift(
                    ts,
                    md.settlement_date,
                    ref_res.yield_rate,
                    dem[1],
                    md.compounding,
                    dem[0],
                )
                assert _rel_err(fout.new_clean_price, float(ref_dem.new_clean_price)) <= (
                    numerics.FASTPATH_PRICE_REL_TOL
                )
                assert (
                    abs(fout.new_yield - float(ref_dem.new_yield))
                    <= numerics.FASTPATH_YIELD_TOL
                )
                for fv, rv in (
                    (fout.pct_price_change, float(ref_dem.pct_price_change)),
                    (fout.pct_quantity_change, float(ref_dem.pct_quantity_change)),
                    (fout.eps_py_clean, float(ref_dem.eps_py_clean)),
                    (fout.eps_qy, float(ref_dem.eps_qy)),
                ):
                    assert (
                        min(abs(fv - rv), _rel_err(fv, rv))
                        <= numerics.FASTPATH_DEMAND_PCT_TOL
                    )

    @pytest.mark.slow
    def test_serialized_quantum_unit_bounds(self, tmp_path: Path) -> None:
        """Assert serialized fast-vs-reference field errors in units of output quanta.

        On 5,000 seed-1 bonds (pq=0.0 and pq=0.3), observed maxima were:
        2.0 quanta on clean/dirty prices (10 dp), 1.0 quantum on yield_rate and
        demand prices/yields, and 0.0 quanta on 8-dp duration/convexity/elasticity
        and 10-dp accrued/dv01. Enforce a 2x-or-1-quantum margin (3 / 2 / 1).
        """
        from yubi_bond.cli import EXIT_OK, EXIT_RECORD_ERRORS
        from yubi_bond.cli import main as cli_main

        in_path = tmp_path / "sample_150_pq03.jsonl"
        ref_out = tmp_path / "ref.jsonl"
        fast_out = tmp_path / "fast.jsonl"
        gen_script = Path("scripts/generate_bonds.py").resolve()
        subprocess.run(
            [
                sys.executable,
                str(gen_script),
                "--count",
                "150",
                "--seed",
                "1",
                "--price-quoted-fraction",
                "0.3",
                "--output",
                str(in_path),
            ],
            check=True,
        )
        assert cli_main(
            ["--input", str(in_path), "--output", str(ref_out), "--engine", "reference"]
        ) in (EXIT_OK, EXIT_RECORD_ERRORS)
        assert cli_main(
            ["--input", str(in_path), "--output", str(fast_out), "--engine", "fast"]
        ) in (EXIT_OK, EXIT_RECORD_ERRORS)

        # Max allowed discrepancy in units of each field's output quantum
        bounds: dict[str, tuple[Decimal, int]] = {
            "clean_price": (Decimal("1e-10"), 3),
            "dirty_price": (Decimal("1e-10"), 3),
            "accrued": (Decimal("1e-10"), 1),
            "yield_rate": (Decimal("1e-12"), 2),
            "macaulay_duration": (Decimal("1e-8"), 1),
            "modified_duration": (Decimal("1e-8"), 1),
            "convexity": (Decimal("1e-8"), 1),
            "dv01": (Decimal("1e-10"), 1),
            "yield_elasticity": (Decimal("1e-8"), 1),
        }
        d_bounds: dict[str, tuple[Decimal, int]] = {
            "old_yield": (Decimal("1e-12"), 2),
            "new_yield": (Decimal("1e-12"), 2),
            "old_clean_price": (Decimal("1e-10"), 3),
            "new_clean_price": (Decimal("1e-10"), 3),
            "pct_price_change": (Decimal("1e-8"), 1),
            "pct_quantity_change": (Decimal("1e-8"), 1),
            "eps_py_clean": (Decimal("1e-8"), 1),
            "eps_qy": (Decimal("1e-8"), 1),
        }
        ref_lines = ref_out.read_text(encoding="utf-8").splitlines()
        fast_lines = fast_out.read_text(encoding="utf-8").splitlines()
        assert len(ref_lines) == len(fast_lines) == 150
        for r_ln, f_ln in zip(ref_lines, fast_lines, strict=True):
            ro = json.loads(r_ln)
            fo = json.loads(f_ln)
            for k, (q, lim) in bounds.items():
                if ro[k] is not None:
                    assert abs(Decimal(ro[k]) - Decimal(fo[k])) / q <= lim
            if "demand_response" in ro:
                rd, fd = ro["demand_response"], fo["demand_response"]
                for k, (q, lim) in d_bounds.items():
                    assert abs(Decimal(rd[k]) - Decimal(fd[k])) / q <= lim
