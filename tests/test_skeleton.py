"""Smoke tests for numerics, error hierarchy, CLI skeleton, and stubs."""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest

from yubi_bond import (
    DECIMAL_PRECISION,
    DECIMAL_ROUNDING,
    BondEngineError,
    BusinessDayConvention,
    CalendarError,
    CashFlow,
    CashFlowKind,
    DayCount,
    Frequency,
    HolidayCalendar,
    InvalidMarketDataError,
    InvalidTermSheetError,
    MarketData,
    SolverConvergenceError,
    StubType,
    TermSheet,
    YieldCompounding,
    decimal_context,
    get_decimal_context,
    quantize_for_output,
)
from yubi_bond.cli import EXIT_USAGE
from yubi_bond.cli import main as cli_main
from yubi_bond.elasticity import DemandCurveParams, yield_elasticity_of_price
from yubi_bond.engine import PricingJob, run_batch
from yubi_bond.fastpath import price_batch_vectorized
from yubi_bond.io import load_jobs_csv
from yubi_bond.models import PricingResult
from yubi_bond.pricing import price_bond
from yubi_bond.risk import dv01


def test_error_hierarchy() -> None:
    for exc_cls in (
        InvalidTermSheetError,
        InvalidMarketDataError,
        SolverConvergenceError,
        CalendarError,
    ):
        assert issubclass(exc_cls, BondEngineError)


def test_numerics_context_and_quantization() -> None:
    ctx = get_decimal_context()
    assert DECIMAL_PRECISION == 50
    assert DECIMAL_ROUNDING == ROUND_HALF_EVEN
    assert ctx.prec == 50
    assert ctx.rounding == ROUND_HALF_EVEN

    outer_prec = getcontext().prec
    with decimal_context() as active:
        assert active.prec == 50
        one_third = Decimal("1") / Decimal("3")
        assert len(str(one_third).split(".")[1]) == 50
    assert getcontext().prec == outer_prec

    # ROUND_HALF_EVEN: 2.5 -> 2, 3.5 -> 4
    assert quantize_for_output(Decimal("2.5"), Decimal("1")) == Decimal("2")
    assert quantize_for_output(Decimal("3.5"), Decimal("1")) == Decimal("4")

    with pytest.raises(BondEngineError):
        quantize_for_output(1.23)  # type: ignore[arg-type]
    with pytest.raises(BondEngineError):
        quantize_for_output(Decimal("1.23"), Decimal("0"))


def test_cli_usage_errors_exit_two(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main([]) == EXIT_USAGE
    assert cli_main(["--unknown-flag"]) == EXIT_USAGE
    captured = capsys.readouterr()
    assert "--input" in captured.err
    assert "unrecognized arguments" in captured.err


def test_stubs_raise_not_implemented() -> None:
    ts = TermSheet(
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI,
        day_count=DayCount.ACT_ACT_ICMA,
        bdc=BusinessDayConvention.FOLLOWING,
        eom=False,
        stub_type=StubType.SHORT_FIRST,
        face_value=Decimal("100"),
    )
    md = MarketData(
        settlement_date=date(2026, 1, 15),
        yield_rate=Decimal("0.05"),
        compounding=YieldCompounding.SEMI_ANNUAL,
    )
    cal = HolidayCalendar()
    cf = CashFlow(date=date(2026, 7, 15), amount=Decimal("2.5"), kind=CashFlowKind.COUPON)
    assert cal.is_business_day(date(2026, 1, 15))
    assert cf.amount == Decimal("2.5")
    assert np.isfinite(1.0)

    assert isinstance(price_bond(ts, md), PricingResult)
    assert isinstance(dv01(ts, md, Decimal("0.05")), Decimal)
    assert isinstance(
        yield_elasticity_of_price(
            ts, md.settlement_date, Decimal("0.05"), md.compounding
        ),
        Decimal,
    )
    _ = DemandCurveParams(Decimal("100"), Decimal("1000"), Decimal("-1.5"))
    fast_res = price_batch_vectorized([ts], [md])
    assert len(fast_res) == 1
    assert isinstance(fast_res[0], PricingResult)
    batch_res = list(run_batch([PricingJob(ts, md)]))
    assert len(batch_res) == 1
    assert batch_res[0].status == "ok"
    with pytest.raises(NotImplementedError):
        load_jobs_csv(Path("data/sample.csv"))
