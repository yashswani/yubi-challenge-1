"""Known-value, estimation, yield-shock, and Hypothesis tests for elasticity.py."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import assert_ambient_context_invariant
from yubi_bond.elasticity import (
    DemandCurveParams,
    IsoelasticFitResult,
    YieldShockDemandResult,
    arc_elasticity,
    demand_quantity,
    demand_response_to_yield_shift,
    evaluate_isoelastic_demand,
    evaluate_linear_demand,
    fit_isoelastic_demand,
    isoelastic_point_elasticity,
    linear_point_elasticity,
    yield_elasticity_of_price,
)
from yubi_bond.errors import InvalidMarketDataError
from yubi_bond.models import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    StubType,
    TermSheet,
    YieldCompounding,
)
from yubi_bond.numerics import decimal_context
from yubi_bond.pricing import accrued_interest
from yubi_bond.risk import risk_from_yield


def _ts(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "issue_date": date(2020, 1, 15),
        "maturity_date": date(2030, 1, 15),
        "coupon_rate": Decimal("0.05"),
        "frequency": Frequency.ANNUAL,
        "day_count": DayCount.THIRTY_360_US,
        "bdc": BusinessDayConvention.UNADJUSTED,
        "eom": False,
        "stub_type": StubType.SHORT_FIRST,
        "face_value": Decimal("100"),
    }
    defaults.update(overrides)
    return TermSheet(**defaults)  # type: ignore[arg-type]


class TestKnownElasticityValues:
    def test_ten_year_yield_elasticity_of_price_by_hand(self) -> None:
        # 10-year 5% annual bond at y = 5% on coupon date:
        # ModDur ≈ 7.7217349 -> eps_Py = -ModDur * 0.05 ≈ -0.3861.
        ts = _ts()
        sett = date(2020, 1, 15)
        y = Decimal("0.05")
        eps_dirty = yield_elasticity_of_price(
            ts, sett, y, YieldCompounding.ANNUAL, basis="dirty"
        )
        eps_clean = yield_elasticity_of_price(
            ts, sett, y, YieldCompounding.ANNUAL, basis="clean"
        )
        assert abs(eps_dirty - Decimal("-0.3861")) < Decimal("1e-4")
        # Accrued == 0 on coupon date -> clean and dirty bases coincide.
        assert eps_clean == eps_dirty

        # y = 0 gives exact 0
        assert (
            yield_elasticity_of_price(
                ts, sett, Decimal("0"), YieldCompounding.ANNUAL, basis="dirty"
            )
            == Decimal("0")
        )
        assert (
            yield_elasticity_of_price(
                ts, sett, Decimal("0"), YieldCompounding.ANNUAL, basis="clean"
            )
            == Decimal("0")
        )

    def test_demand_curves_and_arc_elasticity_by_hand(self) -> None:
        # Isoelastic: P0 = 100, Q0 = 1000, eps = -2, P = 125 ->
        # Q(125) = 1000 * (1.25)^(-2) = 1000 / 1.5625 = 640.
        q = evaluate_isoelastic_demand(
            Decimal("125"), Decimal("100"), Decimal("1000"), Decimal("-2")
        )
        assert q == Decimal("640")
        assert isoelastic_point_elasticity(Decimal("-2")) == Decimal("-2")
        params = DemandCurveParams(Decimal("100"), Decimal("1000"), Decimal("-2"))
        assert demand_quantity(Decimal("125"), params) == Decimal("640")

        # Linear: Q(P) = 500 - 3*P at P = 100 -> Q = 200; eps = -3 * 100 / 200 = -1.5.
        q_lin = evaluate_linear_demand(Decimal("100"), Decimal("500"), Decimal("3"))
        assert q_lin == Decimal("200")
        assert linear_point_elasticity(
            Decimal("100"), Decimal("500"), Decimal("3")
        ) == Decimal("-1.5")

        # Arc elasticity between (100, 1000) and (125, 640):
        # ((640 - 1000) / 1640) * (225 / (125 - 100)) = (-360 / 1640) * 9 = -3240 / 1640 = -81/41.
        with decimal_context():
            expected_arc = Decimal("-81") / Decimal("41")
        assert (
            arc_elasticity(Decimal("100"), Decimal("1000"), Decimal("125"), Decimal("640"))
            == expected_arc
        )

    def test_fit_isoelastic_demand_noise_free_and_constant_quantity(self) -> None:
        # Exact noise-free isoelastic data Q = 1000 * (P / 100)^(-1.5)
        prices = [Decimal("80"), Decimal("95"), Decimal("100"), Decimal("110"), Decimal("125")]
        with decimal_context():
            quantities = [
                Decimal("1000") * (p / Decimal("100")) ** Decimal("-1.5") for p in prices
            ]
        fit = fit_isoelastic_demand(prices, quantities)
        assert isinstance(fit, IsoelasticFitResult)
        assert fit.n == 5
        assert abs(fit.elasticity - Decimal("-1.5")) < Decimal("1e-40")
        assert abs(fit.r_squared - Decimal("1")) < Decimal("1e-40")

        # Constant quantities (eps = 0): slope == 0 and r_squared == 1 without div-by-zero
        const_fit = fit_isoelastic_demand(
            [Decimal("90"), Decimal("100"), Decimal("110")],
            [Decimal("500"), Decimal("500"), Decimal("500")],
        )
        assert const_fit.elasticity == Decimal("0")
        assert const_fit.r_squared == Decimal("1")

    def test_yield_shock_demand_response_worked(self) -> None:
        ts = _ts()
        sett = date(2020, 1, 15)
        res = demand_response_to_yield_shift(
            ts,
            sett,
            Decimal("0.05"),
            Decimal("0.01"),
            YieldCompounding.ANNUAL,
            Decimal("-2"),
        )
        assert isinstance(res, YieldShockDemandResult)
        assert abs(res.old_clean_price - Decimal("100")) < Decimal("1e-40")
        assert res.new_clean_price < res.old_clean_price
        assert res.pct_price_change < Decimal("0")
        assert res.pct_quantity_change > Decimal("0")
        assert res.eps_qy > Decimal("0")
        with decimal_context():
            assert res.eps_qy == Decimal("-2") * res.eps_py_clean


class TestElasticityAdversarial:
    def test_ambient_context_invariance_elasticity(self) -> None:
        ts = _ts()
        sett = date(2022, 6, 1)
        assert_ambient_context_invariant(
            yield_elasticity_of_price,
            ts,
            sett,
            Decimal("0.05"),
            YieldCompounding.ANNUAL,
            basis="clean",
        )
        assert_ambient_context_invariant(
            evaluate_isoelastic_demand,
            Decimal("105"),
            Decimal("100"),
            Decimal("1000"),
            Decimal("-1.5"),
        )
        assert_ambient_context_invariant(
            fit_isoelastic_demand,
            [Decimal("90"), Decimal("100"), Decimal("110")],
            [Decimal("1200"), Decimal("1000"), Decimal("850")],
        )
        assert_ambient_context_invariant(
            demand_response_to_yield_shift,
            ts,
            sett,
            Decimal("0.05"),
            Decimal("0.005"),
            YieldCompounding.ANNUAL,
            Decimal("-1.5"),
        )

    def test_rejections(self) -> None:
        ts = _ts()
        sett = date(2020, 1, 15)

        with pytest.raises(InvalidMarketDataError):
            yield_elasticity_of_price(
                ts, sett, Decimal("0.05"), YieldCompounding.ANNUAL, basis="dirty_clean"
            )
        with pytest.raises(InvalidMarketDataError):
            evaluate_isoelastic_demand(
                Decimal("100"), Decimal("100"), Decimal("1000"), Decimal("0.5")
            )
        with pytest.raises(InvalidMarketDataError):
            evaluate_isoelastic_demand(
                100.0, Decimal("100"), Decimal("1000"), Decimal("-1")  # type: ignore[arg-type]
            )
        with pytest.raises(InvalidMarketDataError):
            evaluate_linear_demand(Decimal("200"), Decimal("500"), Decimal("3"))  # Q = -100
        with pytest.raises(InvalidMarketDataError):
            arc_elasticity(Decimal("100"), Decimal("500"), Decimal("100"), Decimal("400"))

        # Fit rejections
        with pytest.raises(InvalidMarketDataError, match="At least 2"):
            fit_isoelastic_demand([Decimal("100")], [Decimal("500")])
        with pytest.raises(InvalidMarketDataError, match="length"):
            fit_isoelastic_demand(
                [Decimal("90"), Decimal("100")], [Decimal("500")]
            )
        with pytest.raises(InvalidMarketDataError, match="Zero price variance"):
            fit_isoelastic_demand(
                [Decimal("100"), Decimal("100")],
                [Decimal("500"), Decimal("400")],
            )
        with pytest.raises(InvalidMarketDataError):
            fit_isoelastic_demand([100.0, 105.0], [Decimal("500"), Decimal("400")])  # type: ignore[list-item]
        with pytest.raises(InvalidMarketDataError):
            fit_isoelastic_demand(
                [Decimal("-100"), Decimal("105")], [Decimal("500"), Decimal("400")]
            )

        # Shift crossing yield domain bound (-1 for ANNUAL)
        with pytest.raises(InvalidMarketDataError):
            demand_response_to_yield_shift(
                ts,
                sett,
                Decimal("-0.5"),
                Decimal("-0.6"),
                YieldCompounding.ANNUAL,
                Decimal("-1.5"),
            )


@st.composite
def _elas_case_strategy(draw: st.DrawStrategy) -> tuple[TermSheet, date, YieldCompounding]:
    issue = draw(st.dates(min_value=date(2015, 1, 1), max_value=date(2030, 12, 31)))
    tenor_days = draw(st.integers(min_value=60, max_value=365 * 10))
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
    offset = draw(st.integers(min_value=0, max_value=tenor_days - 1))
    sett = issue + timedelta(days=offset)
    comp = draw(st.sampled_from(list(YieldCompounding)))
    return ts, sett, comp


class TestElasticityProperties:
    @given(
        case=_elas_case_strategy(),
        y=st.decimals(min_value="-0.15", max_value="0.50", places=4),
        eps=st.decimals(min_value="-5.00", max_value="-0.10", places=2),
    )
    @settings(max_examples=75, deadline=None)
    def test_elasticity_identities_and_zero_shift(
        self,
        case: tuple[TermSheet, date, YieldCompounding],
        y: Decimal,
        eps: Decimal,
    ) -> None:
        ts, sett, comp = case
        rm = risk_from_yield(ts, sett, y, comp)
        eps_dirty = yield_elasticity_of_price(ts, sett, y, comp, basis="dirty")
        eps_clean = yield_elasticity_of_price(ts, sett, y, comp, basis="clean")

        assert eps_dirty == yield_elasticity_of_price(ts, sett, y, comp, basis="dirty")
        assert type(eps_dirty) is Decimal and eps_dirty.is_finite()
        assert type(eps_clean) is Decimal and eps_clean.is_finite()

        with decimal_context():
            expected_dirty = Decimal("0") if y == Decimal("0") else -rm.modified_duration * y
            assert eps_dirty == expected_dirty
        if accrued_interest(ts, sett) == Decimal("0"):
            assert eps_clean == eps_dirty

        # Zero yield shift gives exact 0 pct changes and exact eps_qy == eps * eps_Py_clean
        shock0 = demand_response_to_yield_shift(
            ts, sett, y, Decimal("0"), comp, eps
        )
        assert shock0.pct_price_change == Decimal("0")
        assert shock0.pct_quantity_change == Decimal("0")
        with decimal_context():
            assert shock0.eps_qy == eps * shock0.eps_py_clean
