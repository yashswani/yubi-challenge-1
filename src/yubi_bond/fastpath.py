"""Vectorized IEEE-754 ``float64`` NumPy fast-path bond pricer and yield solver.

Architecture (PREPARE -> EVALUATE / SOLVE -> FALLBACK)
------------------------------------------------------
1. **PREPARE** (:func:`prepare_bond`):
   Calls the Decimal reference :func:`~yubi_bond.pricing.discount_terms` once
   per ``(term_sheet, settlement_date, compounding)`` tuple (cached in a
   bounded ``functools.lru_cache(maxsize=4096)``) and converts cash flows,
   exponents, ``mm``, and ``accrued`` into an immutable, picklable
   :class:`PreparedBond`.
2. **EVALUATE / SOLVE** (:func:`evaluate_fast_batch`):
   Flattens chunks of bonds into CSR-style contiguous arrays (``cf_flat``,
   ``ee_flat``, ``offsets``) grouped by ``kind`` (``POWER`` vs ``CONTINUOUS``),
   and evaluates present value, first/second yield derivatives, duration,
   convexity, DV01, and per-bond safeguarded Newton yield solving in pure
   vectorized NumPy (no Python loops over individual bonds inside chunks).
3. **STATUS & FALLBACK**:
   All NumPy math runs inside ``np.errstate(all="ignore")``. Non-finite values,
   near-boundary yields, unattainable prices, non-converged solves, and
   unsupported features (such as ``demand`` blocks) are tagged with a
   ``FALLBACK_*`` :class:`FastStatus` so the caller routes them through the
   authoritative 50-digit ``Decimal`` reference path.

Determinism Guarantee
---------------------
- The 50-digit ``Decimal`` reference path is bit-deterministic across all
  platforms and hardware.
- The ``float64`` fast path is deterministic for a fixed pinned runtime
  (NumPy build + CPU/OS) and tolerance-bounded against the reference, **not**
  guaranteed bit-identical across different CPU architectures or BLAS/SIMD
  builds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
from functools import lru_cache
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from yubi_bond.elasticity import YieldShockDemandResult
from yubi_bond.errors import BondEngineError
from yubi_bond.models import MarketData, PricingResult, TermSheet, YieldCompounding
from yubi_bond.pricing import discount_terms, price_from_market_data

PREPARE_CACHE_MAXSIZE: Final[int] = 4096
DEFAULT_CHUNK_SIZE: Final[int] = 4096
FASTPATH_MAX_SOLVER_ITERS: Final[int] = 100
FASTPATH_DOMAIN_MARGIN: Final[float] = 1e-6
FASTPATH_SOLVE_PRICE_TOL: Final[float] = 1e-12
FASTPATH_SOLVE_YIELD_TOL: Final[float] = 1e-12
FASTPATH_UPPER_CAP: Final[float] = 1000.0


class FastStatus(StrEnum):
    """Per-bond fast-path execution status."""

    OK = "OK"
    FALLBACK_NONCONVERGED = "FALLBACK_NONCONVERGED"
    FALLBACK_NONFINITE = "FALLBACK_NONFINITE"
    FALLBACK_DOMAIN = "FALLBACK_DOMAIN"
    FALLBACK_UNATTAINABLE = "FALLBACK_UNATTAINABLE"
    FALLBACK_UNSUPPORTED = "FALLBACK_UNSUPPORTED"


@dataclass(frozen=True, slots=True)
class PreparedBond:
    """Immutable, picklable ``float64`` discounting payload for one bond."""

    cash_flows: tuple[float, ...]
    exponents: tuple[float, ...]
    mm: float
    kind: Literal["POWER", "CONTINUOUS"]
    accrued: float
    coupon_rate: float
    has_positive_sensitivity: bool
    all_finite: bool


@dataclass(frozen=True, slots=True)
class FastBondOutput:
    """Per-bond output from :func:`evaluate_fast_batch`."""

    status: FastStatus
    clean_price: float = math.nan
    dirty_price: float = math.nan
    accrued: float = math.nan
    yield_rate: float = math.nan
    macaulay_duration: float = math.nan
    modified_duration: float = math.nan
    convexity: float = math.nan
    dv01: float = math.nan
    has_demand: bool = False
    new_yield: float = math.nan
    old_clean_price: float = math.nan
    new_clean_price: float = math.nan
    pct_price_change: float = math.nan
    pct_quantity_change: float = math.nan
    eps_py_clean: float = math.nan
    eps_qy: float = math.nan


@lru_cache(maxsize=PREPARE_CACHE_MAXSIZE)
def prepare_bond(
    term_sheet: TermSheet,
    settlement_date: date,
    compounding: YieldCompounding,
) -> PreparedBond:
    """Prepare and cache ``float64`` discounting arrays from :func:`discount_terms`."""
    dt = discount_terms(term_sheet, settlement_date, compounding)
    cfs_list = [float(x) for x in dt.cash_flows]
    ees_list = [float(x) for x in dt.exponents]
    mm_f = float(dt.mm)
    acc_f = float(dt.accrued)
    cpn_f = float(term_sheet.coupon_rate)
    isfinite = math.isfinite
    has_sens = False
    all_fin = isfinite(mm_f) and isfinite(acc_f) and isfinite(cpn_f)
    for cf, ee in zip(cfs_list, ees_list, strict=True):
        if cf > 0.0 and ee > 0.0:
            has_sens = True
        if all_fin and not (isfinite(cf) and isfinite(ee)):
            all_fin = False
    return PreparedBond(
        cash_flows=tuple(cfs_list),
        exponents=tuple(ees_list),
        mm=mm_f,
        kind=dt.kind,
        accrued=acc_f,
        coupon_rate=cpn_f,
        has_positive_sensitivity=has_sens,
        all_finite=all_fin,
    )


def _pack_csr(
    bonds: Sequence[PreparedBond],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
]:
    """Pack a sequence of :class:`PreparedBond` into flat CSR arrays."""
    counts = np.fromiter((len(b.cash_flows) for b in bonds), dtype=np.int64, count=len(bonds))
    offsets = np.empty(len(bonds), dtype=np.int64)
    if len(bonds) > 0:
        offsets[0] = 0
        if len(bonds) > 1:
            np.cumsum(counts[:-1], out=offsets[1:])
    cf_flat = np.array(
        [cf for b in bonds for cf in b.cash_flows],
        dtype=np.float64,
    )
    ee_flat = np.array(
        [ee for b in bonds for ee in b.exponents],
        dtype=np.float64,
    )
    mm_arr = np.fromiter((b.mm for b in bonds), dtype=np.float64, count=len(bonds))
    return cf_flat, ee_flat, offsets, counts, mm_arr


def _eval_csr_power(
    cf_flat: npt.NDArray[np.float64],
    ee_flat: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    mm_arr: npt.NDArray[np.float64],
    y_arr: npt.NDArray[np.float64],
    *,
    need_second: bool,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Evaluate POWER bonds: ``DF = (1 + y / mm) ** (-ee)``."""
    base = 1.0 + y_arr / mm_arr
    safe_base = np.where(base > 0.0, base, 1.0)
    base_flow = np.repeat(safe_base, counts)
    df = np.power(base_flow, -ee_flat)
    pv = cf_flat * df
    e_pv = ee_flat * pv

    p_arr = np.add.reduceat(pv, offsets)
    e_pv_sum = np.add.reduceat(e_pv, offsets)
    mac_num = e_pv_sum / mm_arr
    d1 = -e_pv_sum / (mm_arr * safe_base)
    if need_second:
        ee2_pv = ee_flat * (ee_flat + 1.0) * pv
        d2 = np.add.reduceat(ee2_pv, offsets) / (mm_arr * mm_arr * safe_base * safe_base)
    else:
        d2 = np.zeros_like(p_arr)
    return p_arr, d1, d2, mac_num


def _eval_csr_continuous(
    cf_flat: npt.NDArray[np.float64],
    ee_flat: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
    y_arr: npt.NDArray[np.float64],
    *,
    need_second: bool,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Evaluate CONTINUOUS bonds: ``DF = exp(-y * t)``."""
    y_flow = np.repeat(y_arr, counts)
    df = np.exp(-y_flow * ee_flat)
    pv = cf_flat * df
    t_pv = ee_flat * pv

    p_arr = np.add.reduceat(pv, offsets)
    t_pv_sum = np.add.reduceat(t_pv, offsets)
    mac_num = t_pv_sum
    d1 = -t_pv_sum
    d2 = (
        np.add.reduceat(ee_flat * t_pv, offsets)
        if need_second
        else np.zeros_like(p_arr)
    )
    return p_arr, d1, d2, mac_num


def _finalize_risk_arrays(
    p_arr: npt.NDArray[np.float64],
    d1: npt.NDArray[np.float64],
    d2: npt.NDArray[np.float64],
    mac_num: npt.NDArray[np.float64],
    counts: npt.NDArray[np.int64],
    ee_flat: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.int64],
    mm_arr: npt.NDArray[np.float64],
    y_arr: npt.NDArray[np.float64],
    kind: Literal["POWER", "CONTINUOUS"],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Compute Macaulay, ModDur, Convexity, and DV01 (with exact single-flow ratio)."""
    mac = mac_num / p_arr
    mod = -d1 / p_arr
    conv = d2 / p_arr

    single = counts == 1
    if np.any(single):
        ee_only = ee_flat[offsets[single]]
        if kind == "CONTINUOUS":
            mac[single] = ee_only
            mod[single] = ee_only
            conv[single] = ee_only * ee_only
        else:
            mm_s = mm_arr[single]
            base_s = 1.0 + y_arr[single] / mm_s
            mac_s = ee_only / mm_s
            mod_s = mac_s / base_s
            conv_s = (ee_only * (ee_only + 1.0)) / (mm_s * mm_s * base_s * base_s)
            mac[single] = mac_s
            mod[single] = mod_s
            conv[single] = conv_s

    dv01 = mod * p_arr * 1e-4
    return mac, mod, conv, dv01


def _solve_csr_group(
    bonds: Sequence[PreparedBond],
    target_dirty: npt.NDArray[np.float64],
    kind: Literal["POWER", "CONTINUOUS"],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    list[FastStatus],
]:
    """Vectorized per-bond safeguarded Newton solver for a homogeneous ``kind`` group."""
    n = len(bonds)
    cf_flat, ee_flat, offsets, counts, mm_arr = _pack_csr(bonds)
    coupon_arr = np.fromiter((b.coupon_rate for b in bonds), dtype=np.float64, count=n)
    statuses: list[FastStatus] = [FastStatus.OK] * n
    ok_mask = np.ones(n, dtype=bool)

    def _eval_p_d1(
        y_vec: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        if kind == "POWER":
            p_v, d1_v, _, _ = _eval_csr_power(
                cf_flat, ee_flat, offsets, counts, mm_arr, y_vec, need_second=False
            )
            return p_v, d1_v
        p_v, d1_v, _, _ = _eval_csr_continuous(
            cf_flat, ee_flat, offsets, counts, y_vec, need_second=False
        )
        return p_v, d1_v

    if kind == "POWER":
        lo = np.maximum(-0.5, -0.5 * mm_arr)
        for _ in range(12):
            p_lo_chk, _ = _eval_p_d1(lo)
            need_lower = (
                ok_mask
                & np.isfinite(p_lo_chk)
                & (p_lo_chk < target_dirty)
                & (lo > -0.99 * mm_arr)
            )
            if not np.any(need_lower):
                break
            lo = np.where(
                need_lower,
                np.maximum(0.5 * (lo - mm_arr), -0.99 * mm_arr),
                lo,
            )
    else:
        lo = np.full(n, -2.0, dtype=np.float64)
        for _ in range(10):
            p_lo_chk, _ = _eval_p_d1(lo)
            need_lower = ok_mask & np.isfinite(p_lo_chk) & (p_lo_chk < target_dirty) & (
                lo > -FASTPATH_UPPER_CAP
            )
            if not np.any(need_lower):
                break
            lo = np.where(need_lower, np.maximum(lo * 2.0, -FASTPATH_UPPER_CAP), lo)

    p_lo, _ = _eval_p_d1(lo)
    bad_lo_nf = ok_mask & ~np.isfinite(p_lo)
    bad_lo_unatt = ok_mask & np.isfinite(p_lo) & (p_lo < target_dirty)
    for idx in np.flatnonzero(bad_lo_nf):
        statuses[idx] = FastStatus.FALLBACK_NONFINITE
    for idx in np.flatnonzero(bad_lo_unatt):
        statuses[idx] = FastStatus.FALLBACK_UNATTAINABLE
    ok_mask &= ~(bad_lo_nf | bad_lo_unatt)

    hi = np.maximum(0.10, coupon_arr * 2.0)
    for _ in range(15):
        p_hi_chk, _ = _eval_p_d1(hi)
        need_hi = ok_mask & np.isfinite(p_hi_chk) & (p_hi_chk > target_dirty) & (
            hi < FASTPATH_UPPER_CAP
        )
        if not np.any(need_hi):
            break
        hi = np.where(need_hi, np.minimum(hi * 2.0, FASTPATH_UPPER_CAP), hi)

    p_hi, _ = _eval_p_d1(hi)
    bad_hi_nf = ok_mask & ~np.isfinite(p_hi)
    bad_hi_unatt = ok_mask & np.isfinite(p_hi) & (p_hi > target_dirty)
    for idx in np.flatnonzero(bad_hi_nf):
        statuses[idx] = FastStatus.FALLBACK_NONFINITE
    for idx in np.flatnonzero(bad_hi_unatt):
        statuses[idx] = FastStatus.FALLBACK_UNATTAINABLE
    ok_mask &= ~(bad_hi_nf | bad_hi_unatt)

    # Check exact endpoint hits before starting loop.
    converged = np.zeros(n, dtype=bool)
    y = 0.5 * (lo + hi)
    hit_lo = ok_mask & (p_lo == target_dirty)
    hit_hi = ok_mask & ~hit_lo & (p_hi == target_dirty)
    y = np.where(hit_lo, lo, y)
    y = np.where(hit_hi, hi, y)
    converged |= hit_lo | hit_hi

    tol_p = FASTPATH_SOLVE_PRICE_TOL * np.maximum(1.0, target_dirty)
    two_step_width = hi - lo

    for it in range(1, FASTPATH_MAX_SOLVER_ITERS + 1):
        active = ok_mask & ~converged
        if not np.any(active):
            break

        p_y, df_y = _eval_p_d1(y)
        nf_now = active & (~np.isfinite(p_y) | ~np.isfinite(df_y))
        if np.any(nf_now):
            for idx in np.flatnonzero(nf_now):
                statuses[idx] = FastStatus.FALLBACK_NONFINITE
            ok_mask &= ~nf_now
            active = ok_mask & ~converged
            if not np.any(active):
                break

        f_y = p_y - target_dirty
        lo = np.where(active & (f_y > 0.0), y, lo)
        hi = np.where(active & (f_y < 0.0), y, hi)
        width = hi - lo

        tol_y = FASTPATH_SOLVE_YIELD_TOL * np.maximum(1.0, np.abs(y))
        done_now = active & (
            (f_y == 0.0)
            | ((np.abs(f_y) <= tol_p) & (width <= tol_y))
            | (
                (width <= 1e-15 * np.maximum(1.0, np.abs(y)))
                & (np.abs(f_y) <= 1e-9 * np.maximum(1.0, target_dirty))
            )
        )
        converged |= done_now

        still_active = ok_mask & ~converged
        if not np.any(still_active):
            break

        safe_df = np.where(df_y < 0.0, df_y, -1.0)
        y_newton = y - f_y / safe_df
        bisect = (
            (df_y >= 0.0)
            | ~np.isfinite(y_newton)
            | (y_newton <= lo)
            | (y_newton >= hi)
        )
        if it % 2 == 0:
            bisect |= width > 0.5 * two_step_width
            two_step_width = np.where(still_active, width, two_step_width)

        y_cand = np.where(bisect, 0.5 * (lo + hi), y_newton)
        y = np.where(still_active, y_cand, y)

    nonconv = ok_mask & ~converged
    for idx in np.flatnonzero(nonconv):
        statuses[idx] = FastStatus.FALLBACK_NONCONVERGED
    ok_mask &= ~nonconv

    if kind == "POWER":
        bad_dom = ok_mask & ((1.0 + y / mm_arr) <= FASTPATH_DOMAIN_MARGIN)
        for idx in np.flatnonzero(bad_dom):
            statuses[idx] = FastStatus.FALLBACK_DOMAIN
        ok_mask &= ~bad_dom

    # Final evaluation pass on safe yields (replace flagged entries with 0.0).
    safe_y = np.where(ok_mask, y, 0.0)
    if kind == "POWER":
        p_arr, d1, d2, mac_num = _eval_csr_power(
            cf_flat, ee_flat, offsets, counts, mm_arr, safe_y, need_second=True
        )
    else:
        p_arr, d1, d2, mac_num = _eval_csr_continuous(
            cf_flat, ee_flat, offsets, counts, safe_y, need_second=True
        )
    mac, mod, conv, dv01 = _finalize_risk_arrays(
        p_arr, d1, d2, mac_num, counts, ee_flat, offsets, mm_arr, safe_y, kind
    )

    bad_out = ok_mask & (
        ~np.isfinite(p_arr)
        | (p_arr <= 0.0)
        | ~np.isfinite(mac)
        | ~np.isfinite(mod)
        | ~np.isfinite(conv)
        | ~np.isfinite(dv01)
    )
    for idx in np.flatnonzero(bad_out):
        statuses[idx] = FastStatus.FALLBACK_NONFINITE

    return y, p_arr, mac, mod, conv, dv01, statuses


def _apply_demand_pass(
    outputs: list[FastBondOutput],
    prepared: Sequence[PreparedBond | None],
    demand_specs: Sequence[tuple[float, float] | None],
) -> None:
    """Evaluate vectorized float64 yield-shock demand on ``OK`` outputs."""
    power_dem_idx: list[int] = []
    cont_dem_idx: list[int] = []

    for i, spec in enumerate(demand_specs):
        if spec is None:
            continue
        out = outputs[i]
        if out.status is not FastStatus.OK:
            continue
        pb = prepared[i]
        if pb is None:
            continue
        eps_f, dy_f = spec
        if not (math.isfinite(eps_f) and math.isfinite(dy_f)) or eps_f >= 0.0:
            outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_NONFINITE)
            continue
        if out.clean_price <= 0.0 or out.dirty_price <= 0.0:
            outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_DOMAIN)
            continue
        new_y = out.yield_rate + dy_f
        if not math.isfinite(new_y):
            outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_NONFINITE)
            continue
        if pb.kind == "POWER" and (1.0 + new_y / pb.mm) <= FASTPATH_DOMAIN_MARGIN:
            outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_DOMAIN)
            continue
        if pb.kind == "POWER":
            power_dem_idx.append(i)
        else:
            cont_dem_idx.append(i)

    for idxs, kind in ((power_dem_idx, "POWER"), (cont_dem_idx, "CONTINUOUS")):
        if not idxs:
            continue
        typed_bonds: list[PreparedBond] = [
            prepared[i] for i in idxs if prepared[i] is not None
        ]
        m_cnt = len(typed_bonds)
        y_new_arr = np.empty(m_cnt, dtype=np.float64)
        eps_arr = np.empty(m_cnt, dtype=np.float64)
        p0_arr = np.empty(m_cnt, dtype=np.float64)
        dirty0_arr = np.empty(m_cnt, dtype=np.float64)
        y0_arr = np.empty(m_cnt, dtype=np.float64)
        mod0_arr = np.empty(m_cnt, dtype=np.float64)
        acc_arr = np.empty(m_cnt, dtype=np.float64)

        for pos, orig_idx in enumerate(idxs):
            out = outputs[orig_idx]
            spec = demand_specs[orig_idx]
            assert spec is not None
            eps_f, dy_f = spec
            y_new_arr[pos] = out.yield_rate + dy_f
            eps_arr[pos] = eps_f
            p0_arr[pos] = out.clean_price
            dirty0_arr[pos] = out.dirty_price
            y0_arr[pos] = out.yield_rate
            mod0_arr[pos] = out.modified_duration
            acc_arr[pos] = typed_bonds[pos].accrued

        cf_flat, ee_flat, offsets, counts, mm_arr = _pack_csr(typed_bonds)
        if kind == "POWER":
            p1_dirty_arr, _, _, _ = _eval_csr_power(
                cf_flat, ee_flat, offsets, counts, mm_arr, y_new_arr, need_second=False
            )
        else:
            p1_dirty_arr, _, _, _ = _eval_csr_continuous(
                cf_flat, ee_flat, offsets, counts, y_new_arr, need_second=False
            )

        p1_arr = p1_dirty_arr - acc_arr
        pct_price_arr = (p1_arr - p0_arr) / p0_arr
        pct_qty_arr = np.power(p1_arr / p0_arr, eps_arr) - 1.0
        eps_py_clean_arr = np.where(
            y0_arr == 0.0,
            0.0,
            -mod0_arr * (dirty0_arr / p0_arr) * y0_arr,
        )
        eps_qy_arr = eps_arr * eps_py_clean_arr

        for pos, orig_idx in enumerate(idxs):
            p1_v = float(p1_arr[pos])
            ny_v = float(y_new_arr[pos])
            ppc_v = float(pct_price_arr[pos])
            pqc_v = float(pct_qty_arr[pos])
            epc_v = float(eps_py_clean_arr[pos])
            eqy_v = float(eps_qy_arr[pos])
            if (
                p1_v <= 0.0
                or not math.isfinite(p1_v)
                or not math.isfinite(ny_v)
                or not math.isfinite(ppc_v)
                or not math.isfinite(pqc_v)
                or not math.isfinite(epc_v)
                or not math.isfinite(eqy_v)
            ):
                outputs[orig_idx] = FastBondOutput(status=FastStatus.FALLBACK_NONFINITE)
            else:
                out = outputs[orig_idx]
                outputs[orig_idx] = FastBondOutput(
                    status=FastStatus.OK,
                    clean_price=out.clean_price,
                    dirty_price=out.dirty_price,
                    accrued=out.accrued,
                    yield_rate=out.yield_rate,
                    macaulay_duration=out.macaulay_duration,
                    modified_duration=out.modified_duration,
                    convexity=out.convexity,
                    dv01=out.dv01,
                    has_demand=True,
                    new_yield=ny_v,
                    old_clean_price=out.clean_price,
                    new_clean_price=p1_v,
                    pct_price_change=ppc_v,
                    pct_quantity_change=pqc_v,
                    eps_py_clean=epc_v,
                    eps_qy=eqy_v,
                )


def _evaluate_chunk(
    prepared: Sequence[PreparedBond | None],
    yield_rates: Sequence[float | None],
    clean_prices: Sequence[float | None],
    has_demand: Sequence[bool],
    demand_specs: Sequence[tuple[float, float] | None] | None = None,
) -> list[FastBondOutput]:
    """Evaluate a single chunk of bonds using grouped CSR NumPy passes."""
    n = len(prepared)
    outputs: list[FastBondOutput] = [
        FastBondOutput(status=FastStatus.FALLBACK_NONFINITE) for _ in range(n)
    ]

    power_y_idx: list[int] = []
    cont_y_idx: list[int] = []
    power_p_idx: list[int] = []
    cont_p_idx: list[int] = []

    for i in range(n):
        if has_demand[i] and (demand_specs is None or demand_specs[i] is None):
            outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_UNSUPPORTED)
            continue
        pb = prepared[i]
        if pb is None or not pb.all_finite or len(pb.cash_flows) == 0:
            outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_NONFINITE)
            continue

        y_in = yield_rates[i]
        p_in = clean_prices[i]
        if y_in is not None:
            if not math.isfinite(y_in):
                outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_NONFINITE)
                continue
            if pb.kind == "POWER" and (1.0 + y_in / pb.mm) <= FASTPATH_DOMAIN_MARGIN:
                outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_DOMAIN)
                continue
            if pb.kind == "POWER":
                power_y_idx.append(i)
            else:
                cont_y_idx.append(i)
        elif p_in is not None:
            if not math.isfinite(p_in):
                outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_NONFINITE)
                continue
            if p_in <= 0.0 or (p_in + pb.accrued) <= 0.0 or not pb.has_positive_sensitivity:
                outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_UNATTAINABLE)
                continue
            if pb.kind == "POWER":
                power_p_idx.append(i)
            else:
                cont_p_idx.append(i)
        else:
            outputs[i] = FastBondOutput(status=FastStatus.FALLBACK_NONFINITE)

    with np.errstate(all="ignore"):
        # 1) Yield-input groups (POWER and CONTINUOUS)
        for idxs, kind in ((power_y_idx, "POWER"), (cont_y_idx, "CONTINUOUS")):
            if not idxs:
                continue
            sub_bonds = [prepared[i] for i in idxs]
            assert all(b is not None for b in sub_bonds)
            typed_bonds: list[PreparedBond] = [b for b in sub_bonds if b is not None]
            y_arr = np.fromiter(
                (float(yield_rates[i]) for i in idxs),  # type: ignore[arg-type]
                dtype=np.float64,
                count=len(idxs),
            )
            cf_flat, ee_flat, offsets, counts, mm_arr = _pack_csr(typed_bonds)
            if kind == "POWER":
                p_arr, d1, d2, mac_num = _eval_csr_power(
                    cf_flat, ee_flat, offsets, counts, mm_arr, y_arr, need_second=True
                )
            else:
                p_arr, d1, d2, mac_num = _eval_csr_continuous(
                    cf_flat, ee_flat, offsets, counts, y_arr, need_second=True
                )
            mac, mod, conv, dv01 = _finalize_risk_arrays(
                p_arr,
                d1,
                d2,
                mac_num,
                counts,
                ee_flat,
                offsets,
                mm_arr,
                y_arr,
                kind,  # type: ignore[arg-type]
            )
            for pos, orig_idx in enumerate(idxs):
                pb = typed_bonds[pos]
                dirty_v = float(p_arr[pos])
                clean_v = dirty_v - pb.accrued
                y_v = float(y_arr[pos])
                mac_v = float(mac[pos])
                mod_v = float(mod[pos])
                conv_v = float(conv[pos])
                dv01_v = float(dv01[pos])
                if (
                    dirty_v <= 0.0
                    or not math.isfinite(dirty_v)
                    or not math.isfinite(clean_v)
                    or not math.isfinite(mac_v)
                    or not math.isfinite(mod_v)
                    or not math.isfinite(conv_v)
                    or not math.isfinite(dv01_v)
                ):
                    outputs[orig_idx] = FastBondOutput(status=FastStatus.FALLBACK_NONFINITE)
                else:
                    outputs[orig_idx] = FastBondOutput(
                        status=FastStatus.OK,
                        clean_price=clean_v,
                        dirty_price=dirty_v,
                        accrued=pb.accrued,
                        yield_rate=y_v,
                        macaulay_duration=mac_v,
                        modified_duration=mod_v,
                        convexity=conv_v,
                        dv01=dv01_v,
                    )

        # 2) Clean-price-input groups (POWER and CONTINUOUS)
        for idxs, kind in ((power_p_idx, "POWER"), (cont_p_idx, "CONTINUOUS")):
            if not idxs:
                continue
            typed_bonds = [prepared[i] for i in idxs if prepared[i] is not None]
            target_dirty = np.fromiter(
                (
                    float(clean_prices[i]) + typed_bonds[pos].accrued  # type: ignore[arg-type]
                    for pos, i in enumerate(idxs)
                ),
                dtype=np.float64,
                count=len(idxs),
            )
            y_sol, p_arr, mac, mod, conv, dv01, st_list = _solve_csr_group(
                typed_bonds,
                target_dirty,
                kind,  # type: ignore[arg-type]
            )
            for pos, orig_idx in enumerate(idxs):
                st_i = st_list[pos]
                if st_i is not FastStatus.OK:
                    outputs[orig_idx] = FastBondOutput(status=st_i)
                    continue
                pb = typed_bonds[pos]
                dirty_v = float(p_arr[pos])
                clean_v = dirty_v - pb.accrued
                y_v = float(y_sol[pos])
                mac_v = float(mac[pos])
                mod_v = float(mod[pos])
                conv_v = float(conv[pos])
                dv01_v = float(dv01[pos])
                if (
                    dirty_v <= 0.0
                    or not math.isfinite(dirty_v)
                    or not math.isfinite(clean_v)
                    or not math.isfinite(y_v)
                    or not math.isfinite(mac_v)
                    or not math.isfinite(mod_v)
                    or not math.isfinite(conv_v)
                    or not math.isfinite(dv01_v)
                ):
                    outputs[orig_idx] = FastBondOutput(status=FastStatus.FALLBACK_NONFINITE)
                else:
                    outputs[orig_idx] = FastBondOutput(
                        status=FastStatus.OK,
                        clean_price=clean_v,
                        dirty_price=dirty_v,
                        accrued=pb.accrued,
                        yield_rate=y_v,
                        macaulay_duration=mac_v,
                        modified_duration=mod_v,
                        convexity=conv_v,
                        dv01=dv01_v,
                    )

        if demand_specs is not None:
            _apply_demand_pass(outputs, prepared, demand_specs)

    return outputs


def evaluate_fast_batch(
    prepared: Sequence[PreparedBond | None],
    yield_rates: Sequence[float | None],
    clean_prices: Sequence[float | None],
    has_demand: Sequence[bool],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    demand_specs: Sequence[tuple[float, float] | None] | None = None,
) -> tuple[FastBondOutput, ...]:
    """Evaluate an arbitrary-length batch in chunks of ``chunk_size`` bonds."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    total = len(prepared)
    if not (len(yield_rates) == len(clean_prices) == len(has_demand) == total):
        raise ValueError("Input sequences to evaluate_fast_batch must have equal length")
    if demand_specs is not None and len(demand_specs) != total:
        raise ValueError("demand_specs length must match prepared length")
    if total == 0:
        return ()

    all_out: list[FastBondOutput] = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        all_out.extend(
            _evaluate_chunk(
                prepared[start:end],
                yield_rates[start:end],
                clean_prices[start:end],
                has_demand[start:end],
                demand_specs=None if demand_specs is None else demand_specs[start:end],
            )
        )
    return tuple(all_out)


def fast_output_to_demand_result(
    out: FastBondOutput,
) -> YieldShockDemandResult | None:
    """Convert demand fields of an ``OK`` :class:`FastBondOutput` to Decimal."""
    if not out.has_demand:
        return None
    return YieldShockDemandResult(
        old_yield=Decimal.from_float(out.yield_rate),
        new_yield=Decimal.from_float(out.new_yield),
        old_clean_price=Decimal.from_float(out.old_clean_price),
        new_clean_price=Decimal.from_float(out.new_clean_price),
        pct_price_change=Decimal.from_float(out.pct_price_change),
        pct_quantity_change=Decimal.from_float(out.pct_quantity_change),
        eps_py_clean=Decimal.from_float(out.eps_py_clean),
        eps_qy=Decimal.from_float(out.eps_qy),
    )


def fast_output_to_pricing_result(
    out: FastBondOutput,
    *,
    with_risk: bool = True,
) -> PricingResult:
    """Convert an ``OK`` :class:`FastBondOutput` into a :class:`PricingResult`."""
    clean_d = Decimal.from_float(out.clean_price)
    dirty_d = Decimal.from_float(out.dirty_price)
    accrued_d = Decimal.from_float(out.accrued)
    yield_d = Decimal.from_float(out.yield_rate)
    if not with_risk:
        return PricingResult(
            clean_price=clean_d,
            dirty_price=dirty_d,
            accrued=accrued_d,
            yield_rate=yield_d,
        )
    mac_d = Decimal.from_float(out.macaulay_duration)
    mod_d = Decimal.from_float(out.modified_duration)
    conv_d = Decimal.from_float(out.convexity)
    dv01_d = Decimal.from_float(out.dv01)
    y_elas_d = Decimal("0") if yield_d == Decimal("0") else -mod_d * yield_d
    return PricingResult(
        clean_price=clean_d,
        dirty_price=dirty_d,
        accrued=accrued_d,
        yield_rate=yield_d,
        macaulay_duration=mac_d,
        modified_duration=mod_d,
        convexity=conv_d,
        dv01=dv01_d,
        yield_elasticity=y_elas_d,
    )


def price_batch_vectorized(
    term_sheets: Sequence[TermSheet],
    market_data: Sequence[MarketData],
    *,
    include_risk: bool = True,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[PricingResult, ...]:
    """Price a batch of bonds via the NumPy fast path with automatic Decimal fallback."""
    if len(term_sheets) != len(market_data):
        raise ValueError("term_sheets and market_data must have equal length")
    n = len(term_sheets)
    if n == 0:
        return ()

    prepared: list[PreparedBond | None] = []
    yields: list[float | None] = []
    prices: list[float | None] = []
    has_demand = [False] * n
    prep_errors: dict[int, BondEngineError] = {}

    for i, (ts, md) in enumerate(zip(term_sheets, market_data, strict=True)):
        try:
            pb = prepare_bond(ts, md.settlement_date, md.compounding)
            prepared.append(pb)
        except BondEngineError as exc:
            prepared.append(None)
            prep_errors[i] = exc
        yields.append(float(md.yield_rate) if md.yield_rate is not None else None)
        prices.append(float(md.clean_price) if md.clean_price is not None else None)

    fast_outs = evaluate_fast_batch(
        prepared, yields, prices, has_demand, chunk_size=chunk_size
    )
    results: list[PricingResult] = []
    for i, (ts, md, fout) in enumerate(
        zip(term_sheets, market_data, fast_outs, strict=True)
    ):
        if i in prep_errors:
            raise prep_errors[i]
        if fout.status is FastStatus.OK:
            results.append(fast_output_to_pricing_result(fout, with_risk=include_risk))
        else:
            results.append(price_from_market_data(ts, md, with_risk=include_risk))
    return tuple(results)


def discount_factors_vectorized(
    year_fractions: npt.NDArray[np.float64],
    yields: npt.NDArray[np.float64],
    frequencies: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Compute vectorized periodic discount factors in ``float64``."""
    with np.errstate(all="ignore"):
        freq_f = frequencies.astype(np.float64)
        return np.power(1.0 + yields / freq_f, -freq_f * year_fractions)
