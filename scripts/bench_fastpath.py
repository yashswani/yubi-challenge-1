"""Reproducible throughput and cross-validation benchmark for the NumPy fast path.

Generates synthetic portfolios via :mod:`scripts.generate_bonds` into a
gitignored directory (default ``out/``) and measures wall-clock time and
bonds/sec across:

1. ``reference`` CLI end-to-end (``--workers 1``).
2. ``fast`` CLI end-to-end across ``--workers`` values (e.g. ``1 2 4``).
3. Phase split for ``fast`` (``workers=1``):
   - ``PREPARE``: JSONL parse + :func:`~yubi_bond.fastpath.prepare_bond`.
   - ``EVALUATE``: pure NumPy CSR kernel (:func:`~yubi_bond.fastpath.evaluate_fast_batch`).
   - ``WRAP``: fast-mode serialization / Decimal fallback evaluation.
4. Full :func:`~yubi_bond.crossval.cross_validate` max errors & fallback counts.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

try:
    from scripts.generate_bonds import generate_jsonl
except ModuleNotFoundError:
    from generate_bonds import generate_jsonl  # type: ignore[import-not-found,no-redef]

from yubi_bond.cli import EXIT_OK, EXIT_RECORD_ERRORS
from yubi_bond.cli import main as cli_main
from yubi_bond.crossval import cross_validate
from yubi_bond.engine import BatchResult, evaluate_record
from yubi_bond.errors import BondEngineError
from yubi_bond.fastpath import (
    DEFAULT_CHUNK_SIZE,
    FastStatus,
    PreparedBond,
    evaluate_fast_batch,
    prepare_bond,
)
from yubi_bond.io import BondRecord, iter_jsonl_records, serialize_result_record
from yubi_bond.schedule import _generate_schedule_cached


def clear_caches() -> None:
    """Reset module-level bounded LRU caches for cold-start measurements."""
    _generate_schedule_cached.cache_clear()
    prepare_bond.cache_clear()


def _bench_cli(
    input_path: Path,
    out_path: Path,
    *,
    engine: str,
    chunk_size: int,
    workers: int,
    count: int,
) -> float:
    clear_caches()
    t0 = time.perf_counter()
    rc = cli_main(
        [
            "--input",
            str(input_path),
            "--output",
            str(out_path),
            "--engine",
            engine,
            "--chunk-size",
            str(chunk_size),
            "--workers",
            str(workers),
        ]
    )
    dt = time.perf_counter() - t0
    if rc not in (EXIT_OK, EXIT_RECORD_ERRORS):
        raise RuntimeError(f"CLI exited with code {rc} for engine={engine} workers={workers}")
    print(
        f"  {engine} workers={workers}: {dt:.3f}s ({count / dt:,.1f} bonds/s)",
        flush=True,
    )
    return dt


def run_benchmark(
    jsonl_path: Path,
    *,
    count: int,
    pq_fraction: float,
    chunk_size: int,
    worker_counts: list[int],
    run_ref: bool,
    run_crossval: bool,
    work_dir: Path,
) -> None:
    """Run CLI throughput, fast-path split, and optional cross-validation."""
    tag = f"N={count}, pq_frac={pq_fraction}"
    print(f"\n=== Benchmark [{tag}] ===", flush=True)

    ref_t = None
    if run_ref:
        ref_t = _bench_cli(
            jsonl_path,
            work_dir / f"bench_out_{count}_pq{pq_fraction}_ref.jsonl",
            engine="reference",
            chunk_size=chunk_size,
            workers=1,
            count=count,
        )

    for w in worker_counts:
        fast_t = _bench_cli(
            jsonl_path,
            work_dir / f"bench_out_{count}_pq{pq_fraction}_fast_w{w}.jsonl",
            engine="fast",
            chunk_size=chunk_size,
            workers=w,
            count=count,
        )
        if w == 1 and ref_t is not None:
            print(f"  speedup vs ref(w=1): {ref_t / fast_t:.2f}x", flush=True)

    # Phase split (fast workers=1)
    clear_caches()
    t0 = time.perf_counter()
    recs = [r for r in iter_jsonl_records(jsonl_path) if isinstance(r, BondRecord)]
    prep: list[PreparedBond | None] = []
    for r in recs:
        try:
            prep.append(
                prepare_bond(r.term_sheet, r.market_data.settlement_date, r.market_data.compounding)
            )
        except BondEngineError:
            prep.append(None)
    ys = [
        float(r.market_data.yield_rate) if r.market_data.yield_rate is not None else None
        for r in recs
    ]
    ps = [
        float(r.market_data.clean_price) if r.market_data.clean_price is not None else None
        for r in recs
    ]
    dem = [r.demand is not None for r in recs]
    dspecs = [
        (float(r.demand.elasticity), float(r.demand.yield_shift))
        if r.demand is not None
        else None
        for r in recs
    ]
    t_prep = time.perf_counter() - t0

    t1 = time.perf_counter()
    outs = evaluate_fast_batch(
        prep,
        ys,
        ps,
        dem,
        chunk_size=chunk_size,
        demand_specs=dspecs,
    )
    t_eval = time.perf_counter() - t1

    t2 = time.perf_counter()
    lines_out: list[str] = []
    for r, o in zip(recs, outs, strict=True):
        if o.status is FastStatus.OK:
            br = BatchResult(
                record_id=r.record_id,
                line=r.line,
                status="ok",
                fast_output=o,
                fast_include_risk=True,
            )
        else:
            br = evaluate_record(r, with_risk=True)
        lines_out.append(serialize_result_record(br))
    t_wrap = time.perf_counter() - t2

    fb_counts = Counter(o.status.value for o in outs if o.status is not FastStatus.OK)
    fb_total = sum(fb_counts.values())
    print(
        f"  split(w=1): PREPARE={t_prep:.3f}s ({len(recs) / t_prep:,.0f}/s), "
        f"EVALUATE={t_eval:.3f}s ({len(recs) / t_eval:,.0f}/s), "
        f"WRAP={t_wrap:.3f}s ({len(recs) / t_wrap:,.0f}/s) | "
        f"fallbacks={fb_total} breakdown={dict(fb_counts)} lines={len(lines_out)}",
        flush=True,
    )

    if run_crossval:
        clear_caches()
        t0 = time.perf_counter()
        rep = cross_validate(iter_jsonl_records(jsonl_path), chunk_size=chunk_size)
        t_cv = time.perf_counter() - t0
        print(
            f"  crossval ({t_cv:.3f}s): compared={rep.count_compared}, "
            f"fallback={rep.count_fallback}, errors={rep.count_error}, "
            f"violations={rep.violations}, passed={rep.passed}, worst_id={rep.worst_record_id}",
            flush=True,
        )
        rows = (
            ("price", rep.max_abs_price_err, rep.max_rel_price_err),
            ("yield", rep.max_abs_yield_err, rep.max_rel_yield_err),
            ("mac", rep.max_abs_macaulay_err, rep.max_rel_macaulay_err),
            ("mod", rep.max_abs_mod_dur_err, rep.max_rel_mod_dur_err),
            ("conv", rep.max_abs_convexity_err, rep.max_rel_convexity_err),
            ("dv01", rep.max_abs_dv01_err, rep.max_rel_dv01_err),
            ("dem_p", rep.max_abs_demand_price_err, rep.max_rel_demand_price_err),
            ("dem_%", rep.max_abs_demand_pct_err, rep.max_rel_demand_pct_err),
        )
        for name, a_err, r_err in rows:
            print(f"    {name:<6s}: max_abs={a_err:.3e}, max_rel={r_err:.3e}", flush=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for benchmark runs."""
    parser = argparse.ArgumentParser(
        description="Benchmark reference vs NumPy fast path throughput and accuracy."
    )
    parser.add_argument(
        "--counts",
        type=int,
        nargs="+",
        default=[5000, 20000],
        help="Portfolio sizes to benchmark (default: 5000 20000).",
    )
    parser.add_argument(
        "--price-quoted-fractions",
        type=float,
        nargs="+",
        default=[0.3, 0.0],
        help="Price-quoted fractions to benchmark (default: 0.3 0.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="Fast-mode worker counts (default: 1 2 4).",
    )
    parser.add_argument("--seed", type=int, default=1, help="PRNG seed (default: 1).")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Fast-path chunk size (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("out"),
        help="Directory for generated JSONL datasets (default: out).",
    )
    parser.add_argument(
        "--skip-ref",
        action="store_true",
        help="Skip reference workers=1 baseline timing.",
    )
    parser.add_argument(
        "--skip-crossval",
        action="store_true",
        help="Skip cross_validate checks.",
    )
    args = parser.parse_args(argv)

    for pq_frac in args.price_quoted_fractions:
        for count in args.counts:
            dataset_path = args.work_dir / f"bench_{count}_seed{args.seed}_pq{pq_frac}.jsonl"
            generate_jsonl(count, args.seed, dataset_path, price_quoted_fraction=pq_frac)
            run_benchmark(
                dataset_path,
                count=count,
                pq_fraction=pq_frac,
                chunk_size=args.chunk_size,
                worker_counts=args.workers,
                run_ref=not args.skip_ref,
                run_crossval=not args.skip_crossval,
                work_dir=args.work_dir,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
