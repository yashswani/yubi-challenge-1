"""Reproducible cProfile profiler for reference and fast bond pricing pipelines.

Generates ``N`` synthetic bonds (default 2,000, ``seed=1``) via
:mod:`scripts.generate_bonds`, runs the full CLI pipeline (``iter_jsonl_records``
-> ``run_batch`` -> ``write_jsonl_stream``) under :class:`cProfile.Profile` for
both ``--engine reference`` and ``--engine fast``, and prints:

- Total elapsed wall time and time per bond.
- Top 20 functions sorted by cumulative time (``cumtime``).
- Top 20 functions sorted by total/self time (``tottime``).
- Self-time breakdown grouped into the 11 pipeline stages:
  JSON parsing/validation, model construction (``__post_init__`` validation),
  schedule generation, day-count fractions, ``discount_terms``, pricing, risk,
  demand, quantization, serialization, and Decimal context management.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time
from collections import defaultdict
from pathlib import Path

try:
    from scripts.generate_bonds import generate_jsonl
except ModuleNotFoundError:
    from generate_bonds import generate_jsonl  # type: ignore[import-not-found,no-redef]

from yubi_bond.cli import EXIT_OK, EXIT_RECORD_ERRORS
from yubi_bond.cli import main as cli_main
from yubi_bond.fastpath import DEFAULT_CHUNK_SIZE, prepare_bond
from yubi_bond.schedule import _generate_schedule_cached

STAGE_ORDER: tuple[str, ...] = (
    "JSON parsing/validation",
    "model construction (__post_init__ validation)",
    "schedule generation",
    "day-count fractions",
    "discount_terms",
    "pricing",
    "risk",
    "demand",
    "quantization",
    "serialization",
    "Decimal context management",
    "fastpath / NumPy / engine orchestration",
)


def classify_function(filename: str, func_name: str) -> str:
    """Map a profiled ``(filename, func_name)`` pair to a pipeline stage."""
    norm = filename.replace("\\", "/")
    fname = func_name

    # Decimal context management
    if (
        "numerics.py" in norm
        and fname in ("decimal_context", "get_decimal_context")
    ) or (
        "contextlib" in norm and "helper" in fname or "localcontext" in fname
    ) or ("_decimal" in norm and fname in ("localcontext", "setcontext", "getcontext")):
        return "Decimal context management"

    # Quantization
    if (
        ("numerics.py" in norm and fname in ("quantize_for_output", "require_finite_decimal"))
        or ("io.py" in norm and fname == "format_decimal")
        or ("quantize" in fname)
    ):
        return "quantization"

    # Serialization
    if "io.py" in norm and fname in ("serialize_result_record", "write_jsonl_stream") or (
        "json/" in norm and ("encode" in fname or "iterencode" in fname or "dumps" in fname)
    ):
        return "serialization"

    # JSON parsing/validation
    if "io.py" in norm or ("json/" in norm) or "_json" in norm:
        return "JSON parsing/validation"

    # Model construction (__post_init__ validation)
    if "models.py" in norm or "calendars.py" in norm or "__post_init__" in fname:
        return "model construction (__post_init__ validation)"

    # Day-count fractions
    if "daycount.py" in norm:
        return "day-count fractions"

    # Schedule generation
    if "schedule.py" in norm:
        return "schedule generation"

    # discount_terms
    if "pricing.py" in norm and fname in ("discount_terms", "_resolve_compounding"):
        return "discount_terms"

    # Demand
    if "elasticity.py" in norm:
        return "demand"

    # Risk
    if "risk.py" in norm or ("fastpath.py" in norm and fname == "_finalize_risk_arrays"):
        return "risk"

    # Pricing
    if "pricing.py" in norm or (
        "fastpath.py" in norm
        and (
            "_eval_csr" in fname
            or "_solve_csr" in fname
            or "prepare_bond" in fname
            or "_pack_csr" in fname
        )
    ):
        return "pricing"

    if "_decimal" in norm and fname in ("__enter__", "__exit__"):
        return "Decimal context management"

    return "fastpath / NumPy / engine orchestration"


def _clear_caches() -> None:
    _generate_schedule_cached.cache_clear()
    prepare_bond.cache_clear()


def profile_engine(
    input_path: Path,
    output_path: Path,
    *,
    engine: str,
    count: int,
    chunk_size: int,
) -> None:
    """Profile one full CLI run under ``cProfile`` and print formatted reports."""
    _clear_caches()
    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    rc = cli_main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--engine",
            engine,
            "--chunk-size",
            str(chunk_size),
        ]
    )
    profiler.disable()
    elapsed = time.perf_counter() - t0
    if rc not in (EXIT_OK, EXIT_RECORD_ERRORS):
        raise RuntimeError(f"CLI exited with unexpected code {rc} for engine={engine}")

    stats = pstats.Stats(profiler)
    entries = list(stats.stats.items())
    total_self = sum(stat[2] for _, stat in entries) or 1e-12
    total_wall = elapsed or total_self

    us_per_bond = (elapsed / max(count, 1)) * 1e6
    print(f"\n{'=' * 78}")
    print(
        f"ENGINE={engine.upper()} | count={count} | profiled_wall={elapsed:.3f}s | "
        f"time_per_bond={us_per_bond:.1f} us ({count / total_wall:.1f} bonds/s)"
    )
    print(f"{'=' * 78}")

    def _fmt_loc(filename: str, line: int, func: str) -> str:
        short = filename.replace("\\", "/")
        if "/yubi_bond/" in short:
            short = "yubi_bond/" + short.split("/yubi_bond/", 1)[1]
        elif len(short) > 36:
            short = "..." + short[-33:]
        return f"{short}:{line}({func})"

    # Group self time (tottime) across all pipeline stages
    stage_tottime: dict[str, float] = defaultdict(float)
    stage_calls: dict[str, int] = defaultdict(int)
    for (filename, _line, func), (cc, _nc, tt, _ct, _callers) in entries:
        stage = classify_function(filename, func)
        stage_tottime[stage] += tt
        stage_calls[stage] += cc

    print("\n--- Pipeline Stage Breakdown (summed self time / tottime) ---")
    for stage in sorted(STAGE_ORDER, key=lambda s: stage_tottime.get(s, 0.0), reverse=True):
        tt = stage_tottime.get(stage, 0.0)
        pct = 100.0 * tt / total_self
        print(f"  {stage:<44} {tt:8.3f}s  ({pct:5.1f}%)  calls={stage_calls.get(stage, 0)}")

    print("\n--- Top 20 Functions by CUMULATIVE Time (cumtime) ---")
    by_cum = sorted(entries, key=lambda kv: kv[1][3], reverse=True)[:20]
    print(f"  {'cumtime':>8} {'%wall':>6} {'tottime':>8} {'ncalls':>10}  {'stage':<26} function")
    for (filename, line, func), (cc, nc, tt, ct, _) in by_cum:
        stage = classify_function(filename, func)
        calls_s = str(nc) if cc == nc else f"{nc}/{cc}"
        print(
            f"  {ct:7.3f}s {100.0 * ct / total_wall:5.1f}% {tt:7.3f}s {calls_s:>10}  "
            f"{stage[:26]:<26} {_fmt_loc(filename, line, func)}"
        )

    print("\n--- Top 20 Functions by TOTAL/SELF Time (tottime) ---")
    by_tot = sorted(entries, key=lambda kv: kv[1][2], reverse=True)[:20]
    print(f"  {'tottime':>8} {'%self':>6} {'cumtime':>8} {'ncalls':>10}  {'stage':<26} function")
    for (filename, line, func), (cc, nc, tt, ct, _) in by_tot:
        stage = classify_function(filename, func)
        calls_s = str(nc) if cc == nc else f"{nc}/{cc}"
        print(
            f"  {tt:7.3f}s {100.0 * tt / total_self:5.1f}% {ct:7.3f}s {calls_s:>10}  "
            f"{stage[:26]:<26} {_fmt_loc(filename, line, func)}"
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for profiling ``reference`` and ``fast`` engines."""
    parser = argparse.ArgumentParser(description="Profile yubi_bond reference and fast engines.")
    parser.add_argument("--count", type=int, default=2000, help="Portfolio size (default: 2000).")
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
        help="Working directory for temporary JSONL artifacts (default: out).",
    )
    args = parser.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    input_path = args.work_dir / f"profile_{args.count}_seed{args.seed}.jsonl"
    if not input_path.exists():
        generate_jsonl(args.count, args.seed, input_path)

    for engine in ("reference", "fast"):
        out_path = args.work_dir / f"profile_{args.count}_{engine}.jsonl"
        profile_engine(
            input_path,
            out_path,
            engine=engine,
            count=args.count,
            chunk_size=args.chunk_size,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
