"""Streaming command-line interface for ``python -m yubi_bond``."""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
import os
import sys
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import BinaryIO, TextIO

from yubi_bond.crossval import CrossValAccumulator, CrossValReport
from yubi_bond.engine import (
    BatchResult,
    EngineMode,
    process_raw_chunk_for_worker,
    run_batch,
)
from yubi_bond.fastpath import DEFAULT_CHUNK_SIZE
from yubi_bond.io import iter_jsonl_records, iter_raw_jsonl_chunks, write_jsonl_stream

EXIT_OK = 0
EXIT_FATAL_IO = 1
EXIT_USAGE = 2
EXIT_RECORD_ERRORS = 3


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``yubi_bond``."""
    parser = argparse.ArgumentParser(
        prog="yubi_bond",
        description="Deterministic high-precision fixed-income bond pricing engine.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input bond portfolio file (.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write pricing results (.jsonl); defaults to stdout.",
    )
    parser.add_argument(
        "--engine",
        choices=("reference", "fast", "verified"),
        default="reference",
        help="Execution engine mode: reference (default), fast, or verified.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Batch chunk size across all engines (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of spawned worker processes (1=sequential, 0=os.cpu_count()).",
    )
    parser.add_argument(
        "--no-risk",
        action="store_true",
        help="Omit duration, convexity, DV01, and yield elasticity fields.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 instead of 3 if any record fails validation/pricing.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run quick deterministic throughput benchmark and emit benchmark_report.json.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run verified sample verification and bounded quick benchmark.",
    )
    return parser


def effective_cpu_count(
    *,
    cgroup_v2_path: Path = Path("/sys/fs/cgroup/cpu.max"),
    cgroup_v1_quota_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
    cgroup_v1_period_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
) -> int:
    """Return usable CPU count respecting process affinity and Linux cgroup quotas."""
    base: int | None = None
    affinity_fn = getattr(os, "sched_getaffinity", None)
    if callable(affinity_fn):
        try:
            aff = affinity_fn(0)
            if aff:
                base = len(aff)
        except (OSError, NotImplementedError):
            base = None
    if base is None:
        base = os.cpu_count() or 1

    cgroup_cap: int | None = None
    try:
        if cgroup_v2_path.is_file():
            parts = cgroup_v2_path.read_text(encoding="utf-8", errors="replace").split()
            if len(parts) >= 2 and parts[0] != "max":
                quota = int(parts[0])
                period = int(parts[1])
                if quota > 0 and period > 0:
                    cgroup_cap = max(1, quota // period)
        elif cgroup_v1_quota_path.is_file() and cgroup_v1_period_path.is_file():
            quota = int(
                cgroup_v1_quota_path.read_text(encoding="utf-8", errors="replace").strip()
            )
            period = int(
                cgroup_v1_period_path.read_text(encoding="utf-8", errors="replace").strip()
            )
            if quota > 0 and period > 0:
                cgroup_cap = max(1, quota // period)
    except (OSError, ValueError):
        cgroup_cap = None

    if cgroup_cap is not None:
        return max(1, min(base, cgroup_cap))
    return max(1, base)


def _find_data_root() -> Path:
    """Locate directory containing ``data/sample_bonds.jsonl``."""
    candidates = [
        Path.cwd(),
        Path("/app"),
        Path(__file__).resolve().parents[2],
    ]
    for root in candidates:
        if (root / "data" / "sample_bonds.jsonl").is_file():
            return root
    raise FileNotFoundError("Could not locate data/sample_bonds.jsonl from CWD, /app, or package")


def _writable_output_path(root: Path, rel: str, fallback_name: str) -> Path:
    """Return ``root / rel`` when writable, otherwise a file under ``tempfile.gettempdir()``."""
    import tempfile

    candidate = root / rel
    try:
        candidate.parent.mkdir(parents=True, exist_ok=True)
        probe = candidate.parent / ".write_probe"
        probe.write_bytes(b"")
        probe.unlink()
        return candidate
    except OSError:
        return Path(tempfile.gettempdir()) / fallback_name


def _run_demo() -> int:
    """Execute verified sample check + bounded quick benchmark inside budget."""
    from yubi_bond.bench import harness as bench_mod

    demo_start = time.perf_counter()
    raw_budget = os.environ.get("YUBI_DEMO_BUDGET_S")
    if raw_budget is not None and raw_budget.strip():
        try:
            budget_s = float(raw_budget)
        except ValueError:
            print(
                f"Demo error: invalid YUBI_DEMO_BUDGET_S={raw_budget!r}",
                file=sys.stderr,
            )
            return EXIT_FATAL_IO
        if budget_s <= 0.0:
            print(
                f"Demo error: YUBI_DEMO_BUDGET_S must be positive, got {budget_s}",
                file=sys.stderr,
            )
            return EXIT_FATAL_IO
    else:
        budget_s = 25.0

    try:
        root = _find_data_root()
    except Exception as exc:
        print(f"Demo error: {exc}", file=sys.stderr)
        return EXIT_FATAL_IO

    sample_path = root / "data" / "sample_bonds.jsonl"
    if not sample_path.is_file():
        print(f"Demo error: sample input missing at {sample_path}", file=sys.stderr)
        return EXIT_FATAL_IO

    demo_out = _writable_output_path(root, "out/results.jsonl", "yubi_demo_results.jsonl")
    print("=== yubi_bond --demo: 1/2 Verified Sample Run ===", flush=True)
    sample_rc = main(
        [
            "--input",
            str(sample_path),
            "--output",
            str(demo_out),
            "--engine",
            "verified",
        ]
    )
    if sample_rc not in (EXIT_OK, EXIT_RECORD_ERRORS):
        print(
            f"Demo failed: verified sample exited with unexpected code {sample_rc}.",
            file=sys.stderr,
        )
        return EXIT_FATAL_IO

    raw_bytes = demo_out.read_bytes()
    out_sha = hashlib.sha256(raw_bytes).hexdigest()
    lines = raw_bytes.decode("utf-8").splitlines()
    for line in lines[:3]:
        print(line)
    print(f"sample_lines={len(lines)} sample_sha256={out_sha}")

    remaining_s = max(0.0, budget_s - (time.perf_counter() - demo_start))
    bench_budget_s = min(20.0, remaining_s)
    report_out = _writable_output_path(
        root, "out/benchmark_report.json", "yubi_demo_benchmark_report.json"
    )
    print("\n=== yubi_bond --demo: 2/2 Bounded Smoke Benchmark ===", flush=True)
    cfg = bench_mod.demo_config(budget_seconds=bench_budget_s)
    try:
        report = bench_mod.run_benchmark(cfg, report_path=report_out)
    except Exception as exc:
        print(f"Demo failed: {exc}", file=sys.stderr)
        return EXIT_FATAL_IO
    bench_mod.print_summary_table(report)
    total_demo_s = time.perf_counter() - demo_start
    if report.get("truncated_by_budget"):
        print(
            f"Warning: benchmark truncated by YUBI_DEMO_BUDGET_S={budget_s:.1f}s "
            f"(workloads={report.get('truncated_workloads', [])}).",
            file=sys.stderr,
        )
    print(
        f"demo_elapsed_s={total_demo_s:.2f} gates_passed={report['gates_passed']} "
        f"truncated={bool(report.get('truncated_by_budget'))} report={report_out}"
    )
    if not report["gates_passed"]:
        print("Demo failed: benchmark correctness or resilience gate failed.", file=sys.stderr)
        return EXIT_FATAL_IO
    return EXIT_OK


def _write_parallel_ordered(
    input_path: Path,
    dest: Path | BinaryIO | TextIO,
    *,
    mode: EngineMode,
    chunk_size: int,
    workers: int,
    with_risk: bool,
    cv_reports: list[CrossValReport],
) -> tuple[str, int, int, int, int, dict[str, int]]:
    """Run spawned worker pool over fixed-size raw chunks preserving strict input order."""
    hasher = hashlib.sha256()
    records_read = 0
    ok_count = 0
    error_count = 0
    internal_error_count = 0
    errors_by_type: dict[str, int] = {}
    agg_acc = CrossValAccumulator() if mode == "verified" else None
    max_in_flight = max(workers * 2, 2)
    mp_ctx = multiprocessing.get_context("spawn")

    def _consume_chunk_result(
        fut: Future[tuple[bytes, int, int, int, dict[str, int], object | None]],
        write_fn: object,
    ) -> None:
        nonlocal records_read, ok_count, error_count, internal_error_count
        payload_bytes, c_ok, c_err, c_int, c_by_type, c_acc = fut.result()
        if payload_bytes:
            hasher.update(payload_bytes)
            write_fn(payload_bytes)  # type: ignore[operator]
        records_read += c_ok + c_err
        ok_count += c_ok
        error_count += c_err
        internal_error_count += c_int
        for k, v in c_by_type.items():
            errors_by_type[k] = errors_by_type.get(k, 0) + v
        if agg_acc is not None and isinstance(c_acc, CrossValAccumulator):
            agg_acc.merge(c_acc)

    def _run_with_writer(write_bytes: object) -> None:
        pending: deque[
            Future[tuple[bytes, int, int, int, dict[str, int], object | None]]
        ] = deque()
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx)
        try:
            for raw_chunk in iter_raw_jsonl_chunks(input_path, chunk_size):
                fut = executor.submit(
                    process_raw_chunk_for_worker,
                    raw_chunk,
                    mode=mode,
                    with_risk=with_risk,
                )
                pending.append(fut)
                if len(pending) >= max_in_flight:
                    _consume_chunk_result(pending.popleft(), write_bytes)
            while pending:
                _consume_chunk_result(pending.popleft(), write_bytes)
        except BaseException:
            for fut in pending:
                fut.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)

    if isinstance(dest, Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as fh:
            _run_with_writer(fh.write)
    elif hasattr(dest, "encoding"):
        text_stream: TextIO = dest  # type: ignore[assignment]
        _run_with_writer(lambda b: text_stream.write(b.decode("utf-8")))
    else:
        bin_stream: BinaryIO = dest  # type: ignore[assignment]
        _run_with_writer(bin_stream.write)

    if agg_acc is not None:
        cv_reports.append(agg_acc.finalize())

    return (
        hasher.hexdigest(),
        records_read,
        ok_count,
        error_count,
        internal_error_count,
        errors_by_type,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Streaming CLI entrypoint returning deterministic exit codes."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_USAGE
        return code if code == 0 else EXIT_USAGE

    if args.demo:
        return _run_demo()

    if args.benchmark:
        from yubi_bond.bench import harness as bench_mod

        try:
            return int(bench_mod.main(["--quick", "--budget-seconds", "90"]))
        except Exception as exc:
            print(f"Benchmark error: {exc}", file=sys.stderr)
            return EXIT_FATAL_IO

    if args.chunk_size < 1:
        print(f"Error: --chunk-size must be >= 1, got {args.chunk_size}.", file=sys.stderr)
        return EXIT_USAGE

    if args.workers < 0:
        print(f"Error: --workers must be >= 0, got {args.workers}.", file=sys.stderr)
        return EXIT_USAGE

    effective_workers = effective_cpu_count() if args.workers == 0 else args.workers

    if not args.input:
        print("Error: --input PATH is required.", file=sys.stderr)
        return EXIT_USAGE

    input_path = Path(args.input)
    if not input_path.exists() or not input_path.is_file():
        print(f"Error: input file not found or not a regular file: {input_path}", file=sys.stderr)
        return EXIT_FATAL_IO

    output_path: Path | None = Path(args.output) if args.output is not None else None
    if output_path is not None and output_path.exists() and output_path.is_dir():
        print(f"Error: output path is a directory: {output_path}", file=sys.stderr)
        return EXIT_FATAL_IO

    records_read = 0
    ok_count = 0
    error_count = 0
    internal_error_count = 0
    errors_by_type: dict[str, int] = {}
    cv_reports: list[CrossValReport] = []

    def _counting_results() -> Iterator[BatchResult]:
        nonlocal records_read, ok_count, error_count, internal_error_count
        for res in run_batch(
            iter_jsonl_records(input_path),
            mode=args.engine,
            chunk_size=args.chunk_size,
            with_risk=not args.no_risk,
            cross_val_out=cv_reports if args.engine == "verified" else None,
            materialize_decimal=(args.engine != "fast"),
        ):
            records_read += 1
            if res.status == "ok":
                ok_count += 1
            else:
                error_count += 1
                err_type = res.error_type or "UnknownError"
                if err_type == "InternalError":
                    internal_error_count += 1
                errors_by_type[err_type] = errors_by_type.get(err_type, 0) + 1
            yield res

    start_wall = time.perf_counter()
    try:
        if effective_workers == 1:
            if output_path is not None:
                sha256_hex = write_jsonl_stream(output_path, _counting_results())
            else:
                stdout_dest = getattr(sys.stdout, "buffer", sys.stdout)
                sha256_hex = write_jsonl_stream(stdout_dest, _counting_results())
        else:
            dest: Path | BinaryIO | TextIO = (
                output_path
                if output_path is not None
                else getattr(sys.stdout, "buffer", sys.stdout)
            )
            (
                sha256_hex,
                records_read,
                ok_count,
                error_count,
                internal_error_count,
                errors_by_type,
            ) = _write_parallel_ordered(
                input_path,
                dest,
                mode=args.engine,
                chunk_size=args.chunk_size,
                workers=effective_workers,
                with_risk=not args.no_risk,
                cv_reports=cv_reports,
            )
    except OSError as exc:
        print(f"Error: fatal I/O failure: {exc}", file=sys.stderr)
        return EXIT_FATAL_IO
    except Exception as exc:
        print(f"Error: worker execution failed: {exc}", file=sys.stderr)
        return EXIT_FATAL_IO
    elapsed = time.perf_counter() - start_wall

    err_breakdown = (
        ", ".join(f"{k}={v}" for k, v in sorted(errors_by_type.items()))
        if errors_by_type
        else "none"
    )
    print(
        f"engine={args.engine} records_read={records_read} ok={ok_count} errors={error_count} "
        f"internal_errors={internal_error_count} errors_by_type=[{err_breakdown}] "
        f"elapsed_s={elapsed:.6f} output_sha256={sha256_hex}",
        file=sys.stderr,
    )

    if args.engine == "verified" and cv_reports:
        rep = cv_reports[0]
        print(
            f"crossval compared={rep.count_compared} fallback={rep.count_fallback} "
            f"errors={rep.count_error} "
            f"max_abs_price_err={rep.max_abs_price_err:.3e} "
            f"max_abs_yield_err={rep.max_abs_yield_err:.3e} "
            f"max_abs_mac_err={rep.max_abs_macaulay_err:.3e} "
            f"max_abs_mod_dur_err={rep.max_abs_mod_dur_err:.3e} "
            f"max_abs_conv_err={rep.max_abs_convexity_err:.3e} "
            f"max_abs_dv01_err={rep.max_abs_dv01_err:.3e} "
            f"worst_id={rep.worst_record_id} violations={rep.violations} passed={rep.passed}",
            file=sys.stderr,
        )
        if not rep.passed:
            return EXIT_FATAL_IO

    if error_count > 0:
        return EXIT_FATAL_IO if args.strict else EXIT_RECORD_ERRORS
    return EXIT_OK
