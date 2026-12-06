"""Formal deterministic benchmark harness for ``yubi_bond`` (workloads W1-W4).

Moved under :mod:`yubi_bond.bench` so CLI ``--benchmark`` and ``--demo`` work
both locally and inside the container image without copying ``scripts/`` into
the Docker build context.

Key methodology properties:
- **True cold W1 passes**: clears all bounded ``lru_cache`` tables
  (``intern_calendar``, ``_generate_schedule_cached``, ``prepare_bond``) before
  every warm-up and before every measured repetition. Spawned multi-worker CLI
  processes start with empty caches by construction.
- **Explicit warm-repeat row (``fast_w1_warm_repeat``)**: measures re-running the
  same ``W1`` portfolio with caches populated during warm-up and records actual
  ``cache_info()`` hit/miss counts so cache amplification is never mislabeled as
  cold throughput.
- **Stratified W3 single-bond latency**: reports ``p50``, ``p95``, and ``p99``
  broken down by quote type (``yield`` vs. ``clean_price``) and remaining
  cash-flow bucket (``<=20``, ``21-200``, ``201-1500``, ``>1500``), alongside
  overall distributions with deterministic seeded bootstrap 95% CIs.
- **GC & statistical discipline**: 2 discarded warm-ups (1 in quick), ``gc.collect()``
  + ``gc.disable()`` inside timed sections (always restored in ``finally``),
  median/IQR/CV (flagging CV > 10%), and 2,000-resample bootstrap CIs.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import multiprocessing
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np

from yubi_bond.bench.generator import generate_jsonl
from yubi_bond.calendars import _intern_non_default_calendar
from yubi_bond.cli import EXIT_FATAL_IO, EXIT_OK, effective_cpu_count
from yubi_bond.cli import main as cli_main
from yubi_bond.crossval import CrossValReport, cross_validate
from yubi_bond.fastpath import (
    DEFAULT_CHUNK_SIZE,
    FastStatus,
    PreparedBond,
    evaluate_fast_batch,
    prepare_bond,
)
from yubi_bond.io import BondRecord, iter_jsonl_records
from yubi_bond.models import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    MarketData,
    StubType,
    TermSheet,
    YieldCompounding,
)
from yubi_bond.pricing import discount_terms, price_from_market_data, price_from_yield
from yubi_bond.schedule import _generate_schedule_cached

_FLOW_BUCKETS = ("<=20", "21-200", "201-1500", ">1500")


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Configuration controlling full vs. quick benchmark sizes and bounds."""

    mode: str
    reps: int
    warmups: int
    w1_count: int
    w1_ref_count: int
    w1_cv_count: int
    w1_pq_fraction: float
    w2_bonds: int
    w2_shocks: int
    w3_cold_samples: int
    w3_warm_samples: int
    w3_stratum_samples: int
    w4_duration_s: float
    w4_interval_s: float
    seed: int
    budget_seconds: float | None
    w1_max_workers: int | None = None
    w3_include_tail_in_pool: bool = True
    include_w4: bool = True
    include_w3_stratified: bool = True


def demo_config(budget_seconds: float | None = 20.0, reps: int = 2) -> BenchmarkConfig:
    """Return bounded smoke configuration suitable for fast ``--demo`` verification."""
    return BenchmarkConfig(
        mode="demo",
        reps=reps,
        warmups=1,
        w1_count=150,
        w1_ref_count=15,
        w1_cv_count=30,
        w1_pq_fraction=0.2,
        w2_bonds=100,
        w2_shocks=30,
        w3_cold_samples=5,
        w3_warm_samples=15,
        w3_stratum_samples=1,
        w4_duration_s=0.0,
        w4_interval_s=0.5,
        seed=1,
        budget_seconds=budget_seconds,
        w1_max_workers=1,
        w3_include_tail_in_pool=False,
        include_w4=False,
        include_w3_stratified=False,
    )


def quick_config(budget_seconds: float | None = None, reps: int = 3) -> BenchmarkConfig:
    """Return bounded quick-mode configuration suitable for CI and ``--benchmark``."""
    return BenchmarkConfig(
        mode="quick",
        reps=reps,
        warmups=1,
        w1_count=600,
        w1_ref_count=40,
        w1_cv_count=60,
        w1_pq_fraction=0.2,
        w2_bonds=150,
        w2_shocks=40,
        w3_cold_samples=10,
        w3_warm_samples=40,
        w3_stratum_samples=2,
        w4_duration_s=2.5,
        w4_interval_s=1.0,
        seed=1,
        budget_seconds=budget_seconds,
        w3_include_tail_in_pool=False,
    )


def full_config(budget_seconds: float | None = None, reps: int = 10) -> BenchmarkConfig:
    """Return full-scale formal benchmark configuration (``make bench``)."""
    return BenchmarkConfig(
        mode="full",
        reps=reps,
        warmups=2,
        w1_count=20000,
        w1_ref_count=300,
        w1_cv_count=1000,
        w1_pq_fraction=0.2,
        w2_bonds=500,
        w2_shocks=200,
        w3_cold_samples=200,
        w3_warm_samples=2000,
        w3_stratum_samples=20,
        w4_duration_s=60.0,
        w4_interval_s=5.0,
        seed=1,
        budget_seconds=budget_seconds,
    )


def clear_all_caches() -> None:
    """Clear all internal ``functools.lru_cache`` instances across ``yubi_bond``."""
    _intern_non_default_calendar.cache_clear()
    _generate_schedule_cached.cache_clear()
    prepare_bond.cache_clear()


def cache_snapshot() -> dict[str, dict[str, int]]:
    """Capture current cache hit/miss counters across schedule, prepare, and calendar caches."""
    out: dict[str, dict[str, int]] = {}
    for name, fn in (
        ("schedule", _generate_schedule_cached),
        ("prepare_bond", prepare_bond),
        ("calendar", _intern_non_default_calendar),
    ):
        ci = fn.cache_info()
        out[name] = {
            "hits": ci.hits,
            "misses": ci.misses,
            "maxsize": ci.maxsize or 0,
            "currsize": ci.currsize,
        }
    return out


def compute_percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile ``pct`` in [0, 100]."""
    if not values:
        raise ValueError("values must be non-empty")
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"percentile must be in [0, 100], got {pct}")
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    rank = (pct / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def bootstrap_statistic_ci(
    values: Sequence[float],
    stat_fn: Callable[[Sequence[float]], float],
    *,
    seed: int = 42,
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute a deterministic seeded percentile bootstrap CI for ``stat_fn``."""
    if not values:
        raise ValueError("values must be non-empty")
    data = [float(v) for v in values]
    n = len(data)
    if n == 1:
        val = stat_fn(data)
        return val, val
    rng = random.Random(seed)
    boot_stats = [stat_fn(rng.choices(data, k=n)) for _ in range(n_boot)]
    lo = compute_percentile(boot_stats, 100.0 * (alpha / 2.0))
    hi = compute_percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0))
    return lo, hi


def bootstrap_median_ci(
    values: Sequence[float],
    *,
    seed: int = 42,
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute a deterministic seeded 95% bootstrap CI around the sample median."""
    return bootstrap_statistic_ci(
        values,
        statistics.median,
        seed=seed,
        n_boot=n_boot,
        alpha=alpha,
    )


def summarize_timings(
    samples: Sequence[float],
    *,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute robust location, spread, tail percentiles, and bootstrap CIs."""
    vals = [float(x) for x in samples]
    mean_v = statistics.fmean(vals)
    std_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    cv_v = (std_v / mean_v) if mean_v > 0.0 else 0.0
    p25 = compute_percentile(vals, 25.0)
    p50 = compute_percentile(vals, 50.0)
    p75 = compute_percentile(vals, 75.0)
    p50_ci = bootstrap_median_ci(vals, seed=seed, n_boot=n_boot)
    return {
        "count": len(vals),
        "min": min(vals),
        "max": max(vals),
        "mean": mean_v,
        "std": std_v,
        "cv": cv_v,
        "noisy": cv_v > 0.10,
        "median": p50,
        "iqr": p75 - p25,
        "ci95_low": p50_ci[0],
        "ci95_high": p50_ci[1],
        "p50": p50,
        "p90": compute_percentile(vals, 90.0),
        "p95": compute_percentile(vals, 95.0),
        "p99": compute_percentile(vals, 99.0),
        "p99_9": compute_percentile(vals, 99.9),
    }


def amdahl_serial_fraction(speedup: float, workers: int) -> float | None:
    """Invert Amdahl's law S(p) = 1 / (s + (1 - s)/p) -> serial fraction s."""
    if workers <= 1 or speedup <= 0.0:
        return None
    inv_s = 1.0 / speedup
    inv_p = 1.0 / float(workers)
    return (inv_s - inv_p) / (1.0 - inv_p)


def run_gc_controlled(
    fn: Callable[[], None],
    *,
    reps: int,
    warmups: int = 2,
    pre_pass: Callable[[], None] | None = None,
) -> list[float]:
    """Run ``warmups`` unmeasured passes then ``reps`` GC-disabled timed passes."""
    for _ in range(warmups):
        if pre_pass is not None:
            pre_pass()
        fn()
    timings: list[float] = []
    for _ in range(reps):
        if pre_pass is not None:
            pre_pass()
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
        finally:
            if was_enabled:
                gc.enable()
        timings.append(t1 - t0)
    return timings


def _get_process_rss_bytes() -> int | None:
    """Return current process resident set size in bytes with Linux/Unix fallbacks."""
    if sys.platform.startswith("win"):
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        return int(counters.WorkingSetSize) if ok else None

    proc_statm = Path("/proc/self/statm")
    if proc_statm.exists():
        parts = proc_statm.read_text(encoding="utf-8", errors="replace").split()
        if len(parts) >= 2 and parts[1].isdigit():
            try:
                page_sz = os.sysconf("SC_PAGE_SIZE")
            except (AttributeError, OSError, ValueError):
                page_sz = 4096
            return int(parts[1]) * int(page_sz)

    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        for line in proc_status.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024

    try:
        import resource  # POSIX only

        ru = resource.getrusage(resource.RUSAGE_SELF)
        if ru.ru_maxrss > 0:
            # macOS ru_maxrss is bytes, Linux is KiB
            scale = 1 if sys.platform == "darwin" else 1024
            return int(ru.ru_maxrss) * scale
    except (ImportError, AttributeError, OSError):
        pass
    return None


def _detect_physical_cores() -> int:
    """Detect physical CPU cores via /proc/cpuinfo or Win32 API, falling back to logical cores."""
    proc_cpuinfo = Path("/proc/cpuinfo")
    if proc_cpuinfo.exists():
        pairs: set[tuple[str, str]] = set()
        phys_id = "0"
        core_id: str | None = None
        for line in proc_cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                if core_id is not None:
                    pairs.add((phys_id, core_id))
                phys_id = "0"
                core_id = None
            elif line.lower().startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.lower().startswith("core id"):
                core_id = line.split(":", 1)[1].strip()
        if core_id is not None:
            pairs.add((phys_id, core_id))
        if pairs:
            return len(pairs)

    if sys.platform.startswith("win"):
        import ctypes
        from ctypes import wintypes

        class _SysLogicalProcInfo(ctypes.Structure):
            _fields_ = [
                ("ProcessorMask", ctypes.c_size_t),
                ("Relationship", wintypes.DWORD),
                ("Reserved", ctypes.c_uint64 * 2),
            ]

        try:
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            buf_len = wintypes.DWORD(0)
            k32.GetLogicalProcessorInformation(None, ctypes.byref(buf_len))
            if buf_len.value > 0:
                rec_sz = ctypes.sizeof(_SysLogicalProcInfo)
                count = buf_len.value // rec_sz
                arr_type = _SysLogicalProcInfo * count
                buf = arr_type()
                if k32.GetLogicalProcessorInformation(ctypes.byref(buf), ctypes.byref(buf_len)):
                    # Relationship == 0 is RelationProcessorCore
                    phys = sum(1 for item in buf if item.Relationship == 0)
                    if phys > 0:
                        return phys
        except (OSError, AttributeError):
            pass
    return effective_cpu_count()


def _find_git_root() -> Path | None:
    for candidate in (Path.cwd(), Path(__file__).resolve().parents[3]):
        if (candidate / ".git").exists():
            return candidate
    return None


def capture_environment() -> dict[str, Any]:
    """Collect hardware (logical/physical CPUs), runtime, and git metadata."""
    git_commit = "unknown"
    git_root = _find_git_root()
    if git_root is not None:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(git_root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                git_commit = res.stdout.strip()
        except OSError:
            pass

    cpu_model = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER") or "unknown"
    proc_cpuinfo = Path("/proc/cpuinfo")
    if (not cpu_model or cpu_model == "unknown") and proc_cpuinfo.exists():
        for line in proc_cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    logical = os.cpu_count() or 1
    eff_cpus = effective_cpu_count()
    physical = _detect_physical_cores()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "cpu_model": cpu_model,
        "cpu_count": eff_cpus,
        "logical_cpus": logical,
        "physical_cores": physical,
        "mp_start_method": "spawn",
        "git_commit": git_commit,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _crossval_to_dict(rep: CrossValReport) -> dict[str, Any]:
    return {
        "count_compared": rep.count_compared,
        "count_fallback": rep.count_fallback,
        "count_error": rep.count_error,
        "max_abs_price_err": rep.max_abs_price_err,
        "max_rel_price_err": rep.max_rel_price_err,
        "max_abs_yield_err": rep.max_abs_yield_err,
        "max_rel_yield_err": rep.max_rel_yield_err,
        "max_abs_macaulay_err": rep.max_abs_macaulay_err,
        "max_abs_mod_dur_err": rep.max_abs_mod_dur_err,
        "max_abs_convexity_err": rep.max_abs_convexity_err,
        "max_abs_dv01_err": rep.max_abs_dv01_err,
        "worst_record_id": rep.worst_record_id,
        "violations": rep.violations,
        "passed": rep.passed,
    }


def _check_worker_failure_resilience(tmp_dir: Path, input_path: Path) -> dict[str, Any]:
    """Verify CLI unwritable-output returns nonzero and crashed worker raises cleanly."""
    bad_out = tmp_dir / "existing_dir_as_file"
    bad_out.mkdir(parents=True, exist_ok=True)
    stderr_buf = io.StringIO()
    old_err = sys.stderr
    try:
        sys.stderr = stderr_buf
        cli_rc = cli_main(
            [
                "--input",
                str(input_path),
                "--output",
                str(bad_out),
                "--engine",
                "fast",
                "--workers",
                "2",
            ]
        )
    finally:
        sys.stderr = old_err

    pool_raised = False
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        fut = pool.submit(Decimal, "not-a-decimal")
        try:
            fut.result(timeout=15)
        except InvalidOperation:
            pool_raised = True
    passed = cli_rc == EXIT_FATAL_IO and pool_raised
    return {
        "cli_exit_code": cli_rc,
        "expected_exit_code": EXIT_FATAL_IO,
        "spawn_worker_exception_caught": pool_raised,
        "passed": passed,
    }


def _run_w1(
    cfg: BenchmarkConfig,
    input_path: Path,
    tmp_dir: Path,
    cpu_count: int,
    deadline: float | None,
) -> dict[str, Any]:
    out_path = tmp_dir / "w1_out.jsonl"
    if cfg.mode == "demo":
        raw_workers = [1]
    elif cfg.mode == "quick":
        raw_workers = [1, 2, 4]
    else:
        raw_workers = [1, 2, 4, min(8, cpu_count)]
    cap_w = min(cfg.w1_max_workers, cpu_count) if cfg.w1_max_workers is not None else cpu_count
    worker_counts: list[int] = []
    for w in raw_workers:
        w_clamped = max(1, min(w, cap_w))
        if w_clamped not in worker_counts:
            worker_counts.append(w_clamped)

    parsed_records = [
        item for item in iter_jsonl_records(input_path) if isinstance(item, BondRecord)
    ]
    cv_slice = (
        cfg.w1_cv_count
        if (deadline is None or (deadline - time.perf_counter()) >= 4.0)
        else min(cfg.w1_cv_count, 15)
    )
    cv_report = cross_validate(parsed_records[:cv_slice], chunk_size=DEFAULT_CHUNK_SIZE)
    if not cv_report.passed or cv_report.violations > 0:
        raise RuntimeError(
            f"In-benchmark crossval failed: violations={cv_report.violations}, "
            f"worst_id={cv_report.worst_record_id}"
        )

    ref_slice = (
        min(cfg.w1_ref_count, cfg.w1_count)
        if (deadline is None or (deadline - time.perf_counter()) >= 5.0)
        else min(cfg.w1_ref_count, cfg.w1_count, 5)
    )
    ref_input_path = input_path
    if ref_slice < cfg.w1_count:
        ref_input_path = tmp_dir / "w1_ref_prefix.jsonl"
        with input_path.open("rb") as src_fh, ref_input_path.open("wb") as dst_fh:
            for idx, raw_line in enumerate(src_fh):
                if idx >= ref_slice:
                    break
                dst_fh.write(raw_line)

    # Sequence: cold ref, cold fast w=1..N, plus explicit warm-repeat fast w=1
    configs: list[tuple[str, str, int, Path, int, bool]] = [
        ("reference_w1", "reference", 1, ref_input_path, ref_slice, True)
    ]
    for w in worker_counts:
        configs.append((f"fast_w{w}", "fast", w, input_path, cfg.w1_count, True))
    configs.append(("fast_w1_warm_repeat", "fast", 1, input_path, cfg.w1_count, False))

    results: dict[str, Any] = {}
    ref_tput: float | None = None
    fast1_tput: float | None = None
    w1_truncated = False

    for key, engine, workers, run_in_path, run_count, is_cold in configs:
        if deadline is not None and time.perf_counter() >= deadline:
            w1_truncated = True
            break
        if (
            deadline is not None
            and time.perf_counter() > deadline - 12.0
            and workers > 2
            and is_cold
        ):
            w1_truncated = True
            continue

        chunk_sz = (
            DEFAULT_CHUNK_SIZE
            if workers == 1
            else max(128, min(DEFAULT_CHUNK_SIZE, run_count // (workers * 2)))
        )

        def _invoke(
            _key: str = key,
            _engine: str = engine,
            _workers: int = workers,
            _chunk: int = chunk_sz,
            _in_path: Path = run_in_path,
        ) -> None:
            rc = cli_main(
                [
                    "--input",
                    str(_in_path),
                    "--output",
                    str(out_path),
                    "--engine",
                    _engine,
                    "--workers",
                    str(_workers),
                    "--chunk-size",
                    str(_chunk),
                ]
            )
            if rc != EXIT_OK:
                raise RuntimeError(f"W1 CLI run failed for {_key} with rc={rc}")

        if not is_cold:
            # Populate caches cleanly once before warm-repeat repetitions
            clear_all_caches()
            pre_fn: Callable[[], None] | None = None
        else:
            pre_fn = clear_all_caches

        stderr_buf = io.StringIO()
        old_err = sys.stderr
        try:
            sys.stderr = stderr_buf
            samples = run_gc_controlled(
                _invoke,
                reps=cfg.reps,
                warmups=cfg.warmups,
                pre_pass=pre_fn,
            )
        finally:
            sys.stderr = old_err

        caches_after = cache_snapshot() if workers == 1 else None
        stats = summarize_timings(samples, seed=cfg.seed)
        med = float(stats["median"])
        throughput = run_count / med if med > 0.0 else 0.0
        entry: dict[str, Any] = {
            "engine": engine,
            "workers": workers,
            "cache_state": "cold" if is_cold else "warm_repeat",
            "n_evaluated": run_count,
            "throughput_bonds_per_s": throughput,
            "timings_s": stats,
            "cache_snapshot": caches_after,
        }
        if key == "reference_w1":
            ref_tput = throughput
        if key == "fast_w1":
            fast1_tput = throughput
        results[key] = entry

    clear_all_caches()

    for key, entry in results.items():
        tput = float(entry["throughput_bonds_per_s"])
        workers = int(entry["workers"])
        is_cold = entry["cache_state"] == "cold"
        entry["speedup_vs_ref"] = (tput / ref_tput) if (ref_tput and tput > 0.0) else None
        sp_fast1 = (
            (tput / fast1_tput)
            if (fast1_tput and tput > 0.0 and key != "reference_w1")
            else None
        )
        entry["speedup_vs_fast_w1"] = sp_fast1
        entry["parallel_efficiency"] = (
            (sp_fast1 / workers) if (sp_fast1 is not None and workers > 1 and is_cold) else None
        )
        raw_amdahl = (
            amdahl_serial_fraction(sp_fast1, workers)
            if (sp_fast1 is not None and workers > 1 and is_cold)
            else None
        )
        entry["amdahl_serial_fraction"] = raw_amdahl
        entry["amdahl_model_valid"] = (
            (0.0 <= raw_amdahl <= 1.0) if raw_amdahl is not None else None
        )

    return {
        "status": "truncated by budget" if w1_truncated else "ok",
        "truncated_by_budget": w1_truncated,
        "count": cfg.w1_count,
        "price_quoted_fraction": cfg.w1_pq_fraction,
        "cross_validation": _crossval_to_dict(cv_report),
        "runs": results,
    }


def _run_w2(
    cfg: BenchmarkConfig,
    records: Sequence[BondRecord],
) -> dict[str, Any]:
    clear_all_caches()
    subset = records[: cfg.w2_bonds]
    prepared: list[PreparedBond] = [
        prepare_bond(r.term_sheet, r.market_data.settlement_date, r.market_data.compounding)
        for r in subset
    ]
    base_ys = [
        float(r.market_data.yield_rate) if r.market_data.yield_rate is not None else 0.05
        for r in subset
    ]
    hd = [r.demand is not None for r in subset]
    ds = [
        (float(r.demand.elasticity), float(r.demand.yield_shift))
        if r.demand is not None
        else None
        for r in subset
    ]
    none_ps: list[float | None] = [None] * len(subset)
    shocks = [((i - cfg.w2_shocks // 2) * 0.0005) for i in range(cfg.w2_shocks)]
    shock_grids = [[max(-0.5, y + d) for y in base_ys] for d in shocks]
    total_evals = len(subset) * len(shocks)

    def _run_grid() -> None:
        for grid_ys in shock_grids:
            outs = evaluate_fast_batch(
                prepared,
                grid_ys,
                none_ps,
                hd,
                chunk_size=DEFAULT_CHUNK_SIZE,
                demand_specs=ds,
            )
            if any(o.status is not FastStatus.OK for o in outs):
                raise RuntimeError("W2 fast batch encountered unexpected fallback")

    samples = run_gc_controlled(_run_grid, reps=cfg.reps, warmups=cfg.warmups)
    stats = summarize_timings(samples, seed=cfg.seed)
    med = float(stats["median"])
    return {
        "n_bonds": len(subset),
        "n_shocks": len(shocks),
        "total_evaluations": total_evals,
        "throughput_evals_per_s": total_evals / med if med > 0.0 else 0.0,
        "timings_s": stats,
    }


def _flow_bucket(n_flows: int) -> str:
    if n_flows <= 20:
        return "<=20"
    if n_flows <= 200:
        return "21-200"
    if n_flows <= 1500:
        return "201-1500"
    return ">1500"


def _build_w3_stratified_cases() -> dict[tuple[str, str], list[tuple[TermSheet, MarketData]]]:
    """Construct representative bonds covering all (quote_type, flow_bucket) strata."""
    # Base term sheets spanning <=20, 21-200, 201-1500, and >1500 flows.
    # For >1500, use matching MONTHLY ICMA (integer exponents) so reference solves cleanly < 0.2s.
    bucket_specs: dict[str, list[tuple[TermSheet, date, YieldCompounding, Decimal]]] = {
        "<=20": [
            (
                TermSheet(
                    date(2020, 1, 15),
                    date(2025, 1, 15),
                    Decimal("0.055"),
                    Frequency.SEMI,
                    DayCount.THIRTY_360_US,
                    BusinessDayConvention.UNADJUSTED,
                    False,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                ),
                date(2021, 3, 1),
                YieldCompounding.SEMI_ANNUAL,
                Decimal("0.045"),
            ),
            (
                TermSheet(
                    date(2020, 1, 15),
                    date(2024, 1, 15),
                    Decimal("0.04"),
                    Frequency.ANNUAL,
                    DayCount.ACT_ACT_ISDA,
                    BusinessDayConvention.FOLLOWING,
                    False,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                ),
                date(2020, 6, 1),
                YieldCompounding.ANNUAL,
                Decimal("0.05"),
            ),
        ],
        "21-200": [
            (
                TermSheet(
                    date(2015, 1, 15),
                    date(2030, 1, 15),
                    Decimal("0.06"),
                    Frequency.QUARTERLY,
                    DayCount.ACT_365F,
                    BusinessDayConvention.UNADJUSTED,
                    False,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                ),
                date(2016, 4, 1),
                YieldCompounding.SEMI_ANNUAL,
                Decimal("0.052"),
            ),
            (
                TermSheet(
                    date(2015, 1, 15),
                    date(2030, 1, 15),
                    Decimal("0.05"),
                    Frequency.MONTHLY,
                    DayCount.ACT_ACT_ISDA,
                    BusinessDayConvention.UNADJUSTED,
                    False,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                ),
                date(2016, 4, 1),
                YieldCompounding.SEMI_ANNUAL,
                Decimal("0.048"),
            ),
        ],
        "201-1500": [
            (
                TermSheet(
                    date(2005, 1, 15),
                    date(2025, 1, 15),
                    Decimal("0.06"),
                    Frequency.MONTHLY,
                    DayCount.ACT_ACT_ISDA,
                    BusinessDayConvention.UNADJUSTED,
                    False,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                ),
                date(2006, 6, 1),
                YieldCompounding.SEMI_ANNUAL,
                Decimal("0.055"),
            ),
            (
                TermSheet(
                    date(2000, 1, 15),
                    date(2060, 1, 15),
                    Decimal("0.055"),
                    Frequency.MONTHLY,
                    DayCount.ACT_ACT_ICMA,
                    BusinessDayConvention.UNADJUSTED,
                    False,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                ),
                date(2002, 1, 15),
                YieldCompounding.MONTHLY,
                Decimal("0.049"),
            ),
        ],
        ">1500": [
            (
                TermSheet(
                    date(2000, 1, 15),
                    date(2140, 1, 15),
                    Decimal("0.06"),
                    Frequency.MONTHLY,
                    DayCount.ACT_ACT_ICMA,
                    BusinessDayConvention.UNADJUSTED,
                    False,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                ),
                date(2005, 1, 15),
                YieldCompounding.MONTHLY,
                Decimal("0.05"),
            ),
        ],
    }

    cases: dict[tuple[str, str], list[tuple[TermSheet, MarketData]]] = {}
    for expected_bucket, specs in bucket_specs.items():
        yield_items: list[tuple[TermSheet, MarketData]] = []
        price_items: list[tuple[TermSheet, MarketData]] = []
        for ts, sett, comp, y_val in specs:
            n_flows = len(discount_terms(ts, sett, comp).cash_flows)
            assert _flow_bucket(n_flows) == expected_bucket
            yield_items.append(
                (ts, MarketData(settlement_date=sett, yield_rate=y_val, compounding=comp))
            )
            cp = price_from_yield(ts, sett, y_val, comp).clean_price
            price_items.append(
                (ts, MarketData(settlement_date=sett, clean_price=cp, compounding=comp))
            )
        cases[("yield", expected_bucket)] = yield_items
        cases[("clean_price", expected_bucket)] = price_items
    return cases


def _eval_single_ms(
    items: Sequence[tuple[TermSheet, MarketData]],
    n_samples: int,
    *,
    cold: bool,
    engine: str,
) -> list[float]:
    # Warm-up
    warm_n = min(1 if n_samples <= 3 else 2, len(items))
    for i in range(warm_n):
        ts, md = items[i % len(items)]
        if engine == "reference":
            price_from_market_data(ts, md, with_risk=True)
        else:
            pb = prepare_bond(ts, md.settlement_date, md.compounding)
            evaluate_fast_batch(
                [pb],
                [float(md.yield_rate) if md.yield_rate is not None else None],
                [float(md.clean_price) if md.clean_price is not None else None],
                [False],
                chunk_size=1,
                demand_specs=[None],
            )

    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    lat_ms: list[float] = []
    try:
        for i in range(n_samples):
            ts, md = items[i % len(items)]
            if cold:
                clear_all_caches()
            t0 = time.perf_counter()
            if engine == "reference":
                price_from_market_data(ts, md, with_risk=True)
            else:
                pb = prepare_bond(ts, md.settlement_date, md.compounding)
                y_v = float(md.yield_rate) if md.yield_rate is not None else None
                p_v = float(md.clean_price) if md.clean_price is not None else None
                evaluate_fast_batch(
                    [pb], [y_v], [p_v], [False], chunk_size=1, demand_specs=[None]
                )
            t1 = time.perf_counter()
            lat_ms.append((t1 - t0) * 1000.0)
    finally:
        if was_enabled:
            gc.enable()
    return lat_ms


def _run_w3(
    cfg: BenchmarkConfig,
    records: Sequence[BondRecord],
) -> dict[str, Any]:
    # Stratified sample across quote types and remaining-flow buckets + synthetic pool
    strata_cases = (
        _build_w3_stratified_cases()
        if (cfg.w3_include_tail_in_pool or cfg.include_w3_stratified)
        else {}
    )
    sample_pool: list[tuple[TermSheet, MarketData]] = []
    for r in records[: max(cfg.w3_cold_samples, 30)]:
        if r.demand is None:
            sample_pool.append((r.term_sheet, r.market_data))
    if cfg.w3_include_tail_in_pool:
        for k in (("yield", "201-1500"), ("clean_price", "201-1500"), ("clean_price", ">1500")):
            sample_pool.extend(strata_cases[k])

    out: dict[str, Any] = {}
    for label, cold, engine, n_s in (
        ("reference_cold_ms", True, "reference", cfg.w3_cold_samples),
        ("reference_warm_ms", False, "reference", cfg.w3_warm_samples),
        ("fast_cold_ms", True, "fast", cfg.w3_cold_samples),
        ("fast_warm_ms", False, "fast", cfg.w3_warm_samples),
    ):
        vals = _eval_single_ms(sample_pool, n_s, cold=cold, engine=engine)
        stats = summarize_timings(vals, seed=cfg.seed)
        p50_ci = bootstrap_statistic_ci(
            vals, lambda v: compute_percentile(v, 50.0), seed=cfg.seed + 1
        )
        p99_ci = bootstrap_statistic_ci(
            vals, lambda v: compute_percentile(v, 99.0), seed=cfg.seed + 2
        )
        stats["p50_ci95_low"] = p50_ci[0]
        stats["p50_ci95_high"] = p50_ci[1]
        stats["p99_ci95_low"] = p99_ci[0]
        stats["p99_ci95_high"] = p99_ci[1]
        out[label] = stats

    stratified: list[dict[str, Any]] = []
    if cfg.include_w3_stratified:
        for quote_type in ("yield", "clean_price"):
            for bucket in _FLOW_BUCKETS:
                items = strata_cases[(quote_type, bucket)]
                if quote_type == "clean_price" and bucket != "<=20":
                    ref_n = (
                        1
                        if cfg.mode in ("quick", "demo")
                        else max(1, min(cfg.w3_stratum_samples, 3))
                    )
                else:
                    ref_n = cfg.w3_stratum_samples
                fast_n = max(cfg.w3_stratum_samples * 2, 2)
                ref_vals = _eval_single_ms(items, ref_n, cold=False, engine="reference")
                fast_vals = _eval_single_ms(items, fast_n, cold=False, engine="fast")
                stratified.append(
                    {
                        "quote_type": quote_type,
                        "flow_bucket": bucket,
                        "ref_n": ref_n,
                        "fast_n": fast_n,
                        "reference": {
                            "p50": compute_percentile(ref_vals, 50.0),
                            "p95": compute_percentile(ref_vals, 95.0),
                            "p99": compute_percentile(ref_vals, 99.0),
                            "max": max(ref_vals),
                        },
                        "fast": {
                            "p50": compute_percentile(fast_vals, 50.0),
                            "p95": compute_percentile(fast_vals, 95.0),
                            "p99": compute_percentile(fast_vals, 99.0),
                            "max": max(fast_vals),
                        },
                    }
                )
    out["stratified_warm_ms"] = stratified
    clear_all_caches()
    return out


def _run_w4(
    cfg: BenchmarkConfig,
    input_path: Path,
    tmp_dir: Path,
) -> dict[str, Any]:
    records = [r for r in iter_jsonl_records(input_path) if isinstance(r, BondRecord)]
    prepared = [
        prepare_bond(r.term_sheet, r.market_data.settlement_date, r.market_data.compounding)
        for r in records[:1000]
    ]
    ys = [
        float(r.market_data.yield_rate) if r.market_data.yield_rate is not None else None
        for r in records[:1000]
    ]
    ps = [
        float(r.market_data.clean_price) if r.market_data.clean_price is not None else None
        for r in records[:1000]
    ]
    hd = [r.demand is not None for r in records[:1000]]
    ds = [
        (float(r.demand.elasticity), float(r.demand.yield_shift))
        if r.demand is not None
        else None
        for r in records[:1000]
    ]

    evaluate_fast_batch(prepared, ys, ps, hd, chunk_size=DEFAULT_CHUNK_SIZE, demand_specs=ds)

    tracemalloc.start()
    intervals: list[dict[str, Any]] = []
    start = time.perf_counter()
    next_sample = start + cfg.w4_interval_s
    total_evals = 0
    interval_evals = 0
    interval_start = start
    errors = 0
    base_cur, _ = tracemalloc.get_traced_memory()
    base_rss = _get_process_rss_bytes()

    try:
        while True:
            now = time.perf_counter()
            if now - start >= cfg.w4_duration_s:
                break
            outs = evaluate_fast_batch(
                prepared, ys, ps, hd, chunk_size=DEFAULT_CHUNK_SIZE, demand_specs=ds
            )
            bad = sum(
                1
                for o in outs
                if o.status is not FastStatus.OK or not math.isfinite(o.clean_price)
            )
            errors += bad
            total_evals += len(outs)
            interval_evals += len(outs)
            now = time.perf_counter()
            if now >= next_sample:
                cur_mem, peak_mem = tracemalloc.get_traced_memory()
                dt_i = now - interval_start
                intervals.append(
                    {
                        "elapsed_s": now - start,
                        "interval_evals_per_s": interval_evals / dt_i if dt_i > 0.0 else 0.0,
                        "traced_current_kib": cur_mem / 1024.0,
                        "traced_peak_kib": peak_mem / 1024.0,
                        "rss_mib": (_get_process_rss_bytes() or 0) / (1024.0 * 1024.0),
                    }
                )
                interval_evals = 0
                interval_start = now
                next_sample += cfg.w4_interval_s
        end_cur, end_peak = tracemalloc.get_traced_memory()
        end_rss = _get_process_rss_bytes()
    finally:
        tracemalloc.stop()

    elapsed = time.perf_counter() - start
    worker_resilience = _check_worker_failure_resilience(tmp_dir, input_path)
    return {
        "duration_s": elapsed,
        "total_evaluations": total_evals,
        "mean_throughput_evals_per_s": total_evals / elapsed if elapsed > 0.0 else 0.0,
        "errors": errors,
        "traced_baseline_kib": base_cur / 1024.0,
        "traced_final_kib": end_cur / 1024.0,
        "traced_growth_kib": (end_cur - base_cur) / 1024.0,
        "traced_peak_kib": end_peak / 1024.0,
        "rss_baseline_mib": (base_rss or 0) / (1024.0 * 1024.0),
        "rss_final_mib": (end_rss or 0) / (1024.0 * 1024.0),
        "intervals": intervals,
        "worker_failure_resilience": worker_resilience,
    }


def render_benchmarks_markdown(report: dict[str, Any]) -> str:
    """Format a structured Markdown benchmark report from ``report``."""
    env = report["environment"]
    w1 = report["workloads"]["w1_cold_e2e"]
    w2 = report["workloads"]["w2_warm_reprice"]
    w3 = report["workloads"]["w3_latency_ms"]
    w4 = report["workloads"]["w4_soak"]
    cv = w1["cross_validation"]
    phys_s = str(env["physical_cores"]) if env.get("physical_cores") is not None else "unknown"

    lines = [
        "# Benchmark Report",
        "",
        f"Generated automatically by `scripts/benchmark.py` (`{report['mode']}` mode, "
        f"commit `{env['git_commit']}`).",
        "",
        "## Environment & Protocol",
        "",
        f"- **Platform**: `{env['platform']}` (`{env['machine']}`)",
        f"- **CPU**: `{env['cpu_model']}` "
        f"(`{env['cpu_count']}` logical CPUs, `{phys_s}` physical cores)",
        f"- **Runtime**: Python `{env['python_version']}`, NumPy `{env['numpy_version']}`, "
        f"`mp_start_method={env['mp_start_method']}`",
        f"- **Methodology**: {report['statistical_method']['warmups']} discarded warm-ups, "
        f"R={report['statistical_method']['reps']} measured repetitions with GC collected before "
        "and disabled inside timed blocks. Cold W1 rows call `clear_all_caches()` before every "
        "warm-up and repetition (spawned multi-worker CLI invocations are cold by construction); "
        "`fast_w1_warm_repeat` intentionally leaves bounded `lru_cache`s enabled after warm-up. "
        "Median, IQR, CV (CV > 10% flagged `(!)`), and 2,000-resample seeded bootstrap 95% CIs.",
        f"- **Deterministic Input (`W1`)**: `N={w1['count']}` bonds, `seed={report['seed']}`, "
        f"`pq={w1['price_quoted_fraction']}`, SHA-256 `{report['input_sha256']}`.",
        "",
        "## W1: Cold vs. Warm-Repeat E2E JSONL Throughput & Scaling",
        "",
        "| Run (Cache State) | Median (s) | IQR (s) | CV (%) | 95% CI (s) | "
        "Throughput (bonds/s) | Speedup vs Ref | Speedup vs Fast-1 | Efficiency | "
        "Amdahl Serial s |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    any_neg_amdahl = False
    for name, run in w1["runs"].items():
        t = run["timings_s"]
        ci = f"[{t['ci95_low']:.3f}, {t['ci95_high']:.3f}]"
        sp_ref = f"{run['speedup_vs_ref']:.2f}x" if run["speedup_vs_ref"] is not None else "1.00x"
        sp_f1 = (
            f"{run['speedup_vs_fast_w1']:.2f}x"
            if run["speedup_vs_fast_w1"] is not None
            else "-"
        )
        eff = (
            f"{run['parallel_efficiency'] * 100:.1f}%"
            if run["parallel_efficiency"] is not None
            else "-"
        )
        raw_s = run["amdahl_serial_fraction"]
        if raw_s is None:
            amd = "-"
        elif raw_s < 0.0:
            any_neg_amdahl = True
            amd = f"{raw_s:.3f} (N/A: superlinear)"
        else:
            amd = f"{raw_s:.3f}"
        noisy_tag = " (!)" if t["noisy"] else ""
        label = f"`{name}` ({run['cache_state']}, n={run['n_evaluated']})"
        lines.append(
            f"| {label} | {t['median']:.4f} | {t['iqr']:.4f} | "
            f"{t['cv'] * 100:.2f}%{noisy_tag} | {ci} | {run['throughput_bonds_per_s']:.1f} | "
            f"{sp_ref} | {sp_f1} | {eff} | {amd} |"
        )

    lines.append("")
    if any_neg_amdahl:
        lines.extend(
            [
                "> **Amdahl scaling note**: Where multi-worker runs exceed `p`x speedup over "
                "sequential `fast_w1` (giving negative `s`), strict fixed-cache Amdahl inversion "
                "is not meaningful because the parent process streams/writes JSONL concurrently "
                "with `p` workers (`p+1` pipelined processes) and each worker has an independent "
                "`prepare_bond` (`4096`) / `schedule` (`8192`) cache and allocator.",
                "",
            ]
        )

    w1_cold_c = w1["runs"].get("fast_w1", {}).get("cache_snapshot") or {}
    w1_warm_c = w1["runs"].get("fast_w1_warm_repeat", {}).get("cache_snapshot") or {}
    if w1_cold_c and w1_warm_c:
        p_c = w1_cold_c.get("prepare_bond", {})
        p_w = w1_warm_c.get("prepare_bond", {})
        s_c = w1_cold_c.get("schedule", {})
        s_w = w1_warm_c.get("schedule", {})
        lines.append(
            f"- **Cache verification (`fast_w1` final pass vs. `warm_repeat` cumulative)**: "
            f"cold `prepare_bond` hits={p_c.get('hits')}/misses={p_c.get('misses')}, "
            f"`schedule` hits={s_c.get('hits')}/misses={s_c.get('misses')}; "
            f"warm_repeat `prepare_bond` hits={p_w.get('hits')}/misses={p_w.get('misses')}, "
            f"`schedule` hits={s_w.get('hits')}/misses={s_w.get('misses')}."
        )

    lines.extend(
        [
            f"- **Cross-validation gate (`W1` audited slice)**: compared={cv['count_compared']}, "
            f"fallback={cv['count_fallback']}, violations={cv['violations']}, "
            f"passed={cv['passed']}.",
            "",
            "## W2: Warm In-Memory Vectorized Repricing Grid",
            "",
        ]
    )
    if w2.get("truncated_by_budget"):
        lines.append("- *Status*: `truncated by budget`")
    else:
        lines.extend(
            [
                f"- Grid: `{w2['n_bonds']}` pre-prepared bonds x `{w2['n_shocks']}` yield shocks "
                f"= `{w2['total_evaluations']}` bond evaluations/rep",
                f"- Median time: `{w2['timings_s']['median']:.4f}s` "
                f"(95% CI `[{w2['timings_s']['ci95_low']:.4f}, "
                f"{w2['timings_s']['ci95_high']:.4f}]s`, CV `{w2['timings_s']['cv'] * 100:.2f}%`)",
                f"- Sustained rate: **`{w2['throughput_evals_per_s']:,.0f}` evaluations/s**",
            ]
        )

    lines.extend(["", "## W3: Single-Bond Latency Distribution (ms)", ""])
    if w3.get("truncated_by_budget"):
        lines.append("- *Status*: `truncated by budget`")
    else:
        lines.extend(
            [
                "### Overall Latency (Cold vs. Warm)",
                "",
                "| Path / State | N | Min | p50 (95% CI) | p90 | p95 | "
                "p99 (95% CI) | p99.9 | Max |",
                "| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for label in (
            "reference_cold_ms",
            "reference_warm_ms",
            "fast_cold_ms",
            "fast_warm_ms",
        ):
            s = w3[label]
            p50_s = f"{s['p50']:.3f} [{s['p50_ci95_low']:.3f}, {s['p50_ci95_high']:.3f}]"
            p99_s = f"{s['p99']:.3f} [{s['p99_ci95_low']:.3f}, {s['p99_ci95_high']:.3f}]"
            lines.append(
                f"| `{label}` | {s['count']} | {s['min']:.3f} | {p50_s} | {s['p90']:.3f} | "
                f"{s['p95']:.3f} | {p99_s} | {s['p99_9']:.3f} | {s['max']:.3f} |"
            )

        lines.extend(
            [
                "",
                "### Stratified Warm Latency by Quote Type & Flow Bucket (ms)",
                "",
                "| Quote Type | Flows Bucket | Ref p50 | Ref p95 | Ref p99 | "
                "Fast p50 | Fast p95 | Fast p99 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in w3.get("stratified_warm_ms", []):
            r_s = row["reference"]
            f_s = row["fast"]
            lines.append(
                f"| `{row['quote_type']}` | `{row['flow_bucket']}` | "
                f"{r_s['p50']:.3f} | {r_s['p95']:.3f} | {r_s['p99']:.3f} | "
                f"{f_s['p50']:.3f} | {f_s['p95']:.3f} | {f_s['p99']:.3f} |"
            )

    lines.extend(["", "## W4: Memory Soak & Worker Failure Resilience", ""])
    if w4.get("skipped"):
        lines.append("- *Status*: `skipped in demo smoke`")
    elif w4.get("truncated_by_budget"):
        lines.append("- *Status*: `truncated by budget`")
    else:
        lines.extend(
            [
                f"- Duration: `{w4['duration_s']:.2f}s`, total evals: "
                f"`{w4['total_evaluations']:,}`, mean throughput: "
                f"`{w4['mean_throughput_evals_per_s']:,.0f}` evals/s, errors: `{w4['errors']}`",
                f"- `tracemalloc` current heap: baseline `{w4['traced_baseline_kib']:.1f} KiB` -> "
                f"final `{w4['traced_final_kib']:.1f} KiB` "
                f"(delta `{w4['traced_growth_kib']:+.1f} KiB`, "
                f"peak `{w4['traced_peak_kib']:.1f} KiB`)",
                f"- Worker failure injection: CLI exit "
                f"`{w4['worker_failure_resilience']['cli_exit_code']}` "
                f"(expected `{w4['worker_failure_resilience']['expected_exit_code']}`), "
                f"spawned pool exception caught="
                f"`{w4['worker_failure_resilience']['spawn_worker_exception_caught']}`, "
                f"passed=`{w4['worker_failure_resilience']['passed']}`.",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def print_summary_table(report: dict[str, Any], out: Any = None) -> None:
    """Print a compact summary table of benchmark metrics to stdout (or ``out``)."""
    target = sys.stdout if out is None else out
    env = report["environment"]
    w1 = report["workloads"]["w1_cold_e2e"]
    w2 = report["workloads"]["w2_warm_reprice"]
    w3 = report["workloads"]["w3_latency_ms"]
    w4 = report["workloads"]["w4_soak"]
    print(
        f"Benchmark [{report['mode']}] commit={env['git_commit']} "
        f"effective_cpus={env['cpu_count']} logical_cpus={env.get('logical_cpus')} "
        f"physical_cores={env.get('physical_cores')} elapsed={report['total_elapsed_s']:.2f}s",
        file=target,
    )
    print(
        f"W1 (N={w1['count']}, pq={w1['price_quoted_fraction']}, "
        f"status={w1.get('status', 'ok')}):",
        file=target,
    )
    for name, run in w1["runs"].items():
        t = run["timings_s"]
        sp = f"{run['speedup_vs_ref']:.2f}x" if run["speedup_vs_ref"] is not None else "1.00x"
        print(
            f"  {name:20s} ({run['cache_state']:11s}) med={t['median']:.4f}s "
            f"IQR={t['iqr']:.4f}s CV={t['cv']*100:5.2f}% "
            f"rate={run['throughput_bonds_per_s']:8.1f} bonds/s vs_ref={sp}",
            file=target,
        )
    if w2.get("truncated_by_budget"):
        print("W2: truncated by budget", file=target)
    else:
        print(
            f"W2 ({w2['n_bonds']}x{w2['n_shocks']}={w2['total_evaluations']} evals): "
            f"med={w2['timings_s']['median']:.4f}s "
            f"rate={w2['throughput_evals_per_s']:,.0f} evals/s",
            file=target,
        )
    if w3.get("truncated_by_budget"):
        print("W3: truncated by budget", file=target)
    else:
        print(
            f"W3 (ms): ref_warm p50={w3['reference_warm_ms']['p50']:.3f} "
            f"p99={w3['reference_warm_ms']['p99']:.3f} | "
            f"fast_warm p50={w3['fast_warm_ms']['p50']:.3f} p99={w3['fast_warm_ms']['p99']:.3f}",
            file=target,
        )
    if w4.get("skipped"):
        print(
            "W4: skipped in demo smoke (run --benchmark or make bench-quick for soak)",
            file=target,
        )
    elif w4.get("truncated_by_budget"):
        print("W4: truncated by budget", file=target)
    else:
        print(
            f"W4 ({w4['duration_s']:.1f}s soak): evals={w4['total_evaluations']:,} "
            f"errors={w4['errors']} heap_delta={w4['traced_growth_kib']:+.1f} KiB "
            f"worker_check={w4['worker_failure_resilience']['passed']}",
            file=target,
        )


def run_benchmark(
    cfg: BenchmarkConfig,
    *,
    report_path: Path | None = None,
    docs_path: Path | None = None,
) -> dict[str, Any]:
    """Execute W1-W4 under ``cfg``, verify gates, and persist JSON/Markdown reports."""
    t_all = time.perf_counter()
    deadline = (t_all + cfg.budget_seconds) if cfg.budget_seconds is not None else None
    env = capture_environment()
    truncated_workloads: list[str] = []

    with tempfile.TemporaryDirectory(prefix="yubi_bench_") as td:
        tmp_dir = Path(td)
        input_path = tmp_dir / f"bench_{cfg.w1_count}_seed{cfg.seed}.jsonl"
        generate_jsonl(
            cfg.w1_count,
            cfg.seed,
            input_path,
            price_quoted_fraction=cfg.w1_pq_fraction,
        )
        input_sha = _file_sha256(input_path)
        parsed_records = [
            r for r in iter_jsonl_records(input_path) if isinstance(r, BondRecord)
        ]

        w1_res = _run_w1(cfg, input_path, tmp_dir, int(env["cpu_count"]), deadline)
        if w1_res.get("truncated_by_budget"):
            truncated_workloads.append("w1_cold_e2e")

        if deadline is not None and time.perf_counter() >= deadline:
            w2_res: dict[str, Any] = {
                "status": "truncated by budget",
                "truncated_by_budget": True,
            }
            truncated_workloads.append("w2_warm_reprice")
        else:
            w2_res = _run_w2(cfg, parsed_records)

        if deadline is not None and time.perf_counter() >= deadline:
            w3_res: dict[str, Any] = {
                "status": "truncated by budget",
                "truncated_by_budget": True,
            }
            truncated_workloads.append("w3_latency_ms")
        else:
            w3_res = _run_w3(cfg, parsed_records)

        if not cfg.include_w4:
            w4_res: dict[str, Any] = {
                "status": "skipped (demo smoke)",
                "truncated_by_budget": False,
                "skipped": True,
                "errors": 0,
                "worker_failure_resilience": {"passed": True},
            }
        else:
            rem = (
                (deadline - time.perf_counter())
                if deadline is not None
                else cfg.w4_duration_s + 2.0
            )
            if deadline is not None and rem < 1.2:
                w4_res = {
                    "status": "truncated by budget",
                    "truncated_by_budget": True,
                    "errors": 0,
                }
                truncated_workloads.append("w4_soak")
            else:
                if deadline is not None and rem < cfg.w4_duration_s + 1.5:
                    eff_dur = max(0.3, rem - 1.0)
                    cfg = BenchmarkConfig(
                        mode=cfg.mode,
                        reps=cfg.reps,
                        warmups=cfg.warmups,
                        w1_count=cfg.w1_count,
                        w1_ref_count=cfg.w1_ref_count,
                        w1_cv_count=cfg.w1_cv_count,
                        w1_pq_fraction=cfg.w1_pq_fraction,
                        w2_bonds=cfg.w2_bonds,
                        w2_shocks=cfg.w2_shocks,
                        w3_cold_samples=cfg.w3_cold_samples,
                        w3_warm_samples=cfg.w3_warm_samples,
                        w3_stratum_samples=cfg.w3_stratum_samples,
                        w4_duration_s=eff_dur,
                        w4_interval_s=min(cfg.w4_interval_s, eff_dur),
                        seed=cfg.seed,
                        budget_seconds=cfg.budget_seconds,
                        w1_max_workers=cfg.w1_max_workers,
                        w3_include_tail_in_pool=cfg.w3_include_tail_in_pool,
                        include_w4=cfg.include_w4,
                        include_w3_stratified=cfg.include_w3_stratified,
                    )
                w4_res = _run_w4(cfg, input_path, tmp_dir)

    total_elapsed = time.perf_counter() - t_all
    cv_ok = bool(w1_res["cross_validation"]["passed"])
    w4_ok = (
        True
        if (w4_res.get("truncated_by_budget") or w4_res.get("skipped"))
        else ((w4_res["errors"] == 0) and bool(w4_res["worker_failure_resilience"]["passed"]))
    )
    gates_passed = cv_ok and w4_ok

    report: dict[str, Any] = {
        "schema_version": 2,
        "mode": cfg.mode,
        "seed": cfg.seed,
        "input_sha256": input_sha,
        "total_elapsed_s": total_elapsed,
        "truncated_by_budget": bool(truncated_workloads),
        "truncated_workloads": truncated_workloads,
        "environment": env,
        "statistical_method": {
            "warmups": cfg.warmups,
            "reps": cfg.reps,
            "gc_disabled_in_timed_block": True,
            "caches_cleared_per_cold_pass": True,
            "bootstrap_resamples": 2000,
            "noisy_cv_threshold": 0.10,
        },
        "workloads": {
            "w1_cold_e2e": w1_res,
            "w2_warm_reprice": w2_res,
            "w3_latency_ms": w3_res,
            "w4_soak": w4_res,
        },
        "gates_passed": gates_passed,
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(report, indent=2) + "\n")

    if docs_path is not None:
        docs_path.parent.mkdir(parents=True, exist_ok=True)
        with docs_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(render_benchmarks_markdown(report))

    return report


def build_parser() -> argparse.ArgumentParser:
    """Construct argument parser for the formal benchmark harness."""
    parser = argparse.ArgumentParser(
        prog="benchmark.py",
        description="Formal statistical benchmark harness for yubi_bond.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Run quick benchmark suite.")
    group.add_argument("--full", action="store_true", help="Run full benchmark suite.")
    parser.add_argument(
        "--report",
        type=str,
        default="out/benchmark_report.json",
        help="Path to write JSON benchmark report.",
    )
    parser.add_argument(
        "--write-docs",
        type=str,
        default=None,
        help="Optional path to write Markdown report (e.g., docs/BENCHMARKS.md).",
    )
    parser.add_argument(
        "--budget-seconds",
        type=float,
        default=None,
        help="Optional hard wall-clock budget in seconds.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on passing gates, nonzero on error/violation."""
    args = build_parser().parse_args(argv)
    cfg = (
        full_config(budget_seconds=args.budget_seconds)
        if args.full
        else quick_config(budget_seconds=args.budget_seconds)
    )
    report_path = Path(args.report) if args.report else None
    docs_path = Path(args.write_docs) if args.write_docs else None
    try:
        report = run_benchmark(cfg, report_path=report_path, docs_path=docs_path)
    except Exception as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    print_summary_table(report)
    return 0 if report["gates_passed"] else 1
