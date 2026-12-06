"""Thin CLI wrapper around :mod:`yubi_bond.bench.harness`."""

from __future__ import annotations

from yubi_bond.bench.harness import (
    BenchmarkConfig,
    amdahl_serial_fraction,
    bootstrap_median_ci,
    bootstrap_statistic_ci,
    cache_snapshot,
    capture_environment,
    clear_all_caches,
    compute_percentile,
    full_config,
    main,
    print_summary_table,
    quick_config,
    render_benchmarks_markdown,
    run_benchmark,
    summarize_timings,
)

__all__ = [
    "BenchmarkConfig",
    "amdahl_serial_fraction",
    "bootstrap_median_ci",
    "bootstrap_statistic_ci",
    "cache_snapshot",
    "capture_environment",
    "clear_all_caches",
    "compute_percentile",
    "full_config",
    "main",
    "print_summary_table",
    "quick_config",
    "render_benchmarks_markdown",
    "run_benchmark",
    "summarize_timings",
]

if __name__ == "__main__":
    raise SystemExit(main())
