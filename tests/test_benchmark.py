"""Tests for the formal benchmark harness, statistics, and ``--benchmark`` CLI."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

from yubi_bond.bench.generator import generate_jsonl
from yubi_bond.bench.harness import (
    BenchmarkConfig,
    amdahl_serial_fraction,
    bootstrap_median_ci,
    compute_percentile,
    run_benchmark,
    summarize_timings,
)


def test_percentile_known_arrays() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert compute_percentile(vals, 0.0) == 10.0
    assert compute_percentile(vals, 25.0) == 20.0
    assert compute_percentile(vals, 50.0) == 30.0
    assert compute_percentile(vals, 75.0) == 40.0
    assert compute_percentile(vals, 100.0) == 50.0

    even = [40.0, 10.0, 30.0, 20.0]
    assert compute_percentile(even, 50.0) == 25.0
    assert compute_percentile([7.5], 99.0) == 7.5

    with pytest.raises(ValueError):
        compute_percentile([], 50.0)
    with pytest.raises(ValueError):
        compute_percentile(vals, 101.0)


def test_seeded_bootstrap_ci_deterministic_and_brackets_median() -> None:
    vals = [float(i) for i in range(1, 52)]
    true_med = statistics.median(vals)
    ci_a = bootstrap_median_ci(vals, seed=42, n_boot=1000)
    ci_b = bootstrap_median_ci(vals, seed=42, n_boot=1000)
    assert ci_a == ci_b
    assert ci_a[0] <= true_med <= ci_a[1]

    summary = summarize_timings(vals, seed=42, n_boot=500)
    assert summary["median"] == true_med
    assert summary["iqr"] == pytest.approx(25.0)
    assert summary["ci95_low"] <= summary["median"] <= summary["ci95_high"]


def test_amdahl_serial_fraction() -> None:
    assert amdahl_serial_fraction(2.0, 1) is None
    assert amdahl_serial_fraction(2.0, 4) == pytest.approx(1.0 / 3.0)
    assert amdahl_serial_fraction(4.0, 4) == pytest.approx(0.0)


def _assert_report_schema(report: dict[str, object]) -> None:
    expected_top = {
        "schema_version",
        "mode",
        "seed",
        "input_sha256",
        "total_elapsed_s",
        "environment",
        "statistical_method",
        "workloads",
        "gates_passed",
    }
    assert expected_top.issubset(report.keys())
    workloads = report["workloads"]
    assert isinstance(workloads, dict)
    assert {"w1_cold_e2e", "w2_warm_reprice", "w3_latency_ms", "w4_soak"}.issubset(
        workloads.keys()
    )
    w1 = workloads["w1_cold_e2e"]
    assert isinstance(w1, dict)
    assert w1["cross_validation"]["passed"] is True
    assert w1["cross_validation"]["violations"] == 0
    assert "fast_w1" in w1["runs"]
    assert w1["runs"]["fast_w1"]["cache_state"] == "cold"
    assert w1["runs"]["fast_w1"]["cache_snapshot"]["prepare_bond"]["hits"] == 0
    assert "fast_w1_warm_repeat" in w1["runs"]
    assert w1["runs"]["fast_w1_warm_repeat"]["cache_state"] == "warm_repeat"
    w3 = workloads["w3_latency_ms"]
    assert isinstance(w3, dict)
    assert len(w3.get("stratified_warm_ms", [])) == 8
    w4 = workloads["w4_soak"]
    assert isinstance(w4, dict)
    assert w4["errors"] == 0
    assert w4["worker_failure_resilience"]["passed"] is True


def test_benchmark_schema_and_deterministic_inputs(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        mode="quick",
        reps=2,
        warmups=1,
        w1_count=60,
        w1_ref_count=20,
        w1_cv_count=20,
        w1_pq_fraction=0.2,
        w2_bonds=15,
        w2_shocks=4,
        w3_cold_samples=3,
        w3_warm_samples=6,
        w3_stratum_samples=1,
        w4_duration_s=0.4,
        w4_interval_s=0.2,
        seed=1,
        budget_seconds=60.0,
        w1_max_workers=1,
        w3_include_tail_in_pool=False,
    )
    rep_a = tmp_path / "a.json"
    in_b = tmp_path / "b.jsonl"
    out_a = run_benchmark(cfg, report_path=rep_a)
    generate_jsonl(cfg.w1_count, cfg.seed, in_b, price_quoted_fraction=cfg.w1_pq_fraction)
    assert rep_a.is_file()
    _assert_report_schema(out_a)
    assert out_a["gates_passed"] is True
    import hashlib

    assert out_a["input_sha256"] == hashlib.sha256(in_b.read_bytes()).hexdigest()


@pytest.mark.slow
def test_cli_benchmark_quick_mode_subprocess() -> None:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "yubi_bond", "--benchmark"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert elapsed < 90.0
    report_path = Path("out/benchmark_report.json")
    assert report_path.is_file()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    _assert_report_schema(data)
    assert data["mode"] == "quick"
    assert data["gates_passed"] is True
