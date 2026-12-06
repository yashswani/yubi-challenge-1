"""Tests for the single-command ``python -m yubi_bond --demo`` entrypoint."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from yubi_bond import cli
from yubi_bond.bench import harness as bench_mod
from yubi_bond.cli import EXIT_FATAL_IO, EXIT_OK
from yubi_bond.cli import main as cli_main
from yubi_bond.crossval import CrossValReport

_EXPECTED_SAMPLE_SHA256 = (
    "39c19af0710a1699c7e266096cfdbccd2cef5ccbcf3323d684cc740c8071e6cd"
)


@pytest.mark.slow
def test_demo_subprocess_exits_zero_within_budget() -> None:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "yubi_bond", "--demo"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == EXIT_OK, combined
    assert elapsed < 25.0, f"--demo exceeded 25s budget ({elapsed:.2f}s)"
    assert "1/2 Verified Sample Run" in proc.stdout
    assert "2/2 Bounded Smoke Benchmark" in proc.stdout
    assert _EXPECTED_SAMPLE_SHA256 in proc.stdout
    assert "crossval compared=25 fallback=0 errors=4" in proc.stderr
    assert "violations=0 passed=True" in proc.stderr
    assert "W1 (" in proc.stdout
    assert "W2 (" in proc.stdout
    assert "W3 (" in proc.stdout
    assert "gates_passed=True" in proc.stdout


def test_demo_exits_nonzero_when_benchmark_crossval_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bad_report = CrossValReport(
        count_compared=10,
        count_fallback=0,
        max_abs_price_err=1.0,
        max_rel_price_err=1.0,
        max_abs_yield_err=1.0,
        max_rel_yield_err=1.0,
        max_abs_macaulay_err=0.0,
        max_rel_macaulay_err=0.0,
        max_abs_mod_dur_err=0.0,
        max_rel_mod_dur_err=0.0,
        max_abs_convexity_err=0.0,
        max_rel_convexity_err=0.0,
        max_abs_dv01_err=0.0,
        max_rel_dv01_err=0.0,
        worst_record_id="INJECTED-FAIL",
        passed_price=False,
        passed_yield=False,
        passed_macaulay=True,
        passed_mod_dur=True,
        passed_convexity=True,
        passed_dv01=True,
        passed=False,
        violations=1,
    )
    monkeypatch.setattr(bench_mod, "cross_validate", lambda *a, **kw: bad_report)
    monkeypatch.setattr(
        bench_mod,
        "demo_config",
        lambda budget_seconds=None, reps=2: bench_mod.BenchmarkConfig(
            mode="demo",
            reps=1,
            warmups=0,
            w1_count=20,
            w1_ref_count=20,
            w1_cv_count=20,
            w1_pq_fraction=0.2,
            w2_bonds=5,
            w2_shocks=2,
            w3_cold_samples=2,
            w3_warm_samples=2,
            w3_stratum_samples=1,
            w4_duration_s=0.0,
            w4_interval_s=0.5,
            seed=1,
            budget_seconds=budget_seconds,
            w1_max_workers=1,
            w3_include_tail_in_pool=False,
            include_w4=False,
            include_w3_stratified=False,
        ),
    )
    monkeypatch.setattr(
        cli,
        "_writable_output_path",
        lambda _root, _rel, fallback_name: tmp_path / fallback_name,
    )
    rc = cli_main(["--demo"])
    assert rc == EXIT_FATAL_IO


def test_demo_exits_nonzero_when_sample_crossval_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    real_main = cli.main

    def _mock_main(argv: list[str] | None = None) -> int:
        if argv and "--input" in argv:
            return EXIT_FATAL_IO
        return real_main(argv)

    monkeypatch.setattr(cli, "main", _mock_main)
    monkeypatch.setattr(
        cli,
        "_writable_output_path",
        lambda _root, _rel, fallback_name: tmp_path / fallback_name,
    )
    assert cli_main(["--demo"]) == EXIT_FATAL_IO
