"""Subprocess CLI tests covering exit codes, streaming, SHA-256, and determinism."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from yubi_bond.cli import EXIT_FATAL_IO, EXIT_OK, EXIT_RECORD_ERRORS, EXIT_USAGE
from yubi_bond.cli import main as cli_main
from yubi_bond.elasticity import demand_response_to_yield_shift
from yubi_bond.engine import BatchResult
from yubi_bond.errors import BondEngineError
from yubi_bond.io import (
    BondRecord,
    RecordParseError,
    iter_jsonl_records,
    serialize_result_record,
)
from yubi_bond.pricing import price_from_market_data


def _poisoned_worker_crash(
    raw_items: list[object],
    *,
    mode: str,
    with_risk: bool,
) -> tuple[bytes, int, int, int, dict[str, int], object | None]:
    """Top-level picklable failing worker to simulate child crash in spawn pool."""
    raise RuntimeError(f"Simulated worker crash on {len(raw_items)} items ({mode})")


def _run_cli(
    args: list[str],
    *,
    cwd: Path | None = None,
    hash_seed: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    return subprocess.run(
        [sys.executable, "-m", "yubi_bond", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.slow
class TestCLISubprocess:
    def test_exit_codes_and_no_tracebacks(self, tmp_path: Path) -> None:
        # Missing --input -> exit 2
        res_no_in = _run_cli([])
        assert res_no_in.returncode == EXIT_USAGE
        assert "Traceback" not in res_no_in.stderr

        # Unknown CLI flag -> exit 2
        res_bad_flag = _run_cli(["--unknown-flag"])
        assert res_bad_flag.returncode == EXIT_USAGE
        assert "Traceback" not in res_bad_flag.stderr

        # Nonexistent input -> exit 1 (fatal I/O)
        res_missing = _run_cli(["--input", str(tmp_path / "missing.jsonl")])
        assert res_missing.returncode == EXIT_FATAL_IO
        assert "Traceback" not in res_missing.stderr

        # Output path is a directory -> exit 1
        good_in = tmp_path / "good.jsonl"
        good_in.write_text(
            '{"id":"C1","term_sheet":{"issue_date":"2020-01-15","maturity_date":"2025-01-15",'
            '"coupon_rate":"0.06","frequency":"SEMI","day_count":"THIRTY_360_US",'
            '"bdc":"UNADJUSTED","eom":false,"stub_type":"SHORT_FIRST","face_value":"100"},'
            '"market":{"settlement_date":"2020-01-15","yield_rate":"0.06",'
            '"compounding":"SEMI_ANNUAL"}}\n',
            encoding="utf-8",
        )
        out_dir = tmp_path / "dir_target"
        out_dir.mkdir()
        res_dir = _run_cli(["--input", str(good_in), "--output", str(out_dir)])
        assert res_dir.returncode == EXIT_FATAL_IO
        assert "Traceback" not in res_dir.stderr

        # All valid -> exit 0, SHA-256 on stderr matches output file bytes
        out_file = tmp_path / "good_out.jsonl"
        res_ok = _run_cli(["--input", str(good_in), "--output", str(out_file)])
        assert res_ok.returncode == EXIT_OK
        expected_sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
        assert f"output_sha256={expected_sha}" in res_ok.stderr
        assert "ok=1 errors=0" in res_ok.stderr

        # Stdout output when --output omitted
        res_stdout = _run_cli(["--input", str(good_in)])
        assert res_stdout.returncode == EXIT_OK
        stdout_obj = json.loads(res_stdout.stdout.strip())
        assert stdout_obj["id"] == "C1"
        assert stdout_obj["clean_price"] == "100.0000000000"

        # --no-risk omits risk values (null)
        res_norisk = _run_cli(["--input", str(good_in), "--no-risk"])
        assert res_norisk.returncode == EXIT_OK
        norisk_obj = json.loads(res_norisk.stdout.strip())
        assert norisk_obj["macaulay_duration"] is None
        assert norisk_obj["dv01"] is None

    def test_sample_bonds_exit_3_and_strict_exit_1(self, tmp_path: Path) -> None:
        sample = Path("data/sample_bonds.jsonl").resolve()
        out_file = tmp_path / "sample_out.jsonl"

        res = _run_cli(["--input", str(sample), "--output", str(out_file)])
        assert res.returncode == EXIT_RECORD_ERRORS
        assert "records_read=29 ok=25 errors=4" in res.stderr
        assert "Traceback" not in res.stderr
        expected_sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
        assert f"output_sha256={expected_sha}" in res.stderr
        assert len(out_file.read_text(encoding="utf-8").splitlines()) == 29

        # --strict turns record errors into exit code 1 while still writing output
        out_strict = tmp_path / "strict_out.jsonl"
        res_strict = _run_cli(
            ["--input", str(sample), "--output", str(out_strict), "--strict"]
        )
        assert res_strict.returncode == EXIT_FATAL_IO
        assert out_strict.read_bytes() == out_file.read_bytes()

    def test_byte_identical_across_hash_seeds_and_cwds(self, tmp_path: Path) -> None:
        sample = Path("data/sample_bonds.jsonl").resolve()
        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()
        out_a = dir_a / "out.jsonl"
        out_b = dir_b / "out.jsonl"

        res_a = _run_cli(
            ["--input", str(sample), "--output", str(out_a)],
            cwd=dir_a,
            hash_seed="1",
        )
        res_b = _run_cli(
            ["--input", str(sample), "--output", str(out_b)],
            cwd=dir_b,
            hash_seed="99999",
        )
        assert res_a.returncode == EXIT_RECORD_ERRORS
        assert res_b.returncode == EXIT_RECORD_ERRORS
        assert out_a.read_bytes() == out_b.read_bytes()

    def test_cli_fast_and_verified_engines_on_sample_bonds(self, tmp_path: Path) -> None:
        sample = Path("data/sample_bonds.jsonl").resolve()
        ref_out = tmp_path / "ref.jsonl"
        fast_out = tmp_path / "fast.jsonl"
        ver_out = tmp_path / "ver.jsonl"

        r_ref = _run_cli(
            ["--input", str(sample), "--output", str(ref_out), "--engine", "reference"]
        )
        r_fast = _run_cli(
            [
                "--input",
                str(sample),
                "--output",
                str(fast_out),
                "--engine",
                "fast",
                "--chunk-size",
                "8",
            ]
        )
        r_ver = _run_cli(
            [
                "--input",
                str(sample),
                "--output",
                str(ver_out),
                "--engine",
                "verified",
                "--chunk-size",
                "8",
            ]
        )

        assert r_ref.returncode == EXIT_RECORD_ERRORS
        assert r_fast.returncode == EXIT_RECORD_ERRORS
        assert r_ver.returncode == EXIT_RECORD_ERRORS
        assert "crossval compared=" in r_ver.stderr
        assert "violations=0 passed=True" in r_ver.stderr

        # Verified output is byte-identical to reference output
        assert ver_out.read_bytes() == ref_out.read_bytes()

        # Fast output matches reference within tolerance on every ok record
        ref_lines = [
            json.loads(line) for line in ref_out.read_text(encoding="utf-8").splitlines()
        ]
        fast_lines = [
            json.loads(line) for line in fast_out.read_text(encoding="utf-8").splitlines()
        ]
        assert len(ref_lines) == len(fast_lines) == 29
        for rl, fl in zip(ref_lines, fast_lines, strict=True):
            assert rl["id"] == fl["id"]
            assert rl["status"] == fl["status"]
            if rl["status"] == "ok":
                assert abs(float(rl["clean_price"]) - float(fl["clean_price"])) <= 1e-8
                assert abs(float(rl["yield_rate"]) - float(fl["yield_rate"])) <= 1e-8
                assert abs(float(rl["modified_duration"]) - float(fl["modified_duration"])) <= 1e-7

    def test_reference_output_matches_independent_library_hash(self, tmp_path: Path) -> None:
        sample = Path("data/sample_bonds.jsonl").resolve()
        ref_out = tmp_path / "cli_ref.jsonl"
        res = _run_cli(["--input", str(sample), "--output", str(ref_out), "--engine", "reference"])
        assert res.returncode == EXIT_RECORD_ERRORS

        # Recompute expected JSONL output independently via direct library calls
        expected_lines: list[str] = []
        for item in iter_jsonl_records(sample):
            if isinstance(item, RecordParseError):
                br = BatchResult(
                    record_id=item.record_id,
                    line=item.line,
                    status="error",
                    error_type=item.error_type,
                    message=item.message,
                )
            else:
                assert isinstance(item, BondRecord)
                try:
                    pr = price_from_market_data(item.term_sheet, item.market_data, with_risk=True)
                    dem = None
                    if item.demand is not None:
                        dem = demand_response_to_yield_shift(
                            item.term_sheet,
                            item.market_data.settlement_date,
                            pr.yield_rate,
                            item.demand.yield_shift,
                            item.market_data.compounding,
                            item.demand.elasticity,
                        )
                    br = BatchResult(
                        record_id=item.record_id,
                        line=item.line,
                        status="ok",
                        pricing=pr,
                        demand_response=dem,
                    )
                except BondEngineError as exc:
                    br = BatchResult(
                        record_id=item.record_id,
                        line=item.line,
                        status="error",
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
            expected_lines.append(serialize_result_record(br))

        expected_bytes = ("\n".join(expected_lines) + "\n").encode("utf-8")
        expected_hash = hashlib.sha256(expected_bytes).hexdigest()
        actual_bytes = ref_out.read_bytes()
        assert actual_bytes == expected_bytes
        assert f"output_sha256={expected_hash}" in res.stderr

    def test_parallel_workers_byte_identical_both_engines(self, tmp_path: Path) -> None:
        base_in = tmp_path / "gen_1000.jsonl"
        gen_script = Path("scripts/generate_bonds.py").resolve()
        subprocess.run(
            [
                sys.executable,
                str(gen_script),
                "--count",
                "1000",
                "--seed",
                "1",
                "--output",
                str(base_in),
            ],
            check=True,
        )
        lines = base_in.read_text(encoding="utf-8").splitlines()
        bad_mid = (
            '{"id":"BAD-MID","term_sheet":{"issue_date":"2023-02-30","maturity_date":"2026-01-15",'
            '"coupon_rate":"0.05","frequency":"SEMI","day_count":"THIRTY_360_US",'
            '"bdc":"UNADJUSTED","eom":false,"stub_type":"SHORT_FIRST","face_value":"100"},'
            '"market":{"settlement_date":"2024-01-15","yield_rate":"0.05","compounding":"SEMI_ANNUAL"}}'
        )
        price_q = (
            '{"id":"PQ-MID","term_sheet":{"issue_date":"2020-01-15","maturity_date":"2025-01-15",'
            '"coupon_rate":"0.06","frequency":"SEMI","day_count":"THIRTY_360_US",'
            '"bdc":"UNADJUSTED","eom":false,"stub_type":"SHORT_FIRST","face_value":"100"},'
            '"market":{"settlement_date":"2021-03-19","clean_price":"101.25","compounding":"SEMI_ANNUAL"}}'
        )
        lines.insert(200, price_q)
        lines.insert(500, bad_mid)
        mixed_in = tmp_path / "mixed_1002.jsonl"
        mixed_in.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # 137 does not divide 1002; tests exact chunking, order, and 1-based line numbers
        for engine in ("reference", "fast"):
            outputs: list[bytes] = []
            for workers in (1, 2, 3):
                out_p = tmp_path / f"{engine}_w{workers}.jsonl"
                res = _run_cli(
                    [
                        "--input",
                        str(mixed_in),
                        "--output",
                        str(out_p),
                        "--engine",
                        engine,
                        "--chunk-size",
                        "137",
                        "--workers",
                        str(workers),
                    ]
                )
                assert res.returncode == EXIT_RECORD_ERRORS
                assert "records_read=1002 ok=1001 errors=1" in res.stderr
                outputs.append(out_p.read_bytes())

            assert outputs[0] == outputs[1] == outputs[2]
            parsed = [json.loads(ln) for ln in outputs[0].decode("utf-8").splitlines()]
            assert len(parsed) == 1002
            assert parsed[500]["id"] == "BAD-MID"
            assert parsed[500]["line"] == 501
            assert parsed[500]["status"] == "error"

    def test_worker_failure_exits_one_without_hanging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sample = Path("data/sample_bonds.jsonl").resolve()
        out_p = tmp_path / "crash_out.jsonl"
        monkeypatch.setattr("yubi_bond.cli.process_raw_chunk_for_worker", _poisoned_worker_crash)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1) as watchdog:
            fut = watchdog.submit(
                cli_main,
                [
                    "--input",
                    str(sample),
                    "--output",
                    str(out_p),
                    "--engine",
                    "fast",
                    "--chunk-size",
                    "5",
                    "--workers",
                    "2",
                ],
            )
            rc = fut.result(timeout=20)
        elapsed = time.perf_counter() - t0
        assert rc == EXIT_FATAL_IO
        assert elapsed < 20.0
