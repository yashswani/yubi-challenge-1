"""Cross-platform, Linux/cgroup compatibility, output hygiene, and budget truncation tests."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from yubi_bond import cli
from yubi_bond.bench import harness as bench_mod
from yubi_bond.bench.generator import generate_jsonl
from yubi_bond.cli import EXIT_OK
from yubi_bond.cli import main as cli_main


def test_effective_cpu_count_affinity_and_cgroups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v2 = tmp_path / "cpu.max"
    v1_q = tmp_path / "cpu.cfs_quota_us"
    v1_p = tmp_path / "cpu.cfs_period_us"

    # Simulated Linux with sched_getaffinity -> 8 CPUs, no cgroup limits
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)), raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    assert (
        cli.effective_cpu_count(
            cgroup_v2_path=v2, cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p
        )
        == 8
    )

    # Platform without sched_getaffinity falls back to os.cpu_count()
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert (
        cli.effective_cpu_count(
            cgroup_v2_path=v2, cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p
        )
        == 16
    )

    # cgroup v2 quota 200000 / 100000 -> cap 2
    v2.write_text("200000 100000\n", encoding="utf-8", newline="\n")
    assert (
        cli.effective_cpu_count(
            cgroup_v2_path=v2, cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p
        )
        == 2
    )

    # cgroup v2 sub-1 core quota (0.5 CPU) -> floor 1
    v2.write_text("50000 100000\n", encoding="utf-8", newline="\n")
    assert (
        cli.effective_cpu_count(
            cgroup_v2_path=v2, cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p
        )
        == 1
    )

    # cgroup v2 unlimited ("max"), absent affinity -> 16
    v2.write_text("max 100000\n", encoding="utf-8", newline="\n")
    assert (
        cli.effective_cpu_count(
            cgroup_v2_path=v2, cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p
        )
        == 16
    )

    # cgroup v1 fallback when v2 is absent: quota 300000 / 100000 -> cap 3
    v2.unlink()
    v1_q.write_text("300000\n", encoding="utf-8", newline="\n")
    v1_p.write_text("100000\n", encoding="utf-8", newline="\n")
    assert (
        cli.effective_cpu_count(
            cgroup_v2_path=v2, cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p
        )
        == 3
    )

    # cgroup v1 -1 unlimited
    v1_q.write_text("-1\n", encoding="utf-8", newline="\n")
    assert (
        cli.effective_cpu_count(
            cgroup_v2_path=v2, cgroup_v1_quota_path=v1_q, cgroup_v1_period_path=v1_p
        )
        == 16
    )


def test_cli_workers_zero_uses_effective_cpu_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_workers: list[int] = []
    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    in_path.write_text(
        '{"id":"W0","term_sheet":{"issue_date":"2020-01-15","maturity_date":"2022-01-15",'
        '"coupon_rate":"0.05","frequency":"ANNUAL","day_count":"ACT_365F",'
        '"bdc":"UNADJUSTED","eom":false,"stub_type":"SHORT_FIRST","face_value":"100"},'
        '"market":{"settlement_date":"2020-01-15","yield_rate":"0.05",'
        '"compounding":"ANNUAL"}}\n',
        encoding="utf-8",
        newline="\n",
    )

    def _fake_parallel(
        *args: object,
        workers: int,
        **kwargs: object,
    ) -> tuple[str, int, int, int, int, dict[str, int]]:
        captured_workers.append(workers)
        out_path.write_text('{"id":"W0","status":"ok"}\n', encoding="utf-8", newline="\n")
        return ("0" * 64, 1, 1, 0, 0, {})

    monkeypatch.setattr(cli, "effective_cpu_count", lambda: 3)
    monkeypatch.setattr(cli, "_write_parallel_ordered", _fake_parallel)
    assert cli_main(["--input", str(in_path), "--output", str(out_path), "--workers", "0"]) == 0
    assert captured_workers == [3]


def test_linux_simulation_never_touches_ctypes_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate sys.platform == 'linux' without sched_getaffinity and block ctypes imports."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setitem(sys.modules, "ctypes", None)  # type: ignore[arg-type]

    # _get_process_rss_bytes, _detect_physical_cores, and capture_environment must succeed
    rss = bench_mod._get_process_rss_bytes()
    assert rss is None or rss > 0
    phys = bench_mod._detect_physical_cores()
    assert isinstance(phys, int) and phys >= 1
    env = bench_mod.capture_environment()
    assert env["cpu_count"] >= 1
    assert env["physical_cores"] >= 1


def test_outputs_contain_no_cr_bytes_across_generators_and_engines(tmp_path: Path) -> None:
    in_path = tmp_path / "gen.jsonl"
    generate_jsonl(10, 1, in_path, price_quoted_fraction=0.2)
    assert b"\r" not in in_path.read_bytes()

    for mode in ("reference", "fast", "verified"):
        out_path = tmp_path / f"out_{mode}.jsonl"
        rc = cli_main(["--input", str(in_path), "--output", str(out_path), "--engine", mode])
        assert rc == EXIT_OK
        assert b"\r" not in out_path.read_bytes()


def test_demo_readonly_cwd_uses_tempdir_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate read-only project root: --demo writes outputs into tempdir fallback cleanly."""
    ro_root = tmp_path / "ro_repo"
    (ro_root / "data").mkdir(parents=True)
    sample_src = Path(__file__).resolve().parents[1] / "data" / "sample_bonds.jsonl"
    (ro_root / "data" / "sample_bonds.jsonl").write_bytes(sample_src.read_bytes())

    real_probe = bench_mod.run_benchmark

    orig_mkdir = Path.mkdir

    def _deny_out_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        if self.parent == ro_root and self.name == "out":
            raise PermissionError("simulated read-only filesystem")
        orig_mkdir(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "mkdir", _deny_out_mkdir)
    monkeypatch.setattr(cli, "_find_data_root", lambda: ro_root)
    monkeypatch.setenv("YUBI_DEMO_BUDGET_S", "0.05")
    monkeypatch.setattr(bench_mod, "run_benchmark", real_probe)

    rc = cli_main(["--demo"])
    assert rc == EXIT_OK
    assert not (ro_root / "out").exists()


def test_demo_tiny_budget_truncates_gracefully_and_exits_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("YUBI_DEMO_BUDGET_S", "0.05")
    monkeypatch.setattr(
        cli,
        "_writable_output_path",
        lambda _root, _rel, fallback_name: tmp_path / fallback_name,
    )
    rc = cli_main(["--demo"])
    assert rc == EXIT_OK
    captured = capsys.readouterr()
    assert "truncated" in (captured.out + captured.err).lower()

    report_path = tmp_path / "yubi_demo_benchmark_report.json"
    assert report_path.is_file()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["truncated_by_budget"] is True
    assert data["truncated_workloads"]
    assert data["gates_passed"] is True
    for wk in data["truncated_workloads"]:
        assert data["workloads"][wk]["status"] == "truncated by budget"
