"""Default-suite tests for ``scripts/check_submission.py`` and Makefile targets."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "check_submission.py"


def test_check_submission_passes_draft_mode_on_repo_submission() -> None:
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), str(_REPO_ROOT / "SUBMISSION.md")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "OK [draft]:" in proc.stdout


def test_check_submission_final_mode_rejects_todos_and_accepts_complete(
    tmp_path: Path,
) -> None:
    sections = [
        "## 1. Problem Definition",
        "Body 1.",
        "## 2. Solution Approach with usecase",
        "Body 2.",
        "## 3. User Interface Design wherever applicable",
        "Body 3.",
        "## 4. System Architecture & Technical Approach",
        "Body 4.",
        "## 5. Invariants, Concurrency & Edge Conditions",
        "Body 5.",
        "## 6. Empirical Benchmarks & Performance Metrics",
        "Body 6.",
        "## 7. Trade-Off Analysis & Scalability Limits",
        "Body 7.",
        "## 8. AI Assistance Audit Log (Mandatory)",
        "Body 8.",
    ]

    draft = tmp_path / "SUBMISSION_DRAFT.md"
    draft.write_text(
        "\n".join(
            [
                "Submission Header: Problem 1 - High-Precision Bond Pricing Engine",
                "Candidate Name: Jane Doe",
                "Institution & Roll Identifier: Example Institute | 2026CS001",
                "GitHub Repository Link: https://github.com/example/yubi_bond",
                "Target Commit Hash: <SHA_TODO>",
                "",
                *sections,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_todo = subprocess.run(
        [sys.executable, str(_SCRIPT), "--final", str(draft)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_todo.returncode == 1
    assert "_TODO>" in proc_todo.stderr

    complete = tmp_path / "SUBMISSION.md"
    complete.write_text(
        "\n".join(
            [
                "Submission Header: Problem 1 - High-Precision Bond Pricing Engine",
                "Candidate Name: Jane Doe",
                "Institution & Roll Identifier: Example Institute | 2026CS001",
                "GitHub Repository Link: https://github.com/example/yubi_bond",
                "Target Commit Hash: d4473ff42bc2c895d2e5f2f0a8e07a59560f6cfb",
                "",
                *sections,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [sys.executable, str(_SCRIPT), "--final", str(complete)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"stdout:\n{proc_ok.stdout}\nstderr:\n{proc_ok.stderr}"
    assert "OK [final]:" in proc_ok.stdout


def test_makefile_includes_submission_and_bench_targets() -> None:
    mk = (_REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    for target in ("bench-quick:", "check-submission:", "check-submission-final:"):
        assert target in mk
