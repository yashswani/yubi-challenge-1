"""Validate SUBMISSION.md structure, word budget, and optional final readiness."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MAX_WORDS = 800

EXPECTED_HEADER_KEYS: tuple[str, ...] = (
    "Submission Header",
    "Candidate Name",
    "Institution & Roll Identifier",
    "GitHub Repository Link",
    "Target Commit Hash",
)

EXPECTED_SECTION_TITLES: tuple[str, ...] = (
    "## 1. Problem Definition",
    "## 2. Solution Approach with usecase",
    "## 3. User Interface Design wherever applicable",
    "## 4. System Architecture & Technical Approach",
    "## 5. Invariants, Concurrency & Edge Conditions",
    "## 6. Empirical Benchmarks & Performance Metrics",
    "## 7. Trade-Off Analysis & Scalability Limits",
    "## 8. AI Assistance Audit Log (Mandatory)",
)

_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_TODO_RE = re.compile(r"<[^>\s]*_TODO>")


def validate_submission(path: Path, *, final: bool = False) -> tuple[bool, int, list[str]]:
    """Return ``(ok, word_count, errors)`` validating ``path`` against the PDF template."""
    errors: list[str] = []
    if not path.is_file():
        return False, 0, [f"File not found: {path}"]

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    word_count = len(text.split())

    header_values: dict[str, str] = {}
    if len(lines) < len(EXPECTED_HEADER_KEYS):
        errors.append(
            f"Expected at least {len(EXPECTED_HEADER_KEYS)} header lines, found {len(lines)}"
        )
    else:
        for idx, expected_key in enumerate(EXPECTED_HEADER_KEYS):
            line = lines[idx]
            prefix = f"{expected_key}:"
            if not line.startswith(prefix):
                errors.append(
                    f"Header line {idx + 1} must start with {prefix!r}, got {line!r}"
                )
            else:
                val = line[len(prefix) :].strip()
                header_values[expected_key] = val
                if not val:
                    errors.append(f"Header key {expected_key!r} has an empty value")

    section_titles = [ln for ln in lines if ln.startswith("## ")]
    if tuple(section_titles) != EXPECTED_SECTION_TITLES:
        errors.append(
            "Section titles mismatch.\n"
            f"  expected: {list(EXPECTED_SECTION_TITLES)}\n"
            f"  found:    {section_titles}"
        )

    if word_count > MAX_WORDS:
        errors.append(f"Word count {word_count} exceeds limit of {MAX_WORDS} words")

    if final:
        todos = sorted(set(_TODO_RE.findall(text)))
        if todos:
            errors.append(f"Unfilled TODO placeholders in --final mode: {todos}")
        sha = header_values.get("Target Commit Hash", "")
        if not _HEX_SHA_RE.fullmatch(sha):
            errors.append(
                "Target Commit Hash must be 7 to 40 hex characters in --final mode, "
                f"got {sha!r}"
            )

    return not errors, word_count, errors


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for submission template and final-readiness validation."""
    parser = argparse.ArgumentParser(
        description="Validate SUBMISSION.md against challenge PDF requirements."
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Reject _TODO> placeholders and require a 7-40 hex Target Commit Hash.",
    )
    parser.add_argument(
        "path",
        nargs="?",
        default="SUBMISSION.md",
        help="Path to submission markdown file (default: SUBMISSION.md).",
    )
    args = parser.parse_args(argv)
    target = Path(args.path)
    ok, word_count, errors = validate_submission(target, final=args.final)
    mode = "final" if args.final else "draft"
    if ok:
        print(f"OK [{mode}]: {target} ({word_count}/{MAX_WORDS} words)")
        return 0
    print(
        f"FAIL [{mode}]: {target} ({word_count}/{MAX_WORDS} words)",
        file=sys.stderr,
    )
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
