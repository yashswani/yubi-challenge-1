"""Static validation of Dockerfile, .dockerignore, Makefile, and package boundaries."""

from __future__ import annotations

import ast
import fnmatch
import json
import shlex
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_dockerignore(path: Path) -> list[tuple[bool, bool, str]]:
    """Parse ``.dockerignore`` rules into ``(negated, dir_only, pattern)`` tuples.

    Scope and documented limits:
    - Strips trailing ``\\r``/whitespace, ignores blank lines and ``#`` comments.
    - Supports trailing ``/`` (directory prefix match), leading ``/`` anchoring,
      ``!`` negation rules evaluated top-to-bottom (last match wins), and shell
      wildcards ``*``, ``?``, ``[...]`` via :func:`fnmatch.fnmatchcase`.
    - Does not implement double-star ``**`` multi-level recursive glob semantics
      or backslash-escaped literal spaces/hashes.
    """
    rules: list[tuple[bool, bool, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        if neg:
            line = line[1:].strip()
        dir_only = line.endswith("/")
        pat = line.strip("/")
        if pat:
            rules.append((neg, dir_only, pat))
    return rules


def _is_dockerignored(rel_posix: str, is_dir: bool, rules: list[tuple[bool, bool, str]]) -> bool:
    """Return True if ``rel_posix`` matches active ``.dockerignore`` rules."""
    parts = rel_posix.split("/")
    ignored = False
    for neg, dir_only, pat in rules:
        if "/" in pat:
            matched = fnmatch.fnmatchcase(rel_posix, pat) or any(
                fnmatch.fnmatchcase("/".join(parts[:i]), pat) for i in range(1, len(parts))
            )
        else:
            # Unanchored single-segment pattern can match directory ancestor or basename
            if dir_only:
                matched = any(fnmatch.fnmatchcase(seg, pat) for seg in parts[:-1]) or (
                    is_dir and fnmatch.fnmatchcase(parts[-1], pat)
                )
            else:
                matched = any(fnmatch.fnmatchcase(seg, pat) for seg in parts)
        if matched:
            ignored = not neg
    return ignored


def _parse_dockerfile_instructions(path: Path) -> list[tuple[str, str]]:
    """Collapse line continuations and return ``(INSTRUCTION, args)`` pairs."""
    logical_lines: list[str] = []
    buf = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            buf += stripped
            if buf.strip():
                logical_lines.append(buf.strip())
            buf = ""
    if buf.strip():
        logical_lines.append(buf.strip())

    instructions: list[tuple[str, str]] = []
    for line in logical_lines:
        parts = line.split(None, 1)
        instr = parts[0].upper()
        rest = parts[1] if len(parts) > 1 else ""
        instructions.append((instr, rest))
    return instructions


def test_dockerfile_copy_sources_not_ignored_and_best_practices() -> None:
    dockerfile = _REPO_ROOT / "Dockerfile"
    dockerignore = _REPO_ROOT / ".dockerignore"
    makefile = _REPO_ROOT / "Makefile"

    # Zero CRLF across build/packaging files
    for p in (dockerfile, dockerignore, makefile):
        assert b"\r\n" not in p.read_bytes(), f"CRLF detected in {p.name}"

    rules = _parse_dockerignore(dockerignore)
    instructions = _parse_dockerfile_instructions(dockerfile)

    from_images = [args for instr, args in instructions if instr == "FROM"]
    assert len(from_images) == 1
    base = from_images[0].split()[0]
    assert ":" in base and not base.endswith(":latest")

    # Lock files copied before dependency install step
    copy_lock_idx = next(
        i
        for i, (instr, args) in enumerate(instructions)
        if instr == "COPY" and "pyproject.toml" in args and "uv.lock" in args
    )
    uv_sync_idx = next(
        i
        for i, (instr, args) in enumerate(instructions)
        if instr == "RUN" and "uv sync" in args and "--frozen" in args
    )
    assert copy_lock_idx < uv_sync_idx

    # Validate every COPY source exists in repo and is NOT excluded by .dockerignore
    for instr, args in instructions:
        if instr != "COPY":
            continue
        tokens = [t for t in shlex.split(args) if not t.startswith("--")]
        assert len(tokens) >= 2
        sources = tokens[:-1]
        for src in sources:
            clean_src = src.rstrip("/").lstrip("./")
            target = _REPO_ROOT / clean_src
            assert target.exists(), f"Missing Dockerfile COPY source: {clean_src}"
            assert not _is_dockerignored(clean_src, target.is_dir(), rules), (
                f"Dockerfile COPY source {clean_src!r} is excluded by .dockerignore"
            )
            if target.is_dir():
                included = [
                    child
                    for child in target.rglob("*")
                    if not _is_dockerignored(
                        child.relative_to(_REPO_ROOT).as_posix(), child.is_dir(), rules
                    )
                ]
                assert included, f"All files under {clean_src!r} were excluded by .dockerignore"

    # Non-root user check
    users = [args for instr, args in instructions if instr == "USER"]
    assert users and users[-1].lower() not in ("root", "0")

    # Exec-form ENTRYPOINT + CMD check
    entrypoints = [args for instr, args in instructions if instr == "ENTRYPOINT"]
    assert len(entrypoints) == 1
    parsed_ep = json.loads(entrypoints[0])
    assert isinstance(parsed_ep, list)
    assert parsed_ep == ["python", "-m", "yubi_bond"]

    cmds = [args for instr, args in instructions if instr == "CMD"]
    assert len(cmds) == 1
    parsed_cmd = json.loads(cmds[0])
    assert isinstance(parsed_cmd, list)
    assert parsed_cmd == ["--demo"]


def test_core_modules_do_not_import_bench_or_random_or_time() -> None:
    """Ensure core library modules keep strict determinism without bench/random/time."""
    pkg_dir = _REPO_ROOT / "src" / "yubi_bond"
    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        # cli.py is allowed time and lazy (function-scoped) yubi_bond.bench imports
        if py_file.name == "cli.py":
            for stmt in tree.body:
                if isinstance(stmt, ast.Import):
                    assert all(not a.name.startswith("yubi_bond.bench") for a in stmt.names)
                elif isinstance(stmt, ast.ImportFrom):
                    mod = stmt.module or ""
                    assert not mod.startswith("yubi_bond.bench")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "random"
                    assert not alias.name.startswith("yubi_bond.bench")
                    assert alias.name != "time"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("random")
                assert not mod.startswith("yubi_bond.bench")
                assert mod != "time"
