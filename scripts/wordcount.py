"""Check that SUBMISSION.md stays within the 800-word limit."""

from __future__ import annotations

import sys
from pathlib import Path

MAX_WORDS = 800


def count_words(path: Path) -> int:
    """Count whitespace-delimited words in ``path``."""
    text = path.read_text(encoding="utf-8")
    return len(text.split())


def main(argv: list[str] | None = None) -> int:
    """Validate word count against ``MAX_WORDS``."""
    args = argv if argv is not None else sys.argv[1:]
    target = Path(args[0]) if args else Path("SUBMISSION.md")
    if not target.is_file():
        print(f"Error: file not found: {target}", file=sys.stderr)
        return 1

    words = count_words(target)
    print(f"{target}: {words}/{MAX_WORDS} words")
    if words > MAX_WORDS:
        print(
            f"Error: {target} exceeds {MAX_WORDS}-word limit ({words} words).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
