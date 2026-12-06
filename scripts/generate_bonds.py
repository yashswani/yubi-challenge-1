"""Thin CLI wrapper around :mod:`yubi_bond.bench.generator`."""

from __future__ import annotations

from yubi_bond.bench.generator import build_synthetic_record, generate_jsonl, main

__all__ = ["build_synthetic_record", "generate_jsonl", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
