"""Separated benchmarking and deterministic synthetic portfolio subpackage.

Unlike core ``yubi_bond`` pricing, schedule, day-count, and I/O modules, modules
in this subpackage are explicitly permitted to use fixed-seed ``random.Random``
instances and wall-clock timing (``time.perf_counter``) for benchmarking and
demo orchestration. Core library modules must never import this subpackage;
``cli.py`` imports it lazily only for ``--benchmark`` and ``--demo``.
"""

from __future__ import annotations

__all__ = ["generator", "harness"]
