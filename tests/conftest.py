"""Shared pytest fixtures, Hypothesis CI profile, and ambient-context guards."""

from __future__ import annotations

from collections.abc import Callable
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, ROUND_UP, Context, localcontext
from typing import Any, Final

from hypothesis import settings

# Register a deterministic Hypothesis profile for reproducible CI runs:
# - derandomize=True ensures identical example sequences across runs/machines.
# - deadline=None avoids timing flakiness on slower CI hosts under 50-digit Decimal math.
# - max_examples=75 keeps the full test suite well under 60 seconds.
# - print_blob=True outputs minimal reproduction blobs on any failure.
settings.register_profile(
    "ci_reproducible",
    derandomize=True,
    deadline=None,
    max_examples=75,
    print_blob=True,
)
settings.load_profile("ci_reproducible")

AMBIENT_CONTEXTS: Final[tuple[Context, ...]] = (
    Context(prec=28, rounding=ROUND_HALF_EVEN),
    Context(prec=5, rounding=ROUND_DOWN),
    Context(prec=100, rounding=ROUND_UP),
)


def assert_ambient_context_invariant(
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Assert ``fn(*args, **kwargs)`` produces bit-identical output under 3 ambient contexts."""
    results = []
    for ctx in AMBIENT_CONTEXTS:
        with localcontext(ctx):
            results.append(fn(*args, **kwargs))
    assert results[0] == results[1] == results[2]
    return results[0]
