"""Deterministic synthetic JSONL bond portfolio generator for benchmarks.

Uses ``random.Random(seed)`` exclusively inside this offline helper (core
pricing modules never import ``random`` or read wall-clock time). Identical
``--count``, ``--seed``, and ``--price-quoted-fraction`` arguments produce
byte-identical UTF-8 JSONL output. When ``--price-quoted-fraction 0.0``
(default), zero extra PRNG draws occur, preserving exact legacy outputs.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from yubi_bond.errors import BondEngineError
from yubi_bond.models import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    StubType,
    TermSheet,
    YieldCompounding,
)
from yubi_bond.numerics import quantize_for_output
from yubi_bond.pricing import price_from_yield

_DAY_COUNTS = (
    "ACT_360",
    "ACT_365F",
    "THIRTY_360_US",
    "THIRTY_E_360",
    "THIRTY_E_360_ISDA",
    "ACT_ACT_ISDA",
    "ACT_ACT_ICMA",
)
_FREQUENCIES = ("ANNUAL", "SEMI", "QUARTERLY", "MONTHLY", "ZERO")
_BDCS = ("UNADJUSTED", "FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING")
_STUBS = ("SHORT_FIRST", "LONG_FIRST", "SHORT_LAST", "LONG_LAST")
_COMPOUNDINGS = (
    "PERIODIC",
    "ANNUAL",
    "SEMI_ANNUAL",
    "QUARTERLY",
    "MONTHLY",
    "CONTINUOUS",
)
_CLEAN_QUOTE_QUANTUM = Decimal("0.00000001")


def build_synthetic_record(
    idx: int,
    rng: random.Random,
    *,
    price_quoted_fraction: float = 0.0,
    pq_rng: random.Random | None = None,
) -> dict[str, Any]:
    """Generate a single valid JSON-serializable bond record."""
    issue_year = rng.randint(2018, 2025)
    issue_month = rng.randint(1, 12)
    issue_day = rng.randint(1, 28)
    issue_date = date(issue_year, issue_month, issue_day)

    tenor_days = rng.randint(365, 365 * 20)
    maturity_date = issue_date + timedelta(days=tenor_days)

    freq = rng.choice(_FREQUENCIES)
    coupon_bps = 0 if freq == "ZERO" else rng.randint(50, 950)
    coupon_str = "0" if coupon_bps == 0 else f"{coupon_bps / 10000:.4f}"

    sett_offset = rng.randint(0, tenor_days - 2)
    settlement_date = issue_date + timedelta(days=sett_offset)

    comp = rng.choice(_COMPOUNDINGS)
    yield_bps = rng.randint(-50, 1200)
    yield_str = f"{yield_bps / 10000:.4f}"
    market: dict[str, Any] = {
        "settlement_date": settlement_date.isoformat(),
        "yield_rate": yield_str,
        "compounding": comp,
    }

    dc_name = rng.choice(_DAY_COUNTS)
    bdc_name = rng.choice(_BDCS)
    eom_flag = rng.choice((False, True))
    stub_name = rng.choice(_STUBS)

    record: dict[str, Any] = {
        "id": f"SYN-{idx:06d}",
        "term_sheet": {
            "issue_date": issue_date.isoformat(),
            "maturity_date": maturity_date.isoformat(),
            "coupon_rate": coupon_str,
            "frequency": freq,
            "day_count": dc_name,
            "bdc": bdc_name,
            "eom": eom_flag,
            "stub_type": stub_name,
            "face_value": "100",
        },
        "market": market,
    }

    if rng.random() < 0.25:
        eps_tenths = rng.randint(5, 30)
        shift_bps = rng.randint(-50, 50)
        record["demand"] = {
            "elasticity": f"-{eps_tenths / 10:.1f}",
            "yield_shift": f"{shift_bps / 10000:.4f}",
        }

    quote_selector = pq_rng if pq_rng is not None else rng
    if price_quoted_fraction > 0.0 and quote_selector.random() < price_quoted_fraction:
        ts = TermSheet(
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=Decimal(coupon_str),
            frequency=Frequency[freq],
            day_count=DayCount[dc_name],
            bdc=BusinessDayConvention[bdc_name],
            eom=eom_flag,
            stub_type=StubType[stub_name],
            face_value=Decimal("100"),
        )
        # Ensure clean price is strictly positive; market yields >= -0.005 guarantee solvency.
        try:
            res = price_from_yield(
                ts,
                settlement_date,
                Decimal(yield_str),
                YieldCompounding[comp],
            )
        except BondEngineError:
            res = None
        if res is not None:
            q_clean = quantize_for_output(res.clean_price, _CLEAN_QUOTE_QUANTUM)
            if q_clean > Decimal("0"):
                del market["yield_rate"]
                market["clean_price"] = format(q_clean, "f")

    return record


def generate_jsonl(
    count: int,
    seed: int,
    dest: Path | None,
    *,
    price_quoted_fraction: float = 0.0,
) -> None:
    """Write ``count`` synthetic bond records deterministically to ``dest`` or stdout."""
    rng = random.Random(seed)
    pq_rng = random.Random(seed + 1_000_003) if price_quoted_fraction > 0.0 else None
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8", newline="\n") as fh:
            for idx in range(count):
                line = json.dumps(
                    build_synthetic_record(
                        idx,
                        rng,
                        price_quoted_fraction=price_quoted_fraction,
                        pq_rng=pq_rng,
                    ),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                fh.write(line + "\n")
    else:
        for idx in range(count):
            line = json.dumps(
                build_synthetic_record(
                    idx,
                    rng,
                    price_quoted_fraction=price_quoted_fraction,
                    pq_rng=pq_rng,
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            sys.stdout.write(line + "\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for deterministic synthetic JSONL generation."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic bond portfolios in JSONL format."
    )
    parser.add_argument("--count", type=int, required=True, help="Number of records.")
    parser.add_argument("--seed", type=int, required=True, help="Deterministic PRNG seed.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSONL file path (defaults to stdout).",
    )
    parser.add_argument(
        "--price-quoted-fraction",
        type=float,
        default=0.0,
        help="Fraction of records in [0.0, 1.0] quoted by clean_price (default: 0.0).",
    )
    args = parser.parse_args(argv)
    if args.count < 0:
        print("Error: --count must be >= 0", file=sys.stderr)
        return 2
    if not (0.0 <= args.price_quoted_fraction <= 1.0):
        print("Error: --price-quoted-fraction must be in [0.0, 1.0]", file=sys.stderr)
        return 2

    out_path = Path(args.output) if args.output is not None else None
    generate_jsonl(
        args.count,
        args.seed,
        out_path,
        price_quoted_fraction=args.price_quoted_fraction,
    )
    return 0
