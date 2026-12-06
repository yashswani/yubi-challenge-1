"""Adversarial end-to-end ingestion fuzzing, extreme inputs, and latency cap tests."""

from __future__ import annotations

import json
import random
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from yubi_bond.cli import EXIT_OK, EXIT_RECORD_ERRORS
from yubi_bond.cli import main as cli_main
from yubi_bond.engine import evaluate_record, process_raw_chunk_for_worker, run_batch
from yubi_bond.errors import BondEngineError, InvalidTermSheetError, SolverConvergenceError
from yubi_bond.io import BondRecord, DemandSpec
from yubi_bond.models import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    MarketData,
    StubType,
    TermSheet,
    YieldCompounding,
)
from yubi_bond.pricing import price_from_market_data


def _base_valid_dicts() -> list[dict[str, object]]:
    return [
        {
            "id": "ADV-Y",
            "term_sheet": {
                "issue_date": "2020-01-15",
                "maturity_date": "2025-01-15",
                "coupon_rate": "0.06",
                "frequency": "SEMI",
                "day_count": "THIRTY_360_US",
                "bdc": "UNADJUSTED",
                "eom": False,
                "stub_type": "SHORT_FIRST",
                "face_value": "100",
            },
            "market": {
                "settlement_date": "2021-03-19",
                "yield_rate": "0.05",
                "compounding": "SEMI_ANNUAL",
            },
        },
        {
            "id": "ADV-PD",
            "term_sheet": {
                "issue_date": "2020-01-15",
                "maturity_date": "2025-01-15",
                "coupon_rate": "0.06",
                "frequency": "SEMI",
                "day_count": "ACT_ACT_ICMA",
                "bdc": "MODIFIED_FOLLOWING",
                "eom": False,
                "stub_type": "SHORT_FIRST",
                "face_value": "100",
            },
            "market": {
                "settlement_date": "2021-03-19",
                "clean_price": "102.50",
                "compounding": "SEMI_ANNUAL",
            },
            "demand": {
                "elasticity": "-1.5",
                "yield_shift": "0.005",
            },
        },
    ]


def _mutate_record_bytes(rng: random.Random, idx: int, base: dict[str, object]) -> bytes:
    """Apply one deterministic adversarial byte-level mutation to a valid JSON line."""
    raw_obj = json.loads(json.dumps(base))
    kind = idx % 14
    eol = b"\r\n" if (idx % 2 == 0) else b"\n"

    if kind == 0:
        # Delete a required field
        section = rng.choice(["top", "term_sheet", "market"])
        if section == "top":
            raw_obj.pop(rng.choice(["id", "term_sheet", "market"]), None)
        elif section == "term_sheet":
            raw_obj["term_sheet"].pop(rng.choice(["coupon_rate", "frequency", "day_count"]))
        else:
            raw_obj["market"].pop(rng.choice(["settlement_date", "compounding"]))
        return json.dumps(raw_obj).encode("utf-8") + eol
    if kind == 1:
        # Duplicate JSON key
        line = json.dumps(raw_obj)
        return line[:-1].encode("utf-8") + b',"id":"DUP"}' + eol
    if kind == 2:
        # Type corruption
        raw_obj["term_sheet"]["eom"] = rng.choice(["yes", 1, None, []])
        raw_obj["market"]["yield_rate"] = rng.choice([True, False, [], {}, None])
        return json.dumps(raw_obj).encode("utf-8") + eol
    if kind == 3:
        # Non-standard constants / overflowing exponent
        token = rng.choice(["NaN", "Infinity", "-Infinity", "1e999", "1e-99999"])
        return json.dumps(raw_obj).replace('"0.06"', token, 1).encode("utf-8") + eol
    if kind == 4:
        # Huge string / unknown field
        raw_obj["id"] = "X" * 20000
        return json.dumps(raw_obj).encode("utf-8") + eol
    if kind == 5:
        # Raw NUL byte
        return json.dumps(raw_obj).encode("utf-8") + b"\x00" + eol
    if kind == 6:
        # Invalid UTF-8 bytes
        return b'{"id":"\xff\xfe\x80","bad":true}' + eol
    if kind == 7:
        # Lone UTF-16 surrogates in key and value
        choice = rng.choice(
            [
                b'{"id":"SUR-\\ud800","a":1}',
                b'{"\\udfff":1,"id":"SUR2"}',
                b'{"id":"DUP","id":"SUR-\\ud800"}',
                b'{"id":"OK","extra_\\ud83d":1}',
            ]
        )
        return choice + eol
    if kind == 8:
        # Deeply nested JSON (> recursion limit 1000)
        depth = 1200
        return (b'{"a":' * depth) + b"1" + (b"}" * depth) + eol
    if kind == 9:
        # Truncated JSON line
        text = json.dumps(raw_obj)
        return text[: len(text) // 2].encode("utf-8") + eol
    if kind == 10:
        # Concatenated JSON objects on one line
        s = json.dumps(raw_obj).encode("utf-8")
        return s + s + eol
    if kind == 11:
        # Invalid date or calendar/domain extremes
        raw_obj["term_sheet"]["issue_date"] = rng.choice(["2023-02-29", "2023-13-01", 20230101])
        return json.dumps(raw_obj).encode("utf-8") + eol
    if kind == 12:
        # Invalid demand elasticity or huge magnitude
        raw_obj["demand"] = {"elasticity": rng.choice(["0", "1.5", "NaN"]), "yield_shift": "0.1"}
        return json.dumps(raw_obj).encode("utf-8") + eol
    # Non-dict JSON root
    return rng.choice([b"[1,2,3]", b'"just a string"', b"42", b"true", b"null"]) + eol


@pytest.mark.slow
class TestAdversarialIngestion:
    def test_2000_mutations_plus_5mb_line_zero_internal_errors(self, tmp_path: Path) -> None:
        """2,000 mutated JSONL lines + a 5 MB line + blank lines must never crash
        the CLI, emit tracebacks, or produce any InternalError.
        """
        rng = random.Random(2026)
        bases = _base_valid_dicts()
        payload_chunks: list[bytes] = []
        expected_nonblank = 0

        for idx in range(2000):
            if idx % 200 == 0:
                # Sprinkle blank lines (CRLF, spaces, tabs) that must be skipped
                payload_chunks.append(b"   \t \r\n\n")
            if idx == 1000:
                # 5 MiB oversized line (> MAX_LINE_BYTES)
                big_line = b'{"id":"BIG","pad":"' + (b"a" * (5 * 1024 * 1024)) + b'"}\n'
                payload_chunks.append(big_line)
                expected_nonblank += 1
            payload_chunks.append(_mutate_record_bytes(rng, idx, rng.choice(bases)))
            expected_nonblank += 1

        in_path = tmp_path / "adv_2000.jsonl"
        in_path.write_bytes(b"".join(payload_chunks))

        for engine in ("reference", "fast"):
            out_path = tmp_path / f"adv_out_{engine}.jsonl"
            rc = cli_main(["--input", str(in_path), "--output", str(out_path), "--engine", engine])
            assert rc in (EXIT_OK, EXIT_RECORD_ERRORS)
            out_lines = out_path.read_text(encoding="utf-8").splitlines()
            assert len(out_lines) == expected_nonblank
            for line_text in out_lines:
                obj = json.loads(line_text)
                assert obj["status"] == "error"
                assert isinstance(obj["error_type"], str) and obj["error_type"]
                assert obj["error_type"] != "InternalError"

    def test_only_blank_lines_file_produces_empty_output_exit_0(self, tmp_path: Path) -> None:
        blank_in = tmp_path / "blanks.jsonl"
        out_path = tmp_path / "blanks_out.jsonl"
        blank_in.write_bytes(b"\n   \r\n\t\r\n\n")
        for engine in ("reference", "fast"):
            rc = cli_main(["--input", str(blank_in), "--output", str(out_path), "--engine", engine])
            assert rc == EXIT_OK
            assert out_path.read_bytes() == b""


class TestExtremeInputsAndWorkCap:
    def test_extreme_but_valid_and_guard_boundaries(self) -> None:
        """Years 1 & 9999, face 1e17, coupons 1.0 & 1e-30, 1000y guard, domain
        boundaries, clean_price 1e-30 & 1e30, 1d before maturity, Feb 29, and
        all DayCount x Frequency pairs must succeed cleanly or raise a typed error.
        """
        cases: list[tuple[str, TermSheet, MarketData]] = []

        # Year 1 and Year 9999 bonds
        cases.append(
            (
                "year-1",
                TermSheet(
                    date(1, 1, 15),
                    date(6, 1, 15),
                    Decimal("0.05"),
                    Frequency.ANNUAL,
                    DayCount.ACT_365F,
                    BusinessDayConvention.UNADJUSTED,
                    False,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                ),
                MarketData(
                    date(2, 1, 15),
                    yield_rate=Decimal("0.04"),
                    compounding=YieldCompounding.ANNUAL,
                ),
            )
        )
        cases.append(
            (
                "year-9999",
                TermSheet(
                    date(9995, 1, 15),
                    date(9999, 12, 15),
                    Decimal("0.05"),
                    Frequency.ANNUAL,
                    DayCount.ACT_365F,
                    BusinessDayConvention.UNADJUSTED,
                    False,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                ),
                MarketData(
                    date(9996, 1, 15),
                    yield_rate=Decimal("0.04"),
                    compounding=YieldCompounding.ANNUAL,
                ),
            )
        )

        # Face 1e17, coupons 100% & 1e-30, clean_price 1e-30 & 1e30
        ts_std = TermSheet(
            date(2020, 1, 15),
            date(2025, 1, 15),
            Decimal("1.0"),
            Frequency.SEMI,
            DayCount.THIRTY_360_US,
            BusinessDayConvention.UNADJUSTED,
            False,
            StubType.SHORT_FIRST,
            Decimal("1e17"),
        )
        cases.append(
            (
                "face-1e17-cpn-100pct",
                ts_std,
                MarketData(
                    date(2021, 1, 15),
                    yield_rate=Decimal("0.10"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            )
        )
        ts_tiny_cpn = TermSheet(
            date(2020, 1, 15),
            date(2025, 1, 15),
            Decimal("1e-30"),
            Frequency.SEMI,
            DayCount.THIRTY_360_US,
            BusinessDayConvention.UNADJUSTED,
            False,
            StubType.SHORT_FIRST,
            Decimal("100"),
        )
        cases.append(
            (
                "cpn-1e-30",
                ts_tiny_cpn,
                MarketData(
                    date(2021, 1, 15),
                    yield_rate=Decimal("0.05"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            )
        )
        cases.append(
            (
                "cp-1e-30",
                ts_tiny_cpn,
                MarketData(
                    date(2021, 1, 15),
                    clean_price=Decimal("1e-30"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            )
        )
        cases.append(
            (
                "cp-1e30",
                ts_tiny_cpn,
                MarketData(
                    date(2021, 1, 15),
                    clean_price=Decimal("1e30"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            )
        )

        # Yield at domain bound (-2.0) and next to bound (-1.99999999)
        cases.append(
            (
                "y-at-bound",
                ts_tiny_cpn,
                MarketData(
                    date(2021, 1, 15),
                    yield_rate=Decimal("-2.0"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            )
        )
        cases.append(
            (
                "y-near-bound",
                ts_tiny_cpn,
                MarketData(
                    date(2021, 1, 15),
                    yield_rate=Decimal("-1.99999999"),
                    compounding=YieldCompounding.SEMI_ANNUAL,
                ),
            )
        )

        # Settlement 1 day before maturity & on coupon date & leap-day issue
        ts_leap = TermSheet(
            date(2024, 2, 29),
            date(2029, 2, 28),
            Decimal("0.05"),
            Frequency.ANNUAL,
            DayCount.ACT_ACT_ISDA,
            BusinessDayConvention.UNADJUSTED,
            True,
            StubType.SHORT_FIRST,
            Decimal("100"),
        )
        cases.append(
            (
                "sett-1d-mat",
                ts_leap,
                MarketData(
                    date(2029, 2, 27),
                    yield_rate=Decimal("0.05"),
                    compounding=YieldCompounding.ANNUAL,
                ),
            )
        )
        cases.append(
            (
                "sett-on-cpn",
                ts_leap,
                MarketData(
                    date(2025, 2, 28),
                    yield_rate=Decimal("0.05"),
                    compounding=YieldCompounding.ANNUAL,
                ),
            )
        )

        # Every DayCount x every Frequency
        for dc in DayCount:
            for freq in Frequency:
                ts_combo = TermSheet(
                    date(2024, 2, 29),
                    date(2028, 2, 29),
                    Decimal("0") if freq is Frequency.ZERO else Decimal("0.05"),
                    freq,
                    dc,
                    BusinessDayConvention.UNADJUSTED,
                    True,
                    StubType.SHORT_FIRST,
                    Decimal("100"),
                )
                cases.append(
                    (
                        f"combo-{dc.name}-{freq.name}",
                        ts_combo,
                        MarketData(
                            date(2025, 4, 1),
                            yield_rate=Decimal("0.04"),
                            compounding=YieldCompounding.PERIODIC,
                        ),
                    )
                )

        # 1000-year monthly bond (12,000 periods -> rejected by period guard)
        ts_1000y = TermSheet(
            date(2000, 1, 15),
            date(3000, 1, 15),
            Decimal("0.05"),
            Frequency.MONTHLY,
            DayCount.THIRTY_360_US,
            BusinessDayConvention.UNADJUSTED,
            False,
            StubType.SHORT_FIRST,
            Decimal("100"),
        )
        cases.append(
            (
                "1000y-monthly-guard",
                ts_1000y,
                MarketData(
                    date(2020, 1, 15),
                    yield_rate=Decimal("0.05"),
                    compounding=YieldCompounding.MONTHLY,
                ),
            )
        )

        recs = [BondRecord(cid, i + 1, ts, md) for i, (cid, ts, md) in enumerate(cases)]
        for mode in ("reference", "fast"):
            for rec in recs:
                out = list(run_batch([rec], mode=mode))[0]
                assert out.error_type != "InternalError"
                if rec.record_id in ("y-at-bound", "1000y-monthly-guard"):
                    assert out.status == "error"
                    expected_err = (
                        "InvalidTermSheetError"
                        if rec.record_id == "1000y-monthly-guard"
                        else "InvalidMarketDataError"
                    )
                    assert out.error_type == expected_err

        # Also assert 1000-year raises InvalidTermSheetError directly via engine
        res_1000 = evaluate_record(recs[-1])
        assert res_1000.status == "error"
        assert res_1000.error_type == InvalidTermSheetError.__name__

    @pytest.mark.slow
    def test_worst_case_5000_period_work_cap_bounds_latency(self) -> None:
        """5,000-period non-integer solve with extreme price + demand must abort
        deterministically via SolverConvergenceError instead of DoS stall,
        while 5,000-period integer-ICMA solves continue succeeding cleanly.
        """
        ts_isda = TermSheet(
            date(2000, 1, 15),
            date(2416, 9, 15),
            Decimal("0.06"),
            Frequency.MONTHLY,
            DayCount.ACT_ACT_ISDA,
            BusinessDayConvention.MODIFIED_FOLLOWING,
            False,
            StubType.SHORT_FIRST,
            Decimal("100"),
        )
        rec_dos = BondRecord(
            "DOS-5K-ANNUAL",
            1,
            ts_isda,
            MarketData(
                date(2000, 1, 15),
                clean_price=Decimal("10000"),
                compounding=YieldCompounding.ANNUAL,
            ),
            DemandSpec(Decimal("-1.5"), Decimal("0.005")),
        )
        t0 = time.perf_counter()
        out_ref = list(run_batch([rec_dos], mode="reference"))[0]
        dt_ref = time.perf_counter() - t0
        # At least 10x idle ~4.36s bound; deterministic work budget is pinned in error message
        assert dt_ref < 45.0
        assert out_ref.status == "error"
        assert out_ref.error_type == SolverConvergenceError.__name__
        assert "750000 work units across 5000 cash flows" in (out_ref.message or "")

        # Matching-frequency 5,000-period ICMA integer bond succeeds cleanly
        ts_icma = TermSheet(
            date(2000, 1, 15),
            date(2416, 9, 15),
            Decimal("0.06"),
            Frequency.MONTHLY,
            DayCount.ACT_ACT_ICMA,
            BusinessDayConvention.MODIFIED_FOLLOWING,
            False,
            StubType.SHORT_FIRST,
            Decimal("100"),
        )
        rec_ok = BondRecord(
            "OK-5K-ICMA",
            1,
            ts_icma,
            MarketData(
                date(2000, 1, 15),
                clean_price=Decimal("10000"),
                compounding=YieldCompounding.MONTHLY,
            ),
            DemandSpec(Decimal("-1.5"), Decimal("0.005")),
        )
        for mode in ("reference", "fast"):
            out_ok = list(run_batch([rec_ok], mode=mode))[0]
            assert out_ok.status == "ok"
            assert out_ok.demand_response is not None

    @pytest.mark.slow
    def test_work_cap_deterministic_across_processes_and_timing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Work-cap rejection is typed SolverConvergenceError, byte-identical across runs,
        spawned process boundaries, and altered wall-clock timers; fast may accept while
        verified emits the authoritative reference outcome.
        """
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        ts_isda = TermSheet(
            date(2000, 1, 15),
            date(2416, 9, 15),
            Decimal("0.06"),
            Frequency.MONTHLY,
            DayCount.ACT_ACT_ISDA,
            BusinessDayConvention.MODIFIED_FOLLOWING,
            False,
            StubType.SHORT_FIRST,
            Decimal("100"),
        )
        md_cap = MarketData(
            date(2000, 1, 15),
            clean_price=Decimal("10000"),
            compounding=YieldCompounding.ANNUAL,
        )
        raw_line = (
            '{"id":"CAP-5K","term_sheet":{"issue_date":"2000-01-15",'
            '"maturity_date":"2416-09-15","coupon_rate":"0.06","frequency":"MONTHLY",'
            '"day_count":"ACT_ACT_ISDA","bdc":"MODIFIED_FOLLOWING","eom":false,'
            '"stub_type":"SHORT_FIRST","face_value":"100"},'
            '"market":{"settlement_date":"2000-01-15","clean_price":"10000",'
            '"compounding":"ANNUAL"}}\n'
        )
        local_ref = process_raw_chunk_for_worker(
            [(1, raw_line)], mode="reference", with_risk=True
        )
        parsed_ref = json.loads(local_ref[0].decode("utf-8"))
        assert parsed_ref["status"] == "error"
        assert parsed_ref["error_type"] == SolverConvergenceError.__name__

        # Simulate extreme wall-clock skew + verified/fast divergence + spawn process parity
        monkeypatch.setattr(time, "perf_counter", lambda: 9e12)
        with pytest.raises(SolverConvergenceError) as exc_2:
            price_from_market_data(ts_isda, md_cap)
        assert parsed_ref["message"] == str(exc_2.value)

        local_ver = process_raw_chunk_for_worker(
            [(1, raw_line)], mode="verified", with_risk=True
        )
        local_fast = process_raw_chunk_for_worker(
            [(1, raw_line)], mode="fast", with_risk=True
        )
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            spawned_ref = pool.submit(
                process_raw_chunk_for_worker,
                [(1, raw_line)],
                mode="reference",
                with_risk=True,
            ).result(timeout=20)

        assert local_ref[0] == spawned_ref[0]
        assert local_ref[0] == local_ver[0]
        parsed_fast = json.loads(local_fast[0].decode("utf-8"))
        assert parsed_fast["status"] == "ok"

    def test_typed_errors_base_class_coverage(self) -> None:
        assert issubclass(SolverConvergenceError, BondEngineError)
        assert issubclass(InvalidTermSheetError, BondEngineError)
