"""Adversarial parsing, streaming, generator determinism, and Hypothesis tests for io.py."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bond.errors import (
    CalendarError,
    InvalidMarketDataError,
    InvalidTermSheetError,
)
from yubi_bond.io import (
    MAX_HOLIDAYS,
    MAX_LINE_BYTES,
    BondRecord,
    RecordParseError,
    iter_jsonl_records,
    parse_record,
    serialize_result_record,
)
from yubi_bond.models import DayCount, Frequency
from yubi_bond.numerics import decimal_context
from yubi_bond.pricing import price_from_market_data


def _valid_raw_dict() -> dict[str, object]:
    return {
        "id": "TEST-1",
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
            "redemption": "100",
        },
        "market": {
            "settlement_date": "2021-01-15",
            "yield_rate": "0.05",
            "compounding": "SEMI_ANNUAL",
        },
    }


class TestAdversarialIO:
    def test_duplicate_keys_and_json_constants_rejected(self) -> None:
        dup_top = (
            '{"id":"A","id":"B","term_sheet":{"issue_date":"2020-01-15",'
            '"maturity_date":"2025-01-15","coupon_rate":"0.05","frequency":"SEMI",'
            '"day_count":"THIRTY_360_US","bdc":"UNADJUSTED","eom":false,'
            '"stub_type":"SHORT_FIRST","face_value":"100"},'
            '"market":{"settlement_date":"2021-01-15","yield_rate":"0.05",'
            '"compounding":"SEMI_ANNUAL"}}'
        )
        with pytest.raises(InvalidMarketDataError, match="Duplicate"):
            parse_record(dup_top)

        for const in ("NaN", "Infinity", "-Infinity"):
            bad = json.dumps(_valid_raw_dict()).replace('"0.05"', const)
            with pytest.raises(InvalidMarketDataError, match="constant"):
                parse_record(bad)

    def test_huge_float_and_exponent_rejected_quickly(self) -> None:
        huge_float = json.dumps(_valid_raw_dict()).replace('"0.05"', "1e999")
        with pytest.raises(InvalidMarketDataError, match="magnitude|exponent"):
            parse_record(huge_float)

        huge_str = json.dumps(_valid_raw_dict()).replace('"0.05"', '"1e500"')
        with pytest.raises(InvalidMarketDataError, match="exponent|magnitude"):
            parse_record(huge_str)

        tiny_str = json.dumps(_valid_raw_dict()).replace('"0.05"', '"1e-500"')
        with pytest.raises(InvalidMarketDataError, match="exponent"):
            parse_record(tiny_str)

    def test_unknown_and_missing_fields_at_every_level(self) -> None:
        # Top-level unknown & missing
        d = _valid_raw_dict()
        d["extra"] = 1
        with pytest.raises(InvalidMarketDataError, match="unknown"):
            parse_record(json.dumps(d))

        d_miss = _valid_raw_dict()
        del d_miss["market"]
        with pytest.raises(InvalidMarketDataError, match="missing"):
            parse_record(json.dumps(d_miss))

        # TermSheet unknown & missing
        d_ts_unk = _valid_raw_dict()
        d_ts_unk["term_sheet"]["foo"] = "bar"  # type: ignore[index]
        with pytest.raises(InvalidMarketDataError, match="unknown"):
            parse_record(json.dumps(d_ts_unk))

        # Calendar unknown
        d_cal_unk = _valid_raw_dict()
        d_cal_unk["term_sheet"]["calendar"] = {"holidays": [], "tz": "UTC"}  # type: ignore[index]
        with pytest.raises(InvalidMarketDataError, match="unknown"):
            parse_record(json.dumps(d_cal_unk))

        # Amortization unknown
        d_am_unk = _valid_raw_dict()
        d_am_unk["term_sheet"]["amortization"] = [  # type: ignore[index]
            {"date": "2025-01-15", "amount": "100", "extra": 1}
        ]
        with pytest.raises(InvalidMarketDataError, match="unknown"):
            parse_record(json.dumps(d_am_unk))

        # Market unknown & both quotes
        d_mkt_unk = _valid_raw_dict()
        d_mkt_unk["market"]["clean_price"] = "100"  # type: ignore[index]
        with pytest.raises(InvalidMarketDataError, match="exactly one"):
            parse_record(json.dumps(d_mkt_unk))

        d_mkt_extra = _valid_raw_dict()
        d_mkt_extra["market"]["foo"] = 1  # type: ignore[index]
        with pytest.raises(InvalidMarketDataError, match="unknown"):
            parse_record(json.dumps(d_mkt_extra))

        # Demand unknown
        d_dem_unk = _valid_raw_dict()
        d_dem_unk["demand"] = {"elasticity": "-1.5", "yield_shift": "0.01", "x": 1}
        with pytest.raises(InvalidMarketDataError, match="unknown"):
            parse_record(json.dumps(d_dem_unk))

    def test_wrong_types_and_impossible_dates(self) -> None:
        # Bool as number
        d_bool = _valid_raw_dict()
        d_bool["term_sheet"]["coupon_rate"] = True  # type: ignore[index]
        with pytest.raises(InvalidTermSheetError):
            parse_record(json.dumps(d_bool))

        # Number as string
        d_num_str = _valid_raw_dict()
        d_num_str["id"] = 123
        with pytest.raises(InvalidMarketDataError):
            parse_record(json.dumps(d_num_str))

        # Impossible date & datetime string
        for bad_date in ("2023-02-30", "2023-02-29", "2020-01-15T00:00:00"):
            d_dt = _valid_raw_dict()
            d_dt["term_sheet"]["issue_date"] = bad_date  # type: ignore[index]
            with pytest.raises(InvalidTermSheetError):
                parse_record(json.dumps(d_dt))

    def test_oversized_line_and_holiday_list(self, tmp_path: Path) -> None:
        big_file = tmp_path / "oversized.jsonl"
        big_line = '{"id":"' + ("A" * (MAX_LINE_BYTES + 10)) + '"}\n'
        big_file.write_bytes(
            big_line.encode("utf-8") + json.dumps(_valid_raw_dict()).encode("utf-8")
        )
        items = list(iter_jsonl_records(big_file))
        assert len(items) == 2
        assert isinstance(items[0], RecordParseError)
        assert items[0].line == 1
        assert isinstance(items[1], BondRecord)
        assert items[1].line == 2

        # Fixed ~1.5 MiB line (independent of MAX_LINE_BYTES constant) must reject fast
        # as InvalidMarketDataError while accepting an adjacent smaller valid line.
        valid_json = json.dumps(_valid_raw_dict())
        padded_1_5_mib = valid_json + (" " * (1_500_000 - len(valid_json))) + "\n"
        fixed_file = tmp_path / "oversized_fixed_1_5_mib.jsonl"
        fixed_file.write_bytes(padded_1_5_mib.encode("utf-8") + (valid_json + "\n").encode("utf-8"))
        fixed_items = list(iter_jsonl_records(fixed_file))
        assert len(fixed_items) == 2
        assert isinstance(fixed_items[0], RecordParseError)
        assert fixed_items[0].error_type == "InvalidMarketDataError"
        assert isinstance(fixed_items[1], BondRecord)
        assert fixed_items[1].line == 2

        d_hol = _valid_raw_dict()
        d_hol["term_sheet"]["calendar"] = {  # type: ignore[index]
            "holidays": ["2020-01-01"] * (MAX_HOLIDAYS + 1)
        }
        with pytest.raises(CalendarError, match=str(MAX_HOLIDAYS)):
            parse_record(json.dumps(d_hol))

    def test_bom_crlf_blank_lines_empty_file_no_trailing_newline(self, tmp_path: Path) -> None:
        # Empty file
        empty = tmp_path / "empty.jsonl"
        empty.write_bytes(b"")
        assert list(iter_jsonl_records(empty)) == []

        # BOM + CRLF + blank line + error line + valid line without trailing newline
        mixed = tmp_path / "mixed.jsonl"
        line1 = json.dumps(_valid_raw_dict())
        bad_line = '{"id":"BAD-LINE","term_sheet":{},"market":{}}'
        raw_bytes = (
            b"\xef\xbb\xbf"
            + line1.encode("utf-8")
            + b"\r\n\r\n"
            + bad_line.encode("utf-8")
            + b"\r\n"
            + line1.replace("TEST-1", "TEST-5").encode("utf-8")
        )
        mixed.write_bytes(raw_bytes)
        items = list(iter_jsonl_records(mixed))
        assert len(items) == 3
        assert isinstance(items[0], BondRecord)
        assert items[0].line == 1
        assert items[0].record_id == "TEST-1"
        assert isinstance(items[1], RecordParseError)
        assert items[1].line == 3
        assert items[1].record_id == "BAD-LINE"
        assert isinstance(items[2], BondRecord)
        assert items[2].line == 4
        assert items[2].record_id == "TEST-5"

    def test_serialize_no_file_paths_in_errors(self) -> None:
        from yubi_bond.engine import BatchResult

        err = BatchResult(
            record_id="B1",
            line=2,
            status="error",
            error_type="InvalidMarketDataError",
            message="bad quote",
        )
        line = serialize_result_record(err)
        parsed = json.loads(line)
        assert list(parsed.keys()) == ["id", "line", "status", "error_type", "message"]
        assert parsed["status"] == "error"

    def test_generator_determinism(self, tmp_path: Path) -> None:
        script = Path("scripts/generate_bonds.py")
        out1 = tmp_path / "gen1.jsonl"
        out2 = tmp_path / "gen2.jsonl"
        subprocess.run(
            [sys.executable, str(script), "--count", "30", "--seed", "42", "--output", str(out1)],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(script), "--count", "30", "--seed", "42", "--output", str(out2)],
            check=True,
        )
        assert out1.read_bytes() == out2.read_bytes()
        records = list(iter_jsonl_records(out1))
        assert len(records) == 30
        assert all(isinstance(r, BondRecord) for r in records)


class TestIORoundTripProperties:
    @given(
        coupon=st.decimals(min_value="0", max_value="0.20", places=6),
        face=st.decimals(min_value="10", max_value="100000", places=4),
        redemp=st.decimals(min_value="50", max_value="150", places=4),
        yld=st.decimals(min_value="-0.20", max_value="1.50", places=6),
        day_count=st.sampled_from(list(DayCount)),
        freq=st.sampled_from(
            [Frequency.ANNUAL, Frequency.SEMI, Frequency.QUARTERLY, Frequency.MONTHLY]
        ),
    )
    @settings(max_examples=75, deadline=None)
    def test_parse_write_decimal_lossless_roundtrip(
        self,
        coupon: Decimal,
        face: Decimal,
        redemp: Decimal,
        yld: Decimal,
        day_count: DayCount,
        freq: Frequency,
    ) -> None:
        raw = {
            "id": "PROP-1",
            "term_sheet": {
                "issue_date": "2022-01-15",
                "maturity_date": "2027-01-15",
                "coupon_rate": format(coupon, "f"),
                "frequency": freq.name,
                "day_count": day_count.name,
                "bdc": "UNADJUSTED",
                "eom": False,
                "stub_type": "SHORT_FIRST",
                "face_value": format(face, "f"),
                "redemption": format(redemp, "f"),
            },
            "market": {
                "settlement_date": "2023-05-10",
                "yield_rate": format(yld, "f"),
                "compounding": "PERIODIC",
            },
        }
        rec = parse_record(json.dumps(raw), line_number=1)
        assert rec.term_sheet.coupon_rate == coupon
        assert rec.term_sheet.face_value == face
        assert rec.term_sheet.redemption == redemp
        assert rec.market_data.yield_rate == yld

        # Verify serialize_result_record emits valid JSON with quantized string Decimals
        from yubi_bond.engine import BatchResult

        pr = price_from_market_data(rec.term_sheet, rec.market_data, with_risk=True)
        out_line = serialize_result_record(
            BatchResult(record_id=rec.record_id, line=1, status="ok", pricing=pr)
        )
        out_obj = json.loads(out_line)
        with decimal_context():
            assert abs(Decimal(out_obj["clean_price"]) - pr.clean_price) <= Decimal("1e-9")
            assert abs(Decimal(out_obj["yield_rate"]) - pr.yield_rate) <= Decimal("1e-11")
