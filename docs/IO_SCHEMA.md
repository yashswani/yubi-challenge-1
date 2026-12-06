# `yubi_bond` JSONL Input / Output Schema

## Input Schema (One JSON Object per Line)

Each non-blank line in an input `.jsonl` file is a UTF-8 JSON object (optional UTF-8 BOM on line 1; LF or CRLF line endings). Blank lines are skipped while preserving 1-based line numbers.

```json
{
  "id": "UST-5Y-2025",
  "term_sheet": {
    "issue_date": "2020-01-15",
    "maturity_date": "2025-01-15",
    "coupon_rate": "0.06",
    "frequency": "SEMI",
    "day_count": "THIRTY_360_US",
    "bdc": "MODIFIED_FOLLOWING",
    "eom": false,
    "stub_type": "SHORT_FIRST",
    "face_value": "100",
    "redemption": "100",
    "calendar": {
      "holidays": ["2020-01-01", "2020-12-25"],
      "weekend": [5, 6]
    },
    "amortization": [
      {"date": "2024-01-15", "amount": "50"},
      {"date": "2025-01-15", "amount": "50"}
    ]
  },
  "market": {
    "settlement_date": "2021-03-19",
    "clean_price": "101.25",
    "compounding": "SEMI_ANNUAL"
  },
  "demand": {
    "elasticity": "-1.5",
    "yield_shift": "0.005"
  }
}
```

### Field & Validation Rules

- **Top-level keys**:
  - `id` (required): non-empty string, max length `128`.
  - `term_sheet` (required): object matching `TermSheet` fields.
  - `market` (required): object matching `MarketData` fields.
  - `demand` (optional): object with required `elasticity` (`Decimal < 0`) and `yield_shift` (`Decimal`).
- **`term_sheet` keys**:
  - Required: `issue_date`, `maturity_date` (`YYYY-MM-DD`), `coupon_rate` (`Decimal` or numeric string/number, non-negative), `frequency` (`ANNUAL|SEMI|QUARTERLY|MONTHLY|ZERO`), `day_count` (`ACT_360|ACT_365F|THIRTY_360_US|THIRTY_E_360|THIRTY_E_360_ISDA|ACT_ACT_ISDA|ACT_ACT_ICMA`), `bdc` (`UNADJUSTED|FOLLOWING|MODIFIED_FOLLOWING|PRECEDING`), `eom` (`bool`), `stub_type` (`SHORT_FIRST|LONG_FIRST|SHORT_LAST|LONG_LAST`), `face_value` (`Decimal > 0`).
  - Optional: `redemption` (default `"100"`), `calendar` (`{"holidays": ["YYYY-MM-DD", ...], "weekend": [0..6]}`), `amortization` (`[{"date": "YYYY-MM-DD", "amount": Decimal}, ...]`).
- **`market` keys**:
  - Required: `settlement_date` (`YYYY-MM-DD`), `compounding` (`PERIODIC|ANNUAL|SEMI_ANNUAL|QUARTERLY|MONTHLY|CONTINUOUS`), and **exactly one** of `clean_price` (`Decimal > 0`) or `yield_rate` (`Decimal`).
- **Strict Parsing & Resource Limits**:
  - Unknown keys at any nesting level, duplicate JSON keys, `NaN`/`Infinity`/`-Infinity`, `bool` in numeric fields, `float` binary rounding, and non-`YYYY-MM-DD` dates are rejected.
  - Limits: `1 MiB` max line bytes, `20,000` max holidays per calendar, `5,000` max amortization entries, `128` max `id` characters, `|Decimal| <= 1e18`, max `60` significant digits, and `|exponent| <= 60`.

## Output Schema (Deterministic JSONL)

Keys are emitted in fixed order, UTF-8 encoded with `\n` line endings. All `Decimal` values are quantized at the output boundary (`ROUND_HALF_EVEN`) and formatted as fixed-point JSON strings:

- Prices (`clean_price`, `dirty_price`, `accrued`, `old_clean_price`, `new_clean_price`): **10** decimal places
- Yields (`yield_rate`, `old_yield`, `new_yield`): **12** decimal places
- Durations & convexity (`macaulay_duration`, `modified_duration`, `convexity`): **8** decimal places
- `dv01`: **10** decimal places
- Elasticities & percentage changes (`yield_elasticity`, `eps_py_clean`, `eps_qy`, `pct_price_change`, `pct_quantity_change`): **8** decimal places

### Success Record

```json
{"id":"UST-5Y-2025","status":"ok","clean_price":"101.2500000000","dirty_price":"102.3166666667","accrued":"1.0666666667","yield_rate":"0.056268351621","macaulay_duration":"3.49514217","modified_duration":"3.39950625","convexity":"13.68124123","dv01":"0.0347826347","yield_elasticity":"-0.19128461"}
```

(When `demand` is provided, a `"demand_response"` object with quantized `old_yield`, `new_yield`, `old_clean_price`, `new_clean_price`, `pct_price_change`, `pct_quantity_change`, `eps_py_clean`, `eps_qy` is included. When `--no-risk` is passed, risk fields are `null`.)

### Error Record

```json
{"id":"BAD-001","line":27,"status":"error","error_type":"InvalidMarketDataError","message":"settlement_date (2030-01-01) must be strictly before final pay_date (2025-01-15)"}
```
