# `yubi_bond` Engine Architecture

## Dual-Path Valuation Pipeline

`yubi_bond` pairs an authoritative 50-digit `Decimal` reference path with a vectorized IEEE-754 `float64` NumPy fast path unified through a single discounting specification (`DiscountTerms` in `src/yubi_bond/pricing.py`).

```text
Raw JSONL Input ──► [io.py: iter_raw_jsonl_chunks(chunk_size)] (fixed boundaries, independent of --workers)
                         │
          ┌──────────────┴──────────────┐
          │ --workers 1 (in-process)    │ --workers N (spawn ProcessPoolExecutor, bounded 2N in-flight)
          └──────────────┬──────────────┘
                         ▼
         [io.py: _parse_stream_lines] (strict schema, interned HolidayCalendar)
                         │
                         ▼
      [pricing.py: discount_terms] ──► DiscountTerms(cash_flows, exponents, mm, kind, accrued)
                         │               (single decimal_context() per record; rule (a)/(b)/(c))
       ┌─────────────────┼─────────────────────────────┐
       ▼                 ▼                             ▼
mode="reference"    mode="fast"                   mode="verified"
       │                 │                             │
       ▼                 ▼                             ▼
50-digit Decimal    [fastpath.py]                 Runs BOTH fast & reference
single-pass pricer, 1. PREPARE (cached)           per chunk:
Newton solver,      2. CSR PACK by kind           - Emits authoritative
risk & elasticity   3. EVALUATE / SOLVE (NumPy)     reference results
(exact ROUND_HALF_     + vectorized DEMAND pass   - CrossValAccumulator checks
 EVEN quantize)     4. FALLBACK flagged bonds       FASTPATH_* tolerances
                       to Decimal reference         (compared + fallback == ok)
                    5. Direct fixed float format
                         │
                         ▼
          Main thread writes FIFO chunks in strict input order ──► Output JSONL + SHA-256
```

## Why Flat CSR Arrays?

Heterogeneous bond portfolios vary widely in coupon frequency and remaining tenor (from 1-flow zero-coupon bonds to 1,200-flow 100-year monthly bonds). Rather than padding every bond to a dense `[N, max_flows]` matrix (which wastes `O(N * max_flows)` memory and computes masked dummy powers), `fastpath.py` concatenates active cash flows into contiguous 1D arrays (`cf_flat`, `ee_flat`) indexed by `offsets` and `counts`, grouped by `kind` (`POWER` vs. `CONTINUOUS`), and reduces per bond via `np.add.reduceat`.

Vectorized demand evaluation (`_apply_demand_pass`) reuses `_eval_csr_power` / `_eval_csr_continuous` at `y + yield_shift` on `OK` bonds, computes `pct_price_change`, `eps_py_clean`, `pct_quantity_change = (P1 / P0) ** eps - 1`, and `eps_qy = eps * eps_py_clean` in `float64`, and flags domain-crossing or non-finite shifts for authoritative Decimal reference handling.

## Pipeline Optimization & Bounded Memoization

- **Internal Decimal context reuse**: Public library functions wrap themselves in `decimal_context()` so ambient-context invariance holds unconditionally, while internal record evaluation and JSON serialization enter a single `decimal_context()` per record instead of per day-count period or quantized field.
- **Single-pass evaluation**: `price_from_market_data(..., with_risk=True)` and `demand_response_to_yield_shift` build `DiscountTerms` once and reuse `_eval_discount_terms_one_pass` without duplicate schedule or accrual passes.
- **First-period discounting convention (`DiscountTerms` rule (a))**: For periodic compounding at the bond's coupon frequency under `THIRTY_360_US`, `THIRTY_E_360`, or `THIRTY_E_360_ISDA`, both **regular and stub** first periods use `e_first = min(full_period_exp, max(0, m * dcf(settlement_date, first.accrual_end, term_sheet.day_count)))` (where `full_period_exp = m * dcf(first.accrual_start, first.accrual_end, term_sheet.day_count)`, and regular coupon dates return `1`), matching Excel `PRICE` / `ODDFPRICE` / `ODDFYIELD` (basis 0). Regular `ACT_360` and `ACT_365F` periods use `min(1, max(0, m * dcf(...)))`, while `ACT_360`/`ACT_365F` stubs, `ACT_ACT_ICMA`, and `ACT_ACT_ISDA` retain `ACT_ACT_ICMA` exponents; subsequent regular periods advance by `1`.
- **Canonical calendar & O(1) default BDC**: `calendars.intern_calendar` shares immutable `HolidayCalendar` instances at parse time, and default weekend-only adjustments use O(1) weekday arithmetic.
- **Bounded LRU caches**: `schedule.generate_schedule` (`maxsize=8192`), `fastpath.prepare_bond` (`maxsize=4096`), and `calendars._intern_non_default_calendar` (`maxsize=512`) sit purely over frozen, hashable domain models and never alter outputs.
- **Fast-mode output formatting**: When serializing `FastBondOutput` in `mode="fast"`, fixed templates (`.10f`, `.12f`, `.8f`) format `float64` values directly. Fast-mode output equals `reference` output within the documented `FASTPATH_*` tolerances rather than guaranteeing byte equality (fast root-solver error can reach `~1e-12`, the same magnitude as the 12-dp yield quantum, and price error within `FASTPATH_PRICE_REL_TOL` can span 1–2 output quanta on long-duration bonds). Exact byte equality with the reference oracle is guaranteed only in `mode="reference"` and `mode="verified"` (which emits reference values).

## Parallel Worker Determinism (`--workers N`)

`cli.py` supports `--workers N` (`1` = sequential, `0` = `effective_cpu_count()`, respecting `os.sched_getaffinity(0)` and Linux cgroup v1/v2 CPU quotas):
- Uses `concurrent.futures.ProcessPoolExecutor` with the `"spawn"` start method for Windows/Linux parity and clean isolation.
- The main process reads raw non-empty lines (preserving 1-based physical line numbers and UTF-8/size errors) into **fixed `--chunk-size` slices** before dispatch, so chunk boundaries never depend on `workers`.
- A bounded in-flight deque (`max_in_flight = max(workers * 2, 2)`) caps memory while writing finished chunk payloads strictly in submission order.
- Output bytes and SHA-256 digests are **bit-identical** across any `--workers` value (`1`, `2`, `3`, `4`, ...) for `reference`, `fast`, and `verified`. Any worker exception cancels pending futures cleanly and exits with code `1`.

## Chunking & Fallback Routing

Each bond in `fast` mode carries a `FastStatus`:
- `OK`: accepted from `float64` NumPy evaluation/solve (including demand).
- `FALLBACK_DOMAIN`: yield or `yield + yield_shift` within `1e-6 * mm` of the `-mm` compounding singularity.
- `FALLBACK_UNATTAINABLE`: target price outside `[P(hi), P(lo)]` or non-positive sensitivity.
- `FALLBACK_NONCONVERGED`: per-bond safeguarded Newton did not converge within 100 iterations.
- `FALLBACK_NONFINITE`: any overflow/underflow/NaN/Inf detected inside `np.errstate(all="ignore")`.
- `FALLBACK_UNSUPPORTED`: reserved for explicit fast-batch calls omitting `demand_specs`.

In `verified` mode, `compared` counts valid (`ok`) records compared against `reference`, `fallback` counts valid (`ok`) records routed to `reference` fallback (`compared + fallback == ok`), and `errors` counts rejected parse/domain error records (`compared + fallback + errors == records_read`).

## Determinism Statement

- **Decimal Reference (`mode="reference"`, `mode="verified"` outputs)**: Byte-identical across `PYTHONHASHSEED` values, working directories, ambient `Decimal` contexts, and `--workers` counts (verified on Windows 11; deterministic 50-digit `Decimal` emits a canonical sample SHA-256 digest for comparison on other platforms).
- **Float64 Fast Path (`mode="fast"`)**: Deterministic and bit-identical across `--workers` counts on a fixed pinned runtime for fixed `--chunk-size`, and equals Decimal `reference` within tightened empirical tolerances in `numerics.py` (`1e-11` relative price/duration/convexity/DV01, `1e-11` absolute yield, `2e-10` demand elasticity/percentage change), **not** guaranteed byte-identical to `reference` output (exact byte equality holds only for `reference`/`verified` output).

## Adversarial Hardening & Bounded Work Budget

- **Ingestion Safety (`io.py`)**: Streaming line parsing enforces bounded record bytes, rejects surrogate code points (`_ensure_no_surrogate` / `_scan_surrogates_iter`) before UTF-8/JSON decoding so malformed Unicode never leaks `UnicodeEncodeError`, and catches `RecursionError` in `_strict_json_loads` as `InvalidMarketDataError`. No user input can trigger `InternalError`.
- **Deterministic Solver Work Policy (`pricing.py`)**: `MAX_SOLVER_WORK_UNITS = 750_000` is a deterministic resource-limiting policy (not a mathematical correctness property) tracked in `_solve_yield_from_discount_terms_in_ctx`. It counts weighted pass evaluations rather than wall-clock time, so outcomes are reproducible across runs and processes: weights are `1` per flow for integer `POWER` passes, `15` per flow for `CONTINUOUS` (`exp`), `5` per flow for `<= 1,500`-flow fractional `POWER` bonds, and `65` per flow for `> 1,500`-flow fractional `POWER` bonds. These weights are an empirical calibration (machine-dependent in wall-clock terms, deterministic in outcome): idle single-record probe times on this workstation are `3.256s` (`5k-frac-SEMI-0.01`, `SolverConvergenceError`), `4.360s` (`5k-frac-ANNUAL-10000`, `SolverConvergenceError` on reference), and `4.309s` (`5k-CONT-0.0001`, `SolverConvergenceError`). The `reference` engine is authoritative; `fast` mode can accept a record that `reference` rejects for exceeding this budget (such as the `5k-frac-ANNUAL-10000` case, which fast solves in `0.054s`), whereas `verified` mode emits the `reference` outcome.

## Formal Benchmark & Demo Harness

- `src/yubi_bond/bench/` (`harness.py`, `generator.py`, invoked via `--benchmark`, `--demo`, or thin wrappers in `scripts/benchmark.py` and `scripts/generate_bonds.py`) runs `W1` (cold E2E JSONL throughput clearing all `lru_cache`s before every pass + an explicit `fast_w1_warm_repeat` row and `--workers` scaling), `W2` (warm in-memory repricing grid over cached `PreparedBond`s), `W3` (cold/warm single-bond latency percentiles stratified by quote type and flow bucket, with seeded bootstrap 95% CIs on overall `p50`/`p99`), and `W4` (timed `tracemalloc` soak + spawned worker-failure check), enforcing a live `cross_validate` gate on every run.
- `python -m yubi_bond --demo` (container default `CMD`) runs the `verified` sample verification and a bounded smoke benchmark (`W1`/`W2`/`W3`, `<= 20s` cap) inside a `25s` default budget (`YUBI_DEMO_BUDGET_S`), while `--benchmark` / `make bench-quick` runs the full quick suite (`W1`–`W4`) under a `90s` budget; both exit `0` only if sample cross-validation and internal benchmark gates pass.
