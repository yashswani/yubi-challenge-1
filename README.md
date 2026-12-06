# Yubi Bond Pricing Engine (`yubi_bond`)

`yubi_bond` is a deterministic, high-precision fixed-income valuation engine implemented in Python 3.12 with only NumPy as a runtime dependency. It pairs an authoritative 50-digit `Decimal` reference path (`ROUND_HALF_EVEN`, output-boundary quantization only) with a vectorized IEEE-754 `float64` NumPy compressed-sparse-row (CSR) fast path audited by continuous cross-validation.

## Quickstart (One-Command Run)

```bash
make run
```

Equivalent direct Docker commands (container image pinned on `python:3.12.16-slim` and `uv==0.13.12`, with `ENTRYPOINT ["python", "-m", "yubi_bond"]` and `CMD ["--demo"]`):

```bash
docker build -t yubi-bond . && docker run --rm yubi-bond
```

- **Build and run time**: Container build time depends on the network (base image pull plus the `numpy` wheel download), while the default `--demo` run completes in a few seconds (`~5.2s` locally, hard-capped at `25s`).

### Run on your own data

Because the image uses `ENTRYPOINT ["python", "-m", "yubi_bond"]` and `CMD ["--demo"]`, passing CLI flags overrides `--demo` cleanly for ad-hoc batch runs. Mount a host directory and pass `--input`, `--output`, and `--engine` (the container runs as non-root `appuser` with `uid 10001`, so any mounted output directory must be writable by `uid 10001`):

```bash
docker run --rm -v "$(pwd)/data:/in:ro" -v "$(pwd)/out:/out" yubi-bond \
  --input /in/sample_bonds.jsonl --output /out/results.jsonl --engine fast
```

See [docs/IO_SCHEMA.md](docs/IO_SCHEMA.md) for the complete JSONL input/output schema, supported enum values, and validation rules.

For local execution without Docker (`uv` + virtual environment):

```bash
make setup
make run-local
```

Both `make run` (default container `CMD`) and `make run-local` execute `python -m yubi_bond --demo`, which:
1. Runs `data/sample_bonds.jsonl` (25 diverse valid bonds + 4 deliberate invalid records) under `--engine verified`, verifies `0` cross-validation violations and expected error isolation (`EXIT_OK=0` / `EXIT_RECORD_ERRORS=3`), prints the first 3 lines and output SHA-256 (`39c19af0710a1699c7e266096cfdbccd2cef5ccbcf3323d684cc740c8071e6cd`).
2. Runs a compact benchmark smoke section (`W2` warm repricing, small cold `W1` with caches cleared, and small `W3` latency sample) hard-capped at `20s` inside the `25s` default demo budget (`YUBI_DEMO_BUDGET_S`, taking `~5.2s` locally); if the budget expires, affected workloads are marked `"truncated by budget"` with a warning while still exiting `0` cleanly when sample verification, cross-validation, and benchmark correctness gates pass. Use `--benchmark` or `make bench-quick` for the longer (`~30s` actual / `90s` budget) `W1`–`W4` quick suite including the `W4` soak.

### Direct CLI Usage

```bash
uv run python -m yubi_bond --input data/sample_bonds.jsonl --output out/results.jsonl --engine verified
```

Flags:
- `--input PATH`: Input `.jsonl` bond portfolio file.
- `--output PATH`: Output `.jsonl` path (defaults to `stdout`).
- `--engine {reference,fast,verified}`: Execution engine mode (default `reference`).
- `--chunk-size N`: Fixed line slice size independent of worker count (default `4096`).
- `--workers N`: Spawned `ProcessPoolExecutor` workers (`1`=sequential default, `0`=`effective_cpu_count()` respecting affinity and cgroup quotas).
- `--no-risk`: Omit Macaulay/modified duration, convexity, DV01, and yield elasticity fields.
- `--strict`: Exit `1` instead of `3` when any record fails schema/domain validation or pricing.
- `--benchmark`: Run quick-mode `W1`–`W4` benchmarks inside a `90s` budget (`make bench-quick`) and write `out/benchmark_report.json`.
- `--demo`: Run verified sample audit plus a `20s`-capped benchmark smoke check inside the `25s` default budget.

## Architecture & Execution Flow

```text
Input JSONL stream ──► Strict validation & schema guards (io.py, models.py)
                              │
                              ▼
                  Anchor schedule generation (schedule.py, calendars.py, daycount.py)
                              │
                              ▼
                  Unified DiscountTerms (pricing.py; single decimal_context() per record)
                     ┌────────┴────────────────────────────┐
                     ▼                                     ▼
          Reference Decimal path (prec=50)     NumPy float64 CSR fast path (fastpath.py)
          Exact newton/bisection + risk/demand Vectorized CSR + demand pass; falls back on
                     │                         domain/singular/unattainable records
                     └────────┬────────────────────────────┘
                              ▼
           Cross-validation & parity audit (crossval.py; engine.py verified mode)
                              │
                              ▼
           Order-preserving deterministic JSONL output + SHA-256 (io.py, numerics.py)
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for CSR packing, cache scoping, and worker ordering, [docs/IO_SCHEMA.md](docs/IO_SCHEMA.md) for exact JSONL contracts, and [docs/INVARIANTS.md](docs/INVARIANTS.md) for mathematical and operational invariants.

### Which Engine Mode When

- **`reference`** (default): Authoritative 50-digit `Decimal` arithmetic (`ROUND_HALF_EVEN`) with quantization strictly at the serialized output boundary. Byte-identical across `PYTHONHASHSEED`, working directories, and `--workers` (verified on Windows 11; the sample run prints a SHA-256 you can compare on other platforms); enforces `MAX_SOLVER_WORK_UNITS = 750_000` on pathological fractional-exponent solves. Use whenever exact decimal auditability or canonical reference digests are required.
- **`fast`**: Vectorized IEEE-754 `float64` NumPy CSR kernels with automatic fallback to the `Decimal` reference on near-singularity, unattainable-price, non-finite, or non-converged solves. Formats outputs directly within empirically verified `FASTPATH_*` tolerances (not byte-identical to `reference`). Use for large batch throughput and interactive repricing; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for measured cold, warm-repeat, and multi-worker scaling numbers.
- **`verified`**: Executes both `fast` and `reference` per chunk, verifies every comparable record against `FASTPATH_*` tolerances via `CrossValAccumulator` (exiting `1` on any violation), and emits authoritative `reference` results. Throughput is bounded by the slower `reference` pass. Use for regression gating and CI parity audits.

## Directory Map

```text
.
├── .github/workflows/ci.yml # CI: ruff lint, fast test suite, docker build & --demo run
├── .dockerignore            # Excludes tests/, docs/, scripts/, out/, .venv/ cleanly
├── data/
│   └── sample_bonds.jsonl   # 25 valid diverse bonds + 4 deliberate invalid demo records
├── docs/
│   ├── ARCHITECTURE.md      # Dual-path CSR design, caching, work policy & determinism
│   ├── BENCHMARKS.md        # Regenerated full W1-W4 statistical benchmark report
│   ├── INVARIANTS.md        # Non-negotiable mathematical & operational invariants
│   └── IO_SCHEMA.md         # Strict JSONL input/output schema and quantization rules
├── scripts/
│   ├── bench_fastpath.py    # Fast-path vs. reference cross-validation probe
│   ├── benchmark.py         # Thin CLI wrapper around yubi_bond.bench.harness
│   ├── check_submission.py  # Validates SUBMISSION.md structure, word limit, and --final readiness
│   ├── generate_bonds.py    # Thin CLI wrapper around yubi_bond.bench.generator
│   ├── profile_engine.py    # cProfile stage breakdown for reference & fast engines
│   └── wordcount.py         # Enforces <= 800-word budget on SUBMISSION.md
├── src/yubi_bond/
│   ├── bench/               # Isolated benchmark harness & synthetic generator (--demo/--benchmark)
│   ├── __init__.py          # Public package exports
│   ├── __main__.py          # `python -m yubi_bond` CLI entrypoint
│   ├── calendars.py         # Injected immutable holiday calendars & BDC rolling
│   ├── cli.py               # Streaming CLI, spawn worker pool, --demo & --benchmark
│   ├── crossval.py          # Fast-vs-reference tolerance audit & CrossValReport
│   ├── daycount.py          # 7 ISDA/ICMA day-count conventions
│   ├── elasticity.py        # Yield elasticity, isoelastic demand shift & OLS fit
│   ├── engine.py            # Order-preserving, error-isolated batch orchestrator
│   ├── errors.py            # Typed BondEngineError hierarchy
│   ├── fastpath.py          # Vectorized NumPy CSR batch pricer & solver
│   ├── io.py                # Strict streaming JSONL reader & deterministic writer
│   ├── models.py            # Frozen, slotted domain models & input validation
│   ├── numerics.py          # Decimal(prec=50, ROUND_HALF_EVEN) context & quantizer
│   ├── pricing.py           # DiscountTerms, Decimal reference pricer & bounded solver
│   ├── risk.py              # Duration, convexity, DV01 & effective FD parity
│   └── schedule.py          # Anchor-based schedule & stub generation
├── tests/                   # Unit, property, metamorphic, adversarial, docker & demo tests
├── .gitattributes           # Enforces LF line endings across OSes
├── Dockerfile               # Python 3.12.16-slim + uv 0.13.12 non-root runtime image
├── Makefile                 # setup, test, test-all, lint, run, run-local, bench, bench-quick, check-submission
├── pyproject.toml           # Exact == dependency pins & default `-m 'not slow'` pytest config
├── SUBMISSION.md            # Technical submission (<= 800 words)
└── uv.lock                  # Locked dependency graph
```

## Running Tests & Verification

`pyproject.toml` excludes the `slow` marker by default so standard test runs stay quick (`<= 60s`):

```bash
uv run pytest               # Fast suite (or `make test`)
uv run pytest -m ""         # Full suite including slow subprocess/fuzz/benchmark tests (`make test-all`)
make lint                   # Ruff lint across src/, tests/, scripts/
make bench-quick            # Bounded 90s quick benchmark suite (`--benchmark`)
make bench                  # Regenerate full W1-W4 report (`docs/BENCHMARKS.md`)
make wordcount              # Verify SUBMISSION.md <= 800 words
make check-submission       # Validate SUBMISSION.md headers, 8 PDF sections, and word count
make check-submission-final # Also reject _TODO> placeholders and require 7-40 hex Target Commit Hash
```

## Verification Status

- **Verified (Linux CI & Windows 11 host)**:
  - GitHub Actions (Ubuntu 4 vCPU) built the image from the Dockerfile and ran it: demo exit `0`, output SHA-256 identical to the Windows run (`39c19af0...`), cross-validation `violations=0` (CI run #1 at commit `f6b22a2`).
  - Full test suite (`216` passed) and default fast suite (`200` passed in `about one minute`).
  - Clean local `git clone` (`uv lock --check`, `uv sync --frozen`, default `pytest`, and `--demo` exiting `0`).
  - Reference `data/sample_bonds.jsonl` SHA-256 parity across 4 environments (default cwd, alternate cwd, `PYTHONHASHSEED=0`, `PYTHONHASHSEED=123`) matching `39C19AF0...E6CD`.
  - Replay of Dockerfile `uv sync --frozen --no-dev --no-install-project` and `--no-editable` steps in a `.dockerignore`-filtered temp context with `--demo` exiting `0` cleanly.
  - Three unseen 200-bond portfolios (seeds `101`, `202`, `303`, `pq=0.3`) audited under `--engine verified` with zero violations.


## Determinism & Dependency Pinning

- **Bit-exact (`reference` & `verified`)**: Byte-identical outputs across `PYTHONHASHSEED`, working directories, and `--workers` (verified on Windows 11); the sample run prints a SHA-256 (`39C19AF0...E6CD`) you can compare on other platforms.
- **Tolerance-bounded (`fast`)**: Deterministic and byte-identical across `--workers` on a fixed runtime and `--chunk-size`; values agree with `reference` inside `FASTPATH_*` tolerances (`1e-11` relative price/duration/convexity/DV01, `1e-11` absolute yield, `2e-10` demand shift; serialized outputs differ by at most `3`/`2`/`1` output quanta on prices/yields/risk).
- **Zero drift dependencies**: Exact `==` pins in [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) (`numpy==2.5.5` only runtime dependency; offline execution requires no network).

## Limits & Known Trade-Offs

- **Bounded reference work policy**: `MAX_SOLVER_WORK_UNITS = 750_000` (empirical fractional-weight switch at `1,500` flows) prevents multi-minute solves on pathological 5,000-period non-integer inputs via `SolverConvergenceError`. Because the fast path runs `float64` Newton without this budget, `fast` may solve records that `reference` rejects; `verified` always emits the authoritative `reference` outcome.
- **Cold schedule overhead & cache capacity**: On unique-bond cold batches (`N > 4096`), `prepare_bond` and `generate_schedule` LRU caches (`4096` / `8192`) evict cleanly with `0` hits; Python object creation and schedule generation dominate cold single-worker fast throughput (~75% cumulative time in `prepare_bond`), whereas warm repeated evaluation (`W2` grid) sustains >33k evals/s in NumPy.
- **Process startup overhead**: Bare 2-worker `spawn` `ProcessPoolExecutor` startup measures median `0.46s` (`~1.4–1.6s` across full NumPy CLI child invocations), outweighing parallelism on small batches (`N <= 2000`) while scaling cleanly at `N = 20,000`. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for measured data.
- **Stub convention scope (`ACT/360` and `ACT/365F`)**: Stub first periods on `ACT_360` and `ACT_365F` are not validated against Excel and keep `ACT_ACT_ICMA` actual-day discounting fractions (while `THIRTY_360_US`, `THIRTY_E_360`, and `THIRTY_E_360_ISDA` stubs follow Excel `ODDFPRICE` / `ODDFYIELD` basis 0).
