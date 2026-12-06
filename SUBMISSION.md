Submission Header: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Yashswani Soni
Institution & Registration No.: VIT Bhopal | 23BCE10500
GitHub Repository Link: https://github.com/yashswani/yubi-challenge-1
Target Commit Hash: 04102e22970501632d5f60538f81c52c20ae11f5

## 1. Problem Definition

Institutional desks price portfolios under strict rules: seven day counts (`ACT/360` through `ACT/ACT ICMA`), four BDCs, four stubs, EOM, and amortization. Determinism requires zero intermediate rounding in 50-digit `Decimal` (`ROUND_HALF_EVEN`), boundary-only quantization, zero core PRNG/wall-clock calls, and byte-identical outputs across `PYTHONHASHSEED`, working directories, and worker counts on the reference path.

## 2. Solution Approach with usecase

Desks submit JSONL (`TermSheet`, yield/clean-price `MarketData`, optional `DemandSpec`) getting pricing, risk, and demand under `reference`, `fast`, or `verified` engines. Pairing a 50-digit `Decimal` oracle, vectorized `float64` NumPy CSR engine (`numpy==2.5.5`, sole runtime dependency), and shadow comparator was chosen over Rust or a web stack for exact auditability and iteration speed, while `verified` continuously checks parity.

## 3. User Interface Design wherever applicable

`yubi_bond` exposes a headless CLI (`python -m yubi_bond`: `--input`, `--output`, `--engine`, `--workers`, `--strict`, `--benchmark`, `--demo`) and strict JSONL schema, matching batch pipelines. Malformed JSON, duplicate keys, NaN/Inf, surrogates, deep nesting, or domain/solver errors emit isolated `{"id","line","status":"error","error_type","message"}` lines (exit `3`, `1` on `--strict`/fatal/worker crash, `2` usage), preserving valid rows.

## 4. System Architecture & Technical Approach

Each record compiles into `DiscountTerms`: periodic `DF=(1+y/m)^(-e)` (ICMA quasi-periods via `ref_start`/`ref_end`), continuous `exp(-y*t)`, accrued from the first period with `pay_date > settlement_date`. The first-period exponent follows the bond's own day count (SIFMA/Excel PRICE and ODDF* convention) and is checked against Excel's published PRICE and ODDFPRICE examples. Risk computes Macaulay/modified duration, convexity, `DV01=ModDur*P_dirty*1e-4`, `eps_Py=-ModDur*y`, shifted `P1/P0`, `(P1/P0)^eps-1`, and `eps_Qy=eps*eps_Py_clean`. Models use frozen slotted dataclasses; `fastpath.py` packs flows into 1D CSR arrays with `lru_cache`s (`8192` schedule, `4096` `prepare_bond`, `512` calendar). Yield solving uses safeguarded Newton+bisection (`1e-30` Decimal, `1e-12` `float64`, `100` iterations, fallback on singularities/unattainable quotes).

## 5. Invariants, Concurrency & Edge Conditions

Tests verify determinism across `PYTHONHASHSEED`, CWD, and workers; finiteness; monotonicity; round-trip, par, and zero-coupon identities; schedule tiling; ambient `Decimal` invariance; batch-composition independence; Hypothesis 28-year shift and scaling laws; zero `InternalError` under 2,000-mutation fuzzing, 5 MiB lines, surrogates, and extremes (`0001`–`9999`, `1e±30`). Parallel runs send fixed `--chunk-size` batches to `spawn` workers (`2*workers` in-flight), writing FIFO output and failing (`EXIT_FATAL_IO=1`) on worker crash. Edges include Feb-29/EOM chains, coupon/maturity settlement, negative/singular yields, and 5,000-period caps.

## 6. Empirical Benchmarks & Performance Metrics

Windows 11 (`18` logical / `14` physical cores, Python `3.12.16`, NumPy `2.5.5`, `spawn`, GC disabled, 2,000-resample 95% CIs, max `CV=6.21%`). Full `W1` (`N=20,000`, `pq=0.2`, cold): `reference_w1` (`n=300`) `22.4` bonds/s (`13.3662s`), `fast_w1` `1,236.8` (`16.1711s`, `55.10x`), `fast_w2` `2,172.9` (`1.76x`), `fast_w4` `4,917.0` (`3.98x`), `fast_w8` `7,028.5` (`5.68x`, `313.15x` vs ref). Warm `20,000` replay yields `1,176.4` bonds/s (`hits=0`, LRU thrashing past `4096`). `W2` (`500x200` warm grid) reaches `33,174` evals/s (`3.0144s`). `W3` warm `p50`/`p99`: `2.647ms`/`1199.372ms` ref vs `0.198ms`/`10.070ms` fast; `yield` stays fast (`p99<=62.6ms` ref, `<=1.1ms` fast) while `clean_price` drives the tail (`p99 183.2-4016.2ms` ref vs `7.9-27.6ms` fast). Cross-session variance reached `~25%` (`42k` vs `33k` evals/s). `W4` `60.25s` soak ran `152,000` evals, `0` errors, `+389.7 KiB` heap delta, passed worker crash check; crossval audited `1,000` records (`0` violations). Full benchmarks were measured before the first-period convention fix, which adds one day-count call per record. Default `--demo` completes in `~5.2s` (`<=25s`, `20s` smoke cap), `--benchmark` in `30.2s` (`<=90s`). GitHub Actions built and ran the Docker image on Ubuntu (demo exit 0, output SHA-256 identical to Windows).

## 7. Trade-Off Analysis & Scalability Limits

Trade-offs: `float64` speed vs `1e-11` (`<=3` quanta) tolerance; `1e-30` reference solver (`22.4` bonds/s at `pq=0.2`); `MAX_SOLVER_WORK_UNITS=750_000` policy switching weights (`5` vs `65`) at `1,500` flows (`fast` can solve records `reference` rejects); `spawn` bare pool startup `0.46s`. Post-fix `cProfile` (`2,000` cold fast) shows `prepare_bond` takes `75.0%` wall time (`58.2%` `generate_schedule`, `13.9%` `daycount`), while NumPy CSR `_evaluate_chunk` takes `5.8%`. Reaching 10x single-worker cold throughput requires integer-ordinal vectorized/Cython schedules, term-sheet caches with tick repricing (`W2`), multi-host sharding, and streaming I/O.

## 8. AI Assistance Audit Log (Mandatory)

Tools: Claude (architecture, prompts, reviews) and Google Antigravity (generation, testing). Verified fixes: (1) Exact `Decimal` additivity failed `ACT/365F` (`~1e-52` gap); fixed via integer day additivity + `1e-47` tolerance. (2) `fit_isoelastic_demand` returned `4.96e-97` on constant inputs; added equality check. (3) Mixed `CONTINUOUS` chunks raised NumPy broadcasting `ValueError`; fixed masked assignment + Hypothesis property. (4) `-0.99*m` fast bracket overflowed `float64` (`31.8s` to `2.9s`); tightened bracket + zero-fallback check. (5) Ambient 28-digit contexts truncated math; enforced `decimal_context()` invariance. (6) My spec applied ICMA-style period fractions to 30/360 bonds, so mid-period settlements priced about 1.7 cents below Excel's published PRICE example (94.6512 vs 94.63436); tests missed it because expectations followed the same rule; an independent Excel/SIFMA oracle found it; fix: first-period exponent uses the bond's own day count, plus a test against Excel's figure. (7) Quick `W1` reused warm caches; cleared caches per cold rep + added `warm_repeat`.
