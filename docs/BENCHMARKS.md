# Benchmark Report

Generated automatically by `scripts/benchmark.py` (`full` mode, commit `b79a30f`).

> **Note**: These full benchmark figures were measured before the SIFMA/Excel first-period convention fix in `pricing.py`, which adds one day-count evaluation per record on qualifying bonds.

## Environment & Protocol

- **Platform**: `Windows-11-10.0.26300-SP0` (`AMD64`)
- **CPU**: `Intel64 Family 6 Model 170 Stepping 4, GenuineIntel` (`18` logical CPUs, `14` physical cores)
- **Runtime**: Python `3.12.16`, NumPy `2.5.5`, `mp_start_method=spawn`
- **Methodology**: 2 discarded warm-ups, R=10 measured repetitions with GC collected before and disabled inside timed blocks. Cold W1 rows call `clear_all_caches()` before every warm-up and repetition (spawned multi-worker CLI invocations are cold by construction); `fast_w1_warm_repeat` intentionally leaves bounded `lru_cache`s enabled after warm-up. Median, IQR, CV (CV > 10% flagged `(!)`), and 2,000-resample seeded bootstrap 95% CIs.
- **Deterministic Input (`W1`)**: `N=20000` bonds, `seed=1`, `pq=0.2`, SHA-256 `284f01a351fa241eee78a22263fd2bd77be4cdba539cf6cb9bafd40e558b2efd`.

## W1: Cold vs. Warm-Repeat E2E JSONL Throughput & Scaling

| Run (Cache State) | Median (s) | IQR (s) | CV (%) | 95% CI (s) | Throughput (bonds/s) | Speedup vs Ref | Speedup vs Fast-1 | Efficiency | Amdahl Serial s |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `reference_w1` (cold, n=300) | 13.3662 | 0.3736 | 2.35% | [13.134, 13.618] | 22.4 | 1.00x | - | - | - |
| `fast_w1` (cold, n=20000) | 16.1711 | 0.4795 | 3.02% | [16.036, 16.609] | 1236.8 | 55.10x | 1.00x | - | - |
| `fast_w2` (cold, n=20000) | 9.2043 | 0.4462 | 6.21% | [9.124, 9.900] | 2172.9 | 96.81x | 1.76x | 87.8% | 0.138 |
| `fast_w4` (cold, n=20000) | 4.0675 | 0.1242 | 4.12% | [4.005, 4.203] | 4917.0 | 219.07x | 3.98x | 99.4% | 0.002 |
| `fast_w8` (cold, n=20000) | 2.8456 | 0.0558 | 2.20% | [2.798, 2.878] | 7028.5 | 313.15x | 5.68x | 71.0% | 0.058 |
| `fast_w1_warm_repeat` (warm_repeat, n=20000) | 17.0013 | 0.1132 | 0.98% | [16.883, 17.024] | 1176.4 | 52.41x | 0.95x | - | - |

- **Cache verification (`fast_w1` final pass vs. `warm_repeat` cumulative)**: cold `prepare_bond` hits=0/misses=20000, `schedule` hits=0/misses=20000; warm_repeat `prepare_bond` hits=0/misses=240000, `schedule` hits=0/misses=240000.
- **Cross-validation gate (`W1` audited slice)**: compared=1000, fallback=0, violations=0, passed=True.

## W2: Warm In-Memory Vectorized Repricing Grid

- Grid: `500` pre-prepared bonds x `200` yield shocks = `100000` bond evaluations/rep
- Median time: `3.0144s` (95% CI `[2.9816, 3.0886]s`, CV `2.76%`)
- Sustained rate: **`33,174` evaluations/s**

## W3: Single-Bond Latency Distribution (ms)

### Overall Latency (Cold vs. Warm)

| Path / State | N | Min | p50 (95% CI) | p90 | p95 | p99 (95% CI) | p99.9 | Max |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `reference_cold_ms` | 200 | 0.151 | 2.606 [1.613, 4.292] | 72.812 | 242.928 | 883.366 [414.575, 3947.728] | 3401.547 | 3947.728 |
| `reference_warm_ms` | 2000 | 0.094 | 2.647 [2.167, 2.963] | 78.214 | 343.320 | 1199.372 [911.208, 3807.294] | 4166.822 | 4223.376 |
| `fast_cold_ms` | 200 | 0.185 | 0.645 [0.518, 0.754] | 6.242 | 8.021 | 21.864 [8.589, 38.480] | 35.514 | 38.480 |
| `fast_warm_ms` | 2000 | 0.067 | 0.198 [0.193, 0.205] | 5.136 | 7.222 | 10.070 [9.273, 13.260] | 18.654 | 43.848 |

### Stratified Warm Latency by Quote Type & Flow Bucket (ms)

| Quote Type | Flows Bucket | Ref p50 | Ref p95 | Ref p99 | Fast p50 | Fast p95 | Fast p99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `yield` | `<=20` | 1.688 | 2.233 | 2.301 | 0.133 | 0.161 | 0.342 |
| `yield` | `21-200` | 27.801 | 42.479 | 42.632 | 0.157 | 0.342 | 0.472 |
| `yield` | `201-1500` | 30.781 | 60.964 | 62.631 | 0.342 | 0.564 | 0.961 |
| `yield` | `>1500` | 19.435 | 20.621 | 22.326 | 0.659 | 0.901 | 1.099 |
| `clean_price` | `<=20` | 134.508 | 181.055 | 183.247 | 5.501 | 7.369 | 7.851 |
| `clean_price` | `21-200` | 753.446 | 2740.782 | 2917.434 | 7.881 | 9.923 | 10.925 |
| `clean_price` | `201-1500` | 3901.195 | 4006.784 | 4016.170 | 8.289 | 12.599 | 14.955 |
| `clean_price` | `>1500` | 1190.822 | 1211.702 | 1213.558 | 17.090 | 25.314 | 27.563 |

## W4: Memory Soak & Worker Failure Resilience

- Duration: `60.25s`, total evals: `152,000`, mean throughput: `2,523` evals/s, errors: `0`
- `tracemalloc` current heap: baseline `0.0 KiB` -> final `389.7 KiB` (delta `+389.7 KiB`, peak `1569.5 KiB`)
- Worker failure injection: CLI exit `1` (expected `1`), spawned pool exception caught=`True`, passed=`True`.
