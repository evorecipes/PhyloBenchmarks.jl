# Event-Slab Semigroup (`Phylodynamics v0.4.7`) MTBD Re-Benchmark & Matched-Time BEAST 2.7.7 Lassa `UCLN`

## Part A: Single-Threaded (`JULIA_NUM_THREADS=1`) Paper 04a Table 4 NUTS Arms (`v0.4.7`)

| Benchmark | Wall (s) | Med ESS | Min ESS | Med ESS/s | Min ESS/s |
|---|---:|---:|---:|---:|---:|
| B1: Lassa Fixed NUTS (v0.4.7) | 37.9 | 84 | 8 | **2.23** | **0.22** |
| B2: Ebola Sky Fixed NUTS (v0.4.7) | 11.5 | 121 | 59 | **10.48** | **5.11** |
| J2: Lassa Joint NUTS (v0.4.7) | 8.2 | 9 | 1 | **1.11** | **0.18** |
| J3: Ebola Sky Joint NUTS (v0.4.7) | 12.0 | 119 | 2 | **9.92** | **0.21** |

## Part B: Matched-Wall-Time BEAST 2.7.7 `BDMM-Prime + UCRelaxedClockModel` on Lassa (`N=72`, 160,000 steps)

- **Wall time**: `153.4s` (matching `104.3s` NCP NUTS budget)
- **ESS/s**: Med = `2.53/s` (`389`), Min = `0.05/s` (`7`)
- **Relaxed-clock posterior**: `ucldStdev` = `0.0021 ± 0.0004` (ESS = `7`), `ucldMean` = `1.031e-03 ± 2.36e-05` (ESS = `34`), `TreeHeight` = `112.41 ± 3.70` (ESS = `20`)
