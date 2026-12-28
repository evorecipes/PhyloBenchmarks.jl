# Lassa Virus (`N=72`, 7,429 bp, 221 Dims): Relaxed-Clock (`UCLN`) + 2-Deme `BDMM-Prime` vs BEAST 2.7.7

**Exact initial parity on identical starting tree**: `treeLik` BEAST = `-76591.232` vs `PhyloInference` = `-76591.242` (`Δ = 0.0102`); `BDMM` BEAST = `-861.689` vs `PhyloInference + log(2^71 / 72!)` = `-861.689` (`Δ = 5.36e-05`).

## 1. Sampling Efficiency (221 Unconstrained Dims: 7 Params + 142 Branch Rates + 71 Internal Heights)

| Engine | Wall (s) | Min ESS | Med ESS | Min ESS/s | Med ESS/s | `ucldStdev` (ESS) | `ucldMean` (ESS) | `TreeHeight` |
|---|---:|---:|---:|---:|---:|---|---|---|
| BEAST 2.7.7 BDMM-Prime + UCLN | 49.2 | 3 | 79 | **0.07** | **1.61** | 0.004 ± 0.003 (4) | 9.65e-04 (6) | 124.3 ± 10.1 |
| PhyloInference Centered NUTS | 225.0 | 5 | 51 | **0.02** | **0.23** | 0.221 ± 0.039 (5) | 1.27e-03 (11) | 87.0 ± 6.0 |
| PhyloInference NCP NUTS (v0.5.7) | 243.9 | 8 | 54 | **0.03** | **0.22** | 0.207 ± 0.034 (8) | 1.24e-03 (19) | 93.4 ± 6.9 |

- **NCP NUTS vs BEAST 2.7.7**: **0.5x** `Min ESS/s`, **0.1x** `Med ESS/s`.
- **NCP vs Centered NUTS**: **1.4x** `Min ESS/s` (`sd_r` ESS: `5` → `8`).

## 2. Posterior Agreement (`BDMM-Prime` + `UCLN`)

| Parameter | BEAST 2.7.7 `BDMM-Prime` + `UCLN` | `PhyloInference` NCP NUTS |
|---|---|---|
| `TreeHeight` | 124.3 ± 10.1 | 93.38 ± 6.92 |
| `mean_r` | 0.0009654 ± 3.13e-05 | 0.001239 ± 7.89e-05 |
| `sd_r` | 0.003989 ± 0.00298 | 0.2072 ± 0.0341 |
| `kappa` | 22.34 ± 0.662 | 22.17 ± 0.669 |
| `lam_H` | 0.2401 ± 0.0344 | 0.3236 ± 0.048 |
| `lam_R` | 0.162 ± 0.0114 | 0.1726 ± 0.0117 |
| `q_HR` | 0.02446 ± 0.0132 | 0.04413 ± 0.0232 |
| `q_RH` | 0.01572 ± 0.00425 | 0.01907 ± 0.00462 |

## 3. Thorne–Kishino `AutocorrelatedBMClockPrior` + 2-Deme MTBD (221 Dims, 2-Chain Parallel NCP NUTS)

Wall time (2 parallel chains on 4 threads, 560 pooled draws): **182.4s**.

| Parameter | Pooled Mean ± SD | Pooled ESS | Split $\hat{R}$ |
|---|---|---:|---:|
| `root_r` | 0.001174 ± 0.00014 | 4 | 1.6076 |
| `sigma` | 0.2368 ± 0.107 | 3 | 2.2997 |
| `lam_h` | 0.1814 ± 0.0676 | 3 | 2.0780 |
| `lam_r` | 0.1935 ± 0.0264 | 4 | 1.5730 |
| `tree.root_height` | 93.29 ± 5.36 | 8 | 1.1971 |
