# Lassa Virus (`N=72`, 7,429 bp, 221 Dims): Relaxed-Clock (`UCLN`) + 2-Deme `BDMM-Prime` vs BEAST 2.7.7

**Exact initial parity on identical starting tree**: `treeLik` BEAST = `-76591.232` vs `PhyloInference` = `-76591.242` (`Δ = 0.0102`); `BDMM` BEAST = `-861.689` vs `PhyloInference + log(2^71 / 72!)` = `-861.689` (`Δ = 5.36e-05`).

## 1. Sampling Efficiency (221 Unconstrained Dims: 7 Params + 142 Branch Rates + 71 Internal Heights)

| Engine | Wall (s) | Min ESS | Med ESS | Min ESS/s | Med ESS/s | `ucldStdev` (ESS) | `ucldMean` (ESS) | `TreeHeight` |
|---|---:|---:|---:|---:|---:|---|---|---|
| BEAST 2.7.7 BDMM-Prime + UCLN | 26.7 | 3 | 79 | **0.13** | **2.97** | 0.004 ± 0.003 (4) | 9.65e-04 (6) | 124.3 ± 10.1 |
| PhyloInference Centered NUTS | 95.5 | 10 | 160 | **0.11** | **1.68** | 0.285 ± 0.055 (12) | 1.41e-03 (10) | 82.7 ± 8.9 |
| PhyloInference NCP NUTS (v0.5.7) | 104.3 | 28 | 329 | **0.27** | **3.15** | 0.273 ± 0.057 (28) | 1.39e-03 (41) | 84.0 ± 8.8 |

- **NCP NUTS vs BEAST 2.7.7**: **2.1x** `Min ESS/s`, **1.1x** `Med ESS/s`.
- **NCP vs Centered NUTS**: **2.5x** `Min ESS/s` (`sd_r` ESS: `12` → `28`).

## 2. Posterior Agreement (`BDMM-Prime` + `UCLN`)

| Parameter | BEAST 2.7.7 `BDMM-Prime` + `UCLN` | `PhyloInference` NCP NUTS |
|---|---|---|
| `TreeHeight` | 124.3 ± 10.1 | 84.05 ± 8.81 |
| `mean_r` | 0.0009654 ± 3.13e-05 | 0.001392 ± 0.000125 |
| `sd_r` | 0.003989 ± 0.00298 | 0.2731 ± 0.0572 |
| `kappa` | 22.34 ± 0.662 | 22.23 ± 0.728 |
| `lam_H` | 0.2401 ± 0.0344 | 0.351 ± 0.0542 |
| `lam_R` | 0.162 ± 0.0114 | 0.1756 ± 0.0127 |
| `q_HR` | 0.02446 ± 0.0132 | 0.03917 ± 0.0235 |
| `q_RH` | 0.01572 ± 0.00425 | 0.01889 ± 0.00493 |

## 3. Thorne–Kishino `AutocorrelatedBMClockPrior` + 2-Deme MTBD (221 Dims, 2-Chain Parallel NCP NUTS)

Wall time (2 parallel chains on 4 threads, 1,000 pooled draws): **229.7s**.

| Parameter | Pooled Mean ± SD | Pooled ESS | Split $\hat{R}$ |
|---|---|---:|---:|
| `root_r` | 0.001281 ± 0.000233 | 203 | 1.0049 |
| `sigma` | 0.04496 ± 0.0105 | 85 | 1.0222 |
| `lam_h` | 0.2995 ± 0.0476 | 905 | 1.0005 |
| `lam_r` | 0.1728 ± 0.0113 | 800 | 1.0029 |
| `tree.root_height` | 98.08 ± 8.25 | 306 | 1.0120 |
