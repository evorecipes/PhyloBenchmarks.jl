# Head-to-Head Empirical Phylodynamics Benchmarks vs. BEAST 2.7 (`Mascot 3.0.7` & `BDMM-Prime 2.7.3`)

Single-threaded Apple Silicon comparison using identical empirical alignments, starting dated trees, substitution models (`HKY85 + StrictClock`), and priors across `PhyloInference.jl` + `Phylodynamics.jl` and BEAST 2.7.7.

## 1. Exact Initial Log-Likelihood & Tree-Prior Parity

| Benchmark | BEAST 2 `treeLik` | `PhyloInference` `treeLik` | BEAST 2 Tree Prior | `PhyloInference` Tree Prior | Note |
|---|---:|---:|---:|---:|---|
| A1: HIV-1 D (N=87, Mascot) | -15599.420 | -15599.423 | -898.715 | -901.288 | MASCOT Euler2 vs RK4 |
| A2: Ebola 3-country (N=100, Mascot) | -30225.927 | -30225.928 | -309.658 | -311.167 | MASCOT Euler2 vs RK4 |
| B1: Lassa (N=72, BDMM-Prime) | -76591.232 | -76591.242 | -857.748 | -861.689 | exact Δ=3.94e+00 (+log(2^71/72!)) |
| B2: Ebola Skyline (N=100, BDMM-Prime) | -30225.927 | -30225.928 | -361.230 | -361.230 | exact Δ=3.60e-04 (+log(2^99/100!)) |

## 2. Sampling Efficiency (Wall-Clock Time, Bulk ESS & ESS/s)

| Benchmark | Engine | Wall (s) | States | Min ESS | Med ESS | Min ESS/s | Med ESS/s |
|---|---|---:|---:|---:|---:|---:|---:|
| A1: HIV-1 D (N=87) | BEAST 2.7 Mascot (fix-topo) | 17.14 | 80000 | 3.5 | 243.9 | **0.20** | **14.23** |
| A1: HIV-1 D (N=87) | PhyloInference NUTS (fix-topo) | 25.00 | 400 | 6.5 | 55.2 | **0.26** | **2.21** |
| A1: HIV-1 D (N=87) | PhyloInference MH (fix-topo) | 10.99 | 80000 | 7.4 | 315.6 | **0.67** | **28.72** |
| A2: Ebola 3-country (N=100) | BEAST 2.7 Mascot (fix-topo) | 7.29 | 25000 | 2.3 | 11.7 | **0.31** | **1.61** |
| A2: Ebola 3-country (N=100) | PhyloInference NUTS (fix-topo) | 20.83 | 400 | 88.4 | 142.3 | **4.25** | **6.83** |
| A2: Ebola 3-country (N=100) | PhyloInference MH (fix-topo) | 8.86 | 8000 | 10.8 | 71.5 | **1.22** | **8.07** |
| B1: Lassa (N=72, MTBD) | BEAST 2.7 BDMM-Prime (fix-topo) | 26.97 | 25000 | 2.1 | 25.0 | **0.08** | **0.93** |
| B1: Lassa (N=72, MTBD) | PhyloInference NUTS (fix-topo) | 97.00 | 400 | 4.5 | 164.3 | **0.05** | **1.69** |
| B1: Lassa (N=72, MTBD) | PhyloInference MH (fix-topo) | 13.60 | 25000 | 5.5 | 112.4 | **0.41** | **8.26** |
| B2: Ebola Skyline (N=100) | BEAST 2.7 BDMM-Prime Skyline | 22.97 | 16000 | 3.0 | 10.3 | **0.13** | **0.45** |
| B2: Ebola Skyline (N=100) | PhyloInference Skyline NUTS | 38.96 | 320 | 73.5 | 155.0 | **1.89** | **3.98** |
| B2: Ebola Skyline (N=100) | PhyloInference Skyline MH | 19.41 | 16000 | 7.8 | 62.6 | **0.40** | **3.23** |

## 3. Posterior Mean ± SD Cross-Checks

### A1. HIV-1 Subtype D Posterior Parity (N=87)
| Param | BEAST 2.7 Mascot | PhyloInference NUTS | PhyloInference MH |
|---|---|---|---|
| `TreeHeight` | 27.97 ± 0.35 | 33.47 ± 3.42 | 29.24 ± 1.22 |
| `rate` | 2.089e-03 ± 7.6e-05 | 1.749e-03 ± 1.7e-04 | 2.032e-03 ± 7.1e-05 |
| `kappa` | 7.05 ± 0.35 | 7.01 ± 0.30 | 7.03 ± 0.34 |
| `Ne_FC` | 903.58 ± 330.25 | 274.65 ± 66.17 | 893.83 ± 312.02 |
| `Ne_GP` | 26.54 ± 6.61 | 104.23 ± 46.73 | 29.42 ± 7.73 |

### B1. Lassa Virus MTBD Posterior Parity (N=72)
| Param | BEAST 2.7 BDMM-Prime | PhyloInference NUTS | PhyloInference MH |
|---|---|---|---|
| `TreeHeight` | 124.96 ± 7.99 | 111.10 ± 3.66 | 111.06 ± 3.70 |
| `rate` | 9.743e-04 ± 2.9e-05 | 1.035e-03 ± 2.9e-05 | 1.035e-03 ± 2.9e-05 |
| `kappa` | 22.43 ± 0.64 | 22.20 ± 0.65 | 22.25 ± 0.70 |
| `λ_H` | 0.248 ± 0.031 | 0.257 ± 0.036 | 0.263 ± 0.034 |
| `λ_R` | 0.159 ± 0.012 | 0.165 ± 0.010 | 0.166 ± 0.010 |

### B2. Ebola Makona 2-Epoch Skyline Re(t) Posterior Parity (N=100)
| Parameter | BEAST 2.7 BDMM-Prime | PhyloInference NUTS | PhyloInference MH |
|---|---|---|---|
| `Re (2014 surge) GIN` | 1.11 ± 0.08 | 1.04 ± 0.05 | 1.03 ± 0.05 |
| `Re (2014 surge) LBR` | 1.01 ± 0.04 | 1.11 ± 0.05 | 1.10 ± 0.06 |
| `Re (2014 surge) SLE` | 1.07 ± 0.11 | 1.11 ± 0.05 | 1.09 ± 0.04 |
| `Re (2015 decline) GIN` | 0.60 ± 0.12 | 0.58 ± 0.11 | 0.56 ± 0.13 |
| `Re (2015 decline) LBR` | 0.58 ± 0.10 | 0.56 ± 0.12 | 0.58 ± 0.13 |
| `Re (2015 decline) SLE` | 0.90 ± 0.05 | 0.91 ± 0.05 | 0.91 ± 0.05 |


_Total benchmark runtime: 333.3 s_
