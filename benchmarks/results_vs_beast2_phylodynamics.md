# Head-to-Head Empirical Phylodynamics Benchmarks vs. BEAST 2.7 (`Mascot 3.0.7` & `BDMM-Prime 2.7.3`)

Single-threaded Apple Silicon comparison using identical empirical alignments, starting dated trees, substitution models (`HKY85 + StrictClock`), and priors across `PhyloInference.jl` + `Phylodynamics.jl` and BEAST 2.7.7.

## 1. Exact Initial Log-Likelihood & Tree-Prior Parity

| Benchmark | BEAST 2 `treeLik` | `PhyloInference` `treeLik` | BEAST 2 Tree Prior | `PhyloInference` Tree Prior | Note |
|---|---:|---:|---:|---:|---|
| A1: HIV-1 D (N=87, Mascot) | -15599.420 | -15599.423 | -898.715 | -901.288 | MASCOT Euler2 vs RK4 |
| A2: Ebola 3-country (N=100, Mascot) | -30225.927 | -30225.928 | -309.658 | -311.167 | MASCOT Euler2 vs RK4 |
| B1: Lassa (N=72, BDMM-Prime) | -76591.232 | -76591.242 | -857.748 | -861.689 | exact Δ=3.94e+00 (+log(2^71/72!)) |
| B2: Ebola Skyline (N=100, BDMM-Prime) | -30225.927 | -30225.928 | -361.230 | -361.230 | exact Δ=3.52e-04 (+log(2^99/100!)) |

## 2. Sampling Efficiency (Wall-Clock Time, Bulk ESS & ESS/s)

| Benchmark | Engine | Wall (s) | States | Min ESS | Med ESS | Min ESS/s | Med ESS/s |
|---|---|---:|---:|---:|---:|---:|---:|
| A1: HIV-1 D (N=87) | BEAST 2.7 Mascot (fix-topo) | 16.58 | 80000 | 3.5 | 243.9 | **0.21** | **14.71** |
| A1: HIV-1 D (N=87) | PhyloInference NUTS (fix-topo) | 26.66 | 280 | 4.2 | 11.8 | **0.16** | **0.44** |
| A1: HIV-1 D (N=87) | PhyloInference MH (fix-topo) | 12.40 | 80000 | 7.4 | 315.6 | **0.60** | **25.45** |
| A2: Ebola 3-country (N=100) | BEAST 2.7 Mascot (fix-topo) | 7.60 | 25000 | 2.3 | 11.7 | **0.30** | **1.54** |
| A2: Ebola 3-country (N=100) | PhyloInference NUTS (fix-topo) | 51.28 | 240 | 25.9 | 74.3 | **0.50** | **1.45** |
| A2: Ebola 3-country (N=100) | PhyloInference MH (fix-topo) | 9.43 | 8000 | 10.8 | 71.5 | **1.14** | **7.58** |
| B1: Lassa (N=72, MTBD) | BEAST 2.7 BDMM-Prime (fix-topo) | 26.63 | 25000 | 2.1 | 25.0 | **0.08** | **0.94** |
| B1: Lassa (N=72, MTBD) | PhyloInference NUTS (fix-topo) | 47.07 | 240 | 7.2 | 99.5 | **0.15** | **2.11** |
| B1: Lassa (N=72, MTBD) | PhyloInference MH (fix-topo) | 11.50 | 8000 | 1.7 | 58.2 | **0.15** | **5.06** |
| B2: Ebola Skyline (N=100) | BEAST 2.7 BDMM-Prime Skyline | 21.99 | 16000 | 3.0 | 10.3 | **0.14** | **0.47** |
| B2: Ebola Skyline (N=100) | PhyloInference Skyline NUTS | 60.11 | 90 | 6.9 | 33.2 | **0.12** | **0.55** |
| B2: Ebola Skyline (N=100) | PhyloInference Skyline MH | 78.95 | 8000 | 3.3 | 38.6 | **0.04** | **0.49** |

## 3. Posterior Mean ± SD Cross-Checks

### A1. HIV-1 Subtype D Posterior Parity (N=87)
| Param | BEAST 2.7 Mascot | PhyloInference NUTS | PhyloInference MH |
|---|---|---|---|
| `TreeHeight` | 27.97 ± 0.35 | 34.54 ± 3.29 | 29.24 ± 1.22 |
| `rate` | 2.089e-03 ± 7.6e-05 | 1.697e-03 ± 1.7e-04 | 2.032e-03 ± 7.1e-05 |
| `kappa` | 7.05 ± 0.35 | 7.03 ± 0.33 | 7.03 ± 0.34 |
| `Ne_FC` | 903.58 ± 330.25 | 282.54 ± 67.64 | 893.83 ± 312.02 |
| `Ne_GP` | 26.54 ± 6.61 | 112.06 ± 46.70 | 29.42 ± 7.73 |

### B1. Lassa Virus MTBD Posterior Parity (N=72)
| Param | BEAST 2.7 BDMM-Prime | PhyloInference NUTS | PhyloInference MH |
|---|---|---|---|
| `TreeHeight` | 124.96 ± 7.99 | 112.15 ± 3.78 | 121.37 ± 8.38 |
| `rate` | 9.743e-04 ± 2.9e-05 | 1.029e-03 ± 3.2e-05 | 9.647e-04 ± 6.5e-05 |
| `kappa` | 22.43 ± 0.64 | 22.26 ± 0.57 | 22.25 ± 0.72 |
| `λ_H` | 0.248 ± 0.031 | 0.255 ± 0.035 | 0.248 ± 0.030 |
| `λ_R` | 0.159 ± 0.012 | 0.166 ± 0.009 | 0.161 ± 0.010 |

### B2. Ebola Makona 2-Epoch Skyline Re(t) Posterior Parity (N=100)
| Parameter | BEAST 2.7 BDMM-Prime | PhyloInference NUTS | PhyloInference MH |
|---|---|---|---|
| `Re (2014 surge) GIN` | 1.11 ± 0.08 | 1.04 ± 0.05 | 1.02 ± 0.05 |
| `Re (2014 surge) LBR` | 1.01 ± 0.04 | 1.10 ± 0.04 | 1.08 ± 0.06 |
| `Re (2014 surge) SLE` | 1.07 ± 0.11 | 1.09 ± 0.05 | 1.09 ± 0.04 |
| `Re (2015 decline) GIN` | 0.60 ± 0.12 | 0.54 ± 0.13 | 0.62 ± 0.15 |
| `Re (2015 decline) LBR` | 0.58 ± 0.10 | 0.58 ± 0.11 | 0.55 ± 0.13 |
| `Re (2015 decline) SLE` | 0.90 ± 0.05 | 0.91 ± 0.06 | 0.92 ± 0.06 |


_Total benchmark runtime: 398.1 s_
