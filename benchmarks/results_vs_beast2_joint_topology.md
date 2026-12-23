# Head-to-Head Joint Topology + Phylodynamics Benchmarks: `PhyloInference.jl` + `Phylodynamics.jl` vs. BEAST 2.7.7 (`Mascot 3.0.7` & `BDMM-Prime 2.7.3`)

Single-threaded (`JULIA_NUM_THREADS=1`, BEAST 2.7.7 + BEAGLE CPU, `parallelize="false"`) full tree-space MCMC exploring topology, internal node heights, clock rate, HKY85 `kappa`, and multi-deme / Skyline phylodynamic rates simultaneously (25% burn-in discarded; bulk ESS via `MCMCDiagnosticTools.ess`).

## Wall-Clock ESS/s Comparison

| Benchmark | Engine | Wall (s) | States | States/s | Min ESS/s | Med ESS/s | `treeLik` ESS/s | `TreeLength` ESS/s | Topology Exploration |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| J1: HIV-1 D (N=87, Joint Topo) | BEAST 2.7 Mascot (joint-topo) | 16.23 | 100000 | 6162 | 0.30 | 11.27 | 0.58 | 0.53 | — |
| J1: HIV-1 D (N=87, Joint Topo) | PhyloInference MH (joint-topo) | 10.78 | 100000 | 9273 | 0.34 | 4.25 | 0.89 | 0.34 | 798 topos, RF=72.7 |
| J1: HIV-1 D (N=87, Joint Topo) | PhyloInference NUTS+Topo | 10.80 | 1200 | 111 | 0.26 | 0.66 | 0.66 | 0.33 | 46 topos, RF=47.6 |
| J2: Lassa (N=72, Joint Topo) | BEAST 2.7 BDMM-Prime (joint-topo) | 24.73 | 25000 | 1011 | 0.09 | 0.19 | 0.15 | 0.09 | — |
| J2: Lassa (N=72, Joint Topo) | PhyloInference MH (joint-topo) | 7.40 | 25000 | 3379 | 0.60 | 8.98 | 2.20 | 0.96 | 104 topos, RF=7.0 |
| J2: Lassa (N=72, Joint Topo) | PhyloInference NUTS+Topo | 11.10 | 800 | 72 | 0.12 | 0.70 | 1.27 | 0.70 | 6 topos, RF=6.0 |
| J3: Ebola Skyline (N=100, Joint Topo) | BEAST 2.7 BDMM-Prime Skyline | 22.46 | 20000 | 890 | 0.00 | 0.20 | 0.11 | 0.20 | — |
| J3: Ebola Skyline (N=100, Joint Topo) | PhyloInference Skyline MH | 14.00 | 20000 | 1428 | 0.15 | 3.48 | 0.17 | 0.15 | 473 topos, RF=88.8 |
| J3: Ebola Skyline (N=100, Joint Topo) | PhyloInference Skyline NUTS+Topo | 13.70 | 1000 | 73 | 0.66 | 3.51 | 0.66 | 3.51 | 74 topos, RF=65.3 |

## Posterior Mean ± SD Parity Across Full Tree-Space Exploration

### J1. HIV-1 D Joint-Topology Posterior Parity (N=87)
| Param | BEAST 2.7 Mascot | PhyloInference MH | PhyloInference NUTS+Topo |
|---|---|---|---|
| `TreeHeight` | 29.77 ± 1.93 | 31.01 ± 2.26 | 41.05 ± 4.83 |
| `TreeLength` | 1065.9 ± 26.0 | 1011.5 ± 46.3 | 1454.7 ± 168.8 |
| `treeLik` | -15365.4 ± 9.4 | -15370.7 ± 10.9 | -15452.8 ± 12.0 |
| `rate` | 2.011e-03 ± 6.8e-05 | 2.124e-03 ± 1.0e-04 | 1.504e-03 ± 1.8e-04 |
| `Ne_FC` | 1039.12 ± 356.76 | 967.35 ± 378.67 | 27.78 ± 12.40 |

### J2. Lassa MTBD Joint-Topology Posterior Parity (N=72)
| Param | BEAST 2.7 BDMM-Prime | PhyloInference MH | PhyloInference NUTS+Topo |
|---|---|---|---|
| `TreeHeight` | 121.3 ± 9.7 | 111.1 ± 4.4 | 109.5 ± 3.9 |
| `TreeLength` | 1909.5 ± 69.7 | 1838.5 ± 60.3 | 1833.3 ± 55.2 |
| `treeLik` | -76116.5 ± 12.6 | -76114.0 ± 7.7 | -76113.8 ± 7.1 |
| `λ_H` | 0.254 ± 0.037 | 0.259 ± 0.039 | 0.133 ± 0.010 |
| `λ_R` | 0.162 ± 0.016 | 0.167 ± 0.012 | 0.201 ± 0.011 |

### J3. Ebola 3-Country 2-Epoch Skyline Joint-Topology Posterior Parity (N=100)
| Param | BEAST 2.7 BDMM-Prime | PhyloInference MH | PhyloInference NUTS+Topo |
|---|---|---|---|
| `TreeHeight` | 1.769 ± 0.000 | 1.744 ± 0.049 | 1.697 ± 0.061 |
| `TreeLength` | 29.18 ± 0.55 | 25.36 ± 0.95 | 24.45 ± 0.94 |
| `treeLik` | -30140.3 ± 8.8 | -30128.5 ± 6.9 | -30141.3 ± 6.3 |
| `Re_2014_GIN` | 0.91 ± 0.10 | 1.02 ± 0.05 | 1.05 ± 0.05 |
| `Re_2014_LBR` | 1.06 ± 0.06 | 1.10 ± 0.04 | 1.10 ± 0.05 |
| `Re_2014_SLE` | 1.19 ± 0.00 | 1.12 ± 0.05 | 1.11 ± 0.05 |
| `Re_2015_GIN` | 0.58 ± 0.12 | 0.55 ± 0.11 | 0.57 ± 0.11 |
| `Re_2015_LBR` | 0.58 ± 0.13 | 0.56 ± 0.10 | 0.55 ± 0.12 |
| `Re_2015_SLE` | 0.89 ± 0.00 | 0.92 ± 0.06 | 0.91 ± 0.05 |

