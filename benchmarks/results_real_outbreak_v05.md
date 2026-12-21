# Real-Outbreak End-to-End Phylodynamic Analysis (`PhyloInference v0.5.0` + `Phylodynamics v0.4.2`)

Executed on empirical outbreak datasets from `PhyloBenchmarks.jl` using `PhyloInference v0.5.0` and `Phylodynamics v0.4.2`.

## 1. Lassa Virus Rodent–Human Spillover (`lassa-mastomys-human-andersen2015`, N = 72, 7,429 bp)

| Stage | Metric | Result |
|---|---|---|
| `warmstart_phylodynamics` (`:treedater`) | Clock rate / tMRCA / runtime | `8.918e-04 subs/site/yr` / `1847.4` (height `165.1 yr`) / `2.46 s` |
| `MTBDPrior` O(N) height gradient | Time per grad / max \|analytic − FD\| | `4.00 ms` / `1.94e-06` |
| Joint `NUTSOperator` (72 tips × 7,429 bp) | Runtime / post-burnin draws | `51.8 s` / `75` draws |
| Posterior `rate` / `kappa` / `tMRCA` | Mean ± SD | `1.061e-03 ± 2.49e-05` / `22.17 ± 0.65` / `1904.7 ± 3.1` |
| Posterior `λ_HH` / `λ_R→H` / `λ_RR` | Mean ± SD (yr⁻¹) | `0.129 ± 0.012` / `0.036 ± 0.009` / `0.225 ± 0.027` |
| `posterior_branch_jumps` (Van Loan + M11 maps) | `rodent→human` / `human→rodent` / `P(root=rodent)` | `88.63 ± 1.18` / `32.91 ± 1.04` / `0.999` |
| `structural_tree_ppc` (`:NB2`) | Mahalanobis χ² (df=12, p=0.000) / cherry r | `125.85` / obs `0.774` vs pred `0.057 ± 0.249` (z=`2.88`) |

## 2. Ebola Makona 2014–2015 West Africa (`ebola-makona-100-dudas2017`, N = 100, 18,996 bp, GIN/LBR/SLE)

### 2A. Continuum `InfectionAgeCoalescentPrior` (WHO Serial Interval τ̄ = 15.3 days)

| Kernel | Optimal β₀ (yr⁻¹) | Implied R₀ | Max Log-Likelihood | ∂ll/∂β₀ (AD) | ∂ll/∂CV² (AD) |
|---|---:|---:|---:|---:|---:|
| LogNormal (CV²=0.35) | 30.0 | 1.26 | -216.02 | -15.510 | +53.31 |
| Weibull (CV²=0.35) | 30.0 | 1.26 | -214.63 | -12.531 | +47.35 |
| Gamma (CV²=0.35) | 30.0 | 1.26 | -215.03 | -13.544 | +50.71 |
| Exponential (CV²=1.0) | 32.0 | 1.34 | -214.77 | -0.086 | -3.71 |

### 2B. 3-Country Structured-Coalescent Reverse-Mode Adjoint (N = 100 tips, m = 3)

| Likelihood | Reverse Adjoint (ms) | Chunked ForwardDiff (ms) | Speedup | Max \|grad err\| |
|---|---:|---:|---:|---:|
| `:PL2` | 2.40 | 24.67 | 10.3× | 7.77e-15 |
| `:SC` | 4.70 | 37.44 | 8.0× | 7.77e-15 |

### 2C. 20-Tip Full-Genome (18,996 bp) `MGPPrior` (`SCBridgeGuide`, `HeightStratifiedLorentzSPR`, `AVMVN`) & Multi-Fidelity Evidence

| Component | Result |
|---|---|
| PF Prefix-Checkpoint Reuse | `HeightStratifiedLorentzSPROperator`: **68.0%** (38/60 moves) vs `LorentzSPROperator`: **16.6%** (35/60 moves) |
| Joint `MGPPrior` + `SCBridgeGuide` + `AVMVN` MCMC | `3.8 s` (40 draws) · λ = `20.69 ± 0.01 yr⁻¹` · clock rate = `7.731e-04 ± 7.64e-05 subs/site/yr` |
| `H1` (μ = 26 yr⁻¹, `:is2_psis`) | `log Z = -27214.32 ± 51.45` (`surr = -27693.47`, `bridge = +479.15`, Pareto `k̂ = -0.99`) |
| `H1` (μ = 26 yr⁻¹, `:annealed_pf`) | `log Z = -27214.93 ± 26.41` (`surr = -27693.31`, `bridge = +478.38`) |
| `H2` (μ = 6 yr⁻¹, `:is2_psis`) | `log Z = -27180.54 ± 2.44` (`surr = -27229.44`, `bridge = +48.90`, Pareto `k̂ = -0.49`) |
| `log_bayes_factor(H1, H2)` | **-33.79** |

_Total elapsed wall time: 109.0 s_
