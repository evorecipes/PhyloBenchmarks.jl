# Catalyst `@reaction_network` Adjoint NUTS vs MH & Tuned Joint-Topology Ebola Benchmarks

## A1. Single-Pass `ODESCAdjoint` Gradient Scaling (2-Host Zoonotic Spillover, 6 Species, 5 ODE Params)

| Tips (`N`) | Total Dims | Single-Pass Adjoint (ms) | 1 Primal Eval (ms) | Central FD Est (ms) | Adjoint Speedup |
|---:|---:|---:|---:|---:|---:|
| 16 | 22 | 0.54 | 0.07 | 3.0 | **5.6x** |
| 32 | 38 | 0.76 | 0.08 | 6.4 | **8.5x** |
| 64 | 70 | 1.42 | 0.12 | 16.9 | **11.9x** |
| 100 | 106 | 2.69 | 0.17 | 35.6 | **13.2x** |

## A2. Head-to-Head MCMC on 40-Tip (46-Dim) Catalyst Zoonotic Spillover Model

| Sampler | Wall (s) | Min ESS | Med ESS | Min ESS/s | Med ESS/s | Mean Log-Joint |
|---|---:|---:|---:|---:|---:|---:|
| `ReactionNetworkCoalescentPrior` Single-Pass `ODESCAdjoint` Dense-Core NUTS | 22.9 | 704 | 1167 | **30.7** | **50.8** | -9440.3 |
| Classic MH (`Bactrian` + `UpDown` + `StructuredCoalescentBlockOperator`) | 2.3 | 29 | 364 | 12.4 | 157.5 | -9440.3 |

- **NUTS vs MH speedup**: **2.5x** Min ESS/s, **0.3x** Med ESS/s.

## B. Tuned Joint-Topology Ebola Makona (`N=100`, 18,996 bp, 2 Overdispersed Chains, 2,800 Pooled Draws)

| Parameter | Posterior Mean ± SD | Pooled ESS | Split $\hat{R}$ |
|---|---|---:|---:|
| $R_0$ | 1.236 ± 0.051 | 607 | 1.0096 |
| $\text{CV}^2$ | 0.588 ± 0.352 ($P<1=0.88$) | 629 | 1.0022 |
| $\log_{10} N_{\text{pop}}$ | 4.24 ± 0.13 | 832 | 1.0021 |
| Clock rate | 8.79e-04 ± 5.74e-05 | 63 | 1.0584 |
| Root height $H_{\text{root}}$ | 1.680 ± 0.050 | 327 | 1.0164 |

- Total wall time (2 chains): **97.8s**; subsampled unique topologies (every 10th draw): `[73, 72]`; mean log-joint: `-30315.5`.
