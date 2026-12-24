# Empirical Non-Markovian Phylodynamics Study (`InfectionAgeCoalescentPrior` + `NUTSOperator`)

Tests whether real genomic alignments distinguish peaked non-Markovian generation intervals ($\text{CV}^2 < 1$) from Markovian exponential dynamics ($\text{CV}^2 = 1$), and quantifies how generation-interval shape (`Gamma`, `LogNormal`, `Weibull`) shifts inferred $R_0$ under joint `HKY85 + StrictClock + 99 internal node heights + McKendrick–von Foerster PDE` inference.

## 1. Ebola Makona 2014–2015 (`N=100`, 18,996 bp): Joint Bayesian NUTS Posteriors

| Model | Wall (s) | $R_0$ (Mean ± SD, ESS) | $\text{CV}^2$ (Mean ± SD, 95% CrI) | $P(\text{CV}^2 < 1)$ | $\rho(R_0, \text{CV}^2)$ | $\log_{10} N_{\text{pop}}$ | Mean Log-Joint |
|---|---:|---|---|---:|---:|---:|---:|
| M0: Markovian Exp (cv2=1.0) | 23.2 | 1.290 ± 0.012 (199) | 1.00 (fixed) | 0.00 | — | 4.18 ± 0.12 | -30328.4 |
| M1: Peaked Gamma (cv2=0.37) | 24.1 | 1.203 ± 0.007 (230) | 0.37 (fixed) | 1.00 | — | 4.28 ± 0.11 | -30330.0 |
| M2: Free-CV² Gamma (1-bin) | 31.8 | 1.235 ± 0.049 (50) | 0.606 ± 0.334 [0.18, 1.39] | 0.88 | +0.98 | 4.26 ± 0.13 | -30329.2 |
| M3: Free-CV² LogNormal (1-bin) | 33.1 | 1.221 ± 0.041 (92) | 0.551 ± 0.342 [0.13, 1.42] | 0.90 | +0.97 | 4.27 ± 0.12 | -30329.9 |
| M4: Free-CV² Weibull (1-bin) | 30.5 | 1.268 ± 0.083 (23) | 0.859 ± 0.638 [0.17, 2.40] | 0.73 | +0.99 | 4.21 ± 0.14 | -30329.3 |
| M5: Free-CV² Gamma (4-bin) | 98.2 | 1.249 ± 0.063 (32) | 0.701 ± 0.440 [0.17, 1.87] | 0.83 | +0.98 | 4.25 ± 0.13 | -30329.0 |

## 2. Ebola Makona Profile Log-Likelihood over $\text{CV}^2$ (Optimizing $R_0, N_{\text{pop}}$)

| $\text{CV}^2$ | Gamma (1-bin) `ll` | Gamma $\hat{R}_0$ | LogNormal `ll` | LogNormal $\hat{R}_0$ | Weibull `ll` | Weibull $\hat{R}_0$ | Gamma (4-bin) `ll` | Gamma (4-bin) $\hat{R}_0$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.15 | -205.91 | 1.198 | -205.88 | 1.198 | -205.96 | 1.199 | -206.02 | 1.199 |
| 0.25 | -205.88 | 1.215 | -205.80 | 1.214 | -205.95 | 1.216 | -205.95 | 1.217 |
| 0.37 | -205.80 | 1.235 | -205.65 | 1.232 | -205.88 | 1.236 | -205.87 | 1.237 |
| 0.50 | -205.77 | 1.257 | -205.55 | 1.252 | -205.84 | 1.258 | -205.79 | 1.258 |
| 0.70 | -205.71 | 1.290 | -205.39 | 1.280 | -205.76 | 1.291 | -205.73 | 1.291 |
| 1.00 | -205.67 | 1.339 | -205.26 | 1.318 | -205.67 | 1.339 | -205.69 | 1.339 |
| 1.40 | -205.68 | 1.405 | -205.23 | 1.363 | -205.62 | 1.401 | -205.76 | 1.405 |

## 3. Dengue Virus (`nextstrain-dengue`, `N=175`, 10,506 bp) Profile Log-Likelihood

| $\text{CV}^2$ | Gamma `ll` | Gamma $\hat{R}_0$ | LogNormal `ll` | LogNormal $\hat{R}_0$ |
|---:|---:|---:|---:|---:|
| 0.15 | -693.66 | 1.053 | -693.58 | 1.053 |
| 0.30 | -693.51 | 1.060 | -693.24 | 1.060 |
| 0.50 | -693.37 | 1.069 | -692.58 | 1.068 |
| 0.75 | -692.99 | 1.080 | -691.34 | 1.079 |
| 1.00 | -692.79 | 1.092 | -690.23 | 1.089 |
| 1.40 | -692.33 | 1.111 | -688.11 | 1.105 |
