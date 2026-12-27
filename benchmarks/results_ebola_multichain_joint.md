# Ebola Makona (`N=100`, 18,996 bp): Multi-Chain, Joint-Topology & UCLN Relaxed-Clock Study

All runs use `InfectionAgeCoalescentPrior` (Free-$\text{CV}^2$ Gamma, 1-bin, `HKY85`) with exact single-pass reverse-mode PDE/pruning adjoints and dense-core `NUTSOperator`.

| Regime | Chains (Draws) | Wall (s) | $R_0$ (Mean ± SD, ESS, $\hat{R}$) | $\text{CV}^2$ (Mean ± SD, ESS, $\hat{R}$) | $P(\text{CV}^2 < 1)$ | $\rho(R_0, \text{CV}^2)$ | $H_{\text{root}}$ | Mean Log-Joint |
|---|---:|---:|---|---|---:|---:|---:|---:|
| StrictClock Fixed-MCC (104 dims) | 3 (1,650) | 336.6 | 1.238 ± 0.057 (1075, 1.002) | 0.627 ± 0.403 (1080, 1.001) | 0.85 | +0.98 | 1.680 | -30329.2 |
| StrictClock Joint-Topology (104 dims + topo) | 2 (1,300) | 15.6 | 1.249 ± 0.045 (27, 1.055) | 0.661 ± 0.302 (28, 1.058) | 0.85 | +0.97 | 1.667 | -30319.3 |
| UCLN Relaxed Clock (303 dims, core=7) | 1 (350) | 28.6 | 1.212 ± 0.045 (4, —) | 0.469 ± 0.312 (5, —) | 0.92 | +0.98 | 1.700 | -29004.1 |

- **Joint-Topology exploration**: subsampled unique topologies per chain = `[62, 52]` (every 5th draw).
- **UCLN Relaxed Clock hyperparameters**: `mean_r = 9.34e-04 ± 5.58e-05` (ESS = 6), `sd_r = 0.417 ± 0.063` (ESS = 5), `mean_loglik = -30121.3`.
