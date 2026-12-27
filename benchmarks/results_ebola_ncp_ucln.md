# 303-Dim Ebola Makona (`N=100`, 18,996 bp) UCLN Benchmark: Centered vs Non-Centered (NCP) NUTS

Compares centered (`ncp_branch_rates = false`) vs non-centered (`ncp_branch_rates = true`, default) `BranchRatePrior` parameterization inside dense-core `NUTSOperator` (`core = 7`, `max_depth = 5`, 450 post-burnin draws) with exact $O(N)$ analytical branch-rate gradients.

| Parameterization | Wall (s) | $R_0$ (ESS) | $\text{CV}^2$ (ESS) | `mean_r` (ESS) | `sd_r` (ESS) | $H_{\text{root}}$ (ESS) | Min ESS/s |
|---|---:|---|---|---|---|---|---:|
| Centered NUTS (ncp=false) | 36.0 | 1.236 ± 0.051 (628) | 0.622 ± 0.363 (570) | 9.27e-04 (26) | 0.407 ± 0.072 (25) | 1.690 (146) | **0.70** |
| NCP NUTS (ncp=true) | 38.3 | 1.235 ± 0.057 (293) | 0.615 ± 0.402 (271) | 9.14e-04 (469) | 0.387 ± 0.081 (172) | 1.685 (638) | **4.49** |

- **NCP vs Centered Min ESS/s speedup**: **6.4x** (`sd_r` ESS: `25` → `172`).
- **2-Chain Overdispersed NCP (`1,000` pooled draws, 87.7s)**: `R0 = 1.236 ± 0.057` (ESS=947, Rhat=1.0021), `cv2 = 0.622 ± 0.413` (ESS=980, Rhat=1.0021, P<1=0.85), `sd_r = 0.386 ± 0.084` (ESS=398, Rhat=1.0020), `H_root = 1.688` (ESS=1013, Rhat=1.0023).
