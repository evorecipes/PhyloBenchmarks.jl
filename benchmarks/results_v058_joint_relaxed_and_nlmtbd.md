# v0.5.8 / v0.4.8 Benchmarks: Joint-Topology Relaxed Clocks & Nonlinear `ReactionNetworkMTBDPrior`

## Part A: Joint-Topology + Relaxed-Clock NCP NUTS on Lassa (`N=72`, 221 dims, 2 parallel chains)

- **UCLN + MTBD**: `118.7s`, `18` unique topologies; `sd_r` `Rhat=1.119`, `mean_r` `Rhat=1.108`, `H_root` `Rhat=1.211`
- **AutocorrelatedBMClock + MTBD**: `116.2s`, `28` unique topologies; `sigma` `Rhat=NaN`, `root_r` `Rhat=NaN`, `H_root` `Rhat=1.398`

## Part B: Nonlinear `ReactionNetworkMTBDPrior` Single-Pass Reverse Adjoint (`N=40`, `D=46`)

- **Single gradient**: `1.84 ms` (Adjoint) vs `231.74 ms` (Central FD) — **125.7x speedup**
- **NUTS**: `30.5s`, Med ESS = `280` (`9.19/s`), Min ESS = `160` (`5.26/s`), mean log-joint = `-9443.79`
- **MH**: `26.2s`, Med ESS = `39` (`1.48/s`), Min ESS = `18` (`0.67/s`), mean log-joint = `-9442.57`
