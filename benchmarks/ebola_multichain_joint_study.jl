#!/usr/bin/env julia
# ==============================================================================
# Ebola Makona 2014–2015 (N=100, 18,996 bp) High-ESS Multi-Chain, Joint-Topology,
# and UCLN Relaxed-Clock Non-Markovian Study (`InfectionAgeCoalescentPrior`)
#
# Closes Part 1C & validates Part 3A on real empirical genomic data:
#   1. Multi-chain split-Rhat & high-ESS check (3 overdispersed chains, 900 iters
#      each, 200 burnin -> 2,100 pooled draws) for Free-CV² Gamma (1-bin) + StrictClock.
#   2. Joint-topology + continuous dense-core NUTS (2 chains, 700 iters, 150 burnin)
#      combining NUTSOperator with NarrowExchange, WideExchange, BactrianSubtreeSlide.
#   3. 303-dim UCLN Relaxed Clock + Free-CV² Gamma (1-bin) dense-core NUTS
#      (6 core hyperparameters + root height in dense core; 198 branch rates +
#      98 non-root internal node heights diagonal), comparing against StrictClock.
# ==============================================================================

using PhyloBenchmarks
using Phylodynamics
using PhyloInference
using Distributions
using ForwardDiff
using LinearAlgebra
using MCMCChains
using Printf
using Random
using Statistics

const RESULTS_MD  = joinpath(@__DIR__, "results_ebola_multichain_joint.md")
const RESULTS_CSV = joinpath(@__DIR__, "results_ebola_multichain_joint.csv")

function multi_ess_rhat(chains::Vector{Vector{Float64}})
    n = minimum(length.(chains))
    k = length(chains)
    mat = Matrix{Float64}(undef, n, k)
    for c in 1:k
        mat[:, c] .= chains[c][1:n]
    end
    e = Float64(MCMCChains.MCMCDiagnosticTools.ess(mat))
    r = k >= 2 ? Float64(MCMCChains.MCMCDiagnosticTools.rhat(mat)) : NaN
    return (ess = isfinite(e) ? max(e, 0.0) : 0.0, rhat = isfinite(r) ? r : NaN)
end

function summarize_pooled(chains::Vector{Vector{Float64}})
    all_v = reduce(vcat, chains)
    qs = quantile(all_v, [0.025, 0.5, 0.975])
    diag = multi_ess_rhat(chains)
    return (mean = mean(all_v), sd = std(all_v), q025 = qs[1], med = qs[2], q975 = qs[3],
            ess = diag.ess, rhat = diag.rhat)
end

function tree_topology_key(tr::TimeTree)
    # Canonical bipartition set of internal clades
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    clades = Vector{BitSet}(undef, ntot)
    for i in 1:nt
        clades[i] = BitSet([i])
    end
    for u in PhyloInference.postorder_nodes(tr)
        u <= nt && continue
        bs = BitSet()
        for ch in tr.children[u]
            union!(bs, clades[ch])
        end
        clades[u] = bs
    end
    r = root_node(tr)
    return sort!([collect(clades[u]) for u in (nt+1):ntot if u != r])
end

function profile_init(tr::TimeTree, t0::Float64, mean_dur::Float64, cv2::Float64)
    kern = kernel_gamma(mean_dur, cv2)
    best_ll = -Inf; best_R0 = 1.25; best_N = 2.0e4
    for R0 in 1.12:0.03:1.48, lN in 4.0:0.3:5.5
        Npop = 10.0^lN
        p = InfectionAgeCoalescentPrior(kern, R0 / mean_dur, Npop;
            I0 = 1.0, t0 = t0, h = 0.0025, n_age_bins = 1, res = 140, likelihood = :SC)
        ll = tree_logpdf(p, tr)
        if isfinite(ll) && ll > best_ll
            best_ll = ll; best_R0 = R0; best_N = Npop
        end
    end
    return (R0 = best_R0, Npop = best_N)
end

function build_strict_dag(tr_eb::TimeTree, aln_eb, freqs_eb, t0_eb::Float64, mean_dur_eb::Float64;
                          cv2_init::Float64 = 0.50)
    ini = profile_init(tr_eb, t0_eb, mean_dur_eb, cv2_init)
    dag = @phylomodel begin
        kappa ~ LogNormal(log(5.0), 0.5)
        rate  ~ LogNormal(log(1.1e-3), 0.4)
        R0    ~ Truncated(LogNormal(log(1.30), 0.25), 1.02, 4.0)
        cv2   ~ Truncated(LogNormal(log(0.50), 0.65), 0.08, 2.5)
        Npop  ~ LogNormal(log(2.0e4), 1.5)
        tree  ~ InfectionAgeCoalescentPrior(
            kernel_gamma(mean_dur_eb, cv2), R0 / mean_dur_eb, Npop;
            I0 = 1.0, t0 = t0_eb, h = 0.0025, n_age_bins = 1,
            res = 140, likelihood = :SC, min_substeps = 2
        ) => copy(tr_eb)
        seq   ~ PhyloCTMC(tree, HKY85(kappa, freqs_eb); clock = StrictClock(rate))
    end
    set_value!(dag, :kappa, 5.0)
    set_value!(dag, :rate, 1.1e-3)
    set_value!(dag, :R0, ini.R0)
    set_value!(dag, :cv2, cv2_init)
    set_value!(dag, :Npop, ini.Npop)
    clamp!(dag, :seq, aln_eb)
    evaluate!(dag; force_full = true)
    return dag
end

function main()
    println("=========================================================================")
    println("EBOLA MAKONA (N=100, 18,996 bp): MULTI-CHAIN, JOINT-TOPOLOGY & UCLN STUDY")
    println("=========================================================================")
    flush(stdout)

    ds_eb = load_dataset("ebola-makona-100-dudas2017")
    tip_map_eb = Dict(t.tip_id => t for t in ds_eb.tips)
    tr_eb = read_newick(ds_eb.newick; rooted = true)
    tr_eb.max_tip_date = Float64(ds_eb.metadata["max_tip_year"])
    for i in 1:ntips(tr_eb); tr_eb.tip_dates[i] = tip_map_eb[tr_eb.tip_labels[i]].sample_year; end
    aln_eb = read_fasta(ds_eb.sequences_path)
    freqs_eb = PhyloInference.empirical_frequencies(aln_eb)
    rh_eb = root_height(tr_eb)
    t0_eb = tr_eb.max_tip_date - (rh_eb + 0.15)
    mean_dur_eb = 15.0 / 365.0

    # Warmup JIT cleanly
    dag_w = build_strict_dag(tr_eb, aln_eb, freqs_eb, t0_eb, mean_dur_eb; cv2_init = 0.50)
    op_w = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                        max_depth = 3, step_size = 0.01, target_accept = 0.85,
                        adapt_mass = true, dense_core = true, weight = 20.0)
    sample_mcmc(dag_w; operators = [op_w], n_iter = 4, burnin = 2, rng = MersenneTwister(1))

    # --------------------------------------------------------------------------
    # 1. Multi-Chain Split-Rhat & High-ESS Verification (3 overdispersed chains)
    # --------------------------------------------------------------------------
    println("\n--- Part 1: 3-Chain Overdispersed Multi-Chain NUTS (M2: Free-CV² Gamma 1-bin, StrictClock) ---")
    flush(stdout)
    init_cv2s = [0.25, 0.55, 1.10]
    seeds_mc = [1001, 2002, 3003]
    mc_R0 = Vector{Float64}[]; mc_cv2 = Vector{Float64}[]; mc_lN = Vector{Float64}[]
    mc_rate = Vector{Float64}[]; mc_h = Vector{Float64}[]; mc_lj = Vector{Float64}[]
    t_mc_total = 0.0
    for (ci, (cv0, sd)) in enumerate(zip(init_cv2s, seeds_mc))
        dag = build_strict_dag(tr_eb, aln_eb, freqs_eb, t0_eb, mean_dur_eb; cv2_init = cv0)
        op_nuts = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                               max_depth = 5, step_size = 0.01, target_accept = 0.85,
                               adapt_mass = true, dense_core = true, weight = 20.0)
        t_c = @elapsed post = sample_mcmc(
            dag; operators = [op_nuts], n_iter = 750, burnin = 200, thin = 1,
            rng = MersenneTwister(sd)
        )
        t_mc_total += t_c
        push!(mc_R0, Float64.(post.params[:R0]))
        push!(mc_cv2, Float64.(post.params[:cv2]))
        push!(mc_lN, log10.(Float64.(post.params[:Npop])))
        push!(mc_rate, Float64.(post.params[:rate]))
        push!(mc_h, Float64[root_height(t) for t in post.trees[:tree]])
        push!(mc_lj, Float64.(post.logjoint))
        @printf("  Chain %d (init cv2=%.2f): %5.1fs | R0=%.3f±%.3f | cv2=%.3f±%.3f | H=%.3f | mean_lj=%.1f\n",
                ci, cv0, t_c, mean(mc_R0[end]), std(mc_R0[end]),
                mean(mc_cv2[end]), std(mc_cv2[end]), mean(mc_h[end]), mean(mc_lj[end]))
        flush(stdout)
    end
    s_mc_R0   = summarize_pooled(mc_R0)
    s_mc_cv2  = summarize_pooled(mc_cv2)
    s_mc_lN   = summarize_pooled(mc_lN)
    s_mc_rate = summarize_pooled(mc_rate)
    s_mc_h    = summarize_pooled(mc_h)
    mc_p_lt1  = mean(reduce(vcat, mc_cv2) .< 1.0)
    mc_corr   = cor(reduce(vcat, mc_R0), reduce(vcat, mc_cv2))
    @printf("  POOLED 3-Chain (1650 draws, %.1fs):\n", t_mc_total)
    @printf("    R0    = %.3f ± %.3f [%.3f, %.3f] | ESS = %5.0f | Rhat = %.4f\n",
            s_mc_R0.mean, s_mc_R0.sd, s_mc_R0.q025, s_mc_R0.q975, s_mc_R0.ess, s_mc_R0.rhat)
    @printf("    cv2   = %.3f ± %.3f [%.3f, %.3f] | ESS = %5.0f | Rhat = %.4f | P(cv2<1)=%.2f | r(R0,cv2)=%+.2f\n",
            s_mc_cv2.mean, s_mc_cv2.sd, s_mc_cv2.q025, s_mc_cv2.q975, s_mc_cv2.ess, s_mc_cv2.rhat, mc_p_lt1, mc_corr)
    @printf("    log10N= %.2f ± %.2f | ESS = %5.0f | Rhat = %.4f\n",
            s_mc_lN.mean, s_mc_lN.sd, s_mc_lN.ess, s_mc_lN.rhat)
    @printf("    rate  = %.2e ± %.2e | ESS = %5.0f | Rhat = %.4f\n",
            s_mc_rate.mean, s_mc_rate.sd, s_mc_rate.ess, s_mc_rate.rhat)
    @printf("    H_root= %.3f ± %.3f | ESS = %5.0f | Rhat = %.4f\n",
            s_mc_h.mean, s_mc_h.sd, s_mc_h.ess, s_mc_h.rhat)
    flush(stdout)

    # --------------------------------------------------------------------------
    # 2. Joint-Topology + Dense-Core NUTS (2 overdispersed chains)
    # --------------------------------------------------------------------------
    println("\n--- Part 2: Joint-Topology + Continuous Dense-Core NUTS (2 chains, Free-CV² Gamma 1-bin) ---")
    flush(stdout)
    jt_R0 = Vector{Float64}[]; jt_cv2 = Vector{Float64}[]; jt_lN = Vector{Float64}[]
    jt_rate = Vector{Float64}[]; jt_h = Vector{Float64}[]; jt_lj = Vector{Float64}[]
    jt_unique_topos = Int[]
    t_jt_total = 0.0
    for (ci, (cv0, sd)) in enumerate(zip([0.30, 0.90], [4004, 5005]))
        dag = build_strict_dag(tr_eb, aln_eb, freqs_eb, t0_eb, mean_dur_eb; cv2_init = cv0)
        ops = [
            NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                         max_depth = 4, step_size = 0.01, target_accept = 0.85,
                         adapt_mass = true, dense_core = true, weight = 12.0),
            NarrowExchangeOperator(:tree; weight = 15.0),
            WideExchangeOperator(:tree; weight = 3.0),
            BactrianSubtreeSlideOperator(:tree; sigma = 0.15 * rh_eb, weight = 12.0)
        ]
        t_c = @elapsed post = sample_mcmc(
            dag; operators = ops, n_iter = 900, burnin = 250, thin = 1,
            rng = MersenneTwister(sd)
        )
        t_jt_total += t_c
        push!(jt_R0, Float64.(post.params[:R0]))
        push!(jt_cv2, Float64.(post.params[:cv2]))
        push!(jt_lN, log10.(Float64.(post.params[:Npop])))
        push!(jt_rate, Float64.(post.params[:rate]))
        push!(jt_h, Float64[root_height(t) for t in post.trees[:tree]])
        push!(jt_lj, Float64.(post.logjoint))
        ut = length(unique(tree_topology_key.(post.trees[:tree][1:5:end])))
        push!(jt_unique_topos, ut)
        @printf("  JT Chain %d (init cv2=%.2f): %5.1fs | R0=%.3f±%.3f | cv2=%.3f±%.3f | H=%.3f | uniq_topos(sub)=%d | mean_lj=%.1f\n",
                ci, cv0, t_c, mean(jt_R0[end]), std(jt_R0[end]),
                mean(jt_cv2[end]), std(jt_cv2[end]), mean(jt_h[end]), ut, mean(jt_lj[end]))
        flush(stdout)
    end
    s_jt_R0   = summarize_pooled(jt_R0)
    s_jt_cv2  = summarize_pooled(jt_cv2)
    s_jt_lN   = summarize_pooled(jt_lN)
    s_jt_rate = summarize_pooled(jt_rate)
    s_jt_h    = summarize_pooled(jt_h)
    jt_p_lt1  = mean(reduce(vcat, jt_cv2) .< 1.0)
    jt_corr   = cor(reduce(vcat, jt_R0), reduce(vcat, jt_cv2))
    @printf("  POOLED Joint-Topo (1300 draws, %.1fs, uniq_topos=%s):\n", t_jt_total, string(jt_unique_topos))
    @printf("    R0    = %.3f ± %.3f [%.3f, %.3f] | ESS = %5.0f | Rhat = %.4f\n",
            s_jt_R0.mean, s_jt_R0.sd, s_jt_R0.q025, s_jt_R0.q975, s_jt_R0.ess, s_jt_R0.rhat)
    @printf("    cv2   = %.3f ± %.3f [%.3f, %.3f] | ESS = %5.0f | Rhat = %.4f | P(cv2<1)=%.2f | r(R0,cv2)=%+.2f\n",
            s_jt_cv2.mean, s_jt_cv2.sd, s_jt_cv2.q025, s_jt_cv2.q975, s_jt_cv2.ess, s_jt_cv2.rhat, jt_p_lt1, jt_corr)
    @printf("    H_root= %.3f ± %.3f | ESS = %5.0f | Rhat = %.4f | mean_lj=%.1f\n",
            s_jt_h.mean, s_jt_h.sd, s_jt_h.ess, s_jt_h.rhat, mean(reduce(vcat, jt_lj)))
    flush(stdout)

    # --------------------------------------------------------------------------
    # 3. 303-dim UCLN Relaxed Molecular Clock + Free-CV² InfectionAge PDE NUTS
    # --------------------------------------------------------------------------
    println("\n--- Part 3: 303-dim UCLN Relaxed Clock + Free-CV² InfectionAge PDE (Dense-Core NUTS) ---")
    flush(stdout)
    ntot_eb = ntotal_nodes(tr_eb)
    r_idx_eb = root_node(tr_eb)
    init_br = fill(1.1e-3, ntot_eb)
    init_br[r_idx_eb] = 1.0
    ini_u = profile_init(tr_eb, t0_eb, mean_dur_eb, 0.50)

    dag_ucln = @phylomodel begin
        kappa    ~ LogNormal(log(5.0), 0.5)
        mean_r   ~ LogNormal(log(1.1e-3), 0.4)
        sd_r     ~ LogNormal(log(0.25), 0.5)
        R0       ~ Truncated(LogNormal(log(1.30), 0.25), 1.02, 4.0)
        cv2      ~ Truncated(LogNormal(log(0.50), 0.65), 0.08, 2.5)
        Npop     ~ LogNormal(log(2.0e4), 1.5)
        tree     ~ InfectionAgeCoalescentPrior(
            kernel_gamma(mean_dur_eb, cv2), R0 / mean_dur_eb, Npop;
            I0 = 1.0, t0 = t0_eb, h = 0.0025, n_age_bins = 1,
            res = 140, likelihood = :SC, min_substeps = 2
        ) => copy(tr_eb)
        br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot_eb, r_idx_eb) => copy(init_br)
        seq      ~ PhyloCTMC(tree, HKY85(kappa, freqs_eb);
                             clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
    end
    set_value!(dag_ucln, :kappa, 5.0)
    set_value!(dag_ucln, :mean_r, 1.1e-3)
    set_value!(dag_ucln, :sd_r, 0.25)
    set_value!(dag_ucln, :R0, ini_u.R0)
    set_value!(dag_ucln, :cv2, 0.50)
    set_value!(dag_ucln, :Npop, ini_u.Npop)
    clamp!(dag_ucln, :seq, aln_eb)
    evaluate!(dag_ucln; force_full = true)

    prob_u = PhyloInference.compile_continuous_block(dag_ucln; include_trees = true)
    core_u = PhyloInference._extract_core_indices(prob_u, 24)
    @printf("  UCLN block dim = %d | dense_core dim = %d (indices: %s)\n", prob_u.dim, length(core_u), string(core_u))
    flush(stdout)

    op_u = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                        max_depth = 4, step_size = 0.008, target_accept = 0.85,
                        adapt_mass = true, dense_core = true, weight = 20.0)
    t_ucln = @elapsed post_u = sample_mcmc(
        dag_ucln; operators = [op_u], n_iter = 500, burnin = 150, thin = 1,
        rng = MersenneTwister(6006)
    )
    u_R0   = summarize_pooled([Float64.(post_u.params[:R0])])
    u_cv2  = summarize_pooled([Float64.(post_u.params[:cv2])])
    u_lN   = summarize_pooled([log10.(Float64.(post_u.params[:Npop]))])
    u_mr   = summarize_pooled([Float64.(post_u.params[:mean_r])])
    u_sr   = summarize_pooled([Float64.(post_u.params[:sd_r])])
    u_h    = summarize_pooled([Float64[root_height(t) for t in post_u.trees[:tree]]])
    u_p_lt1 = mean(Float64.(post_u.params[:cv2]) .< 1.0)
    u_corr  = cor(Float64.(post_u.params[:R0]), Float64.(post_u.params[:cv2]))
    u_mlj   = mean(Float64.(post_u.logjoint))
    u_mll   = mean(Float64.(post_u.loglikelihood))
    @printf("  UCLN 303-dim NUTS (350 post-burnin draws, %.1fs):\n", t_ucln)
    @printf("    R0     = %.3f ± %.3f [%.3f, %.3f] | ESS = %4.0f\n", u_R0.mean, u_R0.sd, u_R0.q025, u_R0.q975, u_R0.ess)
    @printf("    cv2    = %.3f ± %.3f [%.3f, %.3f] | ESS = %4.0f | P(cv2<1)=%.2f | r(R0,cv2)=%+.2f\n",
            u_cv2.mean, u_cv2.sd, u_cv2.q025, u_cv2.q975, u_cv2.ess, u_p_lt1, u_corr)
    @printf("    mean_r = %.2e ± %.2e (ESS=%.0f) | sd_r = %.3f ± %.3f (ESS=%.0f)\n",
            u_mr.mean, u_mr.sd, u_mr.ess, u_sr.mean, u_sr.sd, u_sr.ess)
    @printf("    H_root = %.3f ± %.3f (ESS=%.0f) | mean_ll = %.1f | mean_lj = %.1f\n",
            u_h.mean, u_h.sd, u_h.ess, u_mll, u_mlj)

    # Save Markdown & CSV
    open(RESULTS_CSV, "w") do io
        println(io, "regime,chains,post_draws,wall_s,R0_mean,R0_sd,R0_ess,R0_rhat,cv2_mean,cv2_sd,cv2_ess,cv2_rhat,p_cv2_lt1,corr_R0_cv2,log10N_mean,H_mean,mean_logjoint")
        @printf(io, "StrictClock_FixedMCC_3Chain,3,1650,%.1f,%.4f,%.4f,%.1f,%.4f,%.4f,%.4f,%.1f,%.4f,%.3f,%.3f,%.3f,%.4f,%.1f\n",
                t_mc_total, s_mc_R0.mean, s_mc_R0.sd, s_mc_R0.ess, s_mc_R0.rhat,
                s_mc_cv2.mean, s_mc_cv2.sd, s_mc_cv2.ess, s_mc_cv2.rhat,
                mc_p_lt1, mc_corr, s_mc_lN.mean, s_mc_h.mean, mean(reduce(vcat, mc_lj)))
        @printf(io, "StrictClock_JointTopo_2Chain,2,1300,%.1f,%.4f,%.4f,%.1f,%.4f,%.4f,%.4f,%.1f,%.4f,%.3f,%.3f,%.3f,%.4f,%.1f\n",
                t_jt_total, s_jt_R0.mean, s_jt_R0.sd, s_jt_R0.ess, s_jt_R0.rhat,
                s_jt_cv2.mean, s_jt_cv2.sd, s_jt_cv2.ess, s_jt_cv2.rhat,
                jt_p_lt1, jt_corr, s_jt_lN.mean, s_jt_h.mean, mean(reduce(vcat, jt_lj)))
        @printf(io, "UCLN_303dim_FixedMCC,1,350,%.1f,%.4f,%.4f,%.1f,NaN,%.4f,%.4f,%.1f,NaN,%.3f,%.3f,%.3f,%.4f,%.1f\n",
                t_ucln, u_R0.mean, u_R0.sd, u_R0.ess,
                u_cv2.mean, u_cv2.sd, u_cv2.ess,
                u_p_lt1, u_corr, u_lN.mean, u_h.mean, u_mlj)
    end

    open(RESULTS_MD, "w") do io
        println(io, "# Ebola Makona (`N=100`, 18,996 bp): Multi-Chain, Joint-Topology & UCLN Relaxed-Clock Study\n")
        println(io, "All runs use `InfectionAgeCoalescentPrior` (Free-\$\\text{CV}^2\$ Gamma, 1-bin, `HKY85`) with exact single-pass reverse-mode PDE/pruning adjoints and dense-core `NUTSOperator`.\n")
        println(io, "| Regime | Chains (Draws) | Wall (s) | \$R_0\$ (Mean ± SD, ESS, \$\\hat{R}\$) | \$\\text{CV}^2\$ (Mean ± SD, ESS, \$\\hat{R}\$) | \$P(\\text{CV}^2 < 1)\$ | \$\\rho(R_0, \\text{CV}^2)\$ | \$H_{\\text{root}}\$ | Mean Log-Joint |")
        println(io, "|---|---:|---:|---|---|---:|---:|---:|---:|")
        @printf(io, "| StrictClock Fixed-MCC (104 dims) | 3 (1,650) | %.1f | %.3f ± %.3f (%.0f, %.3f) | %.3f ± %.3f (%.0f, %.3f) | %.2f | %+.2f | %.3f | %.1f |\n",
                t_mc_total, s_mc_R0.mean, s_mc_R0.sd, s_mc_R0.ess, s_mc_R0.rhat,
                s_mc_cv2.mean, s_mc_cv2.sd, s_mc_cv2.ess, s_mc_cv2.rhat,
                mc_p_lt1, mc_corr, s_mc_h.mean, mean(reduce(vcat, mc_lj)))
        @printf(io, "| StrictClock Joint-Topology (104 dims + topo) | 2 (1,300) | %.1f | %.3f ± %.3f (%.0f, %.3f) | %.3f ± %.3f (%.0f, %.3f) | %.2f | %+.2f | %.3f | %.1f |\n",
                t_jt_total, s_jt_R0.mean, s_jt_R0.sd, s_jt_R0.ess, s_jt_R0.rhat,
                s_jt_cv2.mean, s_jt_cv2.sd, s_jt_cv2.ess, s_jt_cv2.rhat,
                jt_p_lt1, jt_corr, s_jt_h.mean, mean(reduce(vcat, jt_lj)))
        @printf(io, "| UCLN Relaxed Clock (303 dims, core=7) | 1 (350) | %.1f | %.3f ± %.3f (%.0f, —) | %.3f ± %.3f (%.0f, —) | %.2f | %+.2f | %.3f | %.1f |\n",
                t_ucln, u_R0.mean, u_R0.sd, u_R0.ess,
                u_cv2.mean, u_cv2.sd, u_cv2.ess,
                u_p_lt1, u_corr, u_h.mean, u_mlj)
        println(io, "\n- **Joint-Topology exploration**: subsampled unique topologies per chain = `$(jt_unique_topos)` (every 5th draw).")
        @printf(io, "- **UCLN Relaxed Clock hyperparameters**: `mean_r = %.2e ± %.2e` (ESS = %.0f), `sd_r = %.3f ± %.3f` (ESS = %.0f), `mean_loglik = %.1f`.\n",
                u_mr.mean, u_mr.sd, u_mr.ess, u_sr.mean, u_sr.sd, u_sr.ess, u_mll)
    end
    println("\nSaved results to:\n  $RESULTS_MD\n  $RESULTS_CSV")
end

main()
