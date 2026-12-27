#!/usr/bin/env julia
# ==============================================================================
# Head-to-Head Benchmark: Centered vs Non-Centered Parameterization (NCP)
# inside Dense-Core NUTSOperator on 303-dim Ebola Makona (N=100, 18,996 bp)
# UCLN Relaxed Molecular Clock + Free-CV² Gamma InfectionAgeCoalescentPrior
# ==============================================================================

using PhyloBenchmarks
using Phylodynamics
using PhyloInference
using Distributions
using LinearAlgebra
using MCMCChains
using Printf
using Random
using Statistics

const RESULTS_MD  = joinpath(@__DIR__, "results_ebola_ncp_ucln.md")
const RESULTS_CSV = joinpath(@__DIR__, "results_ebola_ncp_ucln.csv")

function ess_single(v::AbstractVector{Float64})::Float64
    (length(v) >= 20 && std(v) > 1e-15) || return 0.0
    e = Float64(MCMCChains.MCMCDiagnosticTools.ess(reshape(collect(v), :, 1)))
    return isfinite(e) ? max(e, 0.0) : 0.0
end

function multi_ess_rhat(chains::Vector{Vector{Float64}})
    n = minimum(length.(chains))
    k = length(chains)
    mat = Matrix{Float64}(undef, n, k)
    for c in 1:k; mat[:, c] .= chains[c][1:n]; end
    e = Float64(MCMCChains.MCMCDiagnosticTools.ess(mat))
    r = k >= 2 ? Float64(MCMCChains.MCMCDiagnosticTools.rhat(mat)) : NaN
    return (ess = isfinite(e) ? max(e, 0.0) : 0.0, rhat = isfinite(r) ? r : NaN)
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

function build_ucln_dag(tr_eb, aln_eb, freqs_eb, t0_eb, mean_dur_eb;
                        cv2_init::Float64 = 0.50, sd_init::Float64 = 0.25)
    ntot = ntotal_nodes(tr_eb)
    r_idx = root_node(tr_eb)
    init_br = fill(1.0e-3, ntot)
    init_br[r_idx] = 1.0
    ini = profile_init(tr_eb, t0_eb, mean_dur_eb, cv2_init)
    dag = @phylomodel begin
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
        br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot, r_idx) => copy(init_br)
        seq      ~ PhyloCTMC(tree, HKY85(kappa, freqs_eb);
                             clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
    end
    set_value!(dag, :kappa, 5.0)
    set_value!(dag, :mean_r, 1.0e-3)
    set_value!(dag, :sd_r, sd_init)
    set_value!(dag, :R0, ini.R0)
    set_value!(dag, :cv2, cv2_init)
    set_value!(dag, :Npop, ini.Npop)
    clamp!(dag, :seq, aln_eb)
    evaluate!(dag; force_full = true)
    return dag
end

function main()
    println("==========================================================================")
    println("303-DIM EBOLA MAKONA UCLN BENCHMARK: CENTERED vs NON-CENTERED (NCP) NUTS")
    println("==========================================================================")
    flush(stdout)

    ds_eb = load_dataset("ebola-makona-100-dudas2017")
    tip_map = Dict(t.tip_id => t for t in ds_eb.tips)
    tr_eb = read_newick(ds_eb.newick; rooted = true)
    tr_eb.max_tip_date = Float64(ds_eb.metadata["max_tip_year"])
    for i in 1:ntips(tr_eb); tr_eb.tip_dates[i] = tip_map[tr_eb.tip_labels[i]].sample_year; end
    aln_eb = read_fasta(ds_eb.sequences_path)
    freqs_eb = PhyloInference.empirical_frequencies(aln_eb)
    rh_eb = root_height(tr_eb)
    t0_eb = tr_eb.max_tip_date - (rh_eb + 0.15)
    mean_dur_eb = 15.0 / 365.0

    # Warmup JIT + single-gradient timing comparison
    dag_w = build_ucln_dag(tr_eb, aln_eb, freqs_eb, t0_eb, mean_dur_eb)
    for use_ncp in (false, true)
        ldp = PhyloInference.compile_continuous_block(dag_w; include_trees = true, ncp_branch_rates = use_ncp)
        z = PhyloInference.pack_unconstrained(ldp)
        PhyloInference.LogDensityProblems.logdensity_and_gradient(ldp, z)
        t_g = (@elapsed for _ in 1:5; PhyloInference.LogDensityProblems.logdensity_and_gradient(ldp, z); end) / 5
        @printf("  Gradient eval (303 dims, ncp=%-5s): %.2f ms\n", string(use_ncp), 1e3 * t_g)
    end
    op_w = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                        max_depth = 3, step_size = 0.01, target_accept = 0.85,
                        adapt_mass = true, dense_core = true, ncp_branch_rates = true, weight = 20.0)
    sample_mcmc(deepcopy(dag_w); operators = [op_w], n_iter = 4, burnin = 2, rng = MersenneTwister(1))
    flush(stdout)

    # 1. Head-to-head: Centered vs NCP (600 iters, 150 burnin -> 450 draws, max_depth = 5)
    rows = NamedTuple[]
    for (label, use_ncp) in [("Centered NUTS (ncp=false)", false), ("NCP NUTS (ncp=true)", true)]
        dag = build_ucln_dag(tr_eb, aln_eb, freqs_eb, t0_eb, mean_dur_eb; cv2_init = 0.50, sd_init = 0.25)
        op = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                          max_depth = 5, step_size = 0.01, target_accept = 0.85,
                          adapt_mass = true, dense_core = true, ncp_branch_rates = use_ncp, weight = 20.0)
        t_el = @elapsed post = sample_mcmc(dag; operators = [op], n_iter = 600, burnin = 150, thin = 1, rng = MersenneTwister(7007))
        v_R0 = Float64.(post.params[:R0]); e_R0 = ess_single(v_R0)
        v_cv = Float64.(post.params[:cv2]); e_cv = ess_single(v_cv)
        v_mr = Float64.(post.params[:mean_r]); e_mr = ess_single(v_mr)
        v_sr = Float64.(post.params[:sd_r]); e_sr = ess_single(v_sr)
        v_h  = Float64[root_height(t) for t in post.trees[:tree]]; e_h = ess_single(v_h)
        min_ess = minimum([e_R0, e_cv, e_mr, e_sr, e_h])
        @printf("  %-26s | %5.1fs | R0=%.3f±%.3f (ESS=%4.0f) | cv2=%.3f±%.3f (ESS=%4.0f) | mean_r=%.2e (ESS=%4.0f) | sd_r=%.3f±%.3f (ESS=%4.0f) | H=%.3f (ESS=%4.0f) | Min ESS/s=%.2f\n",
                label, t_el, mean(v_R0), std(v_R0), e_R0, mean(v_cv), std(v_cv), e_cv,
                mean(v_mr), e_mr, mean(v_sr), std(v_sr), e_sr, mean(v_h), e_h, min_ess / t_el)
        flush(stdout)
        push!(rows, (label = label, ncp = use_ncp, wall_s = t_el,
                     R0_m = mean(v_R0), R0_sd = std(v_R0), R0_ess = e_R0,
                     cv_m = mean(v_cv), cv_sd = std(v_cv), cv_ess = e_cv,
                     mr_m = mean(v_mr), mr_ess = e_mr,
                     sr_m = mean(v_sr), sr_sd = std(v_sr), sr_ess = e_sr,
                     h_m = mean(v_h), h_ess = e_h, min_ess_s = min_ess / t_el,
                     mean_ll = mean(post.loglikelihood)))
    end

    # 2. 2-Chain Overdispersed NCP Verification (Rhat check on 303-dim UCLN + InfectionAge)
    println("\n--- 2-Chain Overdispersed NCP Verification (303 dims, init sd_r ∈ {0.15, 0.55}, cv2 ∈ {0.25, 1.00}) ---")
    flush(stdout)
    c_R0 = Vector{Float64}[]; c_cv = Vector{Float64}[]; c_mr = Vector{Float64}[]; c_sr = Vector{Float64}[]; c_h = Vector{Float64}[]
    t_2c = 0.0
    for (ci, (cv0, sd0, seed)) in enumerate([(0.25, 0.15, 8101), (1.00, 0.55, 8202)])
        dag = build_ucln_dag(tr_eb, aln_eb, freqs_eb, t0_eb, mean_dur_eb; cv2_init = cv0, sd_init = sd0)
        op = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                          max_depth = 5, step_size = 0.01, target_accept = 0.85,
                          adapt_mass = true, dense_core = true, ncp_branch_rates = true, weight = 20.0)
        tc = @elapsed post = sample_mcmc(dag; operators = [op], n_iter = 650, burnin = 150, thin = 1, rng = MersenneTwister(seed))
        t_2c += tc
        push!(c_R0, Float64.(post.params[:R0])); push!(c_cv, Float64.(post.params[:cv2]))
        push!(c_mr, Float64.(post.params[:mean_r])); push!(c_sr, Float64.(post.params[:sd_r]))
        push!(c_h, Float64[root_height(t) for t in post.trees[:tree]])
        @printf("  NCP Chain %d: %5.1fs | R0=%.3f±%.3f | cv2=%.3f±%.3f | sd_r=%.3f±%.3f | H=%.3f\n",
                ci, tc, mean(c_R0[end]), std(c_R0[end]), mean(c_cv[end]), std(c_cv[end]),
                mean(c_sr[end]), std(c_sr[end]), mean(c_h[end]))
        flush(stdout)
    end
    d_R0 = multi_ess_rhat(c_R0); d_cv = multi_ess_rhat(c_cv); d_mr = multi_ess_rhat(c_mr)
    d_sr = multi_ess_rhat(c_sr); d_h  = multi_ess_rhat(c_h)
    @printf("  POOLED 2-Chain NCP (1000 draws, %.1fs):\n", t_2c)
    @printf("    R0     = %.3f ± %.3f | ESS = %4.0f | Rhat = %.4f\n", mean(vcat(c_R0...)), std(vcat(c_R0...)), d_R0.ess, d_R0.rhat)
    @printf("    cv2    = %.3f ± %.3f | ESS = %4.0f | Rhat = %.4f | P(cv2<1)=%.2f\n", mean(vcat(c_cv...)), std(vcat(c_cv...)), d_cv.ess, d_cv.rhat, mean(vcat(c_cv...) .< 1.0))
    @printf("    mean_r = %.2e ± %.2e | ESS = %4.0f | Rhat = %.4f\n", mean(vcat(c_mr...)), std(vcat(c_mr...)), d_mr.ess, d_mr.rhat)
    @printf("    sd_r   = %.3f ± %.3f | ESS = %4.0f | Rhat = %.4f\n", mean(vcat(c_sr...)), std(vcat(c_sr...)), d_sr.ess, d_sr.rhat)
    @printf("    H_root = %.3f ± %.3f | ESS = %4.0f | Rhat = %.4f\n", mean(vcat(c_h...)), std(vcat(c_h...)), d_h.ess, d_h.rhat)

    # Save results
    open(RESULTS_CSV, "w") do io
        println(io, "mode,wall_s,R0_mean,R0_sd,R0_ess,cv2_mean,cv2_sd,cv2_ess,mean_r,mean_r_ess,sd_r_mean,sd_r_sd,sd_r_ess,H_mean,H_ess,min_ess_per_s")
        for r in rows
            @printf(io, "\"%s\",%.1f,%.4f,%.4f,%.1f,%.4f,%.4f,%.1f,%.6e,%.1f,%.4f,%.4f,%.1f,%.4f,%.1f,%.3f\n",
                    r.label, r.wall_s, r.R0_m, r.R0_sd, r.R0_ess, r.cv_m, r.cv_sd, r.cv_ess,
                    r.mr_m, r.mr_ess, r.sr_m, r.sr_sd, r.sr_ess, r.h_m, r.h_ess, r.min_ess_s)
        end
    end

    open(RESULTS_MD, "w") do io
        println(io, "# 303-Dim Ebola Makona (`N=100`, 18,996 bp) UCLN Benchmark: Centered vs Non-Centered (NCP) NUTS\n")
        println(io, "Compares centered (`ncp_branch_rates = false`) vs non-centered (`ncp_branch_rates = true`, default) `BranchRatePrior` parameterization inside dense-core `NUTSOperator` (`core = 7`, `max_depth = 5`, 450 post-burnin draws) with exact \$O(N)\$ analytical branch-rate gradients.\n")
        println(io, "| Parameterization | Wall (s) | \$R_0\$ (ESS) | \$\\text{CV}^2\$ (ESS) | `mean_r` (ESS) | `sd_r` (ESS) | \$H_{\\text{root}}\$ (ESS) | Min ESS/s |")
        println(io, "|---|---:|---|---|---|---|---|---:|")
        for r in rows
            @printf(io, "| %s | %.1f | %.3f ± %.3f (%.0f) | %.3f ± %.3f (%.0f) | %.2e (%.0f) | %.3f ± %.3f (%.0f) | %.3f (%.0f) | **%.2f** |\n",
                    r.label, r.wall_s, r.R0_m, r.R0_sd, r.R0_ess, r.cv_m, r.cv_sd, r.cv_ess,
                    r.mr_m, r.mr_ess, r.sr_m, r.sr_sd, r.sr_ess, r.h_m, r.h_ess, r.min_ess_s)
        end
        speedup = rows[2].min_ess_s / max(rows[1].min_ess_s, 1e-9)
        @printf(io, "\n- **NCP vs Centered Min ESS/s speedup**: **%.1fx** (`sd_r` ESS: `%.0f` → `%.0f`).\n",
                speedup, rows[1].sr_ess, rows[2].sr_ess)
        @printf(io, "- **2-Chain Overdispersed NCP (`1,000` pooled draws, %.1fs)**: `R0 = %.3f ± %.3f` (ESS=%.0f, Rhat=%.4f), `cv2 = %.3f ± %.3f` (ESS=%.0f, Rhat=%.4f, P<1=%.2f), `sd_r = %.3f ± %.3f` (ESS=%.0f, Rhat=%.4f), `H_root = %.3f` (ESS=%.0f, Rhat=%.4f).\n",
                t_2c, mean(vcat(c_R0...)), std(vcat(c_R0...)), d_R0.ess, d_R0.rhat,
                mean(vcat(c_cv...)), std(vcat(c_cv...)), d_cv.ess, d_cv.rhat, mean(vcat(c_cv...) .< 1.0),
                mean(vcat(c_sr...)), std(vcat(c_sr...)), d_sr.ess, d_sr.rhat,
                mean(vcat(c_h...)), d_h.ess, d_h.rhat)
    end
    println("\nSaved to:\n  $RESULTS_MD\n  $RESULTS_CSV")
end

main()
