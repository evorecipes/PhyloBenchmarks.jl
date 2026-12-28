#!/usr/bin/env julia
# ==============================================================================
# v0.5.8 / v0.4.8 Benchmark Suite:
#   Part A: Joint-Topology + Relaxed-Clock (UCLN & AutocorrelatedBMClockPrior)
#           2-Chain Parallel NCP NUTS on Lassa Virus (N=72, 221 dims + topology)
#   Part B: Nonlinear ReactionNetworkMTBDPrior Single-Pass Reverse Adjoint
#           Gradient Speedup & NUTS vs. MH on 2-Host Zoonotic Spillover (N=40)
# ==============================================================================

using Printf, Random, Statistics, LinearAlgebra
using Distributions, Catalyst, MCMCChains
using Phylodynamics, PhyloInference, PhyloBenchmarks

const OUT_MD  = joinpath(@__DIR__, "results_v058_joint_relaxed_and_nlmtbd.md")
const OUT_CSV = joinpath(@__DIR__, "results_v058_joint_relaxed_and_nlmtbd.csv")

function safe_ess(x::AbstractVector{<:Real})
    v = Float64.(x)
    (length(v) < 10 || std(v) == 0.0 || !all(isfinite, v)) && return 0.0
    val = MCMCChains.ess(reshape(v, :, 1, 1))
    e = val isa AbstractArray ? Float64(first(val)) : Float64(val)
    return isfinite(e) ? e : 0.0
end

function safe_rhat(chains_vecs::Vector{Vector{Float64}})
    n = minimum(length, chains_vecs)
    n < 10 && return NaN
    M = hcat([v[1:n] for v in chains_vecs]...)
    val = MCMCChains.rhat(reshape(M, n, 1, size(M, 2)))
    return Float64(first(val))
end

function main()
    println("===========================================================================")
    println("PART A: Joint-Topology + Relaxed-Clock NCP NUTS on Lassa (N=72, 221 dims)")
    println("===========================================================================")
    @printf("JULIA_NUM_THREADS = %d\n", Threads.nthreads())

    ds = load_dataset("lassa-mastomys-human-andersen2015")
    tip_map = Dict(t.tip_id => t for t in ds.tips)
    aln = read_fasta(ds.sequences_path)
    freqs = PhyloInference.empirical_frequencies(aln)
    ut = read_newick(ds.newick; rooted = false)
    tip_yrs = [tip_map[nm].sample_year for nm in ut.tip_labels]
    ws = warmstart_phylodynamics(ut, tip_yrs; method = :treedater, seq_length = nsites(aln))
    tr0 = ws.timetree
    ntot = ntotal_nodes(tr0); r_idx = root_node(tr0)
    orig_fixed = root_height(tr0) + 40.0
    demes = sort(String.(ds.metadata["demes"]))
    didx = Dict(d => i for (i, d) in enumerate(demes))
    ts = [didx[tip_map[nm].deme] for nm in tr0.tip_labels]
    mu_la = [0.09, 0.14]; psi_la = [0.04, 0.015]
    br_init = fill(1.0e-3, ntot); br_init[r_idx] = 1.0

    # A1: Joint-topology UCLN + MTBD (2 parallel chains)
    dag_ucln = @phylomodel begin
        kappa ~ LogNormal(log(10.0), 0.8)
        mean_r ~ LogNormal(log(1.0e-3), 0.5)
        sd_r ~ LogNormal(log(0.35), 0.5)
        lam_h ~ LogNormal(log(0.2), 0.6)
        lam_r ~ LogNormal(log(0.2), 0.6)
        q_hr ~ LogNormal(log(0.05), 0.8)
        q_rh ~ LogNormal(log(0.05), 0.8)
        tree ~ MTBDPrior(
            demes, [lam_h 0.0; 0.0 lam_r], [-q_hr q_hr; q_rh -q_rh], mu_la, psi_la;
            origin = orig_fixed, tip_states = ts, condition_survival = true
        ) => copy(tr0)
        br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot, r_idx) => copy(br_init)
        seq ~ PhyloCTMC(tree, HKY85(kappa, freqs);
            clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
    end
    set_value!(dag_ucln, :kappa, 15.0); set_value!(dag_ucln, :mean_r, 1.0e-3); set_value!(dag_ucln, :sd_r, 0.30)
    set_value!(dag_ucln, :lam_h, 0.15); set_value!(dag_ucln, :lam_r, 0.22)
    set_value!(dag_ucln, :q_hr, 0.02);  set_value!(dag_ucln, :q_rh, 0.08)
    clamp!(dag_ucln, :seq, aln); evaluate!(dag_ucln; force_full = true)

    # Warmup JIT
    sample_mcmc(dag_ucln; n_iter = 6, burnin = 3, continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(1))

    t_u = @elapsed posts_u = sample_mcmc(dag_ucln; n_iter = 2400, burnin = 800, thin = 2,
        continuous_sampler = :NUTS, nuts_max_depth = 5, include_topology = true,
        n_chains = 2, parallel = true, chain_seeds = [101, 202])
    u_topos = length(unique(vcat([hash(t.parent) for t in posts_u[1].trees[:tree]], [hash(t.parent) for t in posts_u[2].trees[:tree]])))
    u_params = Dict(
        "mean_r" => [Float64.(p.params[:mean_r]) for p in posts_u],
        "sd_r"   => [Float64.(p.params[:sd_r]) for p in posts_u],
        "lam_h"  => [Float64.(p.params[:lam_h]) for p in posts_u],
        "lam_r"  => [Float64.(p.params[:lam_r]) for p in posts_u],
        "H_root" => [Float64[root_height(t) for t in p.trees[:tree]] for p in posts_u],
    )
    @printf("  Joint-Topo UCLN NCP NUTS (2 chains) | %.1fs | unique topos=%d\n", t_u, u_topos)
    for k in ("mean_r", "sd_r", "lam_h", "lam_r", "H_root")
        v_all = vcat(u_params[k]...)
        @printf("    %-8s mean=%.4g ± %.3g | ESS=%.0f | Rhat=%.3f\n",
                k, mean(v_all), std(v_all), safe_ess(v_all), safe_rhat(u_params[k]))
    end
    flush(stdout)

    # A2: Joint-topology AutocorrelatedBMClockPrior + MTBD (2 parallel chains)
    dag_abm = @phylomodel begin
        kappa ~ LogNormal(log(10.0), 0.8)
        root_r ~ LogNormal(log(1.0e-3), 0.5)
        sigma ~ LogNormal(log(0.05), 0.5)
        lam_h ~ LogNormal(log(0.2), 0.6)
        lam_r ~ LogNormal(log(0.2), 0.6)
        q_hr ~ LogNormal(log(0.05), 0.8)
        q_rh ~ LogNormal(log(0.05), 0.8)
        tree ~ MTBDPrior(
            demes, [lam_h 0.0; 0.0 lam_r], [-q_hr q_hr; q_rh -q_rh], mu_la, psi_la;
            origin = orig_fixed, tip_states = ts, condition_survival = true
        ) => copy(tr0)
        br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma) => copy(br_init)
        seq ~ PhyloCTMC(tree, HKY85(kappa, freqs); clock = AutocorrelatedBMClock(root_r, br_rates, sigma))
    end
    set_value!(dag_abm, :kappa, 15.0); set_value!(dag_abm, :root_r, 1.0e-3); set_value!(dag_abm, :sigma, 0.05)
    set_value!(dag_abm, :lam_h, 0.15); set_value!(dag_abm, :lam_r, 0.22)
    set_value!(dag_abm, :q_hr, 0.02);  set_value!(dag_abm, :q_rh, 0.08)
    clamp!(dag_abm, :seq, aln); evaluate!(dag_abm; force_full = true)

    sample_mcmc(dag_abm; n_iter = 6, burnin = 3, continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(2))

    t_a = @elapsed posts_a = sample_mcmc(dag_abm; n_iter = 2400, burnin = 800, thin = 2,
        continuous_sampler = :NUTS, nuts_max_depth = 5, include_topology = true,
        n_chains = 2, parallel = true, chain_seeds = [301, 402])
    a_topos = length(unique(vcat([hash(t.parent) for t in posts_a[1].trees[:tree]], [hash(t.parent) for t in posts_a[2].trees[:tree]])))
    a_params = Dict(
        "root_r" => [Float64.(p.params[:root_r]) for p in posts_a],
        "sigma"  => [Float64.(p.params[:sigma]) for p in posts_a],
        "lam_h"  => [Float64.(p.params[:lam_h]) for p in posts_a],
        "lam_r"  => [Float64.(p.params[:lam_r]) for p in posts_a],
        "H_root" => [Float64[root_height(t) for t in p.trees[:tree]] for p in posts_a],
    )
    @printf("  Joint-Topo ABM NCP NUTS  (2 chains) | %.1fs | unique topos=%d\n", t_a, a_topos)
    for k in ("root_r", "sigma", "lam_h", "lam_r", "H_root")
        v_all = vcat(a_params[k]...)
        @printf("    %-8s mean=%.4g ± %.3g | ESS=%.0f | Rhat=%.3f\n",
                k, mean(v_all), std(v_all), safe_ess(v_all), safe_rhat(a_params[k]))
    end
    flush(stdout)

    println("\n===========================================================================")
    println("PART B: ReactionNetworkMTBDPrior Single-Pass Reverse Adjoint (N=40, 46 dims)")
    println("===========================================================================")
    rn_spill = @reaction_network begin
        beta1 / 1000.0, S1 + I1 --> 2 * I1
        beta12 / 1000.0, S2 + I1 --> I1 + I2
        beta2 / 1000.0, S2 + I2 --> 2 * I2
        q12, I1 --> I2
        gam1, I1 --> R1
        gam2, I2 --> R2
    end
    @unpack S1, I1, S2, I2, R1, R2 = rn_spill
    compiled = compile_reaction_network_ode(rn_spill, [I1, I2])

    rng = MersenneTwister(2026058)
    nt_nl = 40
    labels_nl = ["T$i" for i in 1:nt_nl]
    Dmat = zeros(nt_nl, nt_nl)
    for i in 1:nt_nl, j in (i+1):nt_nl
        d = 0.2 + 0.8 * rand(rng); Dmat[i, j] = Dmat[j, i] = d
    end
    ut_nl = upgma(Dmat, labels_nl)
    h_nl = copy(ut_nl.node_heights) .* (5.0 / maximum(ut_nl.node_heights))
    for i in 1:nt_nl
        h_nl[i] = max(0.0, rand(rng) * 0.25 * (h_nl[ut_nl.parent[i]] - h_nl[i]))
    end
    h_nl .-= minimum(h_nl[1:nt_nl])
    tr_nl = TimeTree(nt_nl, ut_nl.ninternal, copy(ut_nl.tip_labels), copy(ut_nl.parent),
        [copy(c) for c in ut_nl.children], [12.0 - h_nl[i] for i in 1:nt_nl], 12.0, h_nl,
        zeros(length(h_nl)), [Dict{String, Any}() for _ in 1:length(h_nl)], trues(length(h_nl)))
    sync_branch_lengths!(tr_nl)
    ts_nl = [i <= 20 ? 1 : 2 for i in 1:nt_nl]
    aln_nl = simulate_alignment(tr_nl, HKY85(4.0, [0.25, 0.25, 0.25, 0.25]), 400; clock = StrictClock(0.05), rng = rng)
    u0_nl = [980.0, 20.0, 995.0, 5.0, 0.0, 0.0]

    function build_nl_dag()
        dag = @phylomodel begin
            kappa ~ LogNormal(log(4.0), 0.5)
            rate ~ LogNormal(log(0.05), 0.5)
            beta1 ~ LogNormal(log(0.55), 0.4)
            beta12 ~ LogNormal(log(0.12), 0.5)
            beta2 ~ LogNormal(log(0.35), 0.4)
            gam1 ~ LogNormal(log(0.18), 0.3)
            psi1 ~ LogNormal(log(0.05), 0.4)
            tree ~ ReactionNetworkMTBDPrior(
                compiled, u0_nl,
                (beta1 = beta1, beta12 = beta12, beta2 = beta2, q12 = 0.02, gam1 = gam1, gam2 = 0.22),
                [psi1, 0.04];
                t0 = 0.0, t1 = 12.0, tip_states = ts_nl, nsteps = 80,
                condition_survival = true
            ) => copy(tr_nl)
            seq ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        clamp!(dag, :seq, aln_nl); evaluate!(dag; force_full = true)
        return dag
    end

    dag_g = build_nl_dag()
    ldp_g = compile_continuous_block(dag_g)
    z0 = pack_unconstrained(ldp_g)
    # Warmup
    PhyloInference.LogDensityProblems.logdensity_and_gradient(ldp_g, z0)
    t_adj_ms = (@elapsed for _ in 1:5; PhyloInference.LogDensityProblems.logdensity_and_gradient(ldp_g, z0); end) * 1000.0 / 5
    # Central FD timing
    t_fd_ms = @elapsed begin
        zt = copy(z0)
        for k in eachindex(z0)
            zt[k] = z0[k] + 1e-6; PhyloInference.LogDensityProblems.logdensity(ldp_g, zt)
            zt[k] = z0[k] - 1e-6; PhyloInference.LogDensityProblems.logdensity(ldp_g, zt)
            zt[k] = z0[k]
        end
    end
    t_fd_ms *= 1000.0
    @printf("  Gradient (N=%d, D=%d): Adjoint=%.2f ms vs Central FD=%.2f ms (%.1fx speedup)\n",
            nt_nl, length(z0), t_adj_ms, t_fd_ms, t_fd_ms / t_adj_ms)

    # Warmup MCMC
    sample_mcmc(build_nl_dag(); n_iter = 5, burnin = 2, continuous_sampler = :NUTS, include_topology = false, rng = MersenneTwister(1))
    sample_mcmc(build_nl_dag(); n_iter = 20, burnin = 5, continuous_sampler = :MH, include_topology = false, rng = MersenneTwister(2))

    keys_nl = [:kappa, :rate, :beta1, :beta12, :beta2, :gam1, :psi1]
    t_nuts = @elapsed post_nuts = sample_mcmc(build_nl_dag(); n_iter = 600, burnin = 200, thin = 1,
        continuous_sampler = :NUTS, nuts_max_depth = 6, include_topology = false, rng = MersenneTwister(101))
    ess_nuts = [safe_ess(Float64.(post_nuts.params[k])) for k in keys_nl]
    push!(ess_nuts, safe_ess(Float64[root_height(t) for t in post_nuts.trees[:tree]]))

    t_mh = @elapsed post_mh = sample_mcmc(build_nl_dag(); n_iter = 9000, burnin = 3000, thin = 10,
        continuous_sampler = :MH, include_topology = false, rng = MersenneTwister(101))
    ess_mh = [safe_ess(Float64.(post_mh.params[k])) for k in keys_nl]
    push!(ess_mh, safe_ess(Float64[root_height(t) for t in post_mh.trees[:tree]]))

    @printf("  ReactionNetworkMTBD NUTS: %.1fs | Med ESS=%.0f (%.2f/s) | Min ESS=%.0f (%.2f/s) | mean lj=%.2f\n",
            t_nuts, median(ess_nuts), median(ess_nuts) / t_nuts, minimum(ess_nuts), minimum(ess_nuts) / t_nuts, mean(post_nuts.logjoint))
    @printf("  ReactionNetworkMTBD MH  : %.1fs | Med ESS=%.0f (%.2f/s) | Min ESS=%.0f (%.2f/s) | mean lj=%.2f\n",
            t_mh, median(ess_mh), median(ess_mh) / t_mh, minimum(ess_mh), minimum(ess_mh) / t_mh, mean(post_mh.logjoint))

    open(OUT_MD, "w") do io
        println(io, "# v0.5.8 / v0.4.8 Benchmarks: Joint-Topology Relaxed Clocks & Nonlinear `ReactionNetworkMTBDPrior`\n")
        println(io, "## Part A: Joint-Topology + Relaxed-Clock NCP NUTS on Lassa (`N=72`, 221 dims, 2 parallel chains)\n")
        @printf(io, "- **UCLN + MTBD**: `%.1fs`, `%d` unique topologies; `sd_r` `Rhat=%.3f`, `mean_r` `Rhat=%.3f`, `H_root` `Rhat=%.3f`\n",
                t_u, u_topos, safe_rhat(u_params["sd_r"]), safe_rhat(u_params["mean_r"]), safe_rhat(u_params["H_root"]))
        @printf(io, "- **AutocorrelatedBMClock + MTBD**: `%.1fs`, `%d` unique topologies; `sigma` `Rhat=%.3f`, `root_r` `Rhat=%.3f`, `H_root` `Rhat=%.3f`\n",
                t_a, a_topos, safe_rhat(a_params["sigma"]), safe_rhat(a_params["root_r"]), safe_rhat(a_params["H_root"]))
        println(io, "\n## Part B: Nonlinear `ReactionNetworkMTBDPrior` Single-Pass Reverse Adjoint (`N=40`, `D=$(length(z0))`)\n")
        @printf(io, "- **Single gradient**: `%.2f ms` (Adjoint) vs `%.2f ms` (Central FD) — **%.1fx speedup**\n",
                t_adj_ms, t_fd_ms, t_fd_ms / t_adj_ms)
        @printf(io, "- **NUTS**: `%.1fs`, Med ESS = `%.0f` (`%.2f/s`), Min ESS = `%.0f` (`%.2f/s`), mean log-joint = `%.2f`\n",
                t_nuts, median(ess_nuts), median(ess_nuts) / t_nuts, minimum(ess_nuts), minimum(ess_nuts) / t_nuts, mean(post_nuts.logjoint))
        @printf(io, "- **MH**: `%.1fs`, Med ESS = `%.0f` (`%.2f/s`), Min ESS = `%.0f` (`%.2f/s`), mean log-joint = `%.2f`\n",
                t_mh, median(ess_mh), median(ess_mh) / t_mh, minimum(ess_mh), minimum(ess_mh) / t_mh, mean(post_mh.logjoint))
    end
    println("Saved ", OUT_MD)
end

main()
