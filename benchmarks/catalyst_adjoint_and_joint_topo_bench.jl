#!/usr/bin/env julia
# ==============================================================================
# Option 4 Benchmarks:
#   A. Symbolic Catalyst @reaction_network -> ReactionNetworkCoalescentPrior:
#      1. Gradient scaling curve (N = 16, 32, 64, 100 tips): Single-Pass ODESCAdjoint
#         vs Central FD (O(N) vs O(N^2)).
#      2. Head-to-head MCMC: Single-Pass ODESCAdjoint Dense-Core NUTS vs Classic MH
#         (Bactrian + StructuredCoalescentBlockOperator + UpDown) on a 40-tip 2-host
#         zoonotic spillover model (6 species, 5 nonlinear ODE params, 46 dims).
#   B. Tuned Joint-Topology Ebola Makona (N=100, 18,996 bp, InfectionAgeCoalescentPrior):
#      2 overdispersed chains targeting pooled ESS > 200 and Rhat < 1.015 while
#      sampling topology (NarrowExchange + WideExchange + BactrianSubtreeSlide) +
#      continuous dense-core NUTS jointly.
# ==============================================================================

using Catalyst
using PhyloBenchmarks
using Phylodynamics
using PhyloInference
using Distributions
using LinearAlgebra
using MCMCChains
using Printf
using Random
using Statistics

const LDP = PhyloInference.LogDensityProblems
const RESULTS_MD  = joinpath(@__DIR__, "results_catalyst_and_joint_topo.md")
const RESULTS_CSV = joinpath(@__DIR__, "results_catalyst_and_joint_topo.csv")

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

function make_hetero_tree(nt::Int; seed::Int = 42, target_rh::Float64 = 1.5, max_date::Float64 = 2.0)
    rng = MersenneTwister(seed)
    labels = ["T$i" for i in 1:nt]
    D = zeros(nt, nt)
    for i in 1:nt, j in (i+1):nt
        d = 0.15 + 0.85 * rand(rng)
        D[i, j] = D[j, i] = d
    end
    u_tree = upgma(D, labels)
    h = copy(u_tree.node_heights) .* (target_rh / maximum(u_tree.node_heights))
    for i in 1:nt
        par = u_tree.parent[i]
        h[i] = max(0.0, rand(rng) * 0.25 * (h[par] - h[i]))
    end
    h .-= minimum(h[1:nt])
    tdates = [max_date - h[i] for i in 1:nt]
    tt = TimeTree(nt, u_tree.ninternal, copy(u_tree.tip_labels), copy(u_tree.parent), [copy(c) for c in u_tree.children],
                  tdates, max_date, h, zeros(length(h)), [Dict{String, Any}() for _ in 1:length(h)], trues(length(h)))
    sync_branch_lengths!(tt)
    return tt
end

function tree_topology_key(tr::TimeTree)
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    clades = Vector{BitSet}(undef, ntot)
    for i in 1:nt; clades[i] = BitSet([i]); end
    for u in PhyloInference.postorder_nodes(tr)
        u <= nt && continue
        bs = BitSet()
        for ch in tr.children[u]; union!(bs, clades[ch]); end
        clades[u] = bs
    end
    r = root_node(tr)
    return sort!([collect(clades[u]) for u in (nt+1):ntot if u != r])
end

function main()
    println("==========================================================================")
    println("BENCHMARK A: CATALYST @reaction_network SINGLE-PASS ADJOINT NUTS vs MH")
    println("==========================================================================")
    flush(stdout)

    rn = @reaction_network begin
        beta1, S1 + I1 --> 2I1
        beta2, S2 + I2 --> 2I2
        eps_sp, S2 + I1 --> I1 + I2
        gamma1, I1 --> R1
        gamma2, I2 --> R2
    end
    sp_all = Catalyst.species(rn)
    find_sp(nm::String) = sp_all[findfirst(s -> startswith(string(s), nm * "(") || string(s) == nm, sp_all)]
    inf_sp = [find_sp("I1"), find_sp("I2")]
    compiled = compile_reaction_network_ode(rn, inf_sp)
    u0_dict = Dict(:S1 => 990.0, :I1 => 10.0, :S2 => 1000.0, :I2 => 1.0, :R1 => 0.0, :R2 => 0.0)
    u0_vec = Float64[u0_dict[s] for s in compiled.species_names]

    # A1. Gradient Scaling Curve (N = 16, 32, 64, 100 tips)
    println("\n--- A1. Single-Pass ODESCAdjoint Scaling Curve ---")
    scale_rows = NamedTuple[]
    for nt in (16, 32, 64, 100)
        tr_s = make_hetero_tree(nt; seed = 100 + nt, target_rh = 1.5, max_date = 2.0)
        ts_s = Int[isodd(i) ? 1 : 2 for i in 1:nt]
        aln_s = simulate_alignment(tr_s, HKY85(4.0, [0.25, 0.25, 0.25, 0.25]), 500;
                                   clock = StrictClock(0.05), rng = MersenneTwister(100 + nt))
        dag_s = @phylomodel begin
            kappa  ~ LogNormal(log(4.0), 0.5)
            rate   ~ LogNormal(log(0.05), 0.5)
            beta1  ~ LogNormal(log(0.0045), 0.4)
            beta2  ~ LogNormal(log(0.0025), 0.4)
            eps_sp ~ LogNormal(log(0.0004), 0.5)
            gamma1 ~ LogNormal(log(1.0), 0.3)
            gamma2 ~ LogNormal(log(1.0), 0.3)
            tree   ~ ReactionNetworkCoalescentPrior(
                compiled, u0_vec,
                (beta1 = beta1, beta2 = beta2, eps_sp = eps_sp, gamma1 = gamma1, gamma2 = gamma2);
                tip_states = ts_s, t0 = 0.0, t1 = 2.0, nsteps = 100, likelihood = :PL2, min_substeps = 2
            ) => copy(tr_s)
            seq    ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        set_value!(dag_s, :kappa, 4.0); set_value!(dag_s, :rate, 0.05)
        set_value!(dag_s, :beta1, 0.0045); set_value!(dag_s, :beta2, 0.0025)
        set_value!(dag_s, :eps_sp, 0.0004); set_value!(dag_s, :gamma1, 1.0); set_value!(dag_s, :gamma2, 1.0)
        clamp!(dag_s, :seq, aln_s); evaluate!(dag_s; force_full = true)
        ldp_s = PhyloInference.compile_continuous_block(dag_s; include_trees = true)
        zs = PhyloInference.pack_unconstrained(ldp_s)
        LDP.logdensity_and_gradient(ldp_s, zs)
        LDP.logdensity(ldp_s, zs)
        t_adj = (@elapsed for _ in 1:5; LDP.logdensity_and_gradient(ldp_s, zs); end) / 5
        t_pri = (@elapsed for _ in 1:5; LDP.logdensity(ldp_s, zs); end) / 5
        t_cfd_est = t_pri * 2 * length(zs)
        @printf("  N=%3d (%3d dims) | Adjoint = %5.2f ms | 1 primal = %4.2f ms | Central FD est = %6.1f ms | Speedup = %5.1fx\n",
                nt, length(zs), 1e3 * t_adj, 1e3 * t_pri, 1e3 * t_cfd_est, t_cfd_est / t_adj)
        push!(scale_rows, (nt = nt, dims = length(zs), adj_ms = 1e3 * t_adj, pri_ms = 1e3 * t_pri,
                           cfd_ms = 1e3 * t_cfd_est, speedup = t_cfd_est / t_adj))
    end
    flush(stdout)

    # A2. Head-to-head MCMC: ODESCAdjoint Dense-Core NUTS vs Classic MH on 40-tip 2-host spillover (46 dims)
    println("\n--- A2. Head-to-Head MCMC: Single-Pass ODESCAdjoint NUTS vs Classic MH (N=40, 46 dims) ---")
    nt40 = 40
    tr40 = make_hetero_tree(nt40; seed = 404, target_rh = 1.5, max_date = 2.0)
    ts40 = Int[isodd(i) ? 1 : 2 for i in 1:nt40]
    aln40 = simulate_alignment(tr40, HKY85(4.0, [0.25, 0.25, 0.25, 0.25]), 1000;
                               clock = StrictClock(0.05), rng = MersenneTwister(404))

    function build_spillover_dag()
        d = @phylomodel begin
            kappa  ~ LogNormal(log(4.0), 0.5)
            rate   ~ LogNormal(log(0.05), 0.5)
            beta1  ~ LogNormal(log(0.0045), 0.4)
            beta2  ~ LogNormal(log(0.0025), 0.4)
            eps_sp ~ LogNormal(log(0.0004), 0.5)
            gamma1 ~ LogNormal(log(1.0), 0.3)
            gamma2 ~ LogNormal(log(1.0), 0.3)
            tree   ~ ReactionNetworkCoalescentPrior(
                compiled, u0_vec,
                (beta1 = beta1, beta2 = beta2, eps_sp = eps_sp, gamma1 = gamma1, gamma2 = gamma2);
                tip_states = ts40, t0 = 0.0, t1 = 2.0, nsteps = 80, likelihood = :PL2, min_substeps = 2
            ) => copy(tr40)
            seq    ~ PhyloCTMC(tree, HKY85(kappa, [0.25, 0.25, 0.25, 0.25]); clock = StrictClock(rate))
        end
        set_value!(d, :kappa, 4.0); set_value!(d, :rate, 0.05)
        set_value!(d, :beta1, 0.0045); set_value!(d, :beta2, 0.0025)
        set_value!(d, :eps_sp, 0.0004); set_value!(d, :gamma1, 1.0); set_value!(d, :gamma2, 1.0)
        clamp!(d, :seq, aln40); evaluate!(d; force_full = true)
        return d
    end

    # Warmup
    d_w = build_spillover_dag()
    op_w = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                        max_depth = 3, step_size = 0.02, dense_core = true, weight = 10.0)
    sample_mcmc(d_w; operators = [op_w], n_iter = 4, burnin = 2, rng = MersenneTwister(1))

    # Run NUTS (1,200 iters, 300 burnin -> 900 draws)
    d_nuts = build_spillover_dag()
    op_nuts = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                           max_depth = 5, step_size = 0.02, target_accept = 0.85,
                           adapt_mass = true, dense_core = true, weight = 20.0)
    t_rn_nuts = @elapsed post_rn_nuts = sample_mcmc(d_nuts; operators = [op_nuts], n_iter = 1200, burnin = 300, thin = 1, rng = MersenneTwister(501))

    # Run Classic MH (18,000 iters, 3,000 burnin, thin = 10 -> 1,500 draws, comparable wall time)
    d_mh = build_spillover_dag()
    ops_mh = default_operators(d_mh; continuous_sampler = :MH, include_topology = false)
    sample_mcmc(deepcopy(d_mh); operators = default_operators(deepcopy(d_mh); continuous_sampler = :MH, include_topology = false), n_iter = 20, burnin = 5, rng = MersenneTwister(1))
    t_rn_mh = @elapsed post_rn_mh = sample_mcmc(d_mh; operators = ops_mh, n_iter = 18000, burnin = 3000, thin = 10, rng = MersenneTwister(502))

    p_keys = [:beta1, :beta2, :eps_sp, :gamma1, :gamma2, :rate, :kappa]
    function summarize_rn(post, wall_s)
        ess_map = Dict{Symbol, Float64}()
        for k in p_keys
            ess_map[k] = ess_single(Float64.(post.params[k]))
        end
        ess_map[:H_root] = ess_single(Float64[root_height(t) for t in post.trees[:tree]])
        vals = collect(values(ess_map))
        return (ess = ess_map, min_ess = minimum(vals), med_ess = median(vals),
                min_ess_s = minimum(vals) / wall_s, med_ess_s = median(vals) / wall_s,
                b1 = mean(post.params[:beta1]), eps = mean(post.params[:eps_sp]),
                mean_lj = mean(post.logjoint))
    end
    rn_nuts_s = summarize_rn(post_rn_nuts, t_rn_nuts)
    rn_mh_s   = summarize_rn(post_rn_mh, t_rn_mh)
    @printf("  ODESCAdjoint Dense-Core NUTS | %5.1fs | Min ESS=%5.0f (%5.1f/s) | Med ESS=%5.0f (%5.1f/s) | beta1=%.5f | eps_sp=%.5f | mean_lj=%.1f\n",
            t_rn_nuts, rn_nuts_s.min_ess, rn_nuts_s.min_ess_s, rn_nuts_s.med_ess, rn_nuts_s.med_ess_s,
            rn_nuts_s.b1, rn_nuts_s.eps, rn_nuts_s.mean_lj)
    @printf("  Classic MH (Bactrian+UpDown) | %5.1fs | Min ESS=%5.0f (%5.1f/s) | Med ESS=%5.0f (%5.1f/s) | beta1=%.5f | eps_sp=%.5f | mean_lj=%.1f\n",
            t_rn_mh, rn_mh_s.min_ess, rn_mh_s.min_ess_s, rn_mh_s.med_ess, rn_mh_s.med_ess_s,
            rn_mh_s.b1, rn_mh_s.eps, rn_mh_s.mean_lj)
    @printf("  --> NUTS vs MH Speedup: Min ESS/s = %.1fx | Med ESS/s = %.1fx\n",
            rn_nuts_s.min_ess_s / max(rn_mh_s.min_ess_s, 1e-9),
            rn_nuts_s.med_ess_s / max(rn_mh_s.med_ess_s, 1e-9))
    flush(stdout)

    # ==========================================================================
    # BENCHMARK B: Tuned Joint-Topology Ebola Makona (N=100, 18,996 bp)
    # ==========================================================================
    println("\n==========================================================================")
    println("BENCHMARK B: TUNED JOINT-TOPOLOGY EBOLA MAKONA (N=100, 18,996 bp, 2 CHAINS)")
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

    function profile_init(cv2::Float64)
        kern = kernel_gamma(mean_dur_eb, cv2)
        best_ll = -Inf; best_R0 = 1.25; best_N = 2.0e4
        for R0 in 1.12:0.03:1.48, lN in 4.0:0.3:5.5
            Npop = 10.0^lN
            p = InfectionAgeCoalescentPrior(kern, R0 / mean_dur_eb, Npop;
                I0 = 1.0, t0 = t0_eb, h = 0.0025, n_age_bins = 1, res = 140, likelihood = :SC)
            ll = tree_logpdf(p, tr_eb)
            if isfinite(ll) && ll > best_ll
                best_ll = ll; best_R0 = R0; best_N = Npop
            end
        end
        return (R0 = best_R0, Npop = best_N)
    end

    function build_ebola_dag(cv2_init::Float64)
        ini = profile_init(cv2_init)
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
        set_value!(dag, :kappa, 5.0); set_value!(dag, :rate, 1.1e-3)
        set_value!(dag, :R0, ini.R0); set_value!(dag, :cv2, cv2_init); set_value!(dag, :Npop, ini.Npop)
        clamp!(dag, :seq, aln_eb); evaluate!(dag; force_full = true)
        return dag
    end

    # Warmup
    dw_eb = build_ebola_dag(0.50)
    sample_mcmc(dw_eb; operators = [NUTSOperator(max_depth = 3, step_size = 0.01, dense_core = true, weight = 30.0)],
                n_iter = 4, burnin = 2, rng = MersenneTwister(1))

    # Tuned hybrid schedule: NUTS weight = 32 (52% of proposals!) + NarrowExchange (15) + WideExchange (3) + BactrianSubtreeSlide (12)
    jt_R0 = Vector{Float64}[]; jt_cv = Vector{Float64}[]; jt_lN = Vector{Float64}[]
    jt_r  = Vector{Float64}[]; jt_h  = Vector{Float64}[]; jt_lj = Vector{Float64}[]
    jt_ut = Int[]
    t_jt = 0.0
    for (ci, (cv0, sd)) in enumerate([(0.30, 9101), (0.95, 9202)])
        dag = build_ebola_dag(cv0)
        ops = [
            NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                         max_depth = 5, step_size = 0.01, target_accept = 0.85,
                         adapt_mass = true, dense_core = true, weight = 32.0),
            NarrowExchangeOperator(:tree; weight = 15.0),
            WideExchangeOperator(:tree; weight = 3.0),
            BactrianSubtreeSlideOperator(:tree; sigma = 0.15 * rh_eb, weight = 12.0)
        ]
        tc = @elapsed post = sample_mcmc(dag; operators = ops, n_iter = 1800, burnin = 400, thin = 1, rng = MersenneTwister(sd))
        t_jt += tc
        push!(jt_R0, Float64.(post.params[:R0]))
        push!(jt_cv, Float64.(post.params[:cv2]))
        push!(jt_lN, log10.(Float64.(post.params[:Npop])))
        push!(jt_r,  Float64.(post.params[:rate]))
        push!(jt_h,  Float64[root_height(t) for t in post.trees[:tree]])
        push!(jt_lj, Float64.(post.logjoint))
        ut = length(unique(tree_topology_key.(post.trees[:tree][1:10:end])))
        push!(jt_ut, ut)
        @printf("  JT Chain %d (init cv2=%.2f): %5.1fs | R0=%.3f±%.3f | cv2=%.3f±%.3f | H=%.3f | uniq_topos(sub10)=%d | mean_lj=%.1f\n",
                ci, cv0, tc, mean(jt_R0[end]), std(jt_R0[end]), mean(jt_cv[end]), std(jt_cv[end]),
                mean(jt_h[end]), ut, mean(jt_lj[end]))
        flush(stdout)
    end
    d_R0 = multi_ess_rhat(jt_R0); d_cv = multi_ess_rhat(jt_cv)
    d_lN = multi_ess_rhat(jt_lN); d_r  = multi_ess_rhat(jt_r); d_h = multi_ess_rhat(jt_h)
    @printf("  POOLED Tuned Joint-Topo (2800 draws, %.1fs, uniq_topos=%s):\n", t_jt, string(jt_ut))
    @printf("    R0     = %.3f ± %.3f | ESS = %4.0f | Rhat = %.4f\n", mean(vcat(jt_R0...)), std(vcat(jt_R0...)), d_R0.ess, d_R0.rhat)
    @printf("    cv2    = %.3f ± %.3f | ESS = %4.0f | Rhat = %.4f | P(cv2<1)=%.2f\n", mean(vcat(jt_cv...)), std(vcat(jt_cv...)), d_cv.ess, d_cv.rhat, mean(vcat(jt_cv...) .< 1.0))
    @printf("    log10N = %.2f ± %.2f | ESS = %4.0f | Rhat = %.4f\n", mean(vcat(jt_lN...)), std(vcat(jt_lN...)), d_lN.ess, d_lN.rhat)
    @printf("    rate   = %.2e ± %.2e | ESS = %4.0f | Rhat = %.4f\n", mean(vcat(jt_r...)), std(vcat(jt_r...)), d_r.ess, d_r.rhat)
    @printf("    H_root = %.3f ± %.3f | ESS = %4.0f | Rhat = %.4f | mean_lj=%.1f\n",
            mean(vcat(jt_h...)), std(vcat(jt_h...)), d_h.ess, d_h.rhat, mean(vcat(jt_lj...)))

    # Save CSV & Markdown
    open(RESULTS_CSV, "w") do io
        println(io, "section,label,wall_s,min_ess,med_ess,min_ess_per_s,med_ess_per_s,rhat_max")
        @printf(io, "catalyst_mcmc,ODESCAdjoint_NUTS,%.2f,%.1f,%.1f,%.2f,%.2f,NaN\n",
                t_rn_nuts, rn_nuts_s.min_ess, rn_nuts_s.med_ess, rn_nuts_s.min_ess_s, rn_nuts_s.med_ess_s)
        @printf(io, "catalyst_mcmc,Classic_MH,%.2f,%.1f,%.1f,%.2f,%.2f,NaN\n",
                t_rn_mh, rn_mh_s.min_ess, rn_mh_s.med_ess, rn_mh_s.min_ess_s, rn_mh_s.med_ess_s)
        @printf(io, "ebola_joint_topo,Tuned_2Chain_NUTS_Topo,%.2f,%.1f,%.1f,%.2f,%.2f,%.4f\n",
                t_jt, minimum([d_R0.ess, d_cv.ess, d_lN.ess, d_r.ess, d_h.ess]),
                median([d_R0.ess, d_cv.ess, d_lN.ess, d_r.ess, d_h.ess]),
                minimum([d_R0.ess, d_cv.ess, d_lN.ess, d_r.ess, d_h.ess]) / t_jt,
                median([d_R0.ess, d_cv.ess, d_lN.ess, d_r.ess, d_h.ess]) / t_jt,
                maximum([d_R0.rhat, d_cv.rhat, d_lN.rhat, d_r.rhat, d_h.rhat]))
    end

    open(RESULTS_MD, "w") do io
        println(io, "# Catalyst `@reaction_network` Adjoint NUTS vs MH & Tuned Joint-Topology Ebola Benchmarks\n")
        println(io, "## A1. Single-Pass `ODESCAdjoint` Gradient Scaling (2-Host Zoonotic Spillover, 6 Species, 5 ODE Params)\n")
        println(io, "| Tips (`N`) | Total Dims | Single-Pass Adjoint (ms) | 1 Primal Eval (ms) | Central FD Est (ms) | Adjoint Speedup |")
        println(io, "|---:|---:|---:|---:|---:|---:|")
        for r in scale_rows
            @printf(io, "| %d | %d | %.2f | %.2f | %.1f | **%.1fx** |\n", r.nt, r.dims, r.adj_ms, r.pri_ms, r.cfd_ms, r.speedup)
        end
        println(io, "\n## A2. Head-to-Head MCMC on 40-Tip (46-Dim) Catalyst Zoonotic Spillover Model\n")
        println(io, "| Sampler | Wall (s) | Min ESS | Med ESS | Min ESS/s | Med ESS/s | Mean Log-Joint |")
        println(io, "|---|---:|---:|---:|---:|---:|---:|")
        @printf(io, "| `ReactionNetworkCoalescentPrior` Single-Pass `ODESCAdjoint` Dense-Core NUTS | %.1f | %.0f | %.0f | **%.1f** | **%.1f** | %.1f |\n",
                t_rn_nuts, rn_nuts_s.min_ess, rn_nuts_s.med_ess, rn_nuts_s.min_ess_s, rn_nuts_s.med_ess_s, rn_nuts_s.mean_lj)
        @printf(io, "| Classic MH (`Bactrian` + `UpDown` + `StructuredCoalescentBlockOperator`) | %.1f | %.0f | %.0f | %.1f | %.1f | %.1f |\n",
                t_rn_mh, rn_mh_s.min_ess, rn_mh_s.med_ess, rn_mh_s.min_ess_s, rn_mh_s.med_ess_s, rn_mh_s.mean_lj)
        @printf(io, "\n- **NUTS vs MH speedup**: **%.1fx** Min ESS/s, **%.1fx** Med ESS/s.\n",
                rn_nuts_s.min_ess_s / max(rn_mh_s.min_ess_s, 1e-9),
                rn_nuts_s.med_ess_s / max(rn_mh_s.med_ess_s, 1e-9))
        println(io, "\n## B. Tuned Joint-Topology Ebola Makona (`N=100`, 18,996 bp, 2 Overdispersed Chains, 2,800 Pooled Draws)\n")
        println(io, "| Parameter | Posterior Mean ± SD | Pooled ESS | Split \$\\hat{R}\$ |")
        println(io, "|---|---|---:|---:|")
        @printf(io, "| \$R_0\$ | %.3f ± %.3f | %.0f | %.4f |\n", mean(vcat(jt_R0...)), std(vcat(jt_R0...)), d_R0.ess, d_R0.rhat)
        @printf(io, "| \$\\text{CV}^2\$ | %.3f ± %.3f (\$P<1=%.2f\$) | %.0f | %.4f |\n", mean(vcat(jt_cv...)), std(vcat(jt_cv...)), mean(vcat(jt_cv...) .< 1.0), d_cv.ess, d_cv.rhat)
        @printf(io, "| \$\\log_{10} N_{\\text{pop}}\$ | %.2f ± %.2f | %.0f | %.4f |\n", mean(vcat(jt_lN...)), std(vcat(jt_lN...)), d_lN.ess, d_lN.rhat)
        @printf(io, "| Clock rate | %.2e ± %.2e | %.0f | %.4f |\n", mean(vcat(jt_r...)), std(vcat(jt_r...)), d_r.ess, d_r.rhat)
        @printf(io, "| Root height \$H_{\\text{root}}\$ | %.3f ± %.3f | %.0f | %.4f |\n", mean(vcat(jt_h...)), std(vcat(jt_h...)), d_h.ess, d_h.rhat)
        @printf(io, "\n- Total wall time (2 chains): **%.1fs**; subsampled unique topologies (every 10th draw): `%s`; mean log-joint: `%.1f`.\n",
                t_jt, string(jt_ut), mean(vcat(jt_lj...)))
    end
    println("\nSaved to:\n  $RESULTS_MD\n  $RESULTS_CSV")
end

main()
