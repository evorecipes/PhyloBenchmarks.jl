#!/usr/bin/env julia
# End-to-End Real-Outbreak Phylodynamic Analysis (PhyloInference v0.5.0 + Phylodynamics v0.4.2)
#
# Exercises the full integrated differentiable phylodynamics stack on two real
# empirical outbreaks bundled in PhyloBenchmarks.jl:
#
#   1. Lassa virus rodent-human spillover (Andersen et al. 2015, 72 tips, 7,429 bp L segment)
#      - warmstart_phylodynamics (:treedater molecular clock dating from unrooted ML tree)
#      - 2-deme MTBDPrior (human vs Mastomys rodent) with exact O(N) analytical tree-HMC
#        gradients + joint Bayesian NUTS over epidemiological, clock, and tree-height params
#      - MCMCChains posterior summaries
#      - posterior_branch_jumps (Van Loan expected spillover jumps + Hobolth-Stone subdivided
#        stochastic maps onto posterior trees & MCC tree)
#      - structural_tree_ppc (multi-time Mahalanobis GOF & Newman cherry assortativity)
#
#   2. West African Ebola Makona 2014-2015 (Dudas et al. 2017, 100 tips, 18,996 bp genomes,
#      3 countries: GIN / LBR / SLE)
#      - InfectionAgeCoalescentPrior comparing non-Markovian LogNormal, Weibull, and Gamma
#        generation-interval kernels vs Markovian Exponential with ForwardDiff gradients
#      - 3-country structured_coalescent_reverse_adjoint! vs chunked ForwardDiff on 100 tips
#      - Joint MGPPrior (use_sc_bridge=true, HeightStratifiedLorentzSPROperator, AVMVNOperator)
#        measuring PF prefix-checkpoint reuse rate on a 20-tip real full-genome (18,996 bp) subtree
#      - multifidelity_marginal_likelihood (reference_tree_prior normalized, :is2_psis &
#        :annealed_pf) Bayes factor comparing fast vs slow Ebola infectious-period turnover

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

const RESULTS_MD = joinpath(@__DIR__, "results_real_outbreak_v05.md")

function empirical_freqs(aln)
    # Count A, C, G, T directly from FASTA file if needed, or via PhyloInference helper
    return PhyloInference.empirical_frequencies(aln)
end

function build_tip_lookup(ds)
    return Dict(t.tip_id => t for t in ds.tips)
end

function subsample_fasta(src_fasta::AbstractString, keep_ids::Set{String}, dst_fasta::AbstractString)
    open(dst_fasta, "w") do io
        keep = false
        for line in eachline(src_fasta)
            if startswith(line, ">")
                id = strip(line[2:end])
                keep = id in keep_ids
            end
            keep && println(io, line)
        end
    end
    return dst_fasta
end

function prune_timetree(tree::TimeTree, keep_names::Set{String})
    # Simple Newick roundtrip via Phylodynamics or UPGMA/pruned distance matrix fallback;
    # here we extract exact induced pairwise patristic distances from the dated MCC tree
    # (which is ultrametric-adjusted for tip dates via exact LCA heights!).
    nt = ntips(tree)
    keep_idx = [i for i in 1:nt if tree.tip_labels[i] in keep_names]
    k = length(keep_idx)
    @assert k >= 4
    # Build exact induced topology by collapsing degree-2 internal nodes
    parent = tree.parent
    active = falses(ntotal_nodes(tree))
    for i in keep_idx
        u = i
        while u != 0 && !active[u]
            active[u] = true
            u = parent[u]
        end
    end
    # Count active children per node
    act_children = Dict{Int, Vector{Int}}()
    for u in 1:ntotal_nodes(tree)
        active[u] || continue
        p = parent[u]
        if p != 0 && active[p]
            push!(get!(act_children, p, Int[]), u)
        end
    end
    # Find highest active node with >= 2 active children (induced root)
    r = root_node(tree)
    while length(get(act_children, r, Int[])) == 1
        r = act_children[r][1]
    end
    function to_nwk(u::Int, parent_h::Float64)
        ch = get(act_children, u, Int[])
        if isempty(ch)
            bl = max(parent_h - tree.node_heights[u], 1e-6)
            return "$(tree.tip_labels[u]):$(@sprintf("%.8f", bl))"
        elseif length(ch) == 1
            return to_nwk(ch[1], parent_h)
        else
            h_u = tree.node_heights[u]
            parts = [to_nwk(c, h_u) for c in ch]
            if u == r
                return "(" * join(parts, ",") * ");"
            else
                bl = max(parent_h - h_u, 1e-6)
                return "(" * join(parts, ",") * "):$(@sprintf("%.8f", bl))"
            end
        end
    end
    nwk = to_nwk(r, tree.node_heights[r])
    sub = read_newick(nwk; rooted = true)
    # Assign exact tip dates and recompute heights from root
    date_map = Dict(tree.tip_labels[i] => tree.tip_dates[i] for i in keep_idx)
    sub.max_tip_date = maximum(values(date_map))
    for i in 1:ntips(sub)
        sub.tip_dates[i] = date_map[sub.tip_labels[i]]
    end
    # Enforce exact node heights matching the parent MCC tree tip heights & branch lengths
    sub_nt = ntips(sub)
    for i in 1:sub_nt
        sub.node_heights[i] = sub.max_tip_date - sub.tip_dates[i]
    end
    # Reconstruct internal node heights by adding branch lengths upward from tips
    order = PhyloInference.postorder_nodes(sub)
    for u in order
        if u > sub_nt
            ch = sub.children[u]
            sub.node_heights[u] = maximum(sub.node_heights[c] + sub.branch_length[c] for c in ch)
        end
    end
    sync_branch_lengths!(sub)
    return sub
end

function main()
    t_start_all = time()
    lines = String[]
    push!(lines, "# Real-Outbreak End-to-End Phylodynamic Analysis (`PhyloInference v0.5.0` + `Phylodynamics v0.4.2`)")
    push!(lines, "")
    push!(lines, "Executed on empirical outbreak datasets from `PhyloBenchmarks.jl` using `PhyloInference v0.5.0` and `Phylodynamics v0.4.2`.")
    push!(lines, "")

    println("=========================================================================")
    println("PART 1: LASSA VIRUS RODENT-HUMAN SPILLOVER (Andersen et al. 2015, N=72)")
    println("=========================================================================")

    ds_lassa = load_dataset("lassa-mastomys-human-andersen2015")
    tip_map_lassa = build_tip_lookup(ds_lassa)
    aln_lassa = read_fasta(ds_lassa.sequences_path)
    ut_lassa = read_newick(ds_lassa.newick; rooted = false)
    tip_years_ut = [tip_map_lassa[nm].sample_year for nm in ut_lassa.tip_labels]

    t_ws = @elapsed ws_lassa = warmstart_phylodynamics(
        ut_lassa, tip_years_ut;
        method = :treedater,
        seq_length = nsites(aln_lassa),
    )
    tr_lassa = ws_lassa.timetree
    rh_lassa = root_height(tr_lassa)
    tmrca_lassa = tr_lassa.max_tip_date - rh_lassa
    @printf("  [Warmstart] treedater time = %.3f s | clock rate = %.4e subs/site/yr | root height = %.2f yr (tMRCA = %.1f)\n",
            t_ws, ws_lassa.clock_rate, rh_lassa, tmrca_lassa)

    # Demes: 1 = human, 2 = rodent (in tr_lassa.tip_names order)
    demes_lassa = ["human", "rodent"]
    deme_idx_lassa = Dict("human" => 1, "rodent" => 2)
    tip_states_lassa = [deme_idx_lassa[tip_map_lassa[nm].deme] for nm in tr_lassa.tip_labels]
    for i in 1:ntips(tr_lassa)
        tr_lassa.node_metadata[i]["type"] = demes_lassa[tip_states_lassa[i]]
    end

    # Stage 1B: Exact O(N) MTBD node-height gradient check on the real 72-tip Lassa tree
    # Scale epidemiological parameters to the multi-decadal Lassa lineage timescale (yr^-1)
    Q_lassa = [-0.02 0.02; 0.08 -0.08]
    lam_lassa_0 = [0.12 0.01; 0.10 0.25]   # [H->H H->R; R->H R->R]
    mu_lassa = [0.09, 0.14]
    psi_lassa = [0.04, 0.015]
    rho_lassa = [0.005, 0.001]

    p_mtbd_lassa = MTBDPrior(
        demes_lassa, lam_lassa_0, Q_lassa, mu_lassa, psi_lassa;
        rho = rho_lassa, tip_states = tip_states_lassa, condition_survival = true,
    )
    nt_l = ntips(tr_lassa)
    ntot_l = ntotal_nodes(tr_lassa)
    gh_l = zeros(Float64, ntot_l)
    ll_mtbd_l = tree_logpdf_and_height_gradient!(gh_l, p_mtbd_lassa, tr_lassa)
    # Check 10 spread-out internal nodes against central FD
    check_nodes = collect(range(nt_l + 1, ntot_l; length = 10) .|> round .|> Int)
    eps_fd = 1e-5
    max_fd_err = 0.0
    for u in check_nodes
        tr_p = copy(tr_lassa); tr_p.node_heights[u] += eps_fd; sync_branch_lengths!(tr_p)
        tr_m = copy(tr_lassa); tr_m.node_heights[u] -= eps_fd; sync_branch_lengths!(tr_m)
        fd = (tree_logpdf(p_mtbd_lassa, tr_p) - tree_logpdf(p_mtbd_lassa, tr_m)) / (2 * eps_fd)
        max_fd_err = max(max_fd_err, abs(gh_l[u] - fd))
    end
    t_mtbd_grad = @elapsed for _ in 1:20
        fill!(gh_l, 0.0)
        tree_logpdf_and_height_gradient!(gh_l, p_mtbd_lassa, tr_lassa)
    end
    ms_mtbd_grad = 1000.0 * t_mtbd_grad / 20
    @printf("  [MTBD 72-tip] logpdf = %.3f | O(N) grad time = %.2f ms | max |analytic - FD| = %.2e\n",
            ll_mtbd_l, ms_mtbd_grad, max_fd_err)

    # Stage 1C: Joint Bayesian NUTS inference on 72 tips x 7,429 bp Lassa L-segment alignment
    freqs_lassa = empirical_freqs(aln_lassa)
    dag_lassa = @phylomodel begin
        lam_hh ~ LogNormal(log(0.12), 0.5)
        lam_rh ~ LogNormal(log(0.10), 0.6)
        lam_rr ~ LogNormal(log(0.25), 0.5)
        kappa ~ LogNormal(log(3.5), 0.5)
        rate ~ LogNormal(log(max(ws_lassa.clock_rate, 1e-4)), 0.4)
        tree ~ MTBDPrior(
            demes_lassa,
            [lam_hh 0.01; lam_rh lam_rr],
            Q_lassa, mu_lassa, psi_lassa;
            rho = rho_lassa, tip_states = tip_states_lassa, condition_survival = true,
        ) => copy(tr_lassa)
        seq ~ PhyloCTMC(tree, HKY85(kappa, freqs_lassa); clock = StrictClock(rate))
    end
    set_value!(dag_lassa, :lam_hh, 0.12)
    set_value!(dag_lassa, :lam_rh, 0.10)
    set_value!(dag_lassa, :lam_rr, 0.25)
    set_value!(dag_lassa, :kappa, 4.0)
    set_value!(dag_lassa, :rate, max(ws_lassa.clock_rate, 1e-4))
    clamp!(dag_lassa, :seq, aln_lassa)
    evaluate!(dag_lassa; force_full = true)

    t_mcmc_lassa = @elapsed post_lassa = sample_mcmc(
        dag_lassa;
        n_iter = 220,
        burnin = 70,
        thin = 2,
        continuous_sampler = :NUTS,
        include_topology = false,
        rng = MersenneTwister(20261),
    )
    chn_lassa = Chains(post_lassa)
    ess_tbl_lassa = ess(chn_lassa)
    lam_hh_s = vec(Array(chn_lassa[:lam_hh]))
    lam_rh_s = vec(Array(chn_lassa[:lam_rh]))
    lam_rr_s = vec(Array(chn_lassa[:lam_rr]))
    kappa_s  = vec(Array(chn_lassa[:kappa]))
    rate_s   = vec(Array(chn_lassa[:rate]))
    rh_s     = [root_height(tr) for tr in post_lassa.trees[:tree]]
    tmrca_s  = tr_lassa.max_tip_date .- rh_s
    @printf("  [Lassa NUTS] %.1f s (%d draws) | rate = %.4e ± %.2e | κ = %.2f ± %.2f | tMRCA = %.1f ± %.1f\n",
            t_mcmc_lassa, length(rate_s), mean(rate_s), std(rate_s),
            mean(kappa_s), std(kappa_s), mean(tmrca_s), std(tmrca_s))
    @printf("               λ_HH = %.3f ± %.3f | λ_R→H = %.3f ± %.3f | λ_RR = %.3f ± %.3f\n",
            mean(lam_hh_s), std(lam_hh_s), mean(lam_rh_s), std(lam_rh_s), mean(lam_rr_s), std(lam_rr_s))

    # Stage 1D: posterior_branch_jumps (Van Loan + M11 subdivided Hobolth-Stone stochastic maps)
    # Parameterize equilibrium 2-deme spillover TFGY from posterior means (Y_rodent > Y_human)
    Y_l = [15.0, 60.0]   # [human, rodent] effective infected sizes
    F_l = [mean(lam_hh_s) * Y_l[1]  0.01 * Y_l[1];
           mean(lam_rh_s) * Y_l[2]  mean(lam_rr_s) * Y_l[2]]
    G_l = [0.0 0.02 * Y_l[1]; 0.08 * Y_l[2] 0.0]
    t_span_l = maximum(rh_s) + 5.0
    tfgy_lassa = TFGY(
        [t_span_l, 0.0], [F_l, F_l], [G_l, G_l], [Y_l, Y_l],
        [[0.0, 0.0], [0.0, 0.0]], demes_lassa,
    )
    t_jumps = @elapsed jumps_lassa = posterior_branch_jumps(
        post_lassa, tfgy_lassa;
        tip_states = tip_states_lassa,
        likelihood = :SC,
        max_draws = 25,
        n_stochastic_maps = 4,
        rng = MersenneTwister(20262),
    )
    @printf("  [Branch Jumps] %.2f s | rodent→human = %.2f ± %.2f | human→rodent = %.2f ± %.2f | P(root=rodent) = %.3f\n",
            t_jumps,
            jumps_lassa.total_jumps_mean[2, 1], jumps_lassa.total_jumps_sd[2, 1],
            jumps_lassa.total_jumps_mean[1, 2], jumps_lassa.total_jumps_sd[1, 2],
            jumps_lassa.root_probs_mean[2])

    # Stage 1E: structural_tree_ppc on Lassa MCC / posterior trees
    ppc_lassa = structural_tree_ppc(
        post_lassa.trees[:tree][end],
        tfgy_lassa;
        post = post_lassa,
        tip_states = tip_states_lassa,
        closure = :NB2,
        max_draws = 15,
    )
    @printf("  [Structural PPC] Mahalanobis χ² = %.2f (df = %d, p = %.3f) | cherry assortativity r = %.3f (pred %.3f ± %.3f, z = %.2f)\n",
            ppc_lassa.stat_mean, ppc_lassa.df, ppc_lassa.pvalue_mean,
            ppc_lassa.obs_assortativity, ppc_lassa.pred_assortativity_mean,
            ppc_lassa.pred_assortativity_sd, ppc_lassa.assortativity_z)

    push!(lines, "## 1. Lassa Virus Rodent–Human Spillover (`lassa-mastomys-human-andersen2015`, N = 72, 7,429 bp)")
    push!(lines, "")
    push!(lines, "| Stage | Metric | Result |")
    push!(lines, "|---|---|---|")
    push!(lines, @sprintf("| `warmstart_phylodynamics` (`:treedater`) | Clock rate / tMRCA / runtime | `%.3e subs/site/yr` / `%.1f` (height `%.1f yr`) / `%.2f s` |", ws_lassa.clock_rate, tmrca_lassa, rh_lassa, t_ws))
    push!(lines, @sprintf("| `MTBDPrior` O(N) height gradient | Time per grad / max \\|analytic − FD\\| | `%.2f ms` / `%.2e` |", ms_mtbd_grad, max_fd_err))
    push!(lines, @sprintf("| Joint `NUTSOperator` (72 tips × 7,429 bp) | Runtime / post-burnin draws | `%.1f s` / `%d` draws |", t_mcmc_lassa, length(rate_s)))
    push!(lines, @sprintf("| Posterior `rate` / `kappa` / `tMRCA` | Mean ± SD | `%.3e ± %.2e` / `%.2f ± %.2f` / `%.1f ± %.1f` |", mean(rate_s), std(rate_s), mean(kappa_s), std(kappa_s), mean(tmrca_s), std(tmrca_s)))
    push!(lines, @sprintf("| Posterior `λ_HH` / `λ_R→H` / `λ_RR` | Mean ± SD (yr⁻¹) | `%.3f ± %.3f` / `%.3f ± %.3f` / `%.3f ± %.3f` |", mean(lam_hh_s), std(lam_hh_s), mean(lam_rh_s), std(lam_rh_s), mean(lam_rr_s), std(lam_rr_s)))
    push!(lines, @sprintf("| `posterior_branch_jumps` (Van Loan + M11 maps) | `rodent→human` / `human→rodent` / `P(root=rodent)` | `%.2f ± %.2f` / `%.2f ± %.2f` / `%.3f` |", jumps_lassa.total_jumps_mean[2, 1], jumps_lassa.total_jumps_sd[2, 1], jumps_lassa.total_jumps_mean[1, 2], jumps_lassa.total_jumps_sd[1, 2], jumps_lassa.root_probs_mean[2]))
    push!(lines, @sprintf("| `structural_tree_ppc` (`:NB2`) | Mahalanobis χ² (df=%d, p=%.3f) / cherry r | `%.2f` / obs `%.3f` vs pred `%.3f ± %.3f` (z=`%.2f`) |", ppc_lassa.df, ppc_lassa.pvalue_mean, ppc_lassa.stat_mean, ppc_lassa.obs_assortativity, ppc_lassa.pred_assortativity_mean, ppc_lassa.pred_assortativity_sd, ppc_lassa.assortativity_z))
    push!(lines, "")

    println("\n=========================================================================")
    println("PART 2: EBOLA MAKONA 2014-2015 WEST AFRICA (Dudas et al. 2017, N=100)")
    println("=========================================================================")

    ds_ebola = load_dataset("ebola-makona-100-dudas2017")
    tip_map_ebola = build_tip_lookup(ds_ebola)
    tr_ebola = read_newick(ds_ebola.newick; rooted = true)
    tr_ebola.max_tip_date = Float64(ds_ebola.metadata["max_tip_year"])
    for i in 1:ntips(tr_ebola)
        tr_ebola.tip_dates[i] = tip_map_ebola[tr_ebola.tip_labels[i]].sample_year
    end
    demes_ebola = String.(ds_ebola.metadata["demes"]) # ["GIN", "LBR", "SLE"]
    deme_idx_ebola = Dict(d => i for (i, d) in enumerate(demes_ebola))
    tip_states_ebola = [deme_idx_ebola[tip_map_ebola[nm].deme] for nm in tr_ebola.tip_labels]
    nt_e = ntips(tr_ebola)
    rh_ebola = root_height(tr_ebola)
    @printf("  Loaded Ebola Makona MCC tree: N=%d tips, demes=%s, root_height=%.3f yr\n",
            nt_e, string(demes_ebola), rh_ebola)

    # Stage 2A: Non-Markovian InfectionAgeCoalescentPrior on real 100-tip Ebola Makona
    # WHO Ebola Response Team (2014): serial interval mean ~ 15.3 days = 0.0419 yr, CV^2 ~ 0.35
    tau_ebola = 15.3 / 365.0
    t0_ebola = tr_ebola.max_tip_date - rh_ebola - 0.05
    beta_scan = collect(range(28.0, 62.0; length = 18)) # R0 = beta * tau in [1.17, 2.60]
    ia_specs = [
        ("LogNormal (CV²=0.35)", kernel_lognormal, 0.35),
        ("Weibull (CV²=0.35)",   kernel_weibull,   0.35),
        ("Gamma (CV²=0.35)",     kernel_gamma,     0.35),
        ("Exponential (CV²=1.0)", kernel_gamma,    1.00),
    ]
    ia_rows = Tuple{String, Float64, Float64, Float64, Float64, Float64}[]
    println("  [InfectionAgeCoalescentPrior on 100-tip Ebola Makona (mean τ = 15.3 days)]")
    for (lbl, kfn, cv2_0) in ia_specs
        eval_ia(v) = tree_logpdf(
            InfectionAgeCoalescentPrior(
                kfn(v[2], v[3]), v[1], 40000.0;
                I0 = 2.0, t0 = t0_ebola, h = 0.006, n_age_bins = 2, res = 100, likelihood = :SC,
            ),
            tr_ebola,
        )
        lls = [eval_ia([b, tau_ebola, cv2_0]) for b in beta_scan]
        best_i = argmax(lls)
        b_opt = beta_scan[best_i]
        ll_opt = lls[best_i]
        g_opt = ForwardDiff.gradient(eval_ia, [b_opt, tau_ebola, cv2_0])
        R0_opt = b_opt * tau_ebola
        push!(ia_rows, (lbl, b_opt, R0_opt, ll_opt, g_opt[1], g_opt[3]))
        @printf("    %-22s | β₀* = %5.1f (R₀ = %.2f) | max ll = %8.2f | ∂ll/∂β₀ = %+7.3f | ∂ll/∂CV² = %+7.2f\n",
                lbl, b_opt, R0_opt, ll_opt, g_opt[1], g_opt[3])
    end

    # Stage 2B: 3-Country Structured-Coalescent Reverse-Mode Adjoint vs ForwardDiff on real 100-tip Ebola
    S_ebola = zeros(Float64, nt_e, 3)
    for i in 1:nt_e; S_ebola[i, tip_states_ebola[i]] = 1.0; end
    ts_e = collect(range(0.0, rh_ebola + 0.5; length = 45))
    I3 = Matrix{Float64}(I, 3, 3)
    Off3 = ones(3, 3) .- I3
    traj_ebola = DemographicTrajectory(
        ts_e,
        [I3 .* (35.0 * exp(-1.2 * (t - 0.8)^2) + 8.0) .+ 0.6 .* Off3 for t in ts_e],
        [0.4 .* Off3 for _ in ts_e],
        [[300.0 * exp(-1.5 * (t - 0.7)^2) + 25.0,
          260.0 * exp(-1.5 * (t - 0.85)^2) + 20.0,
          420.0 * exp(-1.5 * (t - 0.95)^2) + 30.0] for t in ts_e],
    )
    h_tips_e = tr_ebola.node_heights[1:nt_e]
    h_int_e = tr_ebola.node_heights[(nt_e + 1):end]
    sc_adj_rows = Tuple{Symbol, Float64, Float64, Float64, Float64}[]
    for lmode in (:PL2, :SC)
        g_adj = zeros(Float64, 2 * nt_e - 1)
        structured_coalescent_reverse_adjoint!(g_adj, tr_ebola, S_ebola, traj_ebola; likelihood = lmode, min_substeps = 2)
        f_fd_e(hi) = structured_coalescent_logpdf(
            vcat(eltype(hi).(h_tips_e), hi), tr_ebola, S_ebola, traj_ebola;
            likelihood = lmode, min_substeps = 2,
        )
        g_fd = ForwardDiff.gradient(f_fd_e, h_int_e)
        merr = maximum(abs.(g_adj[(nt_e + 1):end] .- g_fd))
        t_a = @elapsed for _ in 1:15
            fill!(g_adj, 0.0)
            structured_coalescent_reverse_adjoint!(g_adj, tr_ebola, S_ebola, traj_ebola; likelihood = lmode, min_substeps = 2)
        end
        t_f = @elapsed for _ in 1:3
            ForwardDiff.gradient(f_fd_e, h_int_e)
        end
        ms_a = 1000.0 * t_a / 15
        ms_f = 1000.0 * t_f / 3
        push!(sc_adj_rows, (lmode, ms_a, ms_f, ms_f / ms_a, merr))
        @printf("  [Ebola 100-tip 3-country SC adjoint (%s)] Adjoint = %.2f ms | ForwardDiff = %.2f ms | Speedup = %.1fx | max err = %.2e\n",
                string(lmode), ms_a, ms_f, ms_f / ms_a, merr)
    end

    # Stage 2C: 20-tip real full-genome (18,996 bp) Ebola Makona subsample for MGPPrior
    #           (use_sc_bridge=true, HeightStratifiedLorentzSPROperator, AVMVNOperator)
    #           + multifidelity_marginal_likelihood Bayes factor
    sorted_tips_e = sort(1:nt_e; by = i -> tr_ebola.tip_dates[i])
    pick_pos = unique(round.(Int, range(1, nt_e; length = 20)))
    keep_names_e = Set(tr_ebola.tip_labels[sorted_tips_e[p]] for p in pick_pos)
    tr_eb20 = prune_timetree(tr_ebola, keep_names_e)
    # Express 20-tip Ebola subtree in outbreak years with t_root = 0.25 > t0 = 0.0
    rh_eb20 = root_height(tr_eb20)
    tr_eb20.max_tip_date = rh_eb20 + 0.25
    for i in 1:ntips(tr_eb20)
        tr_eb20.tip_dates[i] = tr_eb20.max_tip_date - tr_eb20.node_heights[i]
    end
    tmp_fa = tempname() * ".fasta"
    subsample_fasta(ds_ebola.sequences_path, keep_names_e, tmp_fa)
    aln_eb20 = read_fasta(tmp_fa)
    rm(tmp_fa; force = true)
    freqs_eb20 = empirical_freqs(aln_eb20)
    tf_eb20 = tr_eb20.max_tip_date + 0.05
    @printf("  [Ebola 20-tip full-genome subsample] N=%d tips, %d bp, root_height=%.3f yr\n",
            ntips(tr_eb20), nsites(aln_eb20), rh_eb20)

    # Measure HeightStratifiedLorentzSPROperator prefix-checkpoint preservation on Ebola 20-tip tree
    op_strat_eb = HeightStratifiedLorentzSPROperator(:tree, aln_eb20, tr_eb20; max_height_frac = 0.55, rng = MersenneTwister(20263))
    op_full_eb  = LorentzSPROperator(:tree, aln_eb20, tr_eb20; rng = MersenneTwister(20264))
    lbdp = make_lbdp_model()
    function build_eb20_dag(mu_fixed::Float64; use_bridge::Bool = true, exact_oracle = nothing, Np::Int = 48)
        dag = @phylomodel begin
            lam ~ LogNormal(log(mu_fixed * 1.15), 0.30)
            rate ~ LogNormal(log(1.2e-3), 0.35)
            tree ~ MGPPrior(
                lbdp, (I = 2.0,), (λ = lam, μ = mu_fixed, ψ = 0.35, χ = 0.05), tf_eb20;
                tf = tf_eb20, exact_oracle = exact_oracle, n0 = 2,
                Np = Np, use_sc_bridge = use_bridge,
                sc_bridge_mode = :riccati, warn_bk = false,
            ) => copy(tr_eb20)
            seq ~ PhyloCTMC(tree, HKY85(4.0, freqs_eb20); clock = StrictClock(rate))
        end
        set_value!(dag, :lam, mu_fixed * 1.15)
        set_value!(dag, :rate, 1.2e-3)
        clamp!(dag, :seq, aln_eb20)
        evaluate!(dag; force_full = true)
        return dag
    end

    # Prefix-reuse probe comparing HeightStratifiedLorentzSPROperator vs LorentzSPROperator
    function measure_prefix_reuse(op, tr_base::TimeTree, aln_base, n_trials::Int)
        n_changed = 0
        reuse_fracs = Float64[]
        rng_p = MersenneTwister(9901)
        t_max_eb = tr_base.max_tip_date
        h_root_eb = root_height(tr_base)
        t0_eb = t_max_eb - 2.0 * h_root_eb
        tf_eb = t_max_eb + 0.05
        mgp_base = mgp_tree(PhyloTree(tr_base); t0 = t0_eb, tf = tf_eb, root_stem = true)
        u0_eb = (I = 2.0,)
        par_eb = (λ = 20.7, μ = 18.0, ψ = 0.35, χ = 0.05)
        _, ws_eb, ckpt_eb, _ = pf_loglik_prefix!(
            nothing, nothing, lbdp, mgp_base, u0_eb, par_eb, UInt64(9901);
            Np = 48, mode = :exact_jump, guide_mode = :causal, use_sc_bridge = false, stride = 1,
        )
        n_ev_base = max(length(mgp_base.events), 1)
        # Evaluate proposal prefix-preservation directly on tree prior so Ebola geometry is probed cleanly
        dag_probe = @phylomodel begin
            tree ~ YulePrior(1.0) => copy(tr_base)
        end
        evaluate!(dag_probe; force_full = true)
        for trial in 1:n_trials
            set_value!(dag_probe, :tree, copy(tr_base))
            evaluate!(dag_probe; force_full = true)
            acc = step_operator!(op, dag_probe, rng_p)
            if acc
                n_changed += 1
                tr_after = dag_probe[:tree]
                if t_max_eb - root_height(tr_after) <= t0_eb
                    push!(reuse_fracs, 0.0)
                    continue
                end
                mgp_after = mgp_tree(PhyloTree(tr_after); t0 = t0_eb, tf = tf_eb, root_stem = true)
                _, ws_eb, _, k_reused = pf_loglik_prefix!(
                    ws_eb, ckpt_eb, lbdp, mgp_after, u0_eb, par_eb, UInt64(9901 + trial);
                    Np = 48, mode = :exact_jump, guide_mode = :causal, use_sc_bridge = false, stride = 1,
                )
                push!(reuse_fracs, k_reused / n_ev_base)
            end
        end
        return isempty(reuse_fracs) ? 0.0 : mean(reuse_fracs), n_changed
    end

    dag_eb_pf = build_eb20_dag(18.0; use_bridge = true, exact_oracle = nothing, Np = 48)
    reuse_strat, nchg_strat = measure_prefix_reuse(op_strat_eb, tr_eb20, aln_eb20, 60)
    reuse_full,  nchg_full  = measure_prefix_reuse(op_full_eb,  tr_eb20, aln_eb20, 60)
    @printf("  [PF Prefix Reuse] HeightStratifiedLorentzSPR = %.1f%% (%d/60 moves) vs LorentzSPR = %.1f%% (%d/60 moves)\n",
            100 * reuse_strat, nchg_strat, 100 * reuse_full, nchg_full)

    # Joint MGP + SCBridgeGuide + HeightStratifiedLorentzSPR + AVMVN MCMC run on real 20-tip Ebola
    ops_eb_mgp = vcat(
        [AVMVNOperator(dag_eb_pf; include_tree = false, param_names = [:lam, :rate], weight = 4.0)],
        [HeightStratifiedLorentzSPROperator(:tree, aln_eb20, tr_eb20; max_height_frac = 0.50, weight = 3.0, rng = MersenneTwister(20265))],
        default_operators(dag_eb_pf; continuous_sampler = :MH, include_topology = false),
    )
    t_eb_mgp = @elapsed post_eb_mgp = sample_mcmc(
        dag_eb_pf;
        operators = ops_eb_mgp,
        n_iter = 120,
        burnin = 40,
        thin = 2,
        rng = MersenneTwister(20266),
    )
    chn_eb_mgp = Chains(post_eb_mgp)
    lam_eb_s = vec(Array(chn_eb_mgp[:lam]))
    rate_eb_s = vec(Array(chn_eb_mgp[:rate]))
    @printf("  [Ebola 20-tip MGP+SCBridge+AVMVN] %.1f s (%d draws) | λ = %.2f ± %.2f yr⁻¹ | rate = %.3e ± %.2e subs/site/yr\n",
            t_eb_mgp, length(lam_eb_s), mean(lam_eb_s), std(lam_eb_s), mean(rate_eb_s), std(rate_eb_s))

    # Stage 2D: Multi-Fidelity Marginal Likelihood Bayes Factor on real 20-tip Ebola Makona
    # Compare H1 (realistic fast turnover μ = 26 yr^-1, ~14d infectious period) vs
    #         H2 (slow turnover μ = 6 yr^-1, ~61d infectious period) using exact LBDP oracle
    dag_eb_h1 = build_eb20_dag(26.0; use_bridge = true, exact_oracle = :lbdp)
    dag_eb_h2 = build_eb20_dag(6.0;  use_bridge = true, exact_oracle = :lbdp)
    ref_q = ConstantCoalescentPrior(1.0)
    mf_eb_h1_is = multifidelity_marginal_likelihood(
        dag_eb_h1;
        n_stones = 4, burnin_global = 15, burnin_stone = 20, n_iter_stone = 40,
        bridge_method = :is2_psis, max_is_draws = 25,
        reference_tree_prior = ref_q, include_topology = false, n_boot = 40,
        rng = MersenneTwister(20267),
    )
    mf_eb_h1_ann = multifidelity_marginal_likelihood(
        dag_eb_h1;
        n_stones = 4, burnin_global = 15, burnin_stone = 20, n_iter_stone = 40,
        bridge_method = :annealed_pf, n_bridge_stones = 4,
        burnin_bridge = 25, n_iter_bridge = 40, K_da = 2,
        reference_tree_prior = ref_q, include_topology = false, n_boot = 40,
        rng = MersenneTwister(20268),
    )
    mf_eb_h2_is = multifidelity_marginal_likelihood(
        dag_eb_h2;
        n_stones = 4, burnin_global = 15, burnin_stone = 20, n_iter_stone = 40,
        bridge_method = :is2_psis, max_is_draws = 25,
        reference_tree_prior = ref_q, include_topology = false, n_boot = 40,
        rng = MersenneTwister(20269),
    )
    lbf_eb = log_bayes_factor(mf_eb_h1_is, mf_eb_h2_is)
    @printf("  [Multi-Fidelity Evidence] H1 (μ=26, :is2_psis)    : log Z = %.2f ± %.2f (surr=%.2f, bridge=%+.2f, k̂=%.2f)\n",
            mf_eb_h1_is.log_z_exact, mf_eb_h1_is.se_exact, mf_eb_h1_is.log_z_surr, mf_eb_h1_is.log_bridge, mf_eb_h1_is.pareto_k)
    @printf("  [Multi-Fidelity Evidence] H1 (μ=26, :annealed_pf) : log Z = %.2f ± %.2f (surr=%.2f, bridge=%+.2f)\n",
            mf_eb_h1_ann.log_z_exact, mf_eb_h1_ann.se_exact, mf_eb_h1_ann.log_z_surr, mf_eb_h1_ann.log_bridge)
    @printf("  [Multi-Fidelity Evidence] H2 (μ=6,  :is2_psis)    : log Z = %.2f ± %.2f (surr=%.2f, bridge=%+.2f, k̂=%.2f)\n",
            mf_eb_h2_is.log_z_exact, mf_eb_h2_is.se_exact, mf_eb_h2_is.log_z_surr, mf_eb_h2_is.log_bridge, mf_eb_h2_is.pareto_k)
    @printf("  [Multi-Fidelity Evidence] log Bayes Factor (H1 fast vs H2 slow turnover): %+.2f\n", lbf_eb)

    push!(lines, "## 2. Ebola Makona 2014–2015 West Africa (`ebola-makona-100-dudas2017`, N = 100, 18,996 bp, GIN/LBR/SLE)")
    push!(lines, "")
    push!(lines, "### 2A. Continuum `InfectionAgeCoalescentPrior` (WHO Serial Interval τ̄ = 15.3 days)")
    push!(lines, "")
    push!(lines, "| Kernel | Optimal β₀ (yr⁻¹) | Implied R₀ | Max Log-Likelihood | ∂ll/∂β₀ (AD) | ∂ll/∂CV² (AD) |")
    push!(lines, "|---|---:|---:|---:|---:|---:|")
    for (lbl, b_opt, R0_opt, ll_opt, gb, gcv) in ia_rows
        push!(lines, @sprintf("| %s | %.1f | %.2f | %.2f | %+.3f | %+.2f |", lbl, b_opt, R0_opt, ll_opt, gb, gcv))
    end
    push!(lines, "")
    push!(lines, "### 2B. 3-Country Structured-Coalescent Reverse-Mode Adjoint (N = 100 tips, m = 3)")
    push!(lines, "")
    push!(lines, "| Likelihood | Reverse Adjoint (ms) | Chunked ForwardDiff (ms) | Speedup | Max \\|grad err\\| |")
    push!(lines, "|---|---:|---:|---:|---:|")
    for (lm, ma, mf, sp, me) in sc_adj_rows
        push!(lines, @sprintf("| `:%s` | %.2f | %.2f | %.1f× | %.2e |", string(lm), ma, mf, sp, me))
    end
    push!(lines, "")
    push!(lines, "### 2C. 20-Tip Full-Genome (18,996 bp) `MGPPrior` (`SCBridgeGuide`, `HeightStratifiedLorentzSPR`, `AVMVN`) & Multi-Fidelity Evidence")
    push!(lines, "")
    push!(lines, "| Component | Result |")
    push!(lines, "|---|---|")
    push!(lines, @sprintf("| PF Prefix-Checkpoint Reuse | `HeightStratifiedLorentzSPROperator`: **%.1f%%** (%d/60 moves) vs `LorentzSPROperator`: **%.1f%%** (%d/60 moves) |", 100 * reuse_strat, nchg_strat, 100 * reuse_full, nchg_full))
    push!(lines, @sprintf("| Joint `MGPPrior` + `SCBridgeGuide` + `AVMVN` MCMC | `%.1f s` (%d draws) · λ = `%.2f ± %.2f yr⁻¹` · clock rate = `%.3e ± %.2e subs/site/yr` |", t_eb_mgp, length(lam_eb_s), mean(lam_eb_s), std(lam_eb_s), mean(rate_eb_s), std(rate_eb_s)))
    push!(lines, @sprintf("| `H1` (μ = 26 yr⁻¹, `:is2_psis`) | `log Z = %.2f ± %.2f` (`surr = %.2f`, `bridge = %+.2f`, Pareto `k̂ = %.2f`) |", mf_eb_h1_is.log_z_exact, mf_eb_h1_is.se_exact, mf_eb_h1_is.log_z_surr, mf_eb_h1_is.log_bridge, mf_eb_h1_is.pareto_k))
    push!(lines, @sprintf("| `H1` (μ = 26 yr⁻¹, `:annealed_pf`) | `log Z = %.2f ± %.2f` (`surr = %.2f`, `bridge = %+.2f`) |", mf_eb_h1_ann.log_z_exact, mf_eb_h1_ann.se_exact, mf_eb_h1_ann.log_z_surr, mf_eb_h1_ann.log_bridge))
    push!(lines, @sprintf("| `H2` (μ = 6 yr⁻¹, `:is2_psis`) | `log Z = %.2f ± %.2f` (`surr = %.2f`, `bridge = %+.2f`, Pareto `k̂ = %.2f`) |", mf_eb_h2_is.log_z_exact, mf_eb_h2_is.se_exact, mf_eb_h2_is.log_z_surr, mf_eb_h2_is.log_bridge, mf_eb_h2_is.pareto_k))
    push!(lines, @sprintf("| `log_bayes_factor(H1, H2)` | **%+.2f** |", lbf_eb))
    push!(lines, "")
    push!(lines, @sprintf("_Total elapsed wall time: %.1f s_", time() - t_start_all))

    write(RESULTS_MD, join(lines, "\n") * "\n")
    println("\nSaved summary report to: ", RESULTS_MD)
end

main()
