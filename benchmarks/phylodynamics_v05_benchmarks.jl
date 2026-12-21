#!/usr/bin/env julia
# Reproducible Computational Benchmark Suite for PhyloInference v0.5.0 + Phylodynamics v0.4.2
#
# Benchmarks four core algorithmic advances:
#   1. Reverse-mode structured-coalescent adjoint vs chunked ForwardDiff (N = 20, 50, 100, 200; m = 3)
#   2. MTBDPrior exact O(N) analytical node-height gradient scaling (N = 20, 50, 100, 200; m = 2)
#      + joint tree-HMC (NUTSOperator) vs random-walk MH ESS/s
#   3. HeightStratifiedLorentzSPROperator vs LorentzSPROperator PF prefix-checkpoint reuse & speedup
#   4. multifidelity_marginal_likelihood (:is2_psis & :annealed_pf, reference-tree normalized)
#      vs direct particle-filter stepping-stone marginal likelihood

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

const RESULTS_MD = joinpath(@__DIR__, "results_v05_benchmarks.md")
const RESULTS_CSV = joinpath(@__DIR__, "results_v05_benchmarks.csv")

function make_synthetic_tree(nt::Int, seed::Int; heterochronous::Bool = true)
    rng = MersenneTwister(seed)
    D = zeros(nt, nt)
    for i in 1:nt, j in (i + 1):nt
        D[i, j] = D[j, i] = 0.25 + 2.0 * rand(rng)
    end
    tr = upgma(D, ["T$i" for i in 1:nt])
    if heterochronous
        rh = root_height(tr)
        tr.max_tip_date = rh + 1.0
        for i in 1:nt
            # Stagger tip heights gently while preserving positivity of terminal branches
            p = tr.parent[i]
            max_h = 0.45 * tr.node_heights[p]
            tr.node_heights[i] = max_h * rand(rng)
            tr.tip_dates[i] = tr.max_tip_date - tr.node_heights[i]
        end
        sync_branch_lengths!(tr)
    end
    return tr
end

function bench_sc_adjoint()
    println("\n=== Benchmark 1: Structured-Coalescent Reverse-Mode Adjoint vs Chunked ForwardDiff (m = 3) ===")
    ns = [20, 50, 100, 200]
    rows = NamedTuple[]
    for nt in ns
        tr = make_synthetic_tree(nt, 5000 + nt; heterochronous = true)
        m = 3
        S = zeros(Float64, nt, m)
        for i in 1:nt; S[i, mod1(i, m)] = 1.0; end
        rh = root_height(tr)
        ts = collect(range(0.0, rh + 1.5; length = 40))
        Im = Matrix{Float64}(I, m, m)
        Off = ones(m, m) .- Im
        traj = DemographicTrajectory(
            ts,
            [Im .* (1.8 + 0.2 * sin(t)) .+ 0.08 .* Off for t in ts],
            [0.15 .* Off for _ in ts],
            [[40.0 + 8.0 * cos(0.5 * t), 35.0, 30.0] for t in ts],
        )
        h_tips = tr.node_heights[1:nt]
        h_int = tr.node_heights[(nt + 1):(2 * nt - 1)]

        for lmode in (:PL2, :SC)
            f_fd(hi) = structured_coalescent_logpdf(
                vcat(eltype(hi).(h_tips), hi), tr, S, traj;
                likelihood = lmode, min_substeps = 2,
            )
            g_adj = zeros(Float64, 2 * nt - 1)
            # Warmup
            structured_coalescent_reverse_adjoint!(g_adj, tr, S, traj; likelihood = lmode, min_substeps = 2)
            g_fd = ForwardDiff.gradient(f_fd, h_int)
            merr = maximum(abs.(g_adj[(nt + 1):end] .- g_fd))

            nrep_a = nt <= 50 ? 40 : (nt <= 100 ? 15 : 6)
            t_a = @elapsed for _ in 1:nrep_a
                fill!(g_adj, 0.0)
                structured_coalescent_reverse_adjoint!(g_adj, tr, S, traj; likelihood = lmode, min_substeps = 2)
            end
            nrep_f = nt <= 50 ? 8 : (nt <= 100 ? 3 : 1)
            t_f = @elapsed for _ in 1:nrep_f
                ForwardDiff.gradient(f_fd, h_int)
            end
            ms_a = 1000.0 * t_a / nrep_a
            ms_f = 1000.0 * t_f / nrep_f
            sp = ms_f / ms_a
            push!(rows, (N = nt, mode = String(lmode), ms_adj = ms_a, ms_fd = ms_f, speedup = sp, max_err = merr))
            @printf("  N=%3d (%-3s) | Adjoint = %7.2f ms | ForwardDiff = %8.2f ms | Speedup = %5.1fx | max err = %.2e\n",
                    nt, string(lmode), ms_a, ms_f, sp, merr)
        end
    end
    return rows
end

function bench_mtbd_scaling_and_hmc()
    println("\n=== Benchmark 2: MTBDPrior O(N) Height Gradient Scaling & Tree-HMC vs MH ESS/s ===")
    ns = [20, 50, 100, 200]
    demes = ["D1", "D2"]
    Q = [-0.20 0.20; 0.30 -0.30]
    lam = [1.25 0.22; 0.14 0.95]
    mu = [0.45, 0.40]
    psi = [0.18, 0.15]
    rho = [0.05, 0.05]

    scale_rows = NamedTuple[]
    for nt in ns
        tr = make_synthetic_tree(nt, 6000 + nt; heterochronous = true)
        tip_states = [mod1(i, 2) for i in 1:nt]
        p = MTBDPrior(demes, lam, Q, mu, psi; rho = rho, tip_states = tip_states, condition_survival = true)
        g = zeros(Float64, 2 * nt - 1)
        # Warmup + FD accuracy check on 5 nodes
        ll0 = tree_logpdf_and_height_gradient!(g, p, tr)
        eps_fd = 1e-6
        max_err = 0.0
        for u in unique(round.(Int, range(nt + 1, 2 * nt - 1; length = 5)))
            trp = copy(tr); trp.node_heights[u] += eps_fd; sync_branch_lengths!(trp)
            trm = copy(tr); trm.node_heights[u] -= eps_fd; sync_branch_lengths!(trm)
            fd = (tree_logpdf(p, trp) - tree_logpdf(p, trm)) / (2 * eps_fd)
            max_err = max(max_err, abs(g[u] - fd))
        end
        nrep = nt <= 50 ? 40 : (nt <= 100 ? 20 : 10)
        t_val = @elapsed for _ in 1:nrep
            tree_logpdf(p, tr)
        end
        t_grad = @elapsed for _ in 1:nrep
            fill!(g, 0.0)
            tree_logpdf_and_height_gradient!(g, p, tr)
        end
        ms_val = 1000.0 * t_val / nrep
        ms_grad = 1000.0 * t_grad / nrep
        overhead = ms_grad / ms_val
        push!(scale_rows, (N = nt, ms_val = ms_val, ms_grad = ms_grad, ratio = overhead, max_err = max_err))
        @printf("  N=%3d | logpdf = %6.2f ms | O(N) grad = %6.2f ms (%.2fx val) | max |analytic-FD| = %.2e\n",
                nt, ms_val, ms_grad, overhead, max_err)
    end

    # Tree-HMC (NUTS) vs MH ESS/s on a 20-tip 2-deme alignment
    rng_sim = MersenneTwister(6100)
    tr20 = make_synthetic_tree(20, 6101; heterochronous = true)
    ts20 = [mod1(i, 2) for i in 1:20]
    aln20 = simulate_alignment(tr20, HKY85(3.0, [0.27, 0.23, 0.24, 0.26]), 500;
                               clock = StrictClock(0.05), rng = rng_sim)

    function build_mtbd_dag()
        dag = @phylomodel begin
            lam1 ~ LogNormal(log(1.2), 0.35)
            lam2 ~ LogNormal(log(0.95), 0.35)
            rate ~ LogNormal(log(0.05), 0.35)
            tree ~ MTBDPrior(demes, [lam1 0.22; 0.14 lam2], Q, mu, psi;
                             rho = rho, tip_states = ts20, condition_survival = true) => copy(tr20)
            seq ~ PhyloCTMC(tree, HKY85(3.0, [0.27, 0.23, 0.24, 0.26]); clock = StrictClock(rate))
        end
        set_value!(dag, :lam1, 1.2)
        set_value!(dag, :lam2, 0.95)
        set_value!(dag, :rate, 0.05)
        clamp!(dag, :seq, aln20)
        evaluate!(dag; force_full = true)
        return dag
    end

    hmc_rows = NamedTuple[]
    for (sampler, n_it, burn, th) in [(:NUTS, 240, 80, 1), (:MH, 2400, 600, 4)]
        dag = build_mtbd_dag()
        t_el = @elapsed post = sample_mcmc(
            dag; n_iter = n_it, burnin = burn, thin = th,
            continuous_sampler = sampler, include_topology = false,
            rng = MersenneTwister(6200),
        )
        chn = Chains(post)
        ess_df = ess(chn)
        ess_raw = ess_df[:, :ess]
        ess_vals = Float64[x for x in ess_raw if x !== missing && isfinite(x)]
        min_ess = isempty(ess_vals) ? 0.0 : minimum(ess_vals)
        med_ess = isempty(ess_vals) ? 0.0 : median(ess_vals)
        push!(hmc_rows, (sampler = String(sampler), elapsed_s = t_el, min_ess = min_ess,
                         med_ess = med_ess, min_ess_s = min_ess / t_el, med_ess_s = med_ess / t_el))
        @printf("  [20-tip MTBD %4s] %.2f s | min ESS = %6.1f (%.1f ESS/s) | median ESS = %6.1f (%.1f ESS/s)\n",
                string(sampler), t_el, min_ess, min_ess / t_el, med_ess, med_ess / t_el)
    end
    return scale_rows, hmc_rows
end

function bench_height_stratified_spr()
    println("\n=== Benchmark 3: HeightStratifiedLorentzSPROperator Prefix-Checkpoint Reuse & PF Speedup ===")
    ns = [20, 40, 80]
    lbdp = make_lbdp_model()
    rows = NamedTuple[]
    for nt in ns
        tr = make_synthetic_tree(nt, 7000 + nt; heterochronous = true)
        aln = simulate_alignment(tr, HKY85(3.0, [0.25, 0.25, 0.25, 0.25]), 400;
                                 clock = StrictClock(0.05), rng = MersenneTwister(7100 + nt))
        tf = root_height(tr) + 0.5
        dag = @phylomodel begin
            tree ~ YulePrior(1.0) => copy(tr)
        end
        evaluate!(dag; force_full = true)

        op_strat = HeightStratifiedLorentzSPROperator(:tree, aln, tr; max_height_frac = 0.55, rng = MersenneTwister(7200 + nt))
        op_full  = LorentzSPROperator(:tree, aln, tr; rng = MersenneTwister(7300 + nt))

        # Build baseline checkpoint on tr (causal guide unlocks exact prefix-checkpoint reuse)
        t_max_b = tr.max_tip_date
        h_root_b = root_height(tr)
        t0_b = t_max_b - 2.0 * h_root_b
        tf_b = t_max_b + 0.1
        mgp0 = mgp_tree(PhyloTree(tr); t0 = t0_b, tf = tf_b, root_stem = true)
        u0_b = (I = 2.0,)
        par_b = (λ = 1.2, μ = 0.4, ψ = 0.2, χ = 0.05)
        n_ev0 = max(length(mgp0.events), 1)
        _, ws_b, ckpt0, _ = pf_loglik_prefix!(
            nothing, nothing, lbdp, mgp0, u0_b, par_b, UInt64(7500 + nt);
            Np = 64, mode = :exact_jump, guide_mode = :causal, use_sc_bridge = false, stride = 1,
        )

        for (label, op) in [("HeightStratifiedLorentzSPR", op_strat), ("LorentzSPR", op_full)]
            rng_p = MersenneTwister(7400 + nt)
            reuse_fracs = Float64[]
            t_full_vec = Float64[]
            t_pref_vec = Float64[]
            n_trials = 40
            for trial in 1:n_trials
                set_value!(dag, :tree, copy(tr))
                evaluate!(dag; force_full = true)
                acc = step_operator!(op, dag, rng_p)
                if acc
                    tr_new = dag[:tree]
                    if t_max_b - root_height(tr_new) <= t0_b
                        push!(reuse_fracs, 0.0)
                        continue
                    end
                    mgp_new = mgp_tree(PhyloTree(tr_new); t0 = t0_b, tf = tf_b, root_stem = true)
                    seed_t = UInt64(8000 + trial)
                    if length(t_full_vec) < 12
                        t1 = @elapsed _, ws_b, _, _ = pf_loglik_prefix!(
                            ws_b, nothing, lbdp, mgp_new, u0_b, par_b, seed_t;
                            Np = 64, mode = :exact_jump, guide_mode = :causal, use_sc_bridge = false, stride = 1,
                            force_full_replay = true,
                        )
                        t2 = @elapsed _, ws_b, _, k_reused = pf_loglik_prefix!(
                            ws_b, ckpt0, lbdp, mgp_new, u0_b, par_b, seed_t;
                            Np = 64, mode = :exact_jump, guide_mode = :causal, use_sc_bridge = false, stride = 1,
                        )
                        push!(reuse_fracs, k_reused / n_ev0)
                        push!(t_full_vec, 1000.0 * t1)
                        push!(t_pref_vec, 1000.0 * t2)
                    else
                        _, ws_b, _, k_reused = pf_loglik_prefix!(
                            ws_b, ckpt0, lbdp, mgp_new, u0_b, par_b, seed_t;
                            Np = 64, mode = :exact_jump, guide_mode = :causal, use_sc_bridge = false, stride = 1,
                        )
                        push!(reuse_fracs, k_reused / n_ev0)
                    end
                end
            end
            mean_reuse = isempty(reuse_fracs) ? 0.0 : 100.0 * mean(reuse_fracs)
            ms_full = isempty(t_full_vec) ? NaN : mean(t_full_vec)
            ms_pref = isempty(t_pref_vec) ? NaN : mean(t_pref_vec)
            sp = ms_full / ms_pref
            push!(rows, (N = nt, operator = label, reuse_pct = mean_reuse,
                         ms_full_pf = ms_full, ms_prefix_pf = ms_pref, pf_speedup = sp))
            @printf("  N=%2d | %-26s | prefix reuse = %5.1f%% | full PF = %5.2f ms | prefix PF = %5.2f ms (%.2fx)\n",
                    nt, label, mean_reuse, ms_full, ms_pref, sp)
        end
    end
    return rows
end

function bench_multifidelity_evidence()
    println("\n=== Benchmark 4: Multi-Fidelity Marginal Likelihood vs Direct PF Stepping-Stone ===")
    true_nwk = "((((T1:0.5,T2:0.9):0.6,(T3:0.8,T4:1.3):0.5):0.7,((T5:0.6,T6:1.1):0.7,(T7:1.0,T8:1.5):0.6):0.8):0.9,((T9:0.9,T10:1.4):1.1,(T11:1.2,T12:1.9):0.9):1.1);"
    tr12 = read_newick(true_nwk; rooted = true)
    tr12.max_tip_date = 6.0
    for i in 1:ntips(tr12); tr12.tip_dates[i] = tr12.max_tip_date - tr12.node_heights[i]; end
    aln12 = simulate_alignment(tr12, HKY85(3.0, [0.28, 0.22, 0.24, 0.26]), 400;
                               clock = StrictClock(0.04), rng = MersenneTwister(9001))
    lbdp = make_lbdp_model()
    ref_q = ConstantCoalescentPrior(1.0)

    function build_lbdp_dag(mu_val::Float64; use_oracle::Bool = true, Np::Int = 64)
        dag = @phylomodel begin
            lam ~ LogNormal(log(1.2), 0.30)
            tree ~ MGPPrior(
                lbdp, (I = 2.0,), (λ = lam, μ = mu_val, ψ = 0.15, χ = 0.25), 6.8;
                tf = 6.8, exact_oracle = use_oracle ? :lbdp : nothing,
                n0 = 2, Np = Np, use_sc_bridge = true, warn_bk = false,
            ) => copy(tr12)
            seq ~ PhyloCTMC(tree, HKY85(3.0, [0.28, 0.22, 0.24, 0.26]); clock = StrictClock(0.04))
        end
        set_value!(dag, :lam, 1.2)
        clamp!(dag, :seq, aln12)
        evaluate!(dag; force_full = true)
        return dag
    end

    rows = NamedTuple[]
    # Compare exact oracle MF (:is2_psis and :annealed_pf) vs stochastic PF MF (:is2_psis)
    # on H1 (mu=0.4) and H2 (mu=1.1) with well-mixed stepping-stone budgets
    for (hyp, mu_v) in [("H1 (μ=0.4)", 0.4), ("H2 (μ=1.1)", 1.1)]
        dag_or = build_lbdp_dag(mu_v; use_oracle = true)
        mf_is = multifidelity_marginal_likelihood(
            dag_or; n_stones = 8, burnin_global = 150, burnin_stone = 100, n_iter_stone = 250,
            bridge_method = :is2_psis, max_is_draws = 80, reference_tree_prior = ref_q,
            include_topology = false, n_boot = 100, rng = MersenneTwister(9100),
        )
        push!(rows, (hypothesis = hyp, method = "MF :is2_psis (exact LBDP)",
                     log_z = mf_is.log_z_exact, se = mf_is.se_exact,
                     pareto_k = mf_is.pareto_k, elapsed_s = mf_is.elapsed_sec))
        @printf("  %-10s | %-28s | log Z = %8.2f ± %4.2f | k̂ = %4.2f | %.2f s\n",
                hyp, "MF :is2_psis (exact LBDP)", mf_is.log_z_exact, mf_is.se_exact, mf_is.pareto_k, mf_is.elapsed_sec)

        mf_ann = multifidelity_marginal_likelihood(
            dag_or; n_stones = 8, burnin_global = 150, burnin_stone = 100, n_iter_stone = 250,
            bridge_method = :annealed_pf, n_bridge_stones = 6, burnin_bridge = 80, n_iter_bridge = 150, K_da = 4,
            reference_tree_prior = ref_q, include_topology = false, n_boot = 100, rng = MersenneTwister(9101),
        )
        push!(rows, (hypothesis = hyp, method = "MF :annealed_pf (exact LBDP)",
                     log_z = mf_ann.log_z_exact, se = mf_ann.se_exact,
                     pareto_k = mf_ann.pareto_k, elapsed_s = mf_ann.elapsed_sec))
        @printf("  %-10s | %-28s | log Z = %8.2f ± %4.2f | k̂ = %4.2f | %.2f s\n",
                hyp, "MF :annealed_pf (exact LBDP)", mf_ann.log_z_exact, mf_ann.se_exact, mf_ann.pareto_k, mf_ann.elapsed_sec)

        dag_pf = build_lbdp_dag(mu_v; use_oracle = false, Np = 64)
        mf_pf = multifidelity_marginal_likelihood(
            dag_pf; n_stones = 8, burnin_global = 150, burnin_stone = 100, n_iter_stone = 250,
            bridge_method = :is2_psis, max_is_draws = 80, reference_tree_prior = ref_q,
            include_topology = false, n_boot = 100, rng = MersenneTwister(9102),
        )
        push!(rows, (hypothesis = hyp, method = "MF :is2_psis (64-ptcl PF)",
                     log_z = mf_pf.log_z_exact, se = mf_pf.se_exact,
                     pareto_k = mf_pf.pareto_k, elapsed_s = mf_pf.elapsed_sec))
        @printf("  %-10s | %-28s | log Z = %8.2f ± %4.2f | k̂ = %4.2f | %.2f s\n",
                hyp, "MF :is2_psis (64-ptcl PF)", mf_pf.log_z_exact, mf_pf.se_exact, mf_pf.pareto_k, mf_pf.elapsed_sec)
    end
    return rows
end

function main()
    t0 = time()
    r1 = bench_sc_adjoint()
    r2_scale, r2_hmc = bench_mtbd_scaling_and_hmc()
    r3 = bench_height_stratified_spr()
    r4 = bench_multifidelity_evidence()

    # Write Markdown summary
    md = String[
        "# Computational Benchmarks (`PhyloInference v0.5.0` + `Phylodynamics v0.4.2`)",
        "",
        "Generated by `benchmarks/phylodynamics_v05_benchmarks.jl`.",
        "",
        "## 1. Reverse-Mode Structured-Coalescent Adjoint vs Chunked `ForwardDiff` (m = 3)",
        "",
        "| Tips (N) | Mode | Adjoint (ms) | ForwardDiff (ms) | Speedup | Max \\|grad err\\| |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in r1
        push!(md, @sprintf("| %d | `:%s` | %.2f | %.2f | %.1f× | %.2e |", r.N, r.mode, r.ms_adj, r.ms_fd, r.speedup, r.max_err))
    end

    append!(md, [
        "",
        "## 2. `MTBDPrior` O(N) Analytical Height Gradient Scaling & Tree-HMC vs MH",
        "",
        "| Tips (N) | `tree_logpdf` (ms) | O(N) Gradient (ms) | Grad / Val | Max \\|analytic − FD\\| |",
        "|---:|---:|---:|---:|---:|",
    ])
    for r in r2_scale
        push!(md, @sprintf("| %d | %.2f | %.2f | %.2f× | %.2e |", r.N, r.ms_val, r.ms_grad, r.ratio, r.max_err))
    end
    append!(md, [
        "",
        "| Sampler (20-tip 2-deme MTBD + 500 bp HKY85) | Runtime (s) | Min ESS | Median ESS | Min ESS/s | Median ESS/s |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in r2_hmc
        push!(md, @sprintf("| `%s` | %.2f | %.1f | %.1f | %.1f | %.1f |", r.sampler, r.elapsed_s, r.min_ess, r.med_ess, r.min_ess_s, r.med_ess_s))
    end

    append!(md, [
        "",
        "## 3. `HeightStratifiedLorentzSPROperator` Prefix-Checkpoint Reuse & PF Speedup",
        "",
        "| Tips (N) | Operator | Prefix Reuse (%) | Full PF (ms) | Prefix PF (ms) | PF Speedup |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for r in r3
        push!(md, @sprintf("| %d | `%s` | %.1f%% | %.2f | %.2f | %.2f× |", r.N, r.operator, r.reuse_pct, r.ms_full_pf, r.ms_prefix_pf, r.pf_speedup))
    end

    append!(md, [
        "",
        "## 4. `multifidelity_marginal_likelihood` (Reference-Tree Normalized, N = 12 LBDP)",
        "",
        "| Hypothesis | Method | log Z | SE | Pareto k̂ | Runtime (s) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for r in r4
        push!(md, @sprintf("| %s | %s | %.2f | %.2f | %.2f | %.2f |", r.hypothesis, r.method, r.log_z, r.se, r.pareto_k, r.elapsed_s))
    end
    push!(md, "")
    push!(md, @sprintf("_Total benchmark suite runtime: %.1f s_", time() - t0))
    write(RESULTS_MD, join(md, "\n") * "\n")

    # Write machine-readable CSV
    csv = String["benchmark,variant,N,metric1,metric2,metric3,metric4"]
    for r in r1
        push!(csv, @sprintf("sc_adjoint,%s,%d,%.4f,%.4f,%.3f,%.3e", r.mode, r.N, r.ms_adj, r.ms_fd, r.speedup, r.max_err))
    end
    for r in r2_scale
        push!(csv, @sprintf("mtbd_grad,analytic,%d,%.4f,%.4f,%.3f,%.3e", r.N, r.ms_val, r.ms_grad, r.ratio, r.max_err))
    end
    for r in r2_hmc
        push!(csv, @sprintf("mtbd_mcmc,%s,20,%.3f,%.2f,%.2f,%.2f", r.sampler, r.elapsed_s, r.min_ess, r.med_ess, r.med_ess_s))
    end
    for r in r3
        push!(csv, @sprintf("prefix_spr,%s,%d,%.2f,%.4f,%.4f,%.3f", r.operator, r.N, r.reuse_pct, r.ms_full_pf, r.ms_prefix_pf, r.pf_speedup))
    end
    for r in r4
        push!(csv, @sprintf("mf_evidence,%s|%s,12,%.4f,%.4f,%.3f,%.3f", r.hypothesis, r.method, r.log_z, r.se, r.pareto_k, r.elapsed_s))
    end
    write(RESULTS_CSV, join(csv, "\n") * "\n")
    println("\nSaved benchmark results to:\n  ", RESULTS_MD, "\n  ", RESULTS_CSV)
end

main()
