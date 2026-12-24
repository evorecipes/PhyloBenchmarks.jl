#!/usr/bin/env julia
# ==============================================================================
# Empirical Non-Markovian Phylodynamics Study:
#   Joint Sequence + Tree-Height + Continuum Infection-Age PDE Inference
#   via InfectionAgeCoalescentPrior + Preconditioned NUTSOperator
#
# Datasets (from PhyloBenchmarks.jl):
#   1. Ebola Makona 2014–2015 (N=100, 18,996 bp, West Africa)
#      - Full joint Bayesian NUTS across 6 models:
#          M0: Markovian Exponential (cv2 = 1.0 fixed)
#          M1: Clinically-informed Peaked Gamma (cv2 = 0.37 fixed; WHO 2014 SI 15.3±9.3 d)
#          M2: Free-CV² Gamma (n_age_bins = 1)
#          M3: Free-CV² LogNormal (n_age_bins = 1)
#          M4: Free-CV² Weibull (n_age_bins = 1)
#          M5: Age-Stratified Free-CV² Gamma (n_age_bins = 4)
#      - Profile log-likelihood over cv2 ∈ [0.10, 1.50] optimizing (R0, N_pop, I0)
#        to test whether real genomic data break the Wallinga-Lipsitch (R0, cv2) ridge.
#   2. Dengue Virus (nextstrain-dengue, N=175, 10,506 bp, 2016–2020)
#      - Free-CV² Gamma vs Markovian Exponential comparison on an endemic/multi-wave
#        vector-borne pathogen (long intrinsic+extrinsic incubation, mean ~16 d).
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

const RESULTS_MD  = joinpath(@__DIR__, "results_empirical_nonmarkovian.md")
const RESULTS_CSV = joinpath(@__DIR__, "results_empirical_nonmarkovian.csv")

function safe_ess(v::AbstractVector{Float64})::Float64
    (length(v) >= 20 && std(v) > 1e-15) || return 0.0
    e = Float64(MCMCChains.MCMCDiagnosticTools.ess(reshape(collect(v), :, 1)))
    return isfinite(e) ? max(e, 0.0) : 0.0
end

function summarize_param(v::AbstractVector{Float64})
    qs = quantile(v, [0.025, 0.5, 0.975])
    return (mean = mean(v), sd = std(v), q025 = qs[1], med = qs[2], q975 = qs[3], ess = safe_ess(v))
end

# 2D/3D coordinate-ascent + Nelder-Mead-free quick profile optimizer over (R0, log10_Npop, log_I0)
function profile_infage_mle(tr::TimeTree, t0::Float64, mean_dur::Float64, kernel_fn, cv2::Float64;
                            h::Float64 = 0.0025, n_age_bins::Int = 1, res::Int = 140,
                            R0_grid = 1.08:0.02:1.55, logN_grid = 4.2:0.3:6.6)
    kern = kernel_fn(mean_dur, cv2)
    best_ll = -Inf
    best_R0 = NaN
    best_N = NaN
    for R0 in R0_grid, lN in logN_grid
        Npop = 10.0^lN
        p = InfectionAgeCoalescentPrior(kern, R0 / mean_dur, Npop;
            I0 = 1.0, t0 = t0, h = h, n_age_bins = n_age_bins, res = res, likelihood = :SC)
        ll = tree_logpdf(p, tr)
        if isfinite(ll) && ll > best_ll
            best_ll = ll; best_R0 = R0; best_N = Npop
        end
    end
    # Local fine refinement around grid optimum
    if isfinite(best_ll)
        for step_R in (0.008, 0.003, 0.001), step_lN in (0.12, 0.04)
            improved = true
            while improved
                improved = false
                for dR in (-step_R, 0.0, step_R), dlN in (-step_lN, 0.0, step_lN)
                    (dR == 0.0 && dlN == 0.0) && continue
                    R_try = best_R0 + dR
                    N_try = 10.0^(log10(best_N) + dlN)
                    (R_try > 1.01 && N_try > 500.0 && N_try < 1e9) || continue
                    p = InfectionAgeCoalescentPrior(kern, R_try / mean_dur, N_try;
                        I0 = 1.0, t0 = t0, h = h, n_age_bins = n_age_bins, res = res, likelihood = :SC)
                    ll = tree_logpdf(p, tr)
                    if isfinite(ll) && ll > best_ll + 1e-5
                        best_ll = ll; best_R0 = R_try; best_N = N_try
                        improved = true
                    end
                end
            end
        end
    end
    return (ll = best_ll, R0 = best_R0, N_pop = best_N)
end

function main()
    println("=========================================================================")
    println("EMPIRICAL NON-MARKOVIAN PHYLODYNAMICS STUDY (InfectionAgeCoalescentPrior)")
    println("=========================================================================")

    # --------------------------------------------------------------------------
    # 1. Load Ebola Makona 2014–2015 (N=100, 18,996 bp)
    # --------------------------------------------------------------------------
    ds_eb = load_dataset("ebola-makona-100-dudas2017")
    tip_map_eb = Dict(t.tip_id => t for t in ds_eb.tips)
    tr_eb = read_newick(ds_eb.newick; rooted = true)
    tr_eb.max_tip_date = Float64(ds_eb.metadata["max_tip_year"])
    for i in 1:ntips(tr_eb); tr_eb.tip_dates[i] = tip_map_eb[tr_eb.tip_labels[i]].sample_year; end
    aln_eb = read_fasta(ds_eb.sequences_path)
    freqs_eb = PhyloInference.empirical_frequencies(aln_eb)
    rh_eb = root_height(tr_eb)
    t0_eb = tr_eb.max_tip_date - (rh_eb + 0.15)
    mean_dur_eb = 15.0 / 365.0  # WHO 2014 Ebola mean serial interval ~15 days (0.0411 yr)

    # --------------------------------------------------------------------------
    # 2. Profile log-likelihood over cv2 ∈ [0.15, 1.50] optimizing (R0, N_pop)
    # --------------------------------------------------------------------------
    println("\n--- Part 1: Profile Log-Likelihood over CV² on Ebola Makona (N=100) ---")
    cv2_grid = [0.15, 0.25, 0.37, 0.50, 0.70, 1.00, 1.40]
    prof_rows = NamedTuple[]
    for cv2 in cv2_grid
        pg = profile_infage_mle(tr_eb, t0_eb, mean_dur_eb, kernel_gamma, cv2; n_age_bins = 1)
        pl = profile_infage_mle(tr_eb, t0_eb, mean_dur_eb, kernel_lognormal, cv2; n_age_bins = 1)
        pw = profile_infage_mle(tr_eb, t0_eb, mean_dur_eb, kernel_weibull, cv2; n_age_bins = 1)
        pg4 = profile_infage_mle(tr_eb, t0_eb, mean_dur_eb, kernel_gamma, cv2; n_age_bins = 4)
        @printf("  cv2=%.2f | Gamma1: ll=%7.2f (R0=%.3f, N=%.1e) | LogN1: ll=%7.2f (R0=%.3f) | Weib1: ll=%7.2f (R0=%.3f) | Gamma4: ll=%7.2f (R0=%.3f)\n",
                cv2, pg.ll, pg.R0, pg.N_pop, pl.ll, pl.R0, pw.ll, pw.R0, pg4.ll, pg4.R0)
        push!(prof_rows, (cv2 = cv2, g1_ll = pg.ll, g1_R0 = pg.R0, g1_N = pg.N_pop,
                          l1_ll = pl.ll, l1_R0 = pl.R0, w1_ll = pw.ll, w1_R0 = pw.R0,
                          g4_ll = pg4.ll, g4_R0 = pg4.R0))
    end

    # Pick good warm starting point from profile
    best_g = argmax(r -> r.g1_ll, prof_rows)
    R0_start = best_g.g1_R0
    N_start = best_g.g1_N

    # --------------------------------------------------------------------------
    # 3. Full Joint Bayesian NUTSOperator Inference on Ebola Makona (18,996 bp)
    # --------------------------------------------------------------------------
    println("\n--- Part 2: Full Joint Bayesian NUTS (HKY85 + StrictClock + 99 Tree Heights + InfectionAge PDE) ---")

    function run_ebola_model(label::String, kernel_kind::Symbol; cv2_fixed::Union{Nothing, Float64} = nothing,
                             n_age_bins::Int = 1, n_iter::Int = 320, burnin::Int = 120, seed::Int = 303)
        k_fn = kernel_kind === :gamma ? kernel_gamma :
               kernel_kind === :lognormal ? kernel_lognormal : kernel_weibull
        cv2_init = cv2_fixed === nothing ? 0.50 : cv2_fixed
        # Initialize cleanly at this kernel's own profile MLE (avoids starting on the extinction cliff)
        p_init = profile_infage_mle(tr_eb, t0_eb, mean_dur_eb, k_fn, cv2_init; n_age_bins = n_age_bins)
        R0_init = p_init.R0
        N_init  = p_init.N_pop

        dag = if cv2_fixed !== nothing
            k_const = k_fn(mean_dur_eb, cv2_fixed)
            @phylomodel begin
                kappa ~ LogNormal(log(5.0), 0.5)
                rate  ~ LogNormal(log(1.1e-3), 0.4)
                R0    ~ Truncated(LogNormal(log(1.30), 0.25), 1.02, 4.0)
                Npop  ~ LogNormal(log(2.0e4), 1.5)
                tree  ~ InfectionAgeCoalescentPrior(
                    k_const, R0 / mean_dur_eb, Npop;
                    I0 = 1.0, t0 = t0_eb, h = 0.0025, n_age_bins = n_age_bins,
                    res = 140, likelihood = :SC, min_substeps = 2
                ) => copy(tr_eb)
                seq   ~ PhyloCTMC(tree, HKY85(kappa, freqs_eb); clock = StrictClock(rate))
            end
        else
            @phylomodel begin
                kappa ~ LogNormal(log(5.0), 0.5)
                rate  ~ LogNormal(log(1.1e-3), 0.4)
                R0    ~ Truncated(LogNormal(log(1.30), 0.25), 1.02, 4.0)
                cv2   ~ Truncated(LogNormal(log(0.50), 0.65), 0.08, 2.5)
                Npop  ~ LogNormal(log(2.0e4), 1.5)
                tree  ~ InfectionAgeCoalescentPrior(
                    k_fn(mean_dur_eb, cv2), R0 / mean_dur_eb, Npop;
                    I0 = 1.0, t0 = t0_eb, h = 0.0025, n_age_bins = n_age_bins,
                    res = 140, likelihood = :SC, min_substeps = 2
                ) => copy(tr_eb)
                seq   ~ PhyloCTMC(tree, HKY85(kappa, freqs_eb); clock = StrictClock(rate))
            end
        end
        set_value!(dag, :kappa, 5.0)
        set_value!(dag, :rate, 1.1e-3)
        set_value!(dag, :R0, R0_init)
        set_value!(dag, :Npop, N_init)
        cv2_fixed === nothing && set_value!(dag, :cv2, cv2_init)
        clamp!(dag, :seq, aln_eb)
        evaluate!(dag; force_full = true)

        # Warmup JIT
        dag_w = deepcopy(dag)
        op_w = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                            max_depth = 3, step_size = 0.01, target_accept = 0.85,
                            adapt_mass = true, dense_core = true, weight = 20.0)
        sample_mcmc(dag_w; operators = [op_w], n_iter = 4, burnin = 2, rng = MersenneTwister(1))

        op_nuts = NUTSOperator(include_continuous = true, include_trees = true, use_nuts = true,
                               max_depth = 4, step_size = 0.01, target_accept = 0.85,
                               adapt_mass = true, dense_core = true, weight = 20.0)
        t_el = @elapsed post = sample_mcmc(
            dag; operators = [op_nuts], n_iter = n_iter, burnin = burnin, thin = 1,
            rng = MersenneTwister(seed)
        )
        R0_s = summarize_param(Float64.(post.params[:R0]))
        N_s  = summarize_param(log10.(Float64.(post.params[:Npop])))
        r_s  = summarize_param(Float64.(post.params[:rate]))
        h_s  = summarize_param(Float64[root_height(t) for t in post.trees[:tree]])
        cv_s = cv2_fixed === nothing ? summarize_param(Float64.(post.params[:cv2])) :
               (mean = cv2_fixed, sd = 0.0, q025 = cv2_fixed, med = cv2_fixed, q975 = cv2_fixed, ess = NaN)
        corr_R0_cv2 = cv2_fixed === nothing ? cor(Float64.(post.params[:R0]), Float64.(post.params[:cv2])) : NaN
        p_lt_1 = cv2_fixed === nothing ? mean(Float64.(post.params[:cv2]) .< 1.0) : (cv2_fixed < 1.0 ? 1.0 : 0.0)
        mean_lprior = mean(post.logprior)
        mean_llik = mean(post.loglikelihood)
        mean_ljoint = mean(post.logjoint)

        @printf("  %-30s | %5.1fs | R0=%.3f±%.3f (ESS=%.0f) | cv2=%.3f±%.3f [P<1=%.2f, r(R0,cv2)=%+.2f] | log10N=%.2f±%.2f | H=%.3f | mean_lj=%.1f\n",
                label, t_el, R0_s.mean, R0_s.sd, R0_s.ess,
                cv_s.mean, cv_s.sd, p_lt_1, isnan(corr_R0_cv2) ? 0.0 : corr_R0_cv2,
                N_s.mean, N_s.sd, h_s.mean, mean_ljoint)
        return (
            label = label, kernel = string(kernel_kind), n_age_bins = n_age_bins,
            wall_s = t_el, R0 = R0_s, cv2 = cv_s, log10N = N_s, rate = r_s, height = h_s,
            corr_R0_cv2 = corr_R0_cv2, p_cv2_lt_1 = p_lt_1,
            mean_logprior = mean_lprior, mean_loglik = mean_llik, mean_logjoint = mean_ljoint
        )
    end

    eb_models = [
        run_ebola_model("M0: Markovian Exp (cv2=1.0)", :gamma; cv2_fixed = 1.0, n_age_bins = 1),
        run_ebola_model("M1: Peaked Gamma (cv2=0.37)", :gamma; cv2_fixed = 0.37, n_age_bins = 1),
        run_ebola_model("M2: Free-CV² Gamma (1-bin)", :gamma; cv2_fixed = nothing, n_age_bins = 1),
        run_ebola_model("M3: Free-CV² LogNormal (1-bin)", :lognormal; cv2_fixed = nothing, n_age_bins = 1),
        run_ebola_model("M4: Free-CV² Weibull (1-bin)", :weibull; cv2_fixed = nothing, n_age_bins = 1),
        run_ebola_model("M5: Free-CV² Gamma (4-bin)", :gamma; cv2_fixed = nothing, n_age_bins = 4),
    ]

    # --------------------------------------------------------------------------
    # 4. Dengue Virus (nextstrain-dengue, N=175, 10,506 bp) Profile Check
    # --------------------------------------------------------------------------
    println("\n--- Part 3: Profile Log-Likelihood over CV² on Dengue (N=175, 10,506 bp) ---")
    ds_dn = load_dataset("nextstrain-dengue")
    tip_map_dn = Dict(t.tip_id => t for t in ds_dn.tips)
    tr_dn = read_newick(ds_dn.newick; rooted = true)
    tr_dn.max_tip_date = Float64(ds_dn.metadata["max_tip_year"])
    for i in 1:ntips(tr_dn); tr_dn.tip_dates[i] = tip_map_dn[tr_dn.tip_labels[i]].sample_year; end
    rh_dn = root_height(tr_dn)
    t0_dn = tr_dn.max_tip_date - (rh_dn + 0.3)
    mean_dur_dn = 16.0 / 365.0 # Dengue mean generation interval ~16 days (human + Aedes)
    dn_rows = NamedTuple[]
    for cv2 in [0.15, 0.30, 0.50, 0.75, 1.00, 1.40]
        pg = profile_infage_mle(tr_dn, t0_dn, mean_dur_dn, kernel_gamma, cv2;
                                h = 0.004, n_age_bins = 1, res = 150,
                                R0_grid = 1.04:0.02:1.30, logN_grid = 4.5:0.4:7.5)
        pl = profile_infage_mle(tr_dn, t0_dn, mean_dur_dn, kernel_lognormal, cv2;
                                h = 0.004, n_age_bins = 1, res = 150,
                                R0_grid = 1.04:0.02:1.30, logN_grid = 4.5:0.4:7.5)
        @printf("  Dengue cv2=%.2f | Gamma: ll=%7.2f (R0=%.3f, N=%.1e) | LogNormal: ll=%7.2f (R0=%.3f)\n",
                cv2, pg.ll, pg.R0, pg.N_pop, pl.ll, pl.R0)
        push!(dn_rows, (cv2 = cv2, g_ll = pg.ll, g_R0 = pg.R0, g_N = pg.N_pop, l_ll = pl.ll, l_R0 = pl.R0))
    end

    # Save CSV
    open(RESULTS_CSV, "w") do io
        println(io, "model,kernel,n_age_bins,wall_s,R0_mean,R0_sd,R0_ess,cv2_mean,cv2_sd,cv2_q025,cv2_q975,p_cv2_lt_1,corr_R0_cv2,log10N_mean,log10N_sd,height_mean,mean_logjoint")
        for r in eb_models
            @printf(io, "\"%s\",%s,%d,%.2f,%.4f,%.4f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.4f,%.2f\n",
                    r.label, r.kernel, r.n_age_bins, r.wall_s,
                    r.R0.mean, r.R0.sd, r.R0.ess,
                    r.cv2.mean, r.cv2.sd, r.cv2.q025, r.cv2.q975,
                    r.p_cv2_lt_1, isnan(r.corr_R0_cv2) ? 0.0 : r.corr_R0_cv2,
                    r.log10N.mean, r.log10N.sd, r.height.mean, r.mean_logjoint)
        end
    end

    # Save Markdown
    open(RESULTS_MD, "w") do io
        println(io, "# Empirical Non-Markovian Phylodynamics Study (`InfectionAgeCoalescentPrior` + `NUTSOperator`)\n")
        println(io, "Tests whether real genomic alignments distinguish peaked non-Markovian generation intervals (\$\\text{CV}^2 < 1\$) from Markovian exponential dynamics (\$\\text{CV}^2 = 1\$), and quantifies how generation-interval shape (`Gamma`, `LogNormal`, `Weibull`) shifts inferred \$R_0\$ under joint `HKY85 + StrictClock + 99 internal node heights + McKendrick–von Foerster PDE` inference.\n")
        println(io, "## 1. Ebola Makona 2014–2015 (`N=100`, 18,996 bp): Joint Bayesian NUTS Posteriors\n")
        println(io, "| Model | Wall (s) | \$R_0\$ (Mean ± SD, ESS) | \$\\text{CV}^2\$ (Mean ± SD, 95% CrI) | \$P(\\text{CV}^2 < 1)\$ | \$\\rho(R_0, \\text{CV}^2)\$ | \$\\log_{10} N_{\\text{pop}}\$ | Mean Log-Joint |")
        println(io, "|---|---:|---|---|---:|---:|---:|---:|")
        for r in eb_models
            cv_str = r.cv2.sd == 0.0 ? @sprintf("%.2f (fixed)", r.cv2.mean) :
                     @sprintf("%.3f ± %.3f [%.2f, %.2f]", r.cv2.mean, r.cv2.sd, r.cv2.q025, r.cv2.q975)
            corr_str = isnan(r.corr_R0_cv2) ? "—" : @sprintf("%+.2f", r.corr_R0_cv2)
            @printf(io, "| %s | %.1f | %.3f ± %.3f (%.0f) | %s | %.2f | %s | %.2f ± %.2f | %.1f |\n",
                    r.label, r.wall_s, r.R0.mean, r.R0.sd, r.R0.ess, cv_str,
                    r.p_cv2_lt_1, corr_str, r.log10N.mean, r.log10N.sd, r.mean_logjoint)
        end
        println(io, "\n## 2. Ebola Makona Profile Log-Likelihood over \$\\text{CV}^2\$ (Optimizing \$R_0, N_{\\text{pop}}\$)\n")
        println(io, "| \$\\text{CV}^2\$ | Gamma (1-bin) `ll` | Gamma \$\\hat{R}_0\$ | LogNormal `ll` | LogNormal \$\\hat{R}_0\$ | Weibull `ll` | Weibull \$\\hat{R}_0\$ | Gamma (4-bin) `ll` | Gamma (4-bin) \$\\hat{R}_0\$ |")
        println(io, "|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in prof_rows
            @printf(io, "| %.2f | %.2f | %.3f | %.2f | %.3f | %.2f | %.3f | %.2f | %.3f |\n",
                    r.cv2, r.g1_ll, r.g1_R0, r.l1_ll, r.l1_R0, r.w1_ll, r.w1_R0, r.g4_ll, r.g4_R0)
        end
        println(io, "\n## 3. Dengue Virus (`nextstrain-dengue`, `N=175`, 10,506 bp) Profile Log-Likelihood\n")
        println(io, "| \$\\text{CV}^2\$ | Gamma `ll` | Gamma \$\\hat{R}_0\$ | LogNormal `ll` | LogNormal \$\\hat{R}_0\$ |")
        println(io, "|---:|---:|---:|---:|---:|")
        for r in dn_rows
            @printf(io, "| %.2f | %.2f | %.3f | %.2f | %.3f |\n",
                    r.cv2, r.g_ll, r.g_R0, r.l_ll, r.l_R0)
        end
    end
    println("\nSaved study results to:\n  $RESULTS_MD\n  $RESULTS_CSV")
end

main()
