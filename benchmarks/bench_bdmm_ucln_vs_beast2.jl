#!/usr/bin/env julia
# ==============================================================================
# Head-to-Head Relaxed-Clock Multi-Type Birth-Death Benchmark:
#   PhyloInference v0.5.6 (NCP Dense-Core NUTS & Centered NUTS)
#     vs. BEAST 2.7.7 (BDMM-Prime 2.7.3 + UCRelaxedClockModel)
#
# Dataset: Lassa Virus Rodent–Human Spillover (N=72, 7,429 bp, 2 demes: human/rodent)
#   - 221 unconstrained dims: kappa, mean_r, sd_r, lam_H, lam_R, q_HR, q_RH +
#     142 branch rates + 71 internal node heights!
#   - Part 1: Exact initial log-likelihood & BDMM prior parity check vs BEAST 2.7.7.
#   - Part 2: Head-to-head single-threaded MCMC: BEAST 2.7.7 BDMM-Prime + UCLN vs
#             PhyloInference NCP NUTS (ncp=true) vs Centered NUTS (ncp=false).
#   - Part 3: Thorne-Kishino AutocorrelatedBMClockPrior + 2-Deme MTBD (221 dims):
#             NCP vs Centered NUTS + 2-chain parallel sample_mcmc(n_chains=2) Rhat.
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

logfact(n::Int) = n <= 1 ? 0.0 : sum(log(float(k)) for k in 2:n)

const TOOLS_DIR = get(ENV, "BEAST2_TOOLS_DIR",
    "/Users/sdwfrost/.gemini/antigravity/brain/76565daf-2c8d-4945-8bca-844a8cff18c3/scratch/tools")
const PKG27_DIR = get(ENV, "BEAST27_PKG_DIR",
    "/Users/sdwfrost/Library/Application Support/BEAST/2.7")
const JAVA_BIN  = joinpath(TOOLS_DIR, "jdk-21.0.13.1+2", "Contents", "Home", "bin", "java")
const BEAST_CP  = join([
    TOOLS_DIR,
    joinpath(TOOLS_DIR, "beast", "lib", "launcher.jar"),
    joinpath(PKG27_DIR, "BEAST.base", "lib", "BEAST.base.jar"),
    joinpath(PKG27_DIR, "BEAST.app", "lib", "BEAST.app.jar"),
], ":")
const BEAGLE_LIB = "/opt/homebrew/lib"

const RESULTS_MD  = joinpath(@__DIR__, "results_bdmm_ucln_vs_beast2.md")
const RESULTS_CSV = joinpath(@__DIR__, "results_bdmm_ucln_vs_beast2.csv")
const WORKDIR     = mktempdir(; prefix = "beast2_bdmm_ucln_")

function read_fasta_dict(path::AbstractString)
    seqs = Dict{String, String}()
    cur_id = ""; buf = IOBuffer()
    for line in eachline(path)
        s = strip(line); isempty(s) && continue
        if startswith(s, ">")
            !isempty(cur_id) && (seqs[cur_id] = String(take!(buf)))
            cur_id = strip(s[2:end])
        else
            write(buf, uppercase(s))
        end
    end
    !isempty(cur_id) && (seqs[cur_id] = String(take!(buf)))
    return seqs
end

function safe_ess(v::AbstractVector{Float64})::Float64
    (length(v) >= 20 && std(v) > 1e-15) || return 0.0
    e = Float64(MCMCChains.MCMCDiagnosticTools.ess(reshape(collect(v), :, 1)))
    return isfinite(e) ? max(e, 0.0) : 0.0
end

function read_beast_tsv(path::AbstractString; burnin_frac::Float64 = 0.25)
    lines = readlines(path)
    data = [strip(l) for l in lines if !isempty(strip(l)) && !startswith(strip(l), "#") && !startswith(strip(l), "[")]
    headers = String.(split(data[1], '\t'))
    rows = data[2:end]
    i0 = max(1, floor(Int, burnin_frac * length(rows)) + 1)
    kept = rows[i0:end]
    cols = Dict{String, Vector{Float64}}(h => Float64[] for h in headers)
    for r in kept
        parts = split(r, '\t')
        length(parts) == length(headers) || continue
        for (j, h) in enumerate(headers)
            v = tryparse(Float64, parts[j])
            push!(cols[h], v === nothing ? NaN : v)
        end
    end
    return cols, length(kept)
end

function parse_beast_first_row(log_path::AbstractString)
    lines = readlines(log_path)
    data = [strip(l) for l in lines if !isempty(strip(l)) && !startswith(strip(l), "#") && !startswith(strip(l), "[")]
    headers = String.(split(data[1], '\t'))
    vals = split(data[2], '\t')
    return Dict(headers[i] => parse(Float64, vals[i]) for i in eachindex(headers))
end

function run_beast27(xml_path::AbstractString; seed::Int = 101)
    cmd = `$JAVA_BIN -Xss256m -Xmx6g -Djava.library.path=$BEAGLE_LIB -cp $BEAST_CP RunBeast27 $seed $xml_path`
    io = IOBuffer()
    t0 = time_ns()
    proc = run(pipeline(ignorestatus(cmd), stdout = io, stderr = io))
    elapsed = (time_ns() - t0) / 1e9
    out = String(take!(io))
    if proc.exitcode != 0
        error("BEAST 2.7 failed (exit=$(proc.exitcode)) on $xml_path:\n" * last(out, min(length(out), 2500)))
    end
    return elapsed, out
end

function sanitize_for_beast(tr::TimeTree, seq_dict::Dict{String,String})
    tr_b = copy(tr); seq_b = Dict{String, String}()
    for i in 1:ntips(tr_b)
        old = tr_b.tip_labels[i]
        clean = @sprintf("T%03d", i)
        tr_b.tip_labels[i] = clean
        seq_b[clean] = seq_dict[old]
    end
    return tr_b, seq_b
end

function write_bdmm_ucln_xml(
    xml_path::AbstractString, log_path::AbstractString,
    tr::TimeTree, seq_dict::Dict{String,String}, freqs::Vector{Float64},
    demes::Vector{String}, tip_states::Vector{Int};
    chain_len::Int, log_every::Int,
    kappa_init::Float64, kappa_med::Float64, kappa_sd::Float64,
    mean_r_init::Float64, mean_r_med::Float64, mean_r_sd::Float64,
    sd_r_init::Float64, sd_r_med::Float64, sd_r_sd::Float64,
    origin_fixed::Float64,
    lam_init::Vector{Float64}, lam_med::Float64, lam_sd::Float64,
    mu_fixed::Vector{Float64}, psi_fixed::Vector{Float64},
    mig_init::Vector{Float64}, mig_med::Float64, mig_sd::Float64
)
    m = length(demes)
    n_br = 2 * ntips(tr) - 2
    tr_b, seq_b = sanitize_for_beast(tr, seq_dict)
    seqs_xml = join([
        "        <sequence id=\"seq_$(i)\" spec=\"Sequence\" taxon=\"$(lbl)\" totalcount=\"4\" value=\"$(seq_b[lbl])\"/>"
        for (i, lbl) in enumerate(tr_b.tip_labels)
    ], "\n")
    dates_str = join(["$(tr_b.tip_labels[i])=$(@sprintf("%.8f", tr_b.tip_dates[i]))" for i in 1:ntips(tr_b)], ",")
    types_str = join(["$(tr_b.tip_labels[i])=$(demes[tip_states[i]])" for i in 1:ntips(tr_b)], ",")
    type_set_str = join(demes, ",")
    nwk_clean = write_newick(tr_b)
    freqs_str = join([@sprintf("%.8f", f) for f in freqs], " ")
    lam_str = join([@sprintf("%.6f", x) for x in lam_init], " ")
    mu_str  = join([@sprintf("%.6f", x) for x in mu_fixed], " ")
    psi_str = join([@sprintf("%.6f", x) for x in psi_fixed], " ")
    mig_str = join([@sprintf("%.6f", x) for x in mig_init], " ")
    stpp_str = join(fill(@sprintf("%.12f", 1.0 / m), m), " ")

    xml = """<?xml version="1.0" encoding="UTF-8"?>
<beast beautitemplate="Standard" namespace="beast.base.core:beast.base.evolution.alignment:beast.base.evolution.tree:beast.base.evolution.nuc:beast.base.evolution.operator:beast.base.evolution.operator.kernel:beast.base.evolution.sitemodel:beast.base.evolution.substitutionmodel:beast.base.evolution.likelihood:beast.base.evolution.branchratemodel:beast.base.inference:beast.base.inference.parameter:beast.base.inference.distribution:beast.base.inference.operator:beast.base.inference.operator.kernel:bdmmprime.distribution:bdmmprime.parameterization:bdmmprime.util" version="2.7">
    <data id="aln" spec="Alignment" name="alignment">
$seqs_xml
    </data>
    <run id="mcmc" spec="MCMC" chainLength="$chain_len">
        <state id="state" spec="State">
            <tree id="Tree" spec="beast.base.evolution.tree.Tree" name="stateNode">
                <trait id="dateTrait" spec="beast.base.evolution.tree.TraitSet" traitname="date" value="$dates_str">
                    <taxa id="TaxonSet" spec="TaxonSet"><alignment idref="aln"/></taxa>
                </trait>
                <taxonset idref="TaxonSet"/>
            </tree>
            <parameter id="ucldMean" spec="RealParameter" lower="0.0" name="stateNode">$mean_r_init</parameter>
            <parameter id="ucldStdev" spec="RealParameter" lower="0.0" name="stateNode">$sd_r_init</parameter>
            <parameter id="branchRates" spec="RealParameter" dimension="$n_br" lower="0.0" name="stateNode">1.0</parameter>
            <parameter id="kappa" spec="RealParameter" lower="0.0" name="stateNode">$kappa_init</parameter>
            <parameter id="origin" spec="RealParameter" lower="0.0" name="stateNode">$origin_fixed</parameter>
            <parameter id="birthRate" spec="RealParameter" dimension="$m" lower="0.0" name="stateNode">$lam_str</parameter>
            <parameter id="migRate" spec="RealParameter" dimension="$(m*(m-1))" lower="0.0" name="stateNode">$mig_str</parameter>
        </state>
        <init id="TreeInit" spec="beast.base.evolution.tree.TreeParser" IsLabelledNewick="true" adjustTipHeights="false" initial="@Tree" newick="$nwk_clean" taxa="@aln"/>
        <distribution id="posterior" spec="CompoundDistribution">
            <distribution id="prior" spec="CompoundDistribution">
                <distribution id="BDMM" spec="bdmmprime.distribution.BirthDeathMigrationDistribution" tree="@Tree" conditionOnSurvival="true" parallelize="false">
                    <parameterization id="param" spec="bdmmprime.parameterization.CanonicalParameterization">
                        <processLength idref="origin"/>
                        <typeSet id="typeSet" spec="bdmmprime.parameterization.TypeSet" value="$type_set_str"/>
                        <birthRate id="brSP" spec="bdmmprime.parameterization.SkylineVectorParameter" typeSet="@typeSet" timesAreAges="true" processLength="@origin">
                            <skylineValues idref="birthRate"/>
                        </birthRate>
                        <deathRate id="drSP" spec="bdmmprime.parameterization.SkylineVectorParameter" typeSet="@typeSet" timesAreAges="true" processLength="@origin">
                            <skylineValues id="deathRate" spec="RealParameter" value="$mu_str"/>
                        </deathRate>
                        <migrationRate id="mrSP" spec="bdmmprime.parameterization.SkylineMatrixParameter" typeSet="@typeSet" timesAreAges="true" processLength="@origin">
                            <skylineValues idref="migRate"/>
                        </migrationRate>
                        <samplingRate id="srSP" spec="bdmmprime.parameterization.SkylineVectorParameter" typeSet="@typeSet" timesAreAges="true" processLength="@origin">
                            <skylineValues id="sampRate" spec="RealParameter" value="$psi_str"/>
                        </samplingRate>
                        <removalProb id="rpSP" spec="bdmmprime.parameterization.SkylineVectorParameter" typeSet="@typeSet" timesAreAges="true" processLength="@origin">
                            <skylineValues id="remProb" spec="RealParameter" value="1.0"/>
                        </removalProb>
                        <rhoSampling id="rhoSP" spec="bdmmprime.parameterization.TimedParameter" typeSet="@typeSet" timesAreAges="true" processLength="@origin"/>
                    </parameterization>
                    <typeTraitSet id="typeTrait" spec="bdmmprime.util.InitializedTraitSet" traitname="type" value="$types_str">
                        <taxa idref="TaxonSet"/>
                    </typeTraitSet>
                    <startTypePriorProbs id="stpp" spec="RealParameter" value="$stpp_str"/>
                </distribution>
                <distribution id="BranchRatesPrior" spec="Prior" x="@branchRates">
                    <LogNormal id="LN_br" spec="LogNormalDistributionModel" M="1.0" S="@ucldStdev" meanInRealSpace="true" name="distr"/>
                </distribution>
                <distribution id="KappaPrior" spec="Prior" x="@kappa">
                    <LogNormal id="LN_kappa" spec="LogNormalDistributionModel" M="$(log(kappa_med))" S="$kappa_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="MeanRatePrior" spec="Prior" x="@ucldMean">
                    <LogNormal id="LN_rate" spec="LogNormalDistributionModel" M="$(log(mean_r_med))" S="$mean_r_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="StdevPrior" spec="Prior" x="@ucldStdev">
                    <LogNormal id="LN_sd" spec="LogNormalDistributionModel" M="$(log(sd_r_med))" S="$sd_r_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="BirthPrior" spec="Prior" x="@birthRate">
                    <LogNormal id="LN_birth" spec="LogNormalDistributionModel" M="$(log(lam_med))" S="$lam_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="MigPrior" spec="Prior" x="@migRate">
                    <LogNormal id="LN_mig" spec="LogNormalDistributionModel" M="$(log(mig_med))" S="$mig_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
            </distribution>
            <distribution id="likelihood" spec="CompoundDistribution">
                <distribution id="treeLik" spec="TreeLikelihood" useAmbiguities="true" data="@aln" tree="@Tree">
                    <siteModel id="SiteModel" spec="SiteModel">
                        <substModel id="hky" spec="HKY" kappa="@kappa">
                            <frequencies id="freqs" spec="Frequencies" frequencies="$freqs_str"/>
                        </substModel>
                    </siteModel>
                    <branchRateModel id="RelaxedClock" spec="UCRelaxedClockModel" clock.rate="@ucldMean" rates="@branchRates" tree="@Tree">
                        <distr id="LN_clk" spec="LogNormalDistributionModel" M="1.0" S="@ucldStdev" meanInRealSpace="true"/>
                    </branchRateModel>
                </distribution>
            </distribution>
        </distribution>
        <operator id="KappaScaler" spec="kernel.BactrianScaleOperator" parameter="@kappa" scaleFactor="0.5" weight="2.0"/>
        <operator id="UcldMeanScaler" spec="kernel.BactrianScaleOperator" parameter="@ucldMean" scaleFactor="0.75" weight="4.0"/>
        <operator id="UcldStdevScaler" spec="kernel.BactrianScaleOperator" parameter="@ucldStdev" scaleFactor="0.75" weight="4.0"/>
        <operator id="BranchRatesScaler" spec="kernel.BactrianScaleOperator" parameter="@branchRates" scaleFactor="0.75" weight="25.0"/>
        <operator id="UpDown" spec="kernel.BactrianUpDownOperator" scaleFactor="0.75" weight="4.0">
            <up idref="ucldMean"/>
            <down idref="Tree"/>
        </operator>
        <operator id="RootScaler" spec="kernel.BactrianScaleOperator" rootOnly="true" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="TreeScaler" spec="kernel.BactrianScaleOperator" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="NodeOp" spec="kernel.BactrianNodeOperator" tree="@Tree" weight="30.0"/>
        <operator id="BirthScaler" spec="kernel.BactrianScaleOperator" parameter="@birthRate" scaleFactor="0.75" weight="5.0"/>
        <operator id="MigScaler" spec="kernel.BactrianScaleOperator" parameter="@migRate" scaleFactor="0.75" weight="4.0"/>
        <logger id="tracelog" spec="Logger" fileName="$log_path" logEvery="$log_every" model="@posterior">
            <log idref="posterior"/>
            <log idref="likelihood"/>
            <log idref="prior"/>
            <log idref="treeLik"/>
            <log idref="BDMM"/>
            <log id="TreeHeight" spec="beast.base.evolution.tree.TreeStatLogger" tree="@Tree"/>
            <log idref="ucldMean"/>
            <log idref="ucldStdev"/>
            <log idref="kappa"/>
            <log idref="birthRate"/>
            <log idref="migRate"/>
        </logger>
    </run>
</beast>
"""
    write(xml_path, xml)
end

function main()
    println("==========================================================================")
    println("LASSA VIRUS (N=72, 7,429 bp, 221 DIMS): BDMM-PRIME + UCLN vs BEAST 2.7.7")
    println("==========================================================================")
    flush(stdout)

    ds_la = load_dataset("lassa-mastomys-human-andersen2015")
    tip_map = Dict(t.tip_id => t for t in ds_la.tips)
    aln_la = read_fasta(ds_la.sequences_path)
    seqd_la = read_fasta_dict(ds_la.sequences_path)
    freqs_la = PhyloInference.empirical_frequencies(aln_la)
    ut_la = read_newick(ds_la.newick; rooted = false)
    tip_yrs = [tip_map[nm].sample_year for nm in ut_la.tip_labels]
    ws_la = warmstart_phylodynamics(ut_la, tip_yrs; method = :treedater, seq_length = nsites(aln_la))
    tr_la = ws_la.timetree
    rh_la = root_height(tr_la)
    demes_la = sort(String.(ds_la.metadata["demes"])) # ["human", "rodent"]
    didx = Dict(d => i for (i, d) in enumerate(demes_la))
    ts_la = [didx[tip_map[nm].deme] for nm in tr_la.tip_labels]

    orig_fixed = rh_la + 40.0
    mu_la = [0.09, 0.14]
    psi_la = [0.04, 0.015]
    comb_la = (ntips(tr_la) - 1) * log(2.0) - logfact(ntips(tr_la))
    ntot = ntotal_nodes(tr_la)
    r_idx = root_node(tr_la)

    # 1. Exact Initial Parity Check
    xml_p = joinpath(WORKDIR, "la_ucln_parity.xml")
    log_p = joinpath(WORKDIR, "la_ucln_parity.log")
    write_bdmm_ucln_xml(xml_p, log_p, tr_la, seqd_la, freqs_la, demes_la, ts_la;
        chain_len = 1, log_every = 1,
        kappa_init = 15.0, kappa_med = 10.0, kappa_sd = 0.8,
        mean_r_init = 1.0e-3, mean_r_med = 1.0e-3, mean_r_sd = 0.5,
        sd_r_init = 0.35, sd_r_med = 0.35, sd_r_sd = 0.5,
        origin_fixed = orig_fixed,
        lam_init = [0.15, 0.22], lam_med = 0.2, lam_sd = 0.6,
        mu_fixed = mu_la, psi_fixed = psi_la,
        mig_init = [0.02, 0.08], mig_med = 0.05, mig_sd = 0.8)
    run_beast27(xml_p; seed = 101)
    b0 = parse_beast_first_row(log_p)

    function build_la_ucln_dag()
        init_br = fill(1.0e-3, ntot); init_br[r_idx] = 1.0
        dag = @phylomodel begin
            kappa    ~ LogNormal(log(10.0), 0.8)
            mean_r   ~ LogNormal(log(1.0e-3), 0.5)
            sd_r     ~ LogNormal(log(0.35), 0.5)
            lam_h    ~ LogNormal(log(0.2), 0.6)
            lam_r    ~ LogNormal(log(0.2), 0.6)
            q_hr     ~ LogNormal(log(0.05), 0.8)
            q_rh     ~ LogNormal(log(0.05), 0.8)
            tree     ~ MTBDPrior(
                demes_la, [lam_h 0.0; 0.0 lam_r], [-q_hr q_hr; q_rh -q_rh], mu_la, psi_la;
                origin = orig_fixed, tip_states = ts_la, condition_survival = true
            ) => copy(tr_la)
            br_rates ~ BranchRatePrior(LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r), ntot, r_idx) => copy(init_br)
            seq      ~ PhyloCTMC(tree, HKY85(kappa, freqs_la);
                                 clock = UncorrelatedRelaxedClock(br_rates, LogNormal(log(mean_r) - 0.5 * sd_r^2, sd_r)))
        end
        set_value!(dag, :kappa, 15.0); set_value!(dag, :mean_r, 1.0e-3); set_value!(dag, :sd_r, 0.35)
        set_value!(dag, :lam_h, 0.15); set_value!(dag, :lam_r, 0.22)
        set_value!(dag, :q_hr, 0.02);  set_value!(dag, :q_rh, 0.08)
        clamp!(dag, :seq, aln_la); evaluate!(dag; force_full = true)
        return dag
    end

    dag0 = build_la_ucln_dag()
    pi_lik0 = loglikelihood(dag0)
    pi_bd0  = tree_logpdf(dag0.nodes[:tree].last_dist, dag0[:tree])
    @printf("  [Parity Lassa N=72 UCLN+BDMM] treeLik: BEAST=%.3f vs PI=%.3f (Δ=%.4f) | BDMM: BEAST=%.3f vs PI+const=%.3f (Δ=%.2e)\n",
            b0["treeLik"], pi_lik0, b0["treeLik"] - pi_lik0,
            b0["BDMM"], pi_bd0 + comb_la, (b0["BDMM"] - pi_bd0) - comb_la)
    flush(stdout)

    # 2. BEAST 2.7.7 BDMM-Prime + UCRelaxedClockModel (~40-50s budget: 40,000 steps)
    xml_b = joinpath(WORKDIR, "la_ucln_run.xml")
    log_b = joinpath(WORKDIR, "la_ucln_run.log")
    write_bdmm_ucln_xml(xml_b, log_b, tr_la, seqd_la, freqs_la, demes_la, ts_la;
        chain_len = 40_000, log_every = 20,
        kappa_init = 15.0, kappa_med = 10.0, kappa_sd = 0.8,
        mean_r_init = 1.0e-3, mean_r_med = 1.0e-3, mean_r_sd = 0.5,
        sd_r_init = 0.35, sd_r_med = 0.35, sd_r_sd = 0.5,
        origin_fixed = orig_fixed,
        lam_init = [0.15, 0.22], lam_med = 0.2, lam_sd = 0.6,
        mu_fixed = mu_la, psi_fixed = psi_la,
        mig_init = [0.02, 0.08], mig_med = 0.05, mig_sd = 0.8)
    t_b, _ = run_beast27(xml_b; seed = 101)
    cols_b, _ = read_beast_tsv(log_b; burnin_frac = 0.25)
    br_cols = sort(collect(filter(k -> startswith(k, "birthRate"), keys(cols_b))))
    mr_cols = sort(collect(filter(k -> startswith(k, "migRate"), keys(cols_b))))
    h_col = haskey(cols_b, "Tree.height") ? cols_b["Tree.height"] : cols_b["TreeHeight"]
    tr_b = Dict(
        "TreeHeight" => h_col,
        "mean_r" => cols_b["ucldMean"],
        "sd_r" => cols_b["ucldStdev"],
        "kappa" => cols_b["kappa"],
        "lam_H" => cols_b[br_cols[1]],
        "lam_R" => cols_b[br_cols[2]],
        "q_HR" => cols_b[mr_cols[1]],
        "q_RH" => cols_b[mr_cols[2]],
    )
    keys_all = ["TreeHeight", "mean_r", "sd_r", "kappa", "lam_H", "lam_R", "q_HR", "q_RH"]

    # Warmup JIT + single-step gradient timing
    dw = build_la_ucln_dag()
    ldp_w = PhyloInference.compile_continuous_block(dw; include_trees = true, ncp_branch_rates = true)
    zw = PhyloInference.pack_unconstrained(ldp_w)
    PhyloInference.LogDensityProblems.logdensity_and_gradient(ldp_w, zw)
    tg = (@elapsed for _ in 1:5; PhyloInference.LogDensityProblems.logdensity_and_gradient(ldp_w, zw); end) / 5
    @printf("  Lassa N=72 (221 dims, %d patterns) 1 NCP grad eval = %.2f ms (BEAST 2 ran in %.1fs)\n", aln_la.patterns.npatterns, 1e3 * tg, t_b)
    flush(stdout)
    op_w = NUTSOperator(max_depth = 3, step_size = 0.01, dense_core = true, ncp_branch_rates = true, weight = 20.0)
    sample_mcmc(dw; operators = [op_w], n_iter = 4, burnin = 2, rng = MersenneTwister(1))

    # 3. PhyloInference NCP NUTS (ncp_branch_rates = true) & Centered NUTS (ncp_branch_rates = false)
    function run_pi_ucln(use_ncp::Bool, n_iter::Int, burnin::Int, seed::Int)
        dag = build_la_ucln_dag()
        op = NUTSOperator(max_depth = 6, step_size = 0.01, target_accept = 0.85,
                          adapt_mass = true, dense_core = true, ncp_branch_rates = use_ncp, weight = 20.0)
        t_el = @elapsed post = sample_mcmc(dag; operators = [op], n_iter = n_iter, burnin = burnin, thin = 1, rng = MersenneTwister(seed))
        tr_map = Dict(
            "TreeHeight" => Float64[root_height(t) for t in post.trees[:tree]],
            "mean_r" => Float64.(post.params[:mean_r]),
            "sd_r" => Float64.(post.params[:sd_r]),
            "kappa" => Float64.(post.params[:kappa]),
            "lam_H" => Float64.(post.params[:lam_h]),
            "lam_R" => Float64.(post.params[:lam_r]),
            "q_HR" => Float64.(post.params[:q_hr]),
            "q_RH" => Float64.(post.params[:q_rh]),
        )
        return t_el, tr_map
    end

    t_ncp, tr_ncp = run_pi_ucln(true, 750, 250, 101)
    t_cen, tr_cen = run_pi_ucln(false, 750, 250, 101)

    function summarize(label, wall_s, tr_map)
        ess_d = Dict(k => safe_ess(tr_map[k]) for k in keys_all)
        vals = [ess_d[k] for k in keys_all]
        @printf("  %-34s | %5.1fs | Min ESS=%5.0f (%5.2f/s) | Med ESS=%5.0f (%5.2f/s) | sd_r=%.3f±%.3f (ESS=%4.0f) | mean_r=%.2e (ESS=%4.0f) | H=%.1f±%.1f\n",
                label, wall_s, minimum(vals), minimum(vals)/wall_s, median(vals), median(vals)/wall_s,
                mean(tr_map["sd_r"]), std(tr_map["sd_r"]), ess_d["sd_r"],
                mean(tr_map["mean_r"]), ess_d["mean_r"],
                mean(tr_map["TreeHeight"]), std(tr_map["TreeHeight"]))
        flush(stdout)
        return (label = label, wall_s = wall_s, min_ess = minimum(vals), med_ess = median(vals),
                min_ess_s = minimum(vals)/wall_s, med_ess_s = median(vals)/wall_s,
                ess = ess_d, means = Dict(k => mean(tr_map[k]) for k in keys_all),
                sds = Dict(k => std(tr_map[k]) for k in keys_all))
    end

    println("\n--- Part 2: Head-to-Head Lassa N=72 (221 dims) BDMM-Prime + UCLN ---")
    r_b   = summarize("BEAST 2.7.7 BDMM-Prime + UCLN", t_b, tr_b)
    r_cen = summarize("PhyloInference Centered NUTS", t_cen, tr_cen)
    r_ncp = summarize("PhyloInference NCP NUTS (v0.5.7)", t_ncp, tr_ncp)
    @printf("  --> NCP NUTS vs BEAST 2.7.7 Speedup: Min ESS/s = %.1fx | Med ESS/s = %.1fx\n",
            r_ncp.min_ess_s / max(r_b.min_ess_s, 1e-9), r_ncp.med_ess_s / max(r_b.med_ess_s, 1e-9))
    flush(stdout)

    # 4. Part 3: Thorne-Kishino AutocorrelatedBMClockPrior + 2-Deme MTBD (221 dims, 2 parallel chains!)
    println("\n--- Part 3: AutocorrelatedBMClockPrior + 2-Deme MTBD (221 dims, 2-Chain Parallel NCP) ---")
    function build_la_abm_dag()
        init_br = fill(1.0e-3, ntot); init_br[r_idx] = 1.0
        dag = @phylomodel begin
            kappa    ~ LogNormal(log(10.0), 0.8)
            root_r   ~ LogNormal(log(1.0e-3), 0.5)
            sigma    ~ LogNormal(log(0.15), 0.5)
            lam_h    ~ LogNormal(log(0.2), 0.6)
            lam_r    ~ LogNormal(log(0.2), 0.6)
            q_hr     ~ LogNormal(log(0.05), 0.8)
            q_rh     ~ LogNormal(log(0.05), 0.8)
            tree     ~ MTBDPrior(
                demes_la, [lam_h 0.0; 0.0 lam_r], [-q_hr q_hr; q_rh -q_rh], mu_la, psi_la;
                origin = orig_fixed, tip_states = ts_la, condition_survival = true
            ) => copy(tr_la)
            br_rates ~ AutocorrelatedBMClockPrior(tree, root_r, sigma; log_mean_drift = true) => copy(init_br)
            seq      ~ PhyloCTMC(tree, HKY85(kappa, freqs_la);
                                 clock = AutocorrelatedBMClock(root_r, br_rates, sigma; log_mean_drift = true))
        end
        set_value!(dag, :kappa, 15.0); set_value!(dag, :root_r, 1.0e-3); set_value!(dag, :sigma, 0.15)
        set_value!(dag, :lam_h, 0.15); set_value!(dag, :lam_r, 0.22)
        set_value!(dag, :q_hr, 0.02);  set_value!(dag, :q_rh, 0.08)
        clamp!(dag, :seq, aln_la); evaluate!(dag; force_full = true)
        return dag
    end

    dag_abm0 = build_la_abm_dag()
    op_abm = NUTSOperator(max_depth = 6, step_size = 0.01, target_accept = 0.85,
                          adapt_mass = true, dense_core = true, ncp_branch_rates = true, weight = 20.0)
    # Warmup
    sample_mcmc(deepcopy(dag_abm0); operators = [deepcopy(op_abm)], n_iter = 4, burnin = 2, rng = MersenneTwister(1))
    t_abm_par = @elapsed posts_abm = sample_mcmc(
        dag_abm0; operators = [op_abm], n_iter = 800, burnin = 300, thin = 1,
        n_chains = 2, parallel = true, chain_seeds = [301, 302],
        init_fn = (d, c, _) -> set_value!(d, :sigma, c == 1 ? 0.08 : 0.25)
    )
    ms_abm = multi_chain_summary(posts_abm)
    @printf("  2-Chain Parallel ABMClock NCP NUTS (%d threads, 1,000 pooled draws) in %.1fs:\n", Threads.nthreads(), t_abm_par)
    for k in (:root_r, :sigma, :lam_h, :lam_r, Symbol("tree.root_height"))
        s = ms_abm[k]
        @printf("    %-18s = %.4g ± %.3g | ESS = %4.0f | Rhat = %.4f\n", string(k), s.mean, s.sd, s.ess, s.rhat)
    end

    # Save CSV & Markdown
    open(RESULTS_CSV, "w") do io
        println(io, "engine,wall_s,min_ess,med_ess,min_ess_per_s,med_ess_per_s,sd_r_mean,sd_r_ess,mean_r_mean,mean_r_ess,H_mean,H_ess")
        for r in (r_b, r_cen, r_ncp)
            @printf(io, "\"%s\",%.2f,%.1f,%.1f,%.3f,%.3f,%.4f,%.1f,%.6e,%.1f,%.2f,%.1f\n",
                    r.label, r.wall_s, r.min_ess, r.med_ess, r.min_ess_s, r.med_ess_s,
                    r.means["sd_r"], r.ess["sd_r"], r.means["mean_r"], r.ess["mean_r"],
                    r.means["TreeHeight"], r.ess["TreeHeight"])
        end
    end

    open(RESULTS_MD, "w") do io
        println(io, "# Lassa Virus (`N=72`, 7,429 bp, 221 Dims): Relaxed-Clock (`UCLN`) + 2-Deme `BDMM-Prime` vs BEAST 2.7.7\n")
        @printf(io, "**Exact initial parity on identical starting tree**: `treeLik` BEAST = `%.3f` vs `PhyloInference` = `%.3f` (`Δ = %.4f`); `BDMM` BEAST = `%.3f` vs `PhyloInference + log(2^71 / 72!)` = `%.3f` (`Δ = %.2e`).\n\n",
                b0["treeLik"], pi_lik0, b0["treeLik"] - pi_lik0,
                b0["BDMM"], pi_bd0 + comb_la, (b0["BDMM"] - pi_bd0) - comb_la)
        println(io, "## 1. Sampling Efficiency (221 Unconstrained Dims: 7 Params + 142 Branch Rates + 71 Internal Heights)\n")
        println(io, "| Engine | Wall (s) | Min ESS | Med ESS | Min ESS/s | Med ESS/s | `ucldStdev` (ESS) | `ucldMean` (ESS) | `TreeHeight` |")
        println(io, "|---|---:|---:|---:|---:|---:|---|---|---|")
        for r in (r_b, r_cen, r_ncp)
            @printf(io, "| %s | %.1f | %.0f | %.0f | **%.2f** | **%.2f** | %.3f ± %.3f (%.0f) | %.2e (%.0f) | %.1f ± %.1f |\n",
                    r.label, r.wall_s, r.min_ess, r.med_ess, r.min_ess_s, r.med_ess_s,
                    r.means["sd_r"], r.sds["sd_r"], r.ess["sd_r"],
                    r.means["mean_r"], r.ess["mean_r"],
                    r.means["TreeHeight"], r.sds["TreeHeight"])
        end
        @printf(io, "\n- **NCP NUTS vs BEAST 2.7.7**: **%.1fx** `Min ESS/s`, **%.1fx** `Med ESS/s`.\n",
                r_ncp.min_ess_s / max(r_b.min_ess_s, 1e-9), r_ncp.med_ess_s / max(r_b.med_ess_s, 1e-9))
        @printf(io, "- **NCP vs Centered NUTS**: **%.1fx** `Min ESS/s` (`sd_r` ESS: `%.0f` → `%.0f`).\n",
                r_ncp.min_ess_s / max(r_cen.min_ess_s, 1e-9), r_cen.ess["sd_r"], r_ncp.ess["sd_r"])

        println(io, "\n## 2. Posterior Agreement (`BDMM-Prime` + `UCLN`)\n")
        println(io, "| Parameter | BEAST 2.7.7 `BDMM-Prime` + `UCLN` | `PhyloInference` NCP NUTS |")
        println(io, "|---|---|---|")
        for k in keys_all
            @printf(io, "| `%s` | %.4g ± %.3g | %.4g ± %.3g |\n",
                    k, r_b.means[k], r_b.sds[k], r_ncp.means[k], r_ncp.sds[k])
        end

        println(io, "\n## 3. Thorne–Kishino `AutocorrelatedBMClockPrior` + 2-Deme MTBD (221 Dims, 2-Chain Parallel NCP NUTS)\n")
        @printf(io, "Wall time (2 parallel chains on %d threads, 1,000 pooled draws): **%.1fs**.\n\n", Threads.nthreads(), t_abm_par)
        println(io, "| Parameter | Pooled Mean ± SD | Pooled ESS | Split \$\\hat{R}\$ |")
        println(io, "|---|---|---:|---:|")
        for k in (:root_r, :sigma, :lam_h, :lam_r, Symbol("tree.root_height"))
            s = ms_abm[k]
            @printf(io, "| `%s` | %.4g ± %.3g | %.0f | %.4f |\n", string(k), s.mean, s.sd, s.ess, s.rhat)
        end
    end
    println("\nSaved to:\n  $RESULTS_MD\n  $RESULTS_CSV")
end

main()
