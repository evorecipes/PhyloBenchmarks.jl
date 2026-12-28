#!/usr/bin/env julia
# Re-benchmark Paper 04a Table 4 NUTS arms (B1, B2, J2, J3) with Phylodynamics v0.4.7
# Event-Slab Semigroup MTBD adjoint (single-threaded JULIA_NUM_THREADS=1) AND run a
# matched-wall-time (~105s, 160,000 steps) BEAST 2.7.7 BDMM-Prime + UCLN Lassa chain.

using Printf, Random, Statistics, LinearAlgebra
using PhyloInference, Phylodynamics, PhyloBenchmarks, Distributions, MCMCChains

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
const WORKDIR = mktempdir(; prefix = "v047_eventslab_")
const OUT_MD  = joinpath(@__DIR__, "results_v047_eventslab_and_matched_beast2.md")
const OUT_CSV = joinpath(@__DIR__, "results_v047_eventslab_and_matched_beast2.csv")

function safe_ess(x::AbstractVector{<:Real})
    v = Float64.(x)
    (length(v) < 10 || std(v) == 0.0 || !all(isfinite, v)) && return 0.0
    val = MCMCChains.ess(reshape(v, :, 1, 1))
    e = val isa AbstractArray ? Float64(first(val)) : Float64(val)
    return isfinite(e) ? e : 0.0
end

function summarize_run(label::String, wall_s::Float64, tr_map::Dict{String, Vector{Float64}}, ks::Vector{String}; note::String = "")
    ess_d = Dict(k => safe_ess(tr_map[k]) for k in ks)
    vals = [ess_d[k] for k in ks]
    med_e = median(vals); min_e = minimum(vals)
    @printf("  %-34s | %6.1fs | Med ESS=%5.0f (%6.2f/s) | Min ESS=%5.0f (%6.2f/s) %s\n",
            label, wall_s, med_e, med_e / wall_s, min_e, min_e / wall_s, note)
    flush(stdout)
    return (label = label, wall_s = wall_s, med_ess = med_e, min_ess = min_e,
            med_ess_s = med_e / wall_s, min_ess_s = min_e / wall_s,
            ess = ess_d, means = Dict(k => mean(tr_map[k]) for k in ks),
            sds = Dict(k => std(tr_map[k]) for k in ks))
end

function tree_length_total(tr::TimeTree)
    r = root_node(tr)
    s = 0.0
    for u in 1:ntotal_nodes(tr)
        u == r && continue
        s += tr.branch_length[u]
    end
    return s
end

function run_beast27(xml_path::String; seed::Int = 101)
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

function read_beast_tsv(path::String; burnin_frac::Float64 = 0.25)
    lines = filter(l -> !isempty(strip(l)) && !startswith(strip(l), "#"), readlines(path))
    hdr = String.(split(strip(lines[1]), '\t'))
    n = length(lines) - 1
    skip_n = floor(Int, burnin_frac * n)
    cols = Dict(h => Float64[] for h in hdr)
    for idx in (skip_n + 2):length(lines)
        parts = split(strip(lines[idx]), '\t')
        length(parts) == length(hdr) || continue
        for (j, h) in enumerate(hdr)
            v = tryparse(Float64, parts[j])
            push!(cols[h], v === nothing ? NaN : v)
        end
    end
    return cols
end

function read_fasta_dict(path::String)
    d = Dict{String, String}()
    cur = ""; buf = IOBuffer()
    for line in eachline(path)
        s = strip(line); isempty(s) && continue
        if startswith(s, '>')
            !isempty(cur) && (d[cur] = String(take!(buf)))
            cur = strip(s[2:end])
        else
            write(buf, uppercase(s))
        end
    end
    !isempty(cur) && (d[cur] = String(take!(buf)))
    return d
end

function write_bdmm_ucln_xml(xml_path::String, log_path::String, tr::TimeTree,
    seqs::Dict{String,String}, freqs::Vector{Float64}, demes::Vector{String},
    tip_states::Vector{Int}; chain_len::Int = 160_000, log_every::Int = 40,
    kappa_init = 15.0, kappa_med = 10.0, kappa_sd = 0.8,
    mean_r_init = 1.0e-3, mean_r_med = 1.0e-3, mean_r_sd = 0.5,
    sd_r_init = 0.35, sd_r_med = 0.35, sd_r_sd = 0.5,
    origin_fixed = 160.0, lam_init = [0.15, 0.22], lam_med = 0.2, lam_sd = 0.6,
    mu_fixed = [0.09, 0.14], psi_fixed = [0.04, 0.015],
    mig_init = [0.02, 0.08], mig_med = 0.05, mig_sd = 0.8)

    m = length(demes)
    n_br = 2 * ntips(tr) - 2
    tr_b, seq_b = sanitize_for_beast(tr, seqs)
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
    println("===========================================================================")
    println("PART A: Phylodynamics v0.4.7 Event-Slab MTBD NUTS Re-Benchmark (1 thread)")
    println("===========================================================================")
    @printf("JULIA_NUM_THREADS = %d\n", Threads.nthreads())
    flush(stdout)

    # Load Lassa N=72
    ds_la = load_dataset("lassa-mastomys-human-andersen2015")
    tip_map_la = Dict(t.tip_id => t for t in ds_la.tips)
    aln_la = read_fasta(ds_la.sequences_path)
    seqd_la = read_fasta_dict(ds_la.sequences_path)
    freqs_la = PhyloInference.empirical_frequencies(aln_la)
    ut_la = read_newick(ds_la.newick; rooted = false)
    tip_yrs_la = [tip_map_la[nm].sample_year for nm in ut_la.tip_labels]
    ws_la = warmstart_phylodynamics(ut_la, tip_yrs_la; method = :treedater, seq_length = nsites(aln_la))
    tr_la = ws_la.timetree
    orig_la_fixed = root_height(tr_la) + 40.0
    demes_la = sort(String.(ds_la.metadata["demes"]))
    didx_la = Dict(d => i for (i, d) in enumerate(demes_la))
    ts_la = [didx_la[tip_map_la[nm].deme] for nm in tr_la.tip_labels]
    mu_la = [0.09, 0.14]; psi_la = [0.04, 0.015]

    function build_la_dag()
        dag = @phylomodel begin
            kappa ~ LogNormal(log(10.0), 0.8)
            rate ~ LogNormal(log(1.0e-3), 0.5)
            lam_h ~ LogNormal(log(0.2), 0.6)
            lam_r ~ LogNormal(log(0.2), 0.6)
            q_hr ~ LogNormal(log(0.05), 0.8)
            q_rh ~ LogNormal(log(0.05), 0.8)
            tree ~ MTBDPrior(
                demes_la, [lam_h 0.0; 0.0 lam_r], [-q_hr q_hr; q_rh -q_rh], mu_la, psi_la;
                origin = orig_la_fixed, tip_states = ts_la, condition_survival = true
            ) => copy(tr_la)
            seq ~ PhyloCTMC(tree, HKY85(kappa, freqs_la); clock = StrictClock(rate))
        end
        set_value!(dag, :kappa, 15.0); set_value!(dag, :rate, 1.0e-3)
        set_value!(dag, :lam_h, 0.15); set_value!(dag, :lam_r, 0.22)
        set_value!(dag, :q_hr, 0.02);  set_value!(dag, :q_rh, 0.08)
        clamp!(dag, :seq, aln_la); evaluate!(dag; force_full = true)
        return dag
    end

    # Load Ebola N=100
    ds_eb = load_dataset("ebola-makona-100-dudas2017")
    tip_map_eb = Dict(t.tip_id => t for t in ds_eb.tips)
    tr_eb = read_newick(ds_eb.newick; rooted = true)
    tr_eb.max_tip_date = Float64(ds_eb.metadata["max_tip_year"])
    for i in 1:ntips(tr_eb); tr_eb.tip_dates[i] = tip_map_eb[tr_eb.tip_labels[i]].sample_year; end
    demes_eb = sort(String.(ds_eb.metadata["demes"]))
    didx_eb = Dict(d => i for (i, d) in enumerate(demes_eb))
    ts_eb = [didx_eb[tip_map_eb[nm].deme] for nm in tr_eb.tip_labels]
    aln_eb = read_fasta(ds_eb.sequences_path)
    freqs_eb = PhyloInference.empirical_frequencies(aln_eb)
    orig_eb_fixed = root_height(tr_eb) + 0.35
    ct_eb = [0.75]
    mu_eb = [26.0, 26.0, 26.0]; psi_eb = [0.5, 0.5, 0.5]

    function build_eb_sky_dag()
        dag = @phylomodel begin
            kappa ~ LogNormal(log(5.0), 0.5)
            rate ~ LogNormal(log(1.1e-3), 0.4)
            l1_g ~ LogNormal(log(26.0), 0.4); l1_l ~ LogNormal(log(26.0), 0.4); l1_s ~ LogNormal(log(26.0), 0.4)
            l2_g ~ LogNormal(log(26.0), 0.4); l2_l ~ LogNormal(log(26.0), 0.4); l2_s ~ LogNormal(log(26.0), 0.4)
            q12 ~ LogNormal(log(1.0), 0.8); q13 ~ LogNormal(log(1.0), 0.8)
            q21 ~ LogNormal(log(1.0), 0.8); q23 ~ LogNormal(log(1.0), 0.8)
            q31 ~ LogNormal(log(1.0), 0.8); q32 ~ LogNormal(log(1.0), 0.8)
            tree ~ MTBDPrior(
                demes_eb,
                [Diagonal([l1_g, l1_l, l1_s]), Diagonal([l2_g, l2_l, l2_s])],
                [-(q12+q13) q12 q13; q21 -(q21+q23) q23; q31 q32 -(q31+q32)],
                mu_eb, psi_eb;
                change_times = ct_eb, origin = orig_eb_fixed,
                tip_states = ts_eb, condition_survival = true
            ) => copy(tr_eb)
            seq ~ PhyloCTMC(tree, HKY85(kappa, freqs_eb); clock = StrictClock(rate))
        end
        set_value!(dag, :kappa, 5.0); set_value!(dag, :rate, 1.1e-3)
        set_value!(dag, :l1_g, 22.0); set_value!(dag, :l1_l, 22.0); set_value!(dag, :l1_s, 22.0)
        set_value!(dag, :l2_g, 34.0); set_value!(dag, :l2_l, 34.0); set_value!(dag, :l2_s, 34.0)
        for s in (:q12, :q13, :q21, :q23, :q31, :q32); set_value!(dag, s, 1.0); end
        clamp!(dag, :seq, aln_eb); evaluate!(dag; force_full = true)
        return dag
    end

    # Warmup JIT
    sample_mcmc(build_la_dag(); n_iter = 4, burnin = 2, continuous_sampler = :NUTS, include_topology = false, rng = MersenneTwister(1))
    sample_mcmc(build_la_dag(); n_iter = 6, burnin = 3, continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(2))
    sample_mcmc(build_eb_sky_dag(); n_iter = 4, burnin = 2, continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = false, rng = MersenneTwister(3))
    sample_mcmc(build_eb_sky_dag(); n_iter = 6, burnin = 3, continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(4))

    # B1: Lassa Fixed NUTS
    keys_b1 = ["TreeHeight", "rate", "kappa", "lam_H", "lam_R", "q_HR", "q_RH"]
    t_b1 = @elapsed post_b1 = sample_mcmc(build_la_dag(); n_iter = 400, burnin = 100, thin = 1,
        continuous_sampler = :NUTS, include_topology = false, rng = MersenneTwister(101))
    tr_b1 = Dict("TreeHeight" => Float64[root_height(t) for t in post_b1.trees[:tree]],
                 "rate" => Float64.(post_b1.params[:rate]), "kappa" => Float64.(post_b1.params[:kappa]),
                 "lam_H" => Float64.(post_b1.params[:lam_h]), "lam_R" => Float64.(post_b1.params[:lam_r]),
                 "q_HR" => Float64.(post_b1.params[:q_hr]), "q_RH" => Float64.(post_b1.params[:q_rh]))
    r_b1 = summarize_run("B1: Lassa Fixed NUTS (v0.4.7)", t_b1, tr_b1, keys_b1)

    # B2: Ebola Skyline Fixed NUTS
    keys_b2 = ["TreeHeight", "rate", "kappa", "Re_2015_GIN", "Re_2015_LBR", "Re_2015_SLE", "Re_2014_GIN", "Re_2014_LBR", "Re_2014_SLE"]
    t_b2 = @elapsed post_b2 = sample_mcmc(build_eb_sky_dag(); n_iter = 320, burnin = 100, thin = 1,
        continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = false, rng = MersenneTwister(101))
    tr_b2 = Dict("TreeHeight" => Float64[root_height(t) for t in post_b2.trees[:tree]],
                 "rate" => Float64.(post_b2.params[:rate]), "kappa" => Float64.(post_b2.params[:kappa]),
                 "Re_2015_GIN" => Float64.(post_b2.params[:l1_g]) ./ 26.5, "Re_2015_LBR" => Float64.(post_b2.params[:l1_l]) ./ 26.5,
                 "Re_2015_SLE" => Float64.(post_b2.params[:l1_s]) ./ 26.5, "Re_2014_GIN" => Float64.(post_b2.params[:l2_g]) ./ 26.5,
                 "Re_2014_LBR" => Float64.(post_b2.params[:l2_l]) ./ 26.5, "Re_2014_SLE" => Float64.(post_b2.params[:l2_s]) ./ 26.5)
    r_b2 = summarize_run("B2: Ebola Sky Fixed NUTS (v0.4.7)", t_b2, tr_b2, keys_b2)

    # J2: Lassa Joint NUTS+Topo
    keys_j2 = ["TreeHeight", "TreeLength", "treeLik", "rate", "kappa", "lam_H", "lam_R", "q_HR", "q_RH"]
    t_j2 = @elapsed post_j2 = sample_mcmc(build_la_dag(); n_iter = 800, burnin = 200, thin = 2,
        continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(202))
    tr_j2 = Dict("TreeHeight" => Float64[root_height(t) for t in post_j2.trees[:tree]],
                 "TreeLength" => Float64[tree_length_total(t) for t in post_j2.trees[:tree]],
                 "treeLik" => Float64.(post_j2.loglikelihood),
                 "rate" => Float64.(post_j2.params[:rate]), "kappa" => Float64.(post_j2.params[:kappa]),
                 "lam_H" => Float64.(post_j2.params[:lam_h]), "lam_R" => Float64.(post_j2.params[:lam_r]),
                 "q_HR" => Float64.(post_j2.params[:q_hr]), "q_RH" => Float64.(post_j2.params[:q_rh]))
    r_j2 = summarize_run("J2: Lassa Joint NUTS (v0.4.7)", t_j2, tr_j2, keys_j2)

    # J3: Ebola Skyline Joint NUTS+Topo (longer 2000-iter run for stable Min ESS)
    keys_j3 = ["TreeHeight", "TreeLength", "treeLik", "rate", "kappa",
               "Re_2015_GIN", "Re_2015_LBR", "Re_2015_SLE", "Re_2014_GIN", "Re_2014_LBR", "Re_2014_SLE"]
    t_j3 = @elapsed post_j3 = sample_mcmc(build_eb_sky_dag(); n_iter = 2000, burnin = 500, thin = 2,
        continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(202))
    tr_j3 = Dict("TreeHeight" => Float64[root_height(t) for t in post_j3.trees[:tree]],
                 "TreeLength" => Float64[tree_length_total(t) for t in post_j3.trees[:tree]],
                 "treeLik" => Float64.(post_j3.loglikelihood),
                 "rate" => Float64.(post_j3.params[:rate]), "kappa" => Float64.(post_j3.params[:kappa]),
                 "Re_2015_GIN" => Float64.(post_j3.params[:l1_g]) ./ 26.5, "Re_2015_LBR" => Float64.(post_j3.params[:l1_l]) ./ 26.5,
                 "Re_2015_SLE" => Float64.(post_j3.params[:l1_s]) ./ 26.5, "Re_2014_GIN" => Float64.(post_j3.params[:l2_g]) ./ 26.5,
                 "Re_2014_LBR" => Float64.(post_j3.params[:l2_l]) ./ 26.5, "Re_2014_SLE" => Float64.(post_j3.params[:l2_s]) ./ 26.5)
    r_j3 = summarize_run("J3: Ebola Sky Joint NUTS (v0.4.7)", t_j3, tr_j3, keys_j3)

    println("\n===========================================================================")
    println("PART B: Matched-Wall-Time BEAST 2.7.7 Lassa BDMM-Prime + UCLN (160,000 steps)")
    println("===========================================================================")
    flush(stdout)
    xml_bm = joinpath(WORKDIR, "la_ucln_160k.xml")
    log_bm = joinpath(WORKDIR, "la_ucln_160k.log")
    write_bdmm_ucln_xml(xml_bm, log_bm, tr_la, seqd_la, freqs_la, demes_la, ts_la;
        chain_len = 160_000, log_every = 40, origin_fixed = orig_la_fixed,
        mu_fixed = mu_la, psi_fixed = psi_la)
    t_bm, _ = run_beast27(xml_bm; seed = 101)
    cols_bm = read_beast_tsv(log_bm; burnin_frac = 0.25)
    br_bm = sort(collect(filter(k -> startswith(k, "birthRate"), keys(cols_bm))))
    mr_bm = sort(collect(filter(k -> startswith(k, "migRate"), keys(cols_bm))))
    h_col = haskey(cols_bm, "Tree.height") ? cols_bm["Tree.height"] : cols_bm["TreeHeight"]
    keys_u = ["TreeHeight", "mean_r", "sd_r", "kappa", "lam_H", "lam_R", "q_HR", "q_RH"]
    tr_bm = Dict("TreeHeight" => h_col, "mean_r" => cols_bm["ucldMean"], "sd_r" => cols_bm["ucldStdev"],
                 "kappa" => cols_bm["kappa"], "lam_H" => cols_bm[br_bm[1]], "lam_R" => cols_bm[br_bm[2]],
                 "q_HR" => cols_bm[mr_bm[1]], "q_RH" => cols_bm[mr_bm[2]])
    r_bm = summarize_run("BEAST 2.7.7 UCLN 160k (matched)", t_bm, tr_bm, keys_u;
        note = @sprintf("| sd_r=%.3f±%.3f (ESS=%.0f), mean_r=%.2e (ESS=%.0f), H=%.1f±%.1f",
                        mean(tr_bm["sd_r"]), std(tr_bm["sd_r"]), safe_ess(tr_bm["sd_r"]),
                        mean(tr_bm["mean_r"]), safe_ess(tr_bm["mean_r"]),
                        mean(tr_bm["TreeHeight"]), std(tr_bm["TreeHeight"])))

    # Write results
    open(OUT_CSV, "w") do io
        println(io, "benchmark,wall_s,med_ess,min_ess,med_ess_s,min_ess_s")
        for r in (r_b1, r_b2, r_j2, r_j3, r_bm)
            @printf(io, "\"%s\",%.2f,%.1f,%.1f,%.3f,%.3f\n", r.label, r.wall_s, r.med_ess, r.min_ess, r.med_ess_s, r.min_ess_s)
        end
    end
    open(OUT_MD, "w") do io
        println(io, "# Event-Slab Semigroup (`Phylodynamics v0.4.7`) MTBD Re-Benchmark & Matched-Time BEAST 2.7.7 Lassa `UCLN`\n")
        println(io, "## Part A: Single-Threaded (`JULIA_NUM_THREADS=1`) Paper 04a Table 4 NUTS Arms (`v0.4.7`)\n")
        println(io, "| Benchmark | Wall (s) | Med ESS | Min ESS | Med ESS/s | Min ESS/s |")
        println(io, "|---|---:|---:|---:|---:|---:|")
        for r in (r_b1, r_b2, r_j2, r_j3)
            @printf(io, "| %s | %.1f | %.0f | %.0f | **%.2f** | **%.2f** |\n",
                    r.label, r.wall_s, r.med_ess, r.min_ess, r.med_ess_s, r.min_ess_s)
        end
        println(io, "\n## Part B: Matched-Wall-Time BEAST 2.7.7 `BDMM-Prime + UCRelaxedClockModel` on Lassa (`N=72`, 160,000 steps)\n")
        @printf(io, "- **Wall time**: `%.1fs` (matching `104.3s` NCP NUTS budget)\n", r_bm.wall_s)
        @printf(io, "- **ESS/s**: Med = `%.2f/s` (`%.0f`), Min = `%.2f/s` (`%.0f`)\n", r_bm.med_ess_s, r_bm.med_ess, r_bm.min_ess_s, r_bm.min_ess)
        @printf(io, "- **Relaxed-clock posterior**: `ucldStdev` = `%.4f ± %.4f` (ESS = `%.0f`), `ucldMean` = `%.3e ± %.2e` (ESS = `%.0f`), `TreeHeight` = `%.2f ± %.2f` (ESS = `%.0f`)\n",
                r_bm.means["sd_r"], r_bm.sds["sd_r"], r_bm.ess["sd_r"],
                r_bm.means["mean_r"], r_bm.sds["mean_r"], r_bm.ess["mean_r"],
                r_bm.means["TreeHeight"], r_bm.sds["TreeHeight"], r_bm.ess["TreeHeight"])
    end
    println("\nSaved to:\n  $OUT_MD\n  $OUT_CSV")
end

main()
