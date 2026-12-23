#!/usr/bin/env julia
# ==============================================================================
# Head-to-Head Empirical Phylodynamics Benchmarks:
#   PhyloInference.jl + Phylodynamics.jl  vs.  BEAST 2.7.7 (Mascot 3.0.7 & BDMM-Prime 2.7.3)
#
# Four real viral outbreak benchmarks from PhyloBenchmarks.jl:
#   A1. Ugandan HIV-1 Subtype D (N=87, 1,257 bp, 2 demes: FC/GP)
#       — Structured Coalescent: IslandStructuredCoalescentPrior(:MASCOT) vs BEAST 2 Mascot 3.0.7
#   A2. Ebola Makona 3-Country (N=100, 18,996 bp, 3 demes: GIN/LBR/SLE)
#       — Structured Coalescent: IslandStructuredCoalescentPrior(:MASCOT) vs BEAST 2 Mascot 3.0.7
#   B1. Lassa Virus Rodent-Human Spillover (N=72, 7,429 bp, 2 demes: human/rodent)
#       — 2-Deme MTBD: MTBDPrior (Preconditioned NUTS & MH) vs BEAST 2 BDMM-Prime 2.7.3
#   B2. Ebola Makona 3-Country 2-Epoch Skyline (N=100, 18,996 bp, 3 demes: GIN/LBR/SLE)
#       — Skyline MTBD (change_times=[0.75] yr): Skyline MTBDPrior (NUTS & MH) vs BDMM-Prime 2.7.3
#
# For every benchmark:
#   1. Exact initial log-likelihood & tree-prior parity check on the identical starting tree.
#   2. Single-threaded wall-clock comparison under comparable ~20–30 s budgets (after 25% burn-in).
#   3. Identical bulk ESS via MCMCDiagnosticTools.ess and posterior mean ± SD agreement check.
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

const RESULTS_MD  = joinpath(@__DIR__, "results_vs_beast2_phylodynamics.md")
const RESULTS_CSV = joinpath(@__DIR__, "results_vs_beast2_phylodynamics.csv")
const WORKDIR     = mktempdir(; prefix = "beast2_phylodyn_")

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

function read_fasta_dict(path::AbstractString)
    seqs = Dict{String, String}()
    cur_id = ""
    buf = IOBuffer()
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        if startswith(s, ">")
            if !isempty(cur_id)
                seqs[cur_id] = String(take!(buf))
            end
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

function get_height_col(cols::Dict{String, Vector{Float64}})
    for k in ("Tree.height", "TreeHeight")
        haskey(cols, k) && return cols[k]
    end
    error("Height column not found in BEAST log; keys = $(collect(keys(cols)))")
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
    # Map empirical tip labels (which may contain `?`, `.`, `-`) to clean BEAST-safe T001..TN labels
    tr_b = copy(tr)
    seq_b = Dict{String, String}()
    for i in 1:ntips(tr_b)
        old = tr_b.tip_labels[i]
        clean = @sprintf("T%03d", i)
        tr_b.tip_labels[i] = clean
        seq_b[clean] = seq_dict[old]
    end
    return tr_b, seq_b
end

function parse_beast_first_row(log_path::AbstractString)
    lines = readlines(log_path)
    data = [strip(l) for l in lines if !isempty(strip(l)) && !startswith(strip(l), "#") && !startswith(strip(l), "[")]
    headers = String.(split(data[1], '\t'))
    vals = split(data[2], '\t')
    return Dict(headers[i] => parse(Float64, vals[i]) for i in eachindex(headers))
end

function build_fasta_xml(tip_labels::Vector{String}, seq_dict::Dict{String,String})
    return join([
        "        <sequence id=\"seq_$(i)\" spec=\"Sequence\" taxon=\"$(lbl)\" totalcount=\"4\" value=\"$(seq_dict[lbl])\"/>"
        for (i, lbl) in enumerate(tip_labels)
    ], "\n")
end

function format_freqs(f::Vector{Float64})
    s = sum(f)
    fn = f ./ s
    return join([@sprintf("%.8f", x) for x in fn], " ")
end

# ------------------------------------------------------------------------------
# BEAST 2.7 Mascot 3.0.7 XML Builder (Constant Structured Coalescent)
# ------------------------------------------------------------------------------

function write_mascot_xml(
    xml_path::AbstractString,
    log_path::AbstractString,
    tr::TimeTree,
    seq_dict::Dict{String,String},
    freqs::Vector{Float64},
    demes::Vector{String},
    tip_states::Vector{Int};
    chain_len::Int,
    log_every::Int,
    include_topology::Bool,
    kappa_init::Float64, kappa_med::Float64, kappa_sd::Float64,
    rate_init::Float64,  rate_med::Float64,  rate_sd::Float64,
    ne_init::Vector{Float64}, ne_med::Float64, ne_sd::Float64,
    mig_init::Vector{Float64}, mig_mean::Float64,
)
    m = length(demes)
    n_mig = m * (m - 1)
    tr_b, seq_b = sanitize_for_beast(tr, seq_dict)
    seqs_xml = build_fasta_xml(tr_b.tip_labels, seq_b)
    dates_str = join(["$(tr_b.tip_labels[i])=$(@sprintf("%.8f", tr_b.tip_dates[i]))" for i in 1:ntips(tr_b)], ",")
    types_str = join(["$(tr_b.tip_labels[i])=$(demes[tip_states[i]])" for i in 1:ntips(tr_b)], ",")
    nwk_clean = write_newick(tr_b)
    freqs_str = format_freqs(freqs)
    ne_str = join([@sprintf("%.6f", x) for x in ne_init], " ")
    mig_str = join([@sprintf("%.6f", x) for x in mig_init], " ")

    topo_ops = include_topology ? """
        <operator id="SubtreeSlide" spec="kernel.BactrianSubtreeSlide" tree="@Tree" weight="15.0"/>
        <operator id="Narrow" spec="Exchange" tree="@Tree" weight="15.0"/>
        <operator id="Wide" spec="Exchange" isNarrow="false" tree="@Tree" weight="3.0"/>
        <operator id="WilsonBalding" spec="WilsonBalding" tree="@Tree" weight="3.0"/>""" : ""

    xml = """<?xml version="1.0" encoding="UTF-8"?>
<beast beautitemplate="Standard" namespace="beast.base.core:beast.base.evolution.alignment:beast.base.evolution.tree.coalescent:beast.base.evolution.tree:beast.base.evolution.nuc:beast.base.evolution.operator:beast.base.evolution.operator.kernel:beast.base.evolution.sitemodel:beast.base.evolution.substitutionmodel:beast.base.evolution.likelihood:beast.base.evolution.branchratemodel:beast.base.inference:beast.base.inference.parameter:beast.base.inference.distribution:beast.base.inference.operator:beast.base.inference.operator.kernel:mascot.distribution:mascot.dynamics:mascot.util" version="2.7">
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
            <parameter id="clockRate" spec="RealParameter" lower="0.0" name="stateNode">$rate_init</parameter>
            <parameter id="kappa" spec="RealParameter" lower="0.0" name="stateNode">$kappa_init</parameter>
            <parameter id="Ne" spec="RealParameter" dimension="$m" lower="0.0" name="stateNode">$ne_str</parameter>
            <parameter id="mig" spec="RealParameter" dimension="$n_mig" lower="0.0" name="stateNode">$mig_str</parameter>
        </state>
        <init id="TreeInit" spec="beast.base.evolution.tree.TreeParser" IsLabelledNewick="true" adjustTipHeights="false" initial="@Tree" newick="$nwk_clean" taxa="@aln"/>
        <distribution id="posterior" spec="CompoundDistribution">
            <distribution id="prior" spec="CompoundDistribution">
                <distribution id="Mascot" spec="mascot.distribution.Mascot" tree="@Tree">
                    <dynamics id="Constant" spec="mascot.dynamics.Constant" Ne="@Ne" backwardsMigration="@mig" dimension="$m">
                        <typeTrait id="typeTrait" spec="mascot.util.InitializedTraitSet" traitname="type" value="$types_str">
                            <taxa idref="TaxonSet"/>
                        </typeTrait>
                    </dynamics>
                    <structuredTreeIntervals id="STI" spec="mascot.distribution.StructuredTreeIntervals" tree="@Tree"/>
                </distribution>
                <distribution id="KappaPrior" spec="Prior" x="@kappa">
                    <LogNormal id="LN_kappa" spec="LogNormalDistributionModel" M="$(log(kappa_med))" S="$kappa_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="RatePrior" spec="Prior" x="@clockRate">
                    <LogNormal id="LN_rate" spec="LogNormalDistributionModel" M="$(log(rate_med))" S="$rate_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="NePrior" spec="Prior" x="@Ne">
                    <LogNormal id="LN_ne" spec="LogNormalDistributionModel" M="$(log(ne_med))" S="$ne_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="MigPrior" spec="Prior" x="@mig">
                    <Exponential id="Exp_mig" spec="Exponential" mean="$mig_mean" name="distr"/>
                </distribution>
            </distribution>
            <distribution id="likelihood" spec="CompoundDistribution">
                <distribution id="treeLik" spec="TreeLikelihood" useAmbiguities="true" data="@aln" tree="@Tree">
                    <siteModel id="SiteModel" spec="SiteModel">
                        <substModel id="hky" spec="HKY" kappa="@kappa">
                            <frequencies id="freqs" spec="Frequencies" frequencies="$freqs_str"/>
                        </substModel>
                    </siteModel>
                    <branchRateModel id="Clock" spec="StrictClockModel" clock.rate="@clockRate"/>
                </distribution>
            </distribution>
        </distribution>
        <operator id="KappaScaler" spec="kernel.BactrianScaleOperator" parameter="@kappa" scaleFactor="0.5" weight="2.0"/>
        <operator id="RateScaler" spec="kernel.BactrianScaleOperator" parameter="@clockRate" scaleFactor="0.75" weight="3.0"/>
        <operator id="UpDown" spec="kernel.BactrianUpDownOperator" scaleFactor="0.75" weight="3.0">
            <up idref="clockRate"/>
            <down idref="Tree"/>
        </operator>
        <operator id="RootScaler" spec="kernel.BactrianScaleOperator" rootOnly="true" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="TreeScaler" spec="kernel.BactrianScaleOperator" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="NodeOp" spec="kernel.BactrianNodeOperator" tree="@Tree" weight="30.0"/>
        <operator id="NeScaler" spec="kernel.BactrianScaleOperator" parameter="@Ne" scaleFactor="0.75" weight="4.0"/>
        <operator id="MigScaler" spec="kernel.BactrianScaleOperator" parameter="@mig" scaleFactor="0.75" weight="4.0"/>
$topo_ops
        <logger id="tracelog" spec="Logger" fileName="$log_path" logEvery="$log_every" model="@posterior">
            <log idref="posterior"/>
            <log idref="likelihood"/>
            <log idref="prior"/>
            <log idref="Mascot"/>
            <log idref="treeLik"/>
            <log id="TreeHeight" spec="beast.base.evolution.tree.TreeStatLogger" tree="@Tree"/>
            <log idref="clockRate"/>
            <log idref="kappa"/>
            <log idref="Ne"/>
            <log idref="mig"/>
        </logger>
    </run>
</beast>
"""
    write(xml_path, xml)
end

# ------------------------------------------------------------------------------
# BEAST 2.7 BDMM-Prime 2.7.3 XML Builder (Constant & Multi-Epoch Skyline MTBD)
# ------------------------------------------------------------------------------

function write_bdmm_xml(
    xml_path::AbstractString,
    log_path::AbstractString,
    tr::TimeTree,
    seq_dict::Dict{String,String},
    freqs::Vector{Float64},
    demes::Vector{String},
    tip_states::Vector{Int};
    chain_len::Int,
    log_every::Int,
    include_topology::Bool,
    kappa_init::Float64, kappa_med::Float64, kappa_sd::Float64,
    rate_init::Float64,  rate_med::Float64,  rate_sd::Float64,
    origin_init::Float64, origin_fixed::Bool, origin_med::Float64, origin_sd::Float64,
    lam_init::Vector{Float64}, lam_med::Float64, lam_sd::Float64,
    change_times::Vector{Float64},
    mu_fixed::Vector{Float64},
    psi_fixed::Vector{Float64},
    mig_init::Vector{Float64}, mig_med::Float64, mig_sd::Float64,
)
    m = length(demes)
    K = length(change_times) + 1
    n_lam = K * m
    n_mig = m * (m - 1)
    tr_b, seq_b = sanitize_for_beast(tr, seq_dict)
    seqs_xml = build_fasta_xml(tr_b.tip_labels, seq_b)
    dates_str = join(["$(tr_b.tip_labels[i])=$(@sprintf("%.8f", tr_b.tip_dates[i]))" for i in 1:ntips(tr_b)], ",")
    types_str = join(["$(tr_b.tip_labels[i])=$(demes[tip_states[i]])" for i in 1:ntips(tr_b)], ",")
    type_set_str = join(demes, ",")
    nwk_clean = write_newick(tr_b)
    freqs_str = format_freqs(freqs)
    lam_str = join([@sprintf("%.6f", x) for x in lam_init], " ")
    mu_str  = join([@sprintf("%.6f", x) for x in mu_fixed], " ")
    psi_str = join([@sprintf("%.6f", x) for x in psi_fixed], " ")
    mig_str = join([@sprintf("%.6f", x) for x in mig_init], " ")
    stpp_vals = fill(round(1.0 / m; digits = 12), m)
    stpp_vals[end] = 1.0 - sum(stpp_vals[1:(m - 1)])
    stpp_str = join([@sprintf("%.12f", x) for x in stpp_vals], " ")
    ct_xml = isempty(change_times) ? "" :
        "<changeTimes id=\"brCT\" spec=\"RealParameter\" value=\"$(join([@sprintf("%.6f", c) for c in change_times], " "))\"/>"

    orig_prior_xml = origin_fixed ? "" : """
                <distribution id="OriginPrior" spec="Prior" x="@origin">
                    <LogNormal id="LN_orig" spec="LogNormalDistributionModel" M="$(log(origin_med))" S="$origin_sd" meanInRealSpace="false" name="distr"/>
                </distribution>"""
    orig_op_xml = origin_fixed ? "" :
        """        <operator id="OriginScaler" spec="kernel.BactrianScaleOperator" parameter="@origin" scaleFactor="0.75" weight="2.0"/>"""
    topo_ops = include_topology ? """
        <operator id="SubtreeSlide" spec="kernel.BactrianSubtreeSlide" tree="@Tree" weight="15.0"/>
        <operator id="Narrow" spec="Exchange" tree="@Tree" weight="15.0"/>
        <operator id="Wide" spec="Exchange" isNarrow="false" tree="@Tree" weight="3.0"/>
        <operator id="WilsonBalding" spec="WilsonBalding" tree="@Tree" weight="3.0"/>""" : ""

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
            <parameter id="clockRate" spec="RealParameter" lower="0.0" name="stateNode">$rate_init</parameter>
            <parameter id="kappa" spec="RealParameter" lower="0.0" name="stateNode">$kappa_init</parameter>
            <parameter id="origin" spec="RealParameter" lower="0.0" name="stateNode">$origin_init</parameter>
            <parameter id="birthRate" spec="RealParameter" dimension="$n_lam" lower="0.0" name="stateNode">$lam_str</parameter>
            <parameter id="migRate" spec="RealParameter" dimension="$n_mig" lower="0.0" name="stateNode">$mig_str</parameter>
        </state>
        <init id="TreeInit" spec="beast.base.evolution.tree.TreeParser" IsLabelledNewick="true" adjustTipHeights="false" initial="@Tree" newick="$nwk_clean" taxa="@aln"/>
        <distribution id="posterior" spec="CompoundDistribution">
            <distribution id="prior" spec="CompoundDistribution">
                <distribution id="BDMM" spec="bdmmprime.distribution.BirthDeathMigrationDistribution" tree="@Tree" conditionOnSurvival="true" parallelize="false">
                    <parameterization id="param" spec="bdmmprime.parameterization.CanonicalParameterization">
                        <processLength idref="origin"/>
                        <typeSet id="typeSet" spec="bdmmprime.parameterization.TypeSet" value="$type_set_str"/>
                        <birthRate id="brSP" spec="bdmmprime.parameterization.SkylineVectorParameter" typeSet="@typeSet" timesAreAges="true" processLength="@origin">
                            $ct_xml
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
                <distribution id="KappaPrior" spec="Prior" x="@kappa">
                    <LogNormal id="LN_kappa" spec="LogNormalDistributionModel" M="$(log(kappa_med))" S="$kappa_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="RatePrior" spec="Prior" x="@clockRate">
                    <LogNormal id="LN_rate" spec="LogNormalDistributionModel" M="$(log(rate_med))" S="$rate_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="BirthPrior" spec="Prior" x="@birthRate">
                    <LogNormal id="LN_birth" spec="LogNormalDistributionModel" M="$(log(lam_med))" S="$lam_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
                <distribution id="MigPrior" spec="Prior" x="@migRate">
                    <LogNormal id="LN_mig" spec="LogNormalDistributionModel" M="$(log(mig_med))" S="$mig_sd" meanInRealSpace="false" name="distr"/>
                </distribution>
$orig_prior_xml
            </distribution>
            <distribution id="likelihood" spec="CompoundDistribution">
                <distribution id="treeLik" spec="TreeLikelihood" useAmbiguities="true" data="@aln" tree="@Tree">
                    <siteModel id="SiteModel" spec="SiteModel">
                        <substModel id="hky" spec="HKY" kappa="@kappa">
                            <frequencies id="freqs" spec="Frequencies" frequencies="$freqs_str"/>
                        </substModel>
                    </siteModel>
                    <branchRateModel id="Clock" spec="StrictClockModel" clock.rate="@clockRate"/>
                </distribution>
            </distribution>
        </distribution>
        <operator id="KappaScaler" spec="kernel.BactrianScaleOperator" parameter="@kappa" scaleFactor="0.5" weight="2.0"/>
        <operator id="RateScaler" spec="kernel.BactrianScaleOperator" parameter="@clockRate" scaleFactor="0.75" weight="3.0"/>
        <operator id="UpDown" spec="kernel.BactrianUpDownOperator" scaleFactor="0.75" weight="3.0">
            <up idref="clockRate"/>
            <down idref="Tree"/>
        </operator>
        <operator id="RootScaler" spec="kernel.BactrianScaleOperator" rootOnly="true" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="TreeScaler" spec="kernel.BactrianScaleOperator" scaleFactor="0.75" tree="@Tree" weight="3.0"/>
        <operator id="NodeOp" spec="kernel.BactrianNodeOperator" tree="@Tree" weight="30.0"/>
        <operator id="BirthScaler" spec="kernel.BactrianScaleOperator" parameter="@birthRate" scaleFactor="0.75" weight="5.0"/>
        <operator id="MigScaler" spec="kernel.BactrianScaleOperator" parameter="@migRate" scaleFactor="0.75" weight="4.0"/>
$orig_op_xml
$topo_ops
        <logger id="tracelog" spec="Logger" fileName="$log_path" logEvery="$log_every" model="@posterior">
            <log idref="posterior"/>
            <log idref="likelihood"/>
            <log idref="prior"/>
            <log idref="BDMM"/>
            <log idref="treeLik"/>
            <log id="TreeHeight" spec="beast.base.evolution.tree.TreeStatLogger" tree="@Tree"/>
            <log idref="clockRate"/>
            <log idref="kappa"/>
            <log idref="origin"/>
            <log idref="birthRate"/>
            <log idref="migRate"/>
        </logger>
    </run>
</beast>
"""
    write(xml_path, xml)
end

# ------------------------------------------------------------------------------
# Summarize traces uniformly
# ------------------------------------------------------------------------------

function summarize_traces(name::String, elapsed::Float64, n_states::Int, traces::Dict{String, Vector{Float64}}, key_order::Vector{String})
    esses = Float64[]
    means = Dict{String, Float64}()
    sds   = Dict{String, Float64}()
    for k in key_order
        v = traces[k]
        push!(esses, safe_ess(v))
        means[k] = mean(v)
        sds[k]   = std(v)
    end
    min_e = minimum(esses)
    med_e = median(esses)
    @printf("  %-34s | %6.2f s | %6d st (%6.0f/s) | Min ESS=%6.1f (%5.2f/s) | Med ESS=%6.1f (%5.2f/s)\n",
            name, elapsed, n_states, n_states / elapsed, min_e, min_e / elapsed, med_e, med_e / elapsed)
    return (engine = name, elapsed = elapsed, n_states = n_states,
            min_ess = min_e, med_ess = med_e,
            min_ess_s = min_e / elapsed, med_ess_s = med_e / elapsed,
            means = means, sds = sds)
end

function extract_pi_traces(post, param_map::Vector{Pair{String, Symbol}})
    out = Dict{String, Vector{Float64}}()
    out["TreeHeight"] = Float64[root_height(tr) for tr in post.trees[:tree]]
    out["treeLik"] = Float64.(post.loglikelihood)
    for (k, sym) in param_map
        out[k] = Float64.(post.params[sym])
    end
    return out
end

function main()
    t_all = time()
    all_rows = NamedTuple[]
    parity_rows = NamedTuple[]
    post_tables = String[]

    # ==========================================================================
    # BENCHMARK A1: Ugandan HIV-1 Subtype D (N=87, 1,257 bp, 2 demes: FC/GP)
    #               Mascot 3.0.7 vs PhyloInference IslandStructuredCoalescent
    # ==========================================================================
    println("=========================================================================")
    println("BENCHMARK A1: UGANDAN HIV-1 SUBTYPE D (N=87, 1,257 bp, FC/GP) — MASCOT")
    println("=========================================================================")
    ds_hiv = load_dataset("hiv1-uganda-fc-gp-subtype-d")
    tip_map_hiv = Dict(t.tip_id => t for t in ds_hiv.tips)
    tr_hiv = read_newick(ds_hiv.newick; rooted = true)
    tr_hiv.max_tip_date = Float64(ds_hiv.metadata["max_tip_year"])
    for i in 1:ntips(tr_hiv); tr_hiv.tip_dates[i] = tip_map_hiv[tr_hiv.tip_labels[i]].sample_year; end
    demes_hiv = sort(String.(ds_hiv.metadata["demes"])) # ["FC", "GP"]
    didx_hiv = Dict(d => i for (i, d) in enumerate(demes_hiv))
    ts_hiv = [didx_hiv[tip_map_hiv[nm].deme] for nm in tr_hiv.tip_labels]
    aln_hiv = read_fasta(ds_hiv.sequences_path)
    seqd_hiv = read_fasta_dict(ds_hiv.sequences_path)
    freqs_hiv = PhyloInference.empirical_frequencies(aln_hiv)

    # Initial parity check (chainLength=1)
    xml_hiv_p = joinpath(WORKDIR, "hiv_mascot_parity.xml")
    log_hiv_p = joinpath(WORKDIR, "hiv_mascot_parity.log")
    write_mascot_xml(xml_hiv_p, log_hiv_p, tr_hiv, seqd_hiv, freqs_hiv, demes_hiv, ts_hiv;
        chain_len = 1, log_every = 1, include_topology = false,
        kappa_init = 5.0, kappa_med = 5.0, kappa_sd = 0.5,
        rate_init = 2.0e-3, rate_med = 2.0e-3, rate_sd = 0.5,
        ne_init = [10.0, 40.0], ne_med = 15.0, ne_sd = 1.0,
        mig_init = [0.05, 0.05], mig_mean = 0.1)
    run_beast27(xml_hiv_p; seed = 101)
    b_p = parse_beast_first_row(log_hiv_p)

    function build_hiv_dag(; likelihood = :MASCOT)
        dag = @phylomodel begin
            kappa ~ LogNormal(log(5.0), 0.5)
            rate ~ LogNormal(log(2.0e-3), 0.5)
            ne1 ~ LogNormal(log(15.0), 1.0)
            ne2 ~ LogNormal(log(15.0), 1.0)
            m12 ~ Exponential(0.1)
            m21 ~ Exponential(0.1)
            tree ~ IslandStructuredCoalescentPrior(
                [ne1, ne2], [0.0 m12; m21 0.0];
                tip_states = ts_hiv, demes = demes_hiv,
                likelihood = likelihood, min_substeps = 2
            ) => copy(tr_hiv)
            seq ~ PhyloCTMC(tree, HKY85(kappa, freqs_hiv); clock = StrictClock(rate))
        end
        set_value!(dag, :kappa, 5.0); set_value!(dag, :rate, 2.0e-3)
        set_value!(dag, :ne1, 10.0); set_value!(dag, :ne2, 40.0)
        set_value!(dag, :m12, 0.05); set_value!(dag, :m21, 0.05)
        clamp!(dag, :seq, aln_hiv); evaluate!(dag; force_full = true)
        return dag
    end
    dag_hiv0 = build_hiv_dag()
    pi_tlik_hiv = loglikelihood(dag_hiv0)
    pi_sc_hiv = tree_logpdf(dag_hiv0.nodes[:tree].last_dist, dag_hiv0[:tree])
    @printf("  [Parity HIV-1 N=87] treeLik: BEAST=%.3f vs PI=%.3f (Δ=%.4f) | SC: Mascot=%.3f vs PI(:MASCOT)=%.3f (Δ=%.3f)\n",
            b_p["treeLik"], pi_tlik_hiv, b_p["treeLik"] - pi_tlik_hiv,
            b_p["Mascot"], pi_sc_hiv, b_p["Mascot"] - pi_sc_hiv)
    push!(parity_rows, (bench = "A1: HIV-1 D (N=87, Mascot)", beast_seq = b_p["treeLik"], pi_seq = pi_tlik_hiv,
                        beast_tree = b_p["Mascot"], pi_tree = pi_sc_hiv, note = "MASCOT Euler2 vs RK4"))

    # Run BEAST 2.7 Mascot (fixed topology, ~20s budget)
    xml_hiv_b = joinpath(WORKDIR, "hiv_mascot_fix.xml")
    log_hiv_b = joinpath(WORKDIR, "hiv_mascot_fix.log")
    write_mascot_xml(xml_hiv_b, log_hiv_b, tr_hiv, seqd_hiv, freqs_hiv, demes_hiv, ts_hiv;
        chain_len = 80_000, log_every = 40, include_topology = false,
        kappa_init = 5.0, kappa_med = 5.0, kappa_sd = 0.5,
        rate_init = 2.0e-3, rate_med = 2.0e-3, rate_sd = 0.5,
        ne_init = [10.0, 40.0], ne_med = 15.0, ne_sd = 1.0,
        mig_init = [0.05, 0.05], mig_mean = 0.1)
    t_hiv_b, _ = run_beast27(xml_hiv_b; seed = 101)
    cols_hiv_b, _ = read_beast_tsv(log_hiv_b; burnin_frac = 0.25)
    # Map Mascot column names
    ne_cols_hiv = sort(collect(filter(k -> startswith(k, "Ne."), keys(cols_hiv_b))))
    mig_cols_hiv = sort(collect(filter(k -> startswith(k, "mig."), keys(cols_hiv_b))))
    tr_b_hiv = Dict(
        "TreeHeight" => get_height_col(cols_hiv_b),
        "rate" => cols_hiv_b["clockRate"],
        "kappa" => cols_hiv_b["kappa"],
        "Ne1" => cols_hiv_b[ne_cols_hiv[1]],
        "Ne2" => cols_hiv_b[ne_cols_hiv[2]],
        "m12" => cols_hiv_b[mig_cols_hiv[1]],
        "m21" => cols_hiv_b[mig_cols_hiv[2]],
    )
    keys_hiv = ["TreeHeight", "rate", "kappa", "Ne1", "Ne2", "m12", "m21"]
    r_hiv_b = summarize_traces("BEAST 2.7 Mascot (fix-topo)", t_hiv_b, 80_000, tr_b_hiv, keys_hiv)
    push!(all_rows, merge((; bench = "A1: HIV-1 D (N=87)"), r_hiv_b))

    # Warmup JIT + Run PhyloInference.jl Preconditioned NUTS (fixed topology)
    dag_w = build_hiv_dag(); sample_mcmc(dag_w; n_iter = 4, burnin = 2, continuous_sampler = :NUTS, include_topology = false, rng = MersenneTwister(1))
    dag_hiv_n = build_hiv_dag()
    t_hiv_n = @elapsed post_hiv_n = sample_mcmc(
        dag_hiv_n; n_iter = 400, burnin = 100, thin = 1,
        continuous_sampler = :NUTS, include_topology = false,
        rng = MersenneTwister(101),
    )
    tr_n_hiv = extract_pi_traces(post_hiv_n, ["rate" => :rate, "kappa" => :kappa, "Ne1" => :ne1, "Ne2" => :ne2, "m12" => :m12, "m21" => :m21])
    r_hiv_n = summarize_traces("PhyloInference NUTS (fix-topo)", t_hiv_n, 400, tr_n_hiv, keys_hiv)
    push!(all_rows, merge((; bench = "A1: HIV-1 D (N=87)"), r_hiv_n))

    # Run PhyloInference.jl :MH (fixed topology)
    dag_w2 = build_hiv_dag(); sample_mcmc(dag_w2; n_iter = 10, burnin = 5, continuous_sampler = :MH, include_topology = false, rng = MersenneTwister(2))
    dag_hiv_m = build_hiv_dag()
    t_hiv_m = @elapsed post_hiv_m = sample_mcmc(
        dag_hiv_m; n_iter = 80_000, burnin = 20_000, thin = 40,
        continuous_sampler = :MH, include_topology = false,
        rng = MersenneTwister(101),
    )
    tr_m_hiv = extract_pi_traces(post_hiv_m, ["rate" => :rate, "kappa" => :kappa, "Ne1" => :ne1, "Ne2" => :ne2, "m12" => :m12, "m21" => :m21])
    r_hiv_m = summarize_traces("PhyloInference MH (fix-topo)", t_hiv_m, 80_000, tr_m_hiv, keys_hiv)
    push!(all_rows, merge((; bench = "A1: HIV-1 D (N=87)"), r_hiv_m))

    push!(post_tables, @sprintf("### A1. HIV-1 Subtype D Posterior Parity (N=87)\n| Param | BEAST 2.7 Mascot | PhyloInference NUTS | PhyloInference MH |\n|---|---|---|---|\n| `TreeHeight` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `rate` | %.3e ± %.1e | %.3e ± %.1e | %.3e ± %.1e |\n| `kappa` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Ne_FC` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Ne_GP` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n",
        r_hiv_b.means["TreeHeight"], r_hiv_b.sds["TreeHeight"], r_hiv_n.means["TreeHeight"], r_hiv_n.sds["TreeHeight"], r_hiv_m.means["TreeHeight"], r_hiv_m.sds["TreeHeight"],
        r_hiv_b.means["rate"], r_hiv_b.sds["rate"], r_hiv_n.means["rate"], r_hiv_n.sds["rate"], r_hiv_m.means["rate"], r_hiv_m.sds["rate"],
        r_hiv_b.means["kappa"], r_hiv_b.sds["kappa"], r_hiv_n.means["kappa"], r_hiv_n.sds["kappa"], r_hiv_m.means["kappa"], r_hiv_m.sds["kappa"],
        r_hiv_b.means["Ne1"], r_hiv_b.sds["Ne1"], r_hiv_n.means["Ne1"], r_hiv_n.sds["Ne1"], r_hiv_m.means["Ne1"], r_hiv_m.sds["Ne1"],
        r_hiv_b.means["Ne2"], r_hiv_b.sds["Ne2"], r_hiv_n.means["Ne2"], r_hiv_n.sds["Ne2"], r_hiv_m.means["Ne2"], r_hiv_m.sds["Ne2"]))

    # ==========================================================================
    # BENCHMARK A2: Ebola Makona 3-Country (N=100, 18,996 bp, GIN/LBR/SLE)
    #               Mascot 3.0.7 vs PhyloInference IslandStructuredCoalescent
    # ==========================================================================
    println("\n=========================================================================")
    println("BENCHMARK A2: EBOLA MAKONA 3-COUNTRY (N=100, 18,996 bp) — MASCOT")
    println("=========================================================================")
    ds_eb = load_dataset("ebola-makona-100-dudas2017")
    tip_map_eb = Dict(t.tip_id => t for t in ds_eb.tips)
    tr_eb = read_newick(ds_eb.newick; rooted = true)
    tr_eb.max_tip_date = Float64(ds_eb.metadata["max_tip_year"])
    for i in 1:ntips(tr_eb); tr_eb.tip_dates[i] = tip_map_eb[tr_eb.tip_labels[i]].sample_year; end
    demes_eb = sort(String.(ds_eb.metadata["demes"])) # ["GIN", "LBR", "SLE"]
    didx_eb = Dict(d => i for (i, d) in enumerate(demes_eb))
    ts_eb = [didx_eb[tip_map_eb[nm].deme] for nm in tr_eb.tip_labels]
    aln_eb = read_fasta(ds_eb.sequences_path)
    seqd_eb = read_fasta_dict(ds_eb.sequences_path)
    freqs_eb = PhyloInference.empirical_frequencies(aln_eb)

    xml_eb_p = joinpath(WORKDIR, "eb_mascot_parity.xml")
    log_eb_p = joinpath(WORKDIR, "eb_mascot_parity.log")
    write_mascot_xml(xml_eb_p, log_eb_p, tr_eb, seqd_eb, freqs_eb, demes_eb, ts_eb;
        chain_len = 1, log_every = 1, include_topology = false,
        kappa_init = 5.0, kappa_med = 5.0, kappa_sd = 0.5,
        rate_init = 1.1e-3, rate_med = 1.1e-3, rate_sd = 0.4,
        ne_init = [0.5, 0.5, 0.5], ne_med = 0.5, ne_sd = 1.0,
        mig_init = fill(0.3, 6), mig_mean = 0.5)
    run_beast27(xml_eb_p; seed = 101)
    b_ep = parse_beast_first_row(log_eb_p)

    function build_eb_sc_dag(; likelihood = :MASCOT)
        dag = @phylomodel begin
            kappa ~ LogNormal(log(5.0), 0.5)
            rate ~ LogNormal(log(1.1e-3), 0.4)
            ne1 ~ LogNormal(log(0.5), 1.0)
            ne2 ~ LogNormal(log(0.5), 1.0)
            ne3 ~ LogNormal(log(0.5), 1.0)
            m12 ~ Exponential(0.5); m13 ~ Exponential(0.5)
            m21 ~ Exponential(0.5); m23 ~ Exponential(0.5)
            m31 ~ Exponential(0.5); m32 ~ Exponential(0.5)
            tree ~ IslandStructuredCoalescentPrior(
                [ne1, ne2, ne3], [0.0 m12 m13; m21 0.0 m23; m31 m32 0.0];
                tip_states = ts_eb, demes = demes_eb,
                likelihood = likelihood, min_substeps = 2
            ) => copy(tr_eb)
            seq ~ PhyloCTMC(tree, HKY85(kappa, freqs_eb); clock = StrictClock(rate))
        end
        set_value!(dag, :kappa, 5.0); set_value!(dag, :rate, 1.1e-3)
        set_value!(dag, :ne1, 0.5); set_value!(dag, :ne2, 0.5); set_value!(dag, :ne3, 0.5)
        for s in (:m12, :m13, :m21, :m23, :m31, :m32); set_value!(dag, s, 0.3); end
        clamp!(dag, :seq, aln_eb); evaluate!(dag; force_full = true)
        return dag
    end
    dag_eb0 = build_eb_sc_dag()
    pi_tlik_eb = loglikelihood(dag_eb0)
    pi_sc_eb = tree_logpdf(dag_eb0.nodes[:tree].last_dist, dag_eb0[:tree])
    @printf("  [Parity Ebola N=100] treeLik: BEAST=%.3f vs PI=%.3f (Δ=%.4f) | SC: Mascot=%.3f vs PI(:MASCOT)=%.3f (Δ=%.3f)\n",
            b_ep["treeLik"], pi_tlik_eb, b_ep["treeLik"] - pi_tlik_eb,
            b_ep["Mascot"], pi_sc_eb, b_ep["Mascot"] - pi_sc_eb)
    push!(parity_rows, (bench = "A2: Ebola 3-country (N=100, Mascot)", beast_seq = b_ep["treeLik"], pi_seq = pi_tlik_eb,
                        beast_tree = b_ep["Mascot"], pi_tree = pi_sc_eb, note = "MASCOT Euler2 vs RK4"))

    xml_eb_b = joinpath(WORKDIR, "eb_mascot_fix.xml")
    log_eb_b = joinpath(WORKDIR, "eb_mascot_fix.log")
    write_mascot_xml(xml_eb_b, log_eb_b, tr_eb, seqd_eb, freqs_eb, demes_eb, ts_eb;
        chain_len = 25_000, log_every = 20, include_topology = false,
        kappa_init = 5.0, kappa_med = 5.0, kappa_sd = 0.5,
        rate_init = 1.1e-3, rate_med = 1.1e-3, rate_sd = 0.4,
        ne_init = [0.5, 0.5, 0.5], ne_med = 0.5, ne_sd = 1.0,
        mig_init = fill(0.3, 6), mig_mean = 0.5)
    t_eb_b, _ = run_beast27(xml_eb_b; seed = 101)
    cols_eb_b, _ = read_beast_tsv(log_eb_b; burnin_frac = 0.25)
    ne_cols_eb = sort(collect(filter(k -> startswith(k, "Ne."), keys(cols_eb_b))))
    tr_b_eb = Dict(
        "TreeHeight" => get_height_col(cols_eb_b),
        "rate" => cols_eb_b["clockRate"],
        "kappa" => cols_eb_b["kappa"],
        "Ne_GIN" => cols_eb_b[ne_cols_eb[1]],
        "Ne_LBR" => cols_eb_b[ne_cols_eb[2]],
        "Ne_SLE" => cols_eb_b[ne_cols_eb[3]],
    )
    keys_eb_sc = ["TreeHeight", "rate", "kappa", "Ne_GIN", "Ne_LBR", "Ne_SLE"]
    r_eb_b = summarize_traces("BEAST 2.7 Mascot (fix-topo)", t_eb_b, 25_000, tr_b_eb, keys_eb_sc)
    push!(all_rows, merge((; bench = "A2: Ebola 3-country (N=100)"), r_eb_b))

    dag_eb_w = build_eb_sc_dag(); sample_mcmc(dag_eb_w; n_iter = 4, burnin = 2, continuous_sampler = :NUTS, include_topology = false, rng = MersenneTwister(11))
    dag_eb_n = build_eb_sc_dag()
    t_eb_n = @elapsed post_eb_n = sample_mcmc(
        dag_eb_n; n_iter = 400, burnin = 100, thin = 1,
        continuous_sampler = :NUTS, include_topology = false,
        rng = MersenneTwister(101),
    )
    tr_n_eb = extract_pi_traces(post_eb_n, ["rate" => :rate, "kappa" => :kappa, "Ne_GIN" => :ne1, "Ne_LBR" => :ne2, "Ne_SLE" => :ne3])
    r_eb_n = summarize_traces("PhyloInference NUTS (fix-topo)", t_eb_n, 400, tr_n_eb, keys_eb_sc)
    push!(all_rows, merge((; bench = "A2: Ebola 3-country (N=100)"), r_eb_n))

    dag_eb_m = build_eb_sc_dag()
    t_eb_m = @elapsed post_eb_m = sample_mcmc(
        dag_eb_m; n_iter = 8000, burnin = 2000, thin = 10,
        continuous_sampler = :MH, include_topology = false,
        rng = MersenneTwister(101),
    )
    tr_m_eb = extract_pi_traces(post_eb_m, ["rate" => :rate, "kappa" => :kappa, "Ne_GIN" => :ne1, "Ne_LBR" => :ne2, "Ne_SLE" => :ne3])
    r_eb_m = summarize_traces("PhyloInference MH (fix-topo)", t_eb_m, 8000, tr_m_eb, keys_eb_sc)
    push!(all_rows, merge((; bench = "A2: Ebola 3-country (N=100)"), r_eb_m))

    # ==========================================================================
    # BENCHMARK B1: Lassa Virus Spillover (N=72, 7,429 bp, human/rodent)
    #               BDMM-Prime 2.7.3 vs PhyloInference MTBDPrior (NUTS & MH)
    # ==========================================================================
    println("\n=========================================================================")
    println("BENCHMARK B1: LASSA VIRUS SPILLOVER (N=72, 7,429 bp) — BDMM-PRIME vs MTBD")
    println("=========================================================================")
    ds_la = load_dataset("lassa-mastomys-human-andersen2015")
    tip_map_la = Dict(t.tip_id => t for t in ds_la.tips)
    aln_la = read_fasta(ds_la.sequences_path)
    seqd_la = read_fasta_dict(ds_la.sequences_path)
    freqs_la = PhyloInference.empirical_frequencies(aln_la)
    ut_la = read_newick(ds_la.newick; rooted = false)
    tip_yrs_la = [tip_map_la[nm].sample_year for nm in ut_la.tip_labels]
    ws_la = warmstart_phylodynamics(ut_la, tip_yrs_la; method = :treedater, seq_length = nsites(aln_la))
    tr_la = ws_la.timetree
    rh_la = root_height(tr_la)
    demes_la = sort(String.(ds_la.metadata["demes"])) # ["human", "rodent"]
    didx_la = Dict(d => i for (i, d) in enumerate(demes_la))
    ts_la = [didx_la[tip_map_la[nm].deme] for nm in tr_la.tip_labels]

    orig_la_fixed = rh_la + 40.0
    mu_la = [0.09, 0.14]
    psi_la = [0.04, 0.015]
    comb_la = (ntips(tr_la) - 1) * log(2.0) - logfact(ntips(tr_la))

    xml_la_p = joinpath(WORKDIR, "la_bdmm_parity.xml")
    log_la_p = joinpath(WORKDIR, "la_bdmm_parity.log")
    write_bdmm_xml(xml_la_p, log_la_p, tr_la, seqd_la, freqs_la, demes_la, ts_la;
        chain_len = 1, log_every = 1, include_topology = false,
        kappa_init = 15.0, kappa_med = 10.0, kappa_sd = 0.8,
        rate_init = 1.0e-3, rate_med = 1.0e-3, rate_sd = 0.5,
        origin_init = orig_la_fixed, origin_fixed = true, origin_med = orig_la_fixed, origin_sd = 0.3,
        lam_init = [0.15, 0.22], lam_med = 0.2, lam_sd = 0.6,
        change_times = Float64[], mu_fixed = mu_la, psi_fixed = psi_la,
        mig_init = [0.02, 0.08], mig_med = 0.05, mig_sd = 0.8)
    run_beast27(xml_la_p; seed = 101)
    b_lp = parse_beast_first_row(log_la_p)

    function build_la_mtbd_dag()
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
    dag_la0 = build_la_mtbd_dag()
    pi_tlik_la = loglikelihood(dag_la0)
    pi_bd_la = tree_logpdf(dag_la0.nodes[:tree].last_dist, dag_la0[:tree])
    adj_diff_la = (b_lp["BDMM"] - pi_bd_la) - comb_la
    @printf("  [Parity Lassa N=72] treeLik: BEAST=%.3f vs PI=%.3f (Δ=%.4f) | BDMM: BEAST=%.3f vs PI+const=%.3f (Δ=%.2e)\n",
            b_lp["treeLik"], pi_tlik_la, b_lp["treeLik"] - pi_tlik_la,
            b_lp["BDMM"], pi_bd_la + comb_la, adj_diff_la)
    push!(parity_rows, (bench = "B1: Lassa (N=72, BDMM-Prime)", beast_seq = b_lp["treeLik"], pi_seq = pi_tlik_la,
                        beast_tree = b_lp["BDMM"], pi_tree = pi_bd_la + comb_la, note = @sprintf("exact Δ=%.2e (+log(2^71/72!))", adj_diff_la)))

    # BEAST 2.7 BDMM-Prime (fixed topology)
    xml_la_b = joinpath(WORKDIR, "la_bdmm_fix.xml")
    log_la_b = joinpath(WORKDIR, "la_bdmm_fix.log")
    write_bdmm_xml(xml_la_b, log_la_b, tr_la, seqd_la, freqs_la, demes_la, ts_la;
        chain_len = 25_000, log_every = 20, include_topology = false,
        kappa_init = 15.0, kappa_med = 10.0, kappa_sd = 0.8,
        rate_init = 1.0e-3, rate_med = 1.0e-3, rate_sd = 0.5,
        origin_init = orig_la_fixed, origin_fixed = true, origin_med = orig_la_fixed, origin_sd = 0.3,
        lam_init = [0.15, 0.22], lam_med = 0.2, lam_sd = 0.6,
        change_times = Float64[], mu_fixed = mu_la, psi_fixed = psi_la,
        mig_init = [0.02, 0.08], mig_med = 0.05, mig_sd = 0.8)
    t_la_b, _ = run_beast27(xml_la_b; seed = 101)
    cols_la_b, _ = read_beast_tsv(log_la_b; burnin_frac = 0.25)
    br_cols_la = sort(collect(filter(k -> startswith(k, "birthRate"), keys(cols_la_b))))
    mr_cols_la = sort(collect(filter(k -> startswith(k, "migRate"), keys(cols_la_b))))
    tr_b_la = Dict(
        "TreeHeight" => get_height_col(cols_la_b),
        "rate" => cols_la_b["clockRate"],
        "kappa" => cols_la_b["kappa"],
        "lam_H" => cols_la_b[br_cols_la[1]],
        "lam_R" => cols_la_b[br_cols_la[2]],
        "q_HR" => cols_la_b[mr_cols_la[1]],
        "q_RH" => cols_la_b[mr_cols_la[2]],
    )
    keys_la = ["TreeHeight", "rate", "kappa", "lam_H", "lam_R", "q_HR", "q_RH"]
    r_la_b = summarize_traces("BEAST 2.7 BDMM-Prime (fix-topo)", t_la_b, 25_000, tr_b_la, keys_la)
    push!(all_rows, merge((; bench = "B1: Lassa (N=72, MTBD)"), r_la_b))

    # PhyloInference.jl Preconditioned NUTS (fixed topology)
    dag_la_w = build_la_mtbd_dag(); sample_mcmc(dag_la_w; n_iter = 4, burnin = 2, continuous_sampler = :NUTS, include_topology = false, rng = MersenneTwister(3))
    dag_la_n = build_la_mtbd_dag()
    t_la_n = @elapsed post_la_n = sample_mcmc(
        dag_la_n; n_iter = 400, burnin = 100, thin = 1,
        continuous_sampler = :NUTS, include_topology = false,
        rng = MersenneTwister(101),
    )
    tr_n_la = extract_pi_traces(post_la_n, ["rate" => :rate, "kappa" => :kappa, "lam_H" => :lam_h, "lam_R" => :lam_r, "q_HR" => :q_hr, "q_RH" => :q_rh])
    r_la_n = summarize_traces("PhyloInference NUTS (fix-topo)", t_la_n, 400, tr_n_la, keys_la)
    push!(all_rows, merge((; bench = "B1: Lassa (N=72, MTBD)"), r_la_n))

    # PhyloInference.jl :MH (fixed topology)
    dag_la_mw = build_la_mtbd_dag(); sample_mcmc(dag_la_mw; n_iter = 10, burnin = 5, continuous_sampler = :MH, include_topology = false, rng = MersenneTwister(4))
    dag_la_m = build_la_mtbd_dag()
    t_la_m = @elapsed post_la_m = sample_mcmc(
        dag_la_m; n_iter = 25_000, burnin = 6_250, thin = 20,
        continuous_sampler = :MH, include_topology = false,
        rng = MersenneTwister(101),
    )
    tr_m_la = extract_pi_traces(post_la_m, ["rate" => :rate, "kappa" => :kappa, "lam_H" => :lam_h, "lam_R" => :lam_r, "q_HR" => :q_hr, "q_RH" => :q_rh])
    r_la_m = summarize_traces("PhyloInference MH (fix-topo)", t_la_m, 25_000, tr_m_la, keys_la)
    push!(all_rows, merge((; bench = "B1: Lassa (N=72, MTBD)"), r_la_m))

    push!(post_tables, @sprintf("### B1. Lassa Virus MTBD Posterior Parity (N=72)\n| Param | BEAST 2.7 BDMM-Prime | PhyloInference NUTS | PhyloInference MH |\n|---|---|---|---|\n| `TreeHeight` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `rate` | %.3e ± %.1e | %.3e ± %.1e | %.3e ± %.1e |\n| `kappa` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `λ_H` | %.3f ± %.3f | %.3f ± %.3f | %.3f ± %.3f |\n| `λ_R` | %.3f ± %.3f | %.3f ± %.3f | %.3f ± %.3f |\n",
        r_la_b.means["TreeHeight"], r_la_b.sds["TreeHeight"], r_la_n.means["TreeHeight"], r_la_n.sds["TreeHeight"], r_la_m.means["TreeHeight"], r_la_m.sds["TreeHeight"],
        r_la_b.means["rate"], r_la_b.sds["rate"], r_la_n.means["rate"], r_la_n.sds["rate"], r_la_m.means["rate"], r_la_m.sds["rate"],
        r_la_b.means["kappa"], r_la_b.sds["kappa"], r_la_n.means["kappa"], r_la_n.sds["kappa"], r_la_m.means["kappa"], r_la_m.sds["kappa"],
        r_la_b.means["lam_H"], r_la_b.sds["lam_H"], r_la_n.means["lam_H"], r_la_n.sds["lam_H"], r_la_m.means["lam_H"], r_la_m.sds["lam_H"],
        r_la_b.means["lam_R"], r_la_b.sds["lam_R"], r_la_n.means["lam_R"], r_la_n.sds["lam_R"], r_la_m.means["lam_R"], r_la_m.sds["lam_R"]))

    # ==========================================================================
    # BENCHMARK B2: Ebola Makona 3-Country 2-Epoch Skyline (N=100, 18,996 bp)
    #               BDMM-Prime 2.7.3 Skyline vs PhyloInference Skyline MTBDPrior
    # ==========================================================================
    println("\n=========================================================================")
    println("BENCHMARK B2: EBOLA MAKONA 3-COUNTRY 2-EPOCH SKYLINE (N=100) — BDMM-PRIME")
    println("=========================================================================")
    rh_eb = root_height(tr_eb)
    orig_eb_fixed = rh_eb + 0.35
    ct_eb = [0.75] # 0.75 yr before 2015.70 -> ~2014.95 (splits 2014 surge vs 2015 decline)
    mu_eb = [26.0, 26.0, 26.0] # ~14 day Ebola infectious period
    psi_eb = [0.5, 0.5, 0.5]
    comb_eb = (ntips(tr_eb) - 1) * log(2.0) - logfact(ntips(tr_eb))

    # 6 birth rates: [recent_GIN, recent_LBR, recent_SLE, early_GIN, early_LBR, early_SLE]
    lam_eb_init = [22.0, 22.0, 22.0, 34.0, 34.0, 34.0]
    mig_eb_init = fill(1.0, 6)

    xml_ebs_p = joinpath(WORKDIR, "eb_sky_parity.xml")
    log_ebs_p = joinpath(WORKDIR, "eb_sky_parity.log")
    write_bdmm_xml(xml_ebs_p, log_ebs_p, tr_eb, seqd_eb, freqs_eb, demes_eb, ts_eb;
        chain_len = 1, log_every = 1, include_topology = false,
        kappa_init = 5.0, kappa_med = 5.0, kappa_sd = 0.5,
        rate_init = 1.1e-3, rate_med = 1.1e-3, rate_sd = 0.4,
        origin_init = orig_eb_fixed, origin_fixed = true, origin_med = orig_eb_fixed, origin_sd = 0.3,
        lam_init = lam_eb_init, lam_med = 26.0, lam_sd = 0.4,
        change_times = ct_eb, mu_fixed = mu_eb, psi_fixed = psi_eb,
        mig_init = mig_eb_init, mig_med = 1.0, mig_sd = 0.8)
    run_beast27(xml_ebs_p; seed = 101)
    b_esp = parse_beast_first_row(log_ebs_p)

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
    dag_ebs0 = build_eb_sky_dag()
    pi_tlik_ebs = loglikelihood(dag_ebs0)
    pi_bd_ebs = tree_logpdf(dag_ebs0.nodes[:tree].last_dist, dag_ebs0[:tree])
    adj_diff_ebs = (b_esp["BDMM"] - pi_bd_ebs) - comb_eb
    @printf("  [Parity Ebola Skyline N=100] treeLik: BEAST=%.3f vs PI=%.3f (Δ=%.4f) | BDMM: BEAST=%.3f vs PI+const=%.3f (Δ=%.2e)\n",
            b_esp["treeLik"], pi_tlik_ebs, b_esp["treeLik"] - pi_tlik_ebs,
            b_esp["BDMM"], pi_bd_ebs + comb_eb, adj_diff_ebs)
    push!(parity_rows, (bench = "B2: Ebola Skyline (N=100, BDMM-Prime)", beast_seq = b_esp["treeLik"], pi_seq = pi_tlik_ebs,
                        beast_tree = b_esp["BDMM"], pi_tree = pi_bd_ebs + comb_eb, note = @sprintf("exact Δ=%.2e (+log(2^99/100!))", adj_diff_ebs)))

    xml_ebs_b = joinpath(WORKDIR, "eb_sky_fix.xml")
    log_ebs_b = joinpath(WORKDIR, "eb_sky_fix.log")
    write_bdmm_xml(xml_ebs_b, log_ebs_b, tr_eb, seqd_eb, freqs_eb, demes_eb, ts_eb;
        chain_len = 16_000, log_every = 10, include_topology = false,
        kappa_init = 5.0, kappa_med = 5.0, kappa_sd = 0.5,
        rate_init = 1.1e-3, rate_med = 1.1e-3, rate_sd = 0.4,
        origin_init = orig_eb_fixed, origin_fixed = true, origin_med = orig_eb_fixed, origin_sd = 0.3,
        lam_init = lam_eb_init, lam_med = 26.0, lam_sd = 0.4,
        change_times = ct_eb, mu_fixed = mu_eb, psi_fixed = psi_eb,
        mig_init = mig_eb_init, mig_med = 1.0, mig_sd = 0.8)
    t_ebs_b, _ = run_beast27(xml_ebs_b; seed = 101)
    cols_ebs_b, _ = read_beast_tsv(log_ebs_b; burnin_frac = 0.25)
    br_cols_eb = sort(collect(filter(k -> startswith(k, "birthRate"), keys(cols_ebs_b))))
    tr_b_ebs = Dict(
        "TreeHeight" => get_height_col(cols_ebs_b),
        "rate" => cols_ebs_b["clockRate"],
        "kappa" => cols_ebs_b["kappa"],
        "Re_2015_GIN" => cols_ebs_b[br_cols_eb[1]] ./ 26.5,
        "Re_2015_LBR" => cols_ebs_b[br_cols_eb[2]] ./ 26.5,
        "Re_2015_SLE" => cols_ebs_b[br_cols_eb[3]] ./ 26.5,
        "Re_2014_GIN" => cols_ebs_b[br_cols_eb[4]] ./ 26.5,
        "Re_2014_LBR" => cols_ebs_b[br_cols_eb[5]] ./ 26.5,
        "Re_2014_SLE" => cols_ebs_b[br_cols_eb[6]] ./ 26.5,
    )
    keys_ebs = ["TreeHeight", "rate", "kappa", "Re_2015_GIN", "Re_2015_LBR", "Re_2015_SLE", "Re_2014_GIN", "Re_2014_LBR", "Re_2014_SLE"]
    r_ebs_b = summarize_traces("BEAST 2.7 BDMM-Prime Skyline", t_ebs_b, 16_000, tr_b_ebs, keys_ebs)
    push!(all_rows, merge((; bench = "B2: Ebola Skyline (N=100)"), r_ebs_b))

    dag_ebs_w = build_eb_sky_dag(); sample_mcmc(dag_ebs_w; n_iter = 4, burnin = 2, continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = false, rng = MersenneTwister(5))
    dag_ebs_n = build_eb_sky_dag()
    t_ebs_n = @elapsed post_ebs_n = sample_mcmc(
        dag_ebs_n; n_iter = 320, burnin = 100, thin = 1,
        continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = false,
        rng = MersenneTwister(101),
    )
    tr_n_ebs = Dict(
        "TreeHeight" => Float64[root_height(tr) for tr in post_ebs_n.trees[:tree]],
        "rate" => Float64.(post_ebs_n.params[:rate]),
        "kappa" => Float64.(post_ebs_n.params[:kappa]),
        "Re_2015_GIN" => Float64.(post_ebs_n.params[:l1_g]) ./ 26.5,
        "Re_2015_LBR" => Float64.(post_ebs_n.params[:l1_l]) ./ 26.5,
        "Re_2015_SLE" => Float64.(post_ebs_n.params[:l1_s]) ./ 26.5,
        "Re_2014_GIN" => Float64.(post_ebs_n.params[:l2_g]) ./ 26.5,
        "Re_2014_LBR" => Float64.(post_ebs_n.params[:l2_l]) ./ 26.5,
        "Re_2014_SLE" => Float64.(post_ebs_n.params[:l2_s]) ./ 26.5,
    )
    r_ebs_n = summarize_traces("PhyloInference Skyline NUTS", t_ebs_n, 320, tr_n_ebs, keys_ebs)
    push!(all_rows, merge((; bench = "B2: Ebola Skyline (N=100)"), r_ebs_n))

    dag_ebs_mw = build_eb_sky_dag(); sample_mcmc(dag_ebs_mw; n_iter = 10, burnin = 5, continuous_sampler = :MH, include_topology = false, rng = MersenneTwister(6))
    dag_ebs_m = build_eb_sky_dag()
    t_ebs_m = @elapsed post_ebs_m = sample_mcmc(
        dag_ebs_m; n_iter = 16_000, burnin = 4_000, thin = 10,
        continuous_sampler = :MH, include_topology = false,
        rng = MersenneTwister(101),
    )
    tr_m_ebs = Dict(
        "TreeHeight" => Float64[root_height(tr) for tr in post_ebs_m.trees[:tree]],
        "rate" => Float64.(post_ebs_m.params[:rate]),
        "kappa" => Float64.(post_ebs_m.params[:kappa]),
        "Re_2015_GIN" => Float64.(post_ebs_m.params[:l1_g]) ./ 26.5,
        "Re_2015_LBR" => Float64.(post_ebs_m.params[:l1_l]) ./ 26.5,
        "Re_2015_SLE" => Float64.(post_ebs_m.params[:l1_s]) ./ 26.5,
        "Re_2014_GIN" => Float64.(post_ebs_m.params[:l2_g]) ./ 26.5,
        "Re_2014_LBR" => Float64.(post_ebs_m.params[:l2_l]) ./ 26.5,
        "Re_2014_SLE" => Float64.(post_ebs_m.params[:l2_s]) ./ 26.5,
    )
    r_ebs_m = summarize_traces("PhyloInference Skyline MH", t_ebs_m, 16_000, tr_m_ebs, keys_ebs)
    push!(all_rows, merge((; bench = "B2: Ebola Skyline (N=100)"), r_ebs_m))

    push!(post_tables, @sprintf("### B2. Ebola Makona 2-Epoch Skyline Re(t) Posterior Parity (N=100)\n| Parameter | BEAST 2.7 BDMM-Prime | PhyloInference NUTS | PhyloInference MH |\n|---|---|---|---|\n| `Re (2014 surge) GIN` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re (2014 surge) LBR` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re (2014 surge) SLE` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re (2015 decline) GIN` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re (2015 decline) LBR` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re (2015 decline) SLE` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n",
        r_ebs_b.means["Re_2014_GIN"], r_ebs_b.sds["Re_2014_GIN"], r_ebs_n.means["Re_2014_GIN"], r_ebs_n.sds["Re_2014_GIN"], r_ebs_m.means["Re_2014_GIN"], r_ebs_m.sds["Re_2014_GIN"],
        r_ebs_b.means["Re_2014_LBR"], r_ebs_b.sds["Re_2014_LBR"], r_ebs_n.means["Re_2014_LBR"], r_ebs_n.sds["Re_2014_LBR"], r_ebs_m.means["Re_2014_LBR"], r_ebs_m.sds["Re_2014_LBR"],
        r_ebs_b.means["Re_2014_SLE"], r_ebs_b.sds["Re_2014_SLE"], r_ebs_n.means["Re_2014_SLE"], r_ebs_n.sds["Re_2014_SLE"], r_ebs_m.means["Re_2014_SLE"], r_ebs_m.sds["Re_2014_SLE"],
        r_ebs_b.means["Re_2015_GIN"], r_ebs_b.sds["Re_2015_GIN"], r_ebs_n.means["Re_2015_GIN"], r_ebs_n.sds["Re_2015_GIN"], r_ebs_m.means["Re_2015_GIN"], r_ebs_m.sds["Re_2015_GIN"],
        r_ebs_b.means["Re_2015_LBR"], r_ebs_b.sds["Re_2015_LBR"], r_ebs_n.means["Re_2015_LBR"], r_ebs_n.sds["Re_2015_LBR"], r_ebs_m.means["Re_2015_LBR"], r_ebs_m.sds["Re_2015_LBR"],
        r_ebs_b.means["Re_2015_SLE"], r_ebs_b.sds["Re_2015_SLE"], r_ebs_n.means["Re_2015_SLE"], r_ebs_n.sds["Re_2015_SLE"], r_ebs_m.means["Re_2015_SLE"], r_ebs_m.sds["Re_2015_SLE"]))

    # --------------------------------------------------------------------------
    # Write Markdown + CSV reports
    # --------------------------------------------------------------------------
    md = String[
        "# Head-to-Head Empirical Phylodynamics Benchmarks vs. BEAST 2.7 (`Mascot 3.0.7` & `BDMM-Prime 2.7.3`)",
        "",
        "Single-threaded Apple Silicon comparison using identical empirical alignments, starting dated trees, substitution models (`HKY85 + StrictClock`), and priors across `PhyloInference.jl` + `Phylodynamics.jl` and BEAST 2.7.7.",
        "",
        "## 1. Exact Initial Log-Likelihood & Tree-Prior Parity",
        "",
        "| Benchmark | BEAST 2 `treeLik` | `PhyloInference` `treeLik` | BEAST 2 Tree Prior | `PhyloInference` Tree Prior | Note |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for p in parity_rows
        push!(md, @sprintf("| %s | %.3f | %.3f | %.3f | %.3f | %s |",
                           p.bench, p.beast_seq, p.pi_seq, p.beast_tree, p.pi_tree, p.note))
    end
    append!(md, [
        "",
        "## 2. Sampling Efficiency (Wall-Clock Time, Bulk ESS & ESS/s)",
        "",
        "| Benchmark | Engine | Wall (s) | States | Min ESS | Med ESS | Min ESS/s | Med ESS/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in all_rows
        push!(md, @sprintf("| %s | %s | %.2f | %d | %.1f | %.1f | **%.2f** | **%.2f** |",
                           r.bench, r.engine, r.elapsed, r.n_states, r.min_ess, r.med_ess, r.min_ess_s, r.med_ess_s))
    end
    push!(md, "")
    push!(md, "## 3. Posterior Mean ± SD Cross-Checks")
    push!(md, "")
    append!(md, post_tables)
    push!(md, @sprintf("\n_Total benchmark runtime: %.1f s_", time() - t_all))
    write(RESULTS_MD, join(md, "\n") * "\n")

    csv = String["benchmark,engine,wall_s,states,min_ess,med_ess,min_ess_per_s,med_ess_per_s"]
    for r in all_rows
        push!(csv, @sprintf("\"%s\",\"%s\",%.3f,%d,%.2f,%.2f,%.4f,%.4f",
                            r.bench, r.engine, r.elapsed, r.n_states, r.min_ess, r.med_ess, r.min_ess_s, r.med_ess_s))
    end
    write(RESULTS_CSV, join(csv, "\n") * "\n")
    println("\nSaved head-to-head results to:\n  ", RESULTS_MD, "\n  ", RESULTS_CSV)
end

main()
