#!/usr/bin/env julia
# ==============================================================================
# Full Joint Topology + Heights + Phylodynamics Benchmarks:
#   PhyloInference.jl + Phylodynamics.jl  vs.  BEAST 2.7.7 (Mascot 3.0.7 & BDMM-Prime 2.7.3)
#
# Full tree-space exploration (topology + internal node heights + clock + HKY85
# + structured phylodynamics) across three real viral outbreak datasets:
#   J1. Ugandan HIV-1 Subtype D (N=87, 1,257 bp, 2 demes: FC/GP) — Mascot
#   J2. Lassa Virus Spillover (N=72, 7,429 bp, 2 demes: human/rodent) — BDMM-Prime
#   J3. Ebola Makona 3-Country 2-Epoch Skyline (N=100, 18,996 bp, GIN/LBR/SLE) — BDMM-Prime Skyline
#
# Tracks wall-clock ESS/s on continuous parameters, TreeHeight, TreeLength, and
# sequence log-likelihood (`treeLik`), plus posterior mean ± SD agreement and
# topology movement diagnostics (unique topologies & RF distance from start tree).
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

const RESULTS_MD  = joinpath(@__DIR__, "results_vs_beast2_joint_topology.md")
const RESULTS_CSV = joinpath(@__DIR__, "results_vs_beast2_joint_topology.csv")
const WORKDIR     = mktempdir(; prefix = "beast2_joint_topo_")

function read_fasta_dict(path::AbstractString)
    seqs = Dict{String, String}()
    cur_id = ""
    buf = IOBuffer()
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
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

function run_beast27(xml_path::AbstractString; seed::Int = 202)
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

function build_fasta_xml(tip_labels::Vector{String}, seq_dict::Dict{String,String})
    return join([
        "        <sequence id=\"seq_$(i)\" spec=\"Sequence\" taxon=\"$(lbl)\" totalcount=\"4\" value=\"$(seq_dict[lbl])\"/>"
        for (i, lbl) in enumerate(tip_labels)
    ], "\n")
end

function format_freqs(f::Vector{Float64})
    fn = f ./ sum(f)
    return join([@sprintf("%.8f", x) for x in fn], " ")
end

# Canonical rooted clade set (BitSet of descendant tip indices) for fast topology & RF metrics
function clade_set(tr::TimeTree)
    nt = ntips(tr)
    ntot = ntotal_nodes(tr)
    r = root_node(tr)
    order = Int[]
    stack = Int[r]
    while !isempty(stack)
        u = pop!(stack)
        push!(order, u)
        for c in tr.children[u]; push!(stack, c); end
    end
    desc = Vector{BitSet}(undef, ntot)
    clades = Set{BitSet}()
    for u in reverse(order)
        if u <= nt
            desc[u] = BitSet([u])
        else
            bs = BitSet()
            for c in tr.children[u]; union!(bs, desc[c]); end
            desc[u] = bs
            (u != r && length(bs) > 1 && length(bs) < nt) && push!(clades, bs)
        end
    end
    return clades
end

function topo_metrics(tr_start::TimeTree, trees::AbstractVector)
    c0 = clade_set(tr_start)
    uniq = Set{UInt64}()
    rf_sum = 0.0
    for tr in trees
        c = clade_set(tr)
        push!(uniq, hash(c))
        rf_sum += length(symdiff(c0, c))
    end
    return length(uniq), rf_sum / max(1, length(trees))
end

function tree_length_total(tr::TimeTree)::Float64
    r = root_node(tr)
    s = 0.0
    @inbounds for u in 1:ntotal_nodes(tr)
        u == r && continue
        s += tr.branch_length[u]
    end
    return s
end

function write_mascot_joint_xml(
    xml_path::AbstractString,
    log_path::AbstractString,
    tr::TimeTree,
    seq_dict::Dict{String,String},
    freqs::Vector{Float64},
    demes::Vector{String},
    tip_states::Vector{Int};
    chain_len::Int,
    log_every::Int,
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
        <operator id="SubtreeSlide" spec="kernel.BactrianSubtreeSlide" tree="@Tree" weight="15.0"/>
        <operator id="Narrow" spec="Exchange" tree="@Tree" weight="15.0"/>
        <operator id="Wide" spec="Exchange" isNarrow="false" tree="@Tree" weight="3.0"/>
        <operator id="WilsonBalding" spec="WilsonBalding" tree="@Tree" weight="3.0"/>
        <logger id="tracelog" spec="Logger" fileName="$log_path" logEvery="$log_every" model="@posterior">
            <log idref="posterior"/>
            <log idref="likelihood"/>
            <log idref="prior"/>
            <log idref="Mascot"/>
            <log idref="treeLik"/>
            <log id="TreeStats" spec="beast.base.evolution.tree.TreeStatLogger" tree="@Tree"/>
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

function write_bdmm_joint_xml(
    xml_path::AbstractString,
    log_path::AbstractString,
    tr::TimeTree,
    seq_dict::Dict{String,String},
    freqs::Vector{Float64},
    demes::Vector{String},
    tip_states::Vector{Int};
    chain_len::Int,
    log_every::Int,
    kappa_init::Float64, kappa_med::Float64, kappa_sd::Float64,
    rate_init::Float64,  rate_med::Float64,  rate_sd::Float64,
    origin_init::Float64,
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
        <operator id="SubtreeSlide" spec="kernel.BactrianSubtreeSlide" tree="@Tree" weight="15.0"/>
        <operator id="Narrow" spec="Exchange" tree="@Tree" weight="15.0"/>
        <operator id="Wide" spec="Exchange" isNarrow="false" tree="@Tree" weight="3.0"/>
        <operator id="WilsonBalding" spec="WilsonBalding" tree="@Tree" weight="3.0"/>
        <logger id="tracelog" spec="Logger" fileName="$log_path" logEvery="$log_every" model="@posterior">
            <log idref="posterior"/>
            <log idref="likelihood"/>
            <log idref="prior"/>
            <log idref="BDMM"/>
            <log idref="treeLik"/>
            <log id="TreeStats" spec="beast.base.evolution.tree.TreeStatLogger" tree="@Tree"/>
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

function summarize_joint(name::String, elapsed::Float64, n_states::Int, traces::Dict{String, Vector{Float64}}, key_order::Vector{String}; topo_note::String = "—")
    esses = Float64[]
    means = Dict{String, Float64}()
    sds   = Dict{String, Float64}()
    for k in key_order
        v = traces[k]
        push!(esses, safe_ess(v))
        means[k] = mean(v)
        sds[k]   = std(v)
    end
    min_ess = minimum(esses)
    med_ess = median(esses)
    tlik_ess = safe_ess(traces["treeLik"])
    tlen_ess = safe_ess(traces["TreeLength"])
    @printf("  %-34s | %6.2f s | %6d st (%6.0f/s) | Min ESS=%6.1f (%5.2f/s) | Med ESS=%6.1f (%5.2f/s) | TLik=%.2f/s | %s\n",
            name, elapsed, n_states, n_states / elapsed,
            min_ess, min_ess / elapsed, med_ess, med_ess / elapsed,
            tlik_ess / elapsed, topo_note)
    return (
        engine = name, elapsed = elapsed, n_states = n_states, states_per_s = n_states / elapsed,
        min_ess = min_ess, min_ess_s = min_ess / elapsed,
        med_ess = med_ess, med_ess_s = med_ess / elapsed,
        tlik_ess_s = tlik_ess / elapsed, tlen_ess_s = tlen_ess / elapsed,
        topo_note = topo_note, means = means, sds = sds,
    )
end

function main()
    all_rows = NamedTuple[]
    post_tables = String[]

    # ==========================================================================
    # J1: HIV-1 Subtype D (N=87, 1,257 bp) — JOINT TOPOLOGY + MASCOT
    # ==========================================================================
    println("=========================================================================")
    println("J1: UGANDAN HIV-1 SUBTYPE D (N=87, 1,257 bp) — JOINT TOPOLOGY + MASCOT")
    println("=========================================================================")
    ds_hiv = load_dataset("hiv1-uganda-fc-gp-subtype-d")
    tip_map_hiv = Dict(t.tip_id => t for t in ds_hiv.tips)
    tr_hiv = read_newick(ds_hiv.newick; rooted = true)
    tr_hiv.max_tip_date = Float64(ds_hiv.metadata["max_tip_year"])
    for i in 1:ntips(tr_hiv); tr_hiv.tip_dates[i] = tip_map_hiv[tr_hiv.tip_labels[i]].sample_year; end
    demes_hiv = sort(String.(ds_hiv.metadata["demes"]))
    didx_hiv = Dict(d => i for (i, d) in enumerate(demes_hiv))
    ts_hiv = [didx_hiv[tip_map_hiv[nm].deme] for nm in tr_hiv.tip_labels]
    aln_hiv = read_fasta(ds_hiv.sequences_path)
    seqd_hiv = read_fasta_dict(ds_hiv.sequences_path)
    freqs_hiv = PhyloInference.empirical_frequencies(aln_hiv)

    function build_hiv_dag()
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
                likelihood = :MASCOT, min_substeps = 2
            ) => copy(tr_hiv)
            seq ~ PhyloCTMC(tree, HKY85(kappa, freqs_hiv); clock = StrictClock(rate))
        end
        set_value!(dag, :kappa, 5.0); set_value!(dag, :rate, 2.0e-3)
        set_value!(dag, :ne1, 10.0); set_value!(dag, :ne2, 40.0)
        set_value!(dag, :m12, 0.05); set_value!(dag, :m21, 0.05)
        clamp!(dag, :seq, aln_hiv); evaluate!(dag; force_full = true)
        return dag
    end

    xml_j1 = joinpath(WORKDIR, "j1_hiv_mascot_joint.xml")
    log_j1 = joinpath(WORKDIR, "j1_hiv_mascot_joint.log")
    write_mascot_joint_xml(xml_j1, log_j1, tr_hiv, seqd_hiv, freqs_hiv, demes_hiv, ts_hiv;
        chain_len = 100_000, log_every = 50,
        kappa_init = 5.0, kappa_med = 5.0, kappa_sd = 0.5,
        rate_init = 2.0e-3, rate_med = 2.0e-3, rate_sd = 0.5,
        ne_init = [10.0, 40.0], ne_med = 15.0, ne_sd = 1.0,
        mig_init = [0.05, 0.05], mig_mean = 0.1)
    t_j1_b, _ = run_beast27(xml_j1; seed = 202)
    cols_j1_b, _ = read_beast_tsv(log_j1; burnin_frac = 0.25)
    ne_c1 = sort(collect(filter(k -> startswith(k, "Ne."), keys(cols_j1_b))))
    mig_c1 = sort(collect(filter(k -> startswith(k, "mig."), keys(cols_j1_b))))
    tr_j1_b = Dict(
        "TreeHeight" => cols_j1_b["Tree.height"],
        "TreeLength" => cols_j1_b["Tree.treeLength"],
        "treeLik" => cols_j1_b["treeLik"],
        "rate" => cols_j1_b["clockRate"],
        "kappa" => cols_j1_b["kappa"],
        "Ne1" => cols_j1_b[ne_c1[1]],
        "Ne2" => cols_j1_b[ne_c1[2]],
        "m12" => cols_j1_b[mig_c1[1]],
        "m21" => cols_j1_b[mig_c1[2]],
    )
    keys_j1 = ["TreeHeight", "TreeLength", "treeLik", "rate", "kappa", "Ne1", "Ne2", "m12", "m21"]
    r_j1_b = summarize_joint("BEAST 2.7 Mascot (joint-topo)", t_j1_b, 100_000, tr_j1_b, keys_j1)
    push!(all_rows, merge((; bench = "J1: HIV-1 D (N=87, Joint Topo)"), r_j1_b))

    # Warmup + PhyloInference :MH (joint-topo)
    sample_mcmc(build_hiv_dag(); n_iter = 20, burnin = 10, continuous_sampler = :MH, include_topology = true, rng = MersenneTwister(1))
    dag_j1_m = build_hiv_dag()
    t_j1_m = @elapsed post_j1_m = sample_mcmc(
        dag_j1_m; n_iter = 100_000, burnin = 25_000, thin = 50,
        continuous_sampler = :MH, include_topology = true, rng = MersenneTwister(202),
    )
    nt_m1, rf_m1 = topo_metrics(tr_hiv, post_j1_m.trees[:tree])
    tr_j1_m = Dict(
        "TreeHeight" => Float64[root_height(t) for t in post_j1_m.trees[:tree]],
        "TreeLength" => Float64[tree_length_total(t) for t in post_j1_m.trees[:tree]],
        "treeLik" => Float64.(post_j1_m.loglikelihood),
        "rate" => Float64.(post_j1_m.params[:rate]),
        "kappa" => Float64.(post_j1_m.params[:kappa]),
        "Ne1" => Float64.(post_j1_m.params[:ne1]),
        "Ne2" => Float64.(post_j1_m.params[:ne2]),
        "m12" => Float64.(post_j1_m.params[:m12]),
        "m21" => Float64.(post_j1_m.params[:m21]),
    )
    r_j1_m = summarize_joint("PhyloInference MH (joint-topo)", t_j1_m, 100_000, tr_j1_m, keys_j1;
                             topo_note = @sprintf("%d topos, RF=%.1f", nt_m1, rf_m1))
    push!(all_rows, merge((; bench = "J1: HIV-1 D (N=87, Joint Topo)"), r_j1_m))

    # Warmup + PhyloInference :NUTS + topology (joint-topo)
    sample_mcmc(build_hiv_dag(); n_iter = 10, burnin = 5, continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = true, rng = MersenneTwister(2))
    dag_j1_n = build_hiv_dag()
    t_j1_n = @elapsed post_j1_n = sample_mcmc(
        dag_j1_n; n_iter = 1200, burnin = 300, thin = 2,
        continuous_sampler = :NUTS, nuts_max_depth = 4, include_topology = true, rng = MersenneTwister(202),
    )
    nt_n1, rf_n1 = topo_metrics(tr_hiv, post_j1_n.trees[:tree])
    tr_j1_n = Dict(
        "TreeHeight" => Float64[root_height(t) for t in post_j1_n.trees[:tree]],
        "TreeLength" => Float64[tree_length_total(t) for t in post_j1_n.trees[:tree]],
        "treeLik" => Float64.(post_j1_n.loglikelihood),
        "rate" => Float64.(post_j1_n.params[:rate]),
        "kappa" => Float64.(post_j1_n.params[:kappa]),
        "Ne1" => Float64.(post_j1_n.params[:ne1]),
        "Ne2" => Float64.(post_j1_n.params[:ne2]),
        "m12" => Float64.(post_j1_n.params[:m12]),
        "m21" => Float64.(post_j1_n.params[:m21]),
    )
    r_j1_n = summarize_joint("PhyloInference NUTS+Topo", t_j1_n, 1200, tr_j1_n, keys_j1;
                             topo_note = @sprintf("%d topos, RF=%.1f", nt_n1, rf_n1))
    push!(all_rows, merge((; bench = "J1: HIV-1 D (N=87, Joint Topo)"), r_j1_n))

    push!(post_tables, @sprintf("### J1. HIV-1 D Joint-Topology Posterior Parity (N=87)\n| Param | BEAST 2.7 Mascot | PhyloInference MH | PhyloInference NUTS+Topo |\n|---|---|---|---|\n| `TreeHeight` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `TreeLength` | %.1f ± %.1f | %.1f ± %.1f | %.1f ± %.1f |\n| `treeLik` | %.1f ± %.1f | %.1f ± %.1f | %.1f ± %.1f |\n| `rate` | %.3e ± %.1e | %.3e ± %.1e | %.3e ± %.1e |\n| `Ne_FC` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n",
        r_j1_b.means["TreeHeight"], r_j1_b.sds["TreeHeight"], r_j1_m.means["TreeHeight"], r_j1_m.sds["TreeHeight"], r_j1_n.means["TreeHeight"], r_j1_n.sds["TreeHeight"],
        r_j1_b.means["TreeLength"], r_j1_b.sds["TreeLength"], r_j1_m.means["TreeLength"], r_j1_m.sds["TreeLength"], r_j1_n.means["TreeLength"], r_j1_n.sds["TreeLength"],
        r_j1_b.means["treeLik"], r_j1_b.sds["treeLik"], r_j1_m.means["treeLik"], r_j1_m.sds["treeLik"], r_j1_n.means["treeLik"], r_j1_n.sds["treeLik"],
        r_j1_b.means["rate"], r_j1_b.sds["rate"], r_j1_m.means["rate"], r_j1_m.sds["rate"], r_j1_n.means["rate"], r_j1_n.sds["rate"],
        r_j1_b.means["Ne1"], r_j1_b.sds["Ne1"], r_j1_m.means["Ne1"], r_j1_m.sds["Ne1"], r_j1_n.means["Ne1"], r_j1_n.sds["Ne1"]))

    # ==========================================================================
    # J2: Lassa Virus Spillover (N=72, 7,429 bp) — JOINT TOPOLOGY + BDMM-PRIME
    # ==========================================================================
    println("\n=========================================================================")
    println("J2: LASSA VIRUS SPILLOVER (N=72, 7,429 bp) — JOINT TOPOLOGY + BDMM-PRIME")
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

    xml_j2 = joinpath(WORKDIR, "j2_lassa_bdmm_joint.xml")
    log_j2 = joinpath(WORKDIR, "j2_lassa_bdmm_joint.log")
    write_bdmm_joint_xml(xml_j2, log_j2, tr_la, seqd_la, freqs_la, demes_la, ts_la;
        chain_len = 25_000, log_every = 20,
        kappa_init = 15.0, kappa_med = 10.0, kappa_sd = 0.8,
        rate_init = 1.0e-3, rate_med = 1.0e-3, rate_sd = 0.5,
        origin_init = orig_la_fixed,
        lam_init = [0.15, 0.22], lam_med = 0.2, lam_sd = 0.6,
        change_times = Float64[], mu_fixed = mu_la, psi_fixed = psi_la,
        mig_init = [0.02, 0.08], mig_med = 0.05, mig_sd = 0.8)
    t_j2_b, _ = run_beast27(xml_j2; seed = 202)
    cols_j2_b, _ = read_beast_tsv(log_j2; burnin_frac = 0.25)
    br_c2 = sort(collect(filter(k -> startswith(k, "birthRate"), keys(cols_j2_b))))
    mr_c2 = sort(collect(filter(k -> startswith(k, "migRate"), keys(cols_j2_b))))
    tr_j2_b = Dict(
        "TreeHeight" => cols_j2_b["Tree.height"],
        "TreeLength" => cols_j2_b["Tree.treeLength"],
        "treeLik" => cols_j2_b["treeLik"],
        "rate" => cols_j2_b["clockRate"],
        "kappa" => cols_j2_b["kappa"],
        "lam_H" => cols_j2_b[br_c2[1]],
        "lam_R" => cols_j2_b[br_c2[2]],
        "q_HR" => cols_j2_b[mr_c2[1]],
        "q_RH" => cols_j2_b[mr_c2[2]],
    )
    keys_j2 = ["TreeHeight", "TreeLength", "treeLik", "rate", "kappa", "lam_H", "lam_R", "q_HR", "q_RH"]
    r_j2_b = summarize_joint("BEAST 2.7 BDMM-Prime (joint-topo)", t_j2_b, 25_000, tr_j2_b, keys_j2)
    push!(all_rows, merge((; bench = "J2: Lassa (N=72, Joint Topo)"), r_j2_b))

    sample_mcmc(build_la_dag(); n_iter = 20, burnin = 10, continuous_sampler = :MH, include_topology = true, rng = MersenneTwister(3))
    dag_j2_m = build_la_dag()
    t_j2_m = @elapsed post_j2_m = sample_mcmc(
        dag_j2_m; n_iter = 25_000, burnin = 6_250, thin = 20,
        continuous_sampler = :MH, include_topology = true, rng = MersenneTwister(202),
    )
    nt_m2, rf_m2 = topo_metrics(tr_la, post_j2_m.trees[:tree])
    tr_j2_m = Dict(
        "TreeHeight" => Float64[root_height(t) for t in post_j2_m.trees[:tree]],
        "TreeLength" => Float64[tree_length_total(t) for t in post_j2_m.trees[:tree]],
        "treeLik" => Float64.(post_j2_m.loglikelihood),
        "rate" => Float64.(post_j2_m.params[:rate]),
        "kappa" => Float64.(post_j2_m.params[:kappa]),
        "lam_H" => Float64.(post_j2_m.params[:lam_h]),
        "lam_R" => Float64.(post_j2_m.params[:lam_r]),
        "q_HR" => Float64.(post_j2_m.params[:q_hr]),
        "q_RH" => Float64.(post_j2_m.params[:q_rh]),
    )
    r_j2_m = summarize_joint("PhyloInference MH (joint-topo)", t_j2_m, 25_000, tr_j2_m, keys_j2;
                             topo_note = @sprintf("%d topos, RF=%.1f", nt_m2, rf_m2))
    push!(all_rows, merge((; bench = "J2: Lassa (N=72, Joint Topo)"), r_j2_m))

    sample_mcmc(build_la_dag(); n_iter = 10, burnin = 5, continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(4))
    dag_j2_n = build_la_dag()
    t_j2_n = @elapsed post_j2_n = sample_mcmc(
        dag_j2_n; n_iter = 800, burnin = 200, thin = 2,
        continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(202),
    )
    nt_n2, rf_n2 = topo_metrics(tr_la, post_j2_n.trees[:tree])
    tr_j2_n = Dict(
        "TreeHeight" => Float64[root_height(t) for t in post_j2_n.trees[:tree]],
        "TreeLength" => Float64[tree_length_total(t) for t in post_j2_n.trees[:tree]],
        "treeLik" => Float64.(post_j2_n.loglikelihood),
        "rate" => Float64.(post_j2_n.params[:rate]),
        "kappa" => Float64.(post_j2_n.params[:kappa]),
        "lam_H" => Float64.(post_j2_n.params[:lam_h]),
        "lam_R" => Float64.(post_j2_n.params[:lam_r]),
        "q_HR" => Float64.(post_j2_n.params[:q_hr]),
        "q_RH" => Float64.(post_j2_n.params[:q_rh]),
    )
    r_j2_n = summarize_joint("PhyloInference NUTS+Topo", t_j2_n, 800, tr_j2_n, keys_j2;
                             topo_note = @sprintf("%d topos, RF=%.1f", nt_n2, rf_n2))
    push!(all_rows, merge((; bench = "J2: Lassa (N=72, Joint Topo)"), r_j2_n))

    push!(post_tables, @sprintf("### J2. Lassa MTBD Joint-Topology Posterior Parity (N=72)\n| Param | BEAST 2.7 BDMM-Prime | PhyloInference MH | PhyloInference NUTS+Topo |\n|---|---|---|---|\n| `TreeHeight` | %.1f ± %.1f | %.1f ± %.1f | %.1f ± %.1f |\n| `TreeLength` | %.1f ± %.1f | %.1f ± %.1f | %.1f ± %.1f |\n| `treeLik` | %.1f ± %.1f | %.1f ± %.1f | %.1f ± %.1f |\n| `λ_H` | %.3f ± %.3f | %.3f ± %.3f | %.3f ± %.3f |\n| `λ_R` | %.3f ± %.3f | %.3f ± %.3f | %.3f ± %.3f |\n",
        r_j2_b.means["TreeHeight"], r_j2_b.sds["TreeHeight"], r_j2_m.means["TreeHeight"], r_j2_m.sds["TreeHeight"], r_j2_n.means["TreeHeight"], r_j2_n.sds["TreeHeight"],
        r_j2_b.means["TreeLength"], r_j2_b.sds["TreeLength"], r_j2_m.means["TreeLength"], r_j2_m.sds["TreeLength"], r_j2_n.means["TreeLength"], r_j2_n.sds["TreeLength"],
        r_j2_b.means["treeLik"], r_j2_b.sds["treeLik"], r_j2_m.means["treeLik"], r_j2_m.sds["treeLik"], r_j2_n.means["treeLik"], r_j2_n.sds["treeLik"],
        r_j2_b.means["lam_H"], r_j2_b.sds["lam_H"], r_j2_m.means["lam_H"], r_j2_m.sds["lam_H"], r_j2_n.means["lam_H"], r_j2_n.sds["lam_H"],
        r_j2_b.means["lam_R"], r_j2_b.sds["lam_R"], r_j2_m.means["lam_R"], r_j2_m.sds["lam_R"], r_j2_n.means["lam_R"], r_j2_n.sds["lam_R"]))

    # ==========================================================================
    # J3: Ebola Makona 3-Country 2-Epoch Skyline (N=100) — JOINT TOPOLOGY + SKYLINE
    # ==========================================================================
    println("\n=========================================================================")
    println("J3: EBOLA MAKONA 3-COUNTRY 2-EPOCH SKYLINE (N=100) — JOINT TOPOLOGY")
    println("=========================================================================")
    ds_eb = load_dataset("ebola-makona-100-dudas2017")
    tip_map_eb = Dict(t.tip_id => t for t in ds_eb.tips)
    tr_eb = read_newick(ds_eb.newick; rooted = true)
    tr_eb.max_tip_date = Float64(ds_eb.metadata["max_tip_year"])
    for i in 1:ntips(tr_eb); tr_eb.tip_dates[i] = tip_map_eb[tr_eb.tip_labels[i]].sample_year; end
    demes_eb = sort(String.(ds_eb.metadata["demes"]))
    didx_eb = Dict(d => i for (i, d) in enumerate(demes_eb))
    ts_eb = [didx_eb[tip_map_eb[nm].deme] for nm in tr_eb.tip_labels]
    aln_eb = read_fasta(ds_eb.sequences_path)
    seqd_eb = read_fasta_dict(ds_eb.sequences_path)
    freqs_eb = PhyloInference.empirical_frequencies(aln_eb)

    orig_eb_fixed = root_height(tr_eb) + 0.35
    ct_eb = [0.75]
    mu_eb = [26.0, 26.0, 26.0]; psi_eb = [0.5, 0.5, 0.5]
    lam_eb_init = [22.0, 22.0, 22.0, 34.0, 34.0, 34.0]
    mig_eb_init = fill(1.0, 6)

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

    xml_j3 = joinpath(WORKDIR, "j3_ebola_sky_joint.xml")
    log_j3 = joinpath(WORKDIR, "j3_ebola_sky_joint.log")
    write_bdmm_joint_xml(xml_j3, log_j3, tr_eb, seqd_eb, freqs_eb, demes_eb, ts_eb;
        chain_len = 20_000, log_every = 20,
        kappa_init = 5.0, kappa_med = 5.0, kappa_sd = 0.5,
        rate_init = 1.1e-3, rate_med = 1.1e-3, rate_sd = 0.4,
        origin_init = orig_eb_fixed,
        lam_init = lam_eb_init, lam_med = 26.0, lam_sd = 0.4,
        change_times = ct_eb, mu_fixed = mu_eb, psi_fixed = psi_eb,
        mig_init = mig_eb_init, mig_med = 1.0, mig_sd = 0.8)
    t_j3_b, _ = run_beast27(xml_j3; seed = 202)
    cols_j3_b, _ = read_beast_tsv(log_j3; burnin_frac = 0.25)
    br_c3 = sort(collect(filter(k -> startswith(k, "birthRate"), keys(cols_j3_b))))
    tr_j3_b = Dict(
        "TreeHeight" => cols_j3_b["Tree.height"],
        "TreeLength" => cols_j3_b["Tree.treeLength"],
        "treeLik" => cols_j3_b["treeLik"],
        "rate" => cols_j3_b["clockRate"],
        "kappa" => cols_j3_b["kappa"],
        "Re_2015_GIN" => cols_j3_b[br_c3[1]] ./ 26.5,
        "Re_2015_LBR" => cols_j3_b[br_c3[2]] ./ 26.5,
        "Re_2015_SLE" => cols_j3_b[br_c3[3]] ./ 26.5,
        "Re_2014_GIN" => cols_j3_b[br_c3[4]] ./ 26.5,
        "Re_2014_LBR" => cols_j3_b[br_c3[5]] ./ 26.5,
        "Re_2014_SLE" => cols_j3_b[br_c3[6]] ./ 26.5,
    )
    keys_j3 = ["TreeHeight", "TreeLength", "treeLik", "rate", "kappa",
               "Re_2015_GIN", "Re_2015_LBR", "Re_2015_SLE", "Re_2014_GIN", "Re_2014_LBR", "Re_2014_SLE"]
    r_j3_b = summarize_joint("BEAST 2.7 BDMM-Prime Skyline", t_j3_b, 20_000, tr_j3_b, keys_j3)
    push!(all_rows, merge((; bench = "J3: Ebola Skyline (N=100, Joint Topo)"), r_j3_b))

    sample_mcmc(build_eb_sky_dag(); n_iter = 20, burnin = 10, continuous_sampler = :MH, include_topology = true, rng = MersenneTwister(5))
    dag_j3_m = build_eb_sky_dag()
    t_j3_m = @elapsed post_j3_m = sample_mcmc(
        dag_j3_m; n_iter = 20_000, burnin = 5_000, thin = 20,
        continuous_sampler = :MH, include_topology = true, rng = MersenneTwister(202),
    )
    nt_m3, rf_m3 = topo_metrics(tr_eb, post_j3_m.trees[:tree])
    tr_j3_m = Dict(
        "TreeHeight" => Float64[root_height(t) for t in post_j3_m.trees[:tree]],
        "TreeLength" => Float64[tree_length_total(t) for t in post_j3_m.trees[:tree]],
        "treeLik" => Float64.(post_j3_m.loglikelihood),
        "rate" => Float64.(post_j3_m.params[:rate]),
        "kappa" => Float64.(post_j3_m.params[:kappa]),
        "Re_2015_GIN" => Float64.(post_j3_m.params[:l1_g]) ./ 26.5,
        "Re_2015_LBR" => Float64.(post_j3_m.params[:l1_l]) ./ 26.5,
        "Re_2015_SLE" => Float64.(post_j3_m.params[:l1_s]) ./ 26.5,
        "Re_2014_GIN" => Float64.(post_j3_m.params[:l2_g]) ./ 26.5,
        "Re_2014_LBR" => Float64.(post_j3_m.params[:l2_l]) ./ 26.5,
        "Re_2014_SLE" => Float64.(post_j3_m.params[:l2_s]) ./ 26.5,
    )
    r_j3_m = summarize_joint("PhyloInference Skyline MH", t_j3_m, 20_000, tr_j3_m, keys_j3;
                             topo_note = @sprintf("%d topos, RF=%.1f", nt_m3, rf_m3))
    push!(all_rows, merge((; bench = "J3: Ebola Skyline (N=100, Joint Topo)"), r_j3_m))

    sample_mcmc(build_eb_sky_dag(); n_iter = 10, burnin = 5, continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(6))
    dag_j3_n = build_eb_sky_dag()
    t_j3_n = @elapsed post_j3_n = sample_mcmc(
        dag_j3_n; n_iter = 1000, burnin = 250, thin = 2,
        continuous_sampler = :NUTS, nuts_max_depth = 3, include_topology = true, rng = MersenneTwister(202),
    )
    nt_n3, rf_n3 = topo_metrics(tr_eb, post_j3_n.trees[:tree])
    tr_j3_n = Dict(
        "TreeHeight" => Float64[root_height(t) for t in post_j3_n.trees[:tree]],
        "TreeLength" => Float64[tree_length_total(t) for t in post_j3_n.trees[:tree]],
        "treeLik" => Float64.(post_j3_n.loglikelihood),
        "rate" => Float64.(post_j3_n.params[:rate]),
        "kappa" => Float64.(post_j3_n.params[:kappa]),
        "Re_2015_GIN" => Float64.(post_j3_n.params[:l1_g]) ./ 26.5,
        "Re_2015_LBR" => Float64.(post_j3_n.params[:l1_l]) ./ 26.5,
        "Re_2015_SLE" => Float64.(post_j3_n.params[:l1_s]) ./ 26.5,
        "Re_2014_GIN" => Float64.(post_j3_n.params[:l2_g]) ./ 26.5,
        "Re_2014_LBR" => Float64.(post_j3_n.params[:l2_l]) ./ 26.5,
        "Re_2014_SLE" => Float64.(post_j3_n.params[:l2_s]) ./ 26.5,
    )
    r_j3_n = summarize_joint("PhyloInference Skyline NUTS+Topo", t_j3_n, 1000, tr_j3_n, keys_j3;
                             topo_note = @sprintf("%d topos, RF=%.1f", nt_n3, rf_n3))
    push!(all_rows, merge((; bench = "J3: Ebola Skyline (N=100, Joint Topo)"), r_j3_n))

    push!(post_tables, @sprintf("### J3. Ebola 3-Country 2-Epoch Skyline Joint-Topology Posterior Parity (N=100)\n| Param | BEAST 2.7 BDMM-Prime | PhyloInference MH | PhyloInference NUTS+Topo |\n|---|---|---|---|\n| `TreeHeight` | %.3f ± %.3f | %.3f ± %.3f | %.3f ± %.3f |\n| `TreeLength` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `treeLik` | %.1f ± %.1f | %.1f ± %.1f | %.1f ± %.1f |\n| `Re_2014_GIN` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re_2014_LBR` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re_2014_SLE` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re_2015_GIN` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re_2015_LBR` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n| `Re_2015_SLE` | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f |\n",
        r_j3_b.means["TreeHeight"], r_j3_b.sds["TreeHeight"], r_j3_m.means["TreeHeight"], r_j3_m.sds["TreeHeight"], r_j3_n.means["TreeHeight"], r_j3_n.sds["TreeHeight"],
        r_j3_b.means["TreeLength"], r_j3_b.sds["TreeLength"], r_j3_m.means["TreeLength"], r_j3_m.sds["TreeLength"], r_j3_n.means["TreeLength"], r_j3_n.sds["TreeLength"],
        r_j3_b.means["treeLik"], r_j3_b.sds["treeLik"], r_j3_m.means["treeLik"], r_j3_m.sds["treeLik"], r_j3_n.means["treeLik"], r_j3_n.sds["treeLik"],
        r_j3_b.means["Re_2014_GIN"], r_j3_b.sds["Re_2014_GIN"], r_j3_m.means["Re_2014_GIN"], r_j3_m.sds["Re_2014_GIN"], r_j3_n.means["Re_2014_GIN"], r_j3_n.sds["Re_2014_GIN"],
        r_j3_b.means["Re_2014_LBR"], r_j3_b.sds["Re_2014_LBR"], r_j3_m.means["Re_2014_LBR"], r_j3_m.sds["Re_2014_LBR"], r_j3_n.means["Re_2014_LBR"], r_j3_n.sds["Re_2014_LBR"],
        r_j3_b.means["Re_2014_SLE"], r_j3_b.sds["Re_2014_SLE"], r_j3_m.means["Re_2014_SLE"], r_j3_m.sds["Re_2014_SLE"], r_j3_n.means["Re_2014_SLE"], r_j3_n.sds["Re_2014_SLE"],
        r_j3_b.means["Re_2015_GIN"], r_j3_b.sds["Re_2015_GIN"], r_j3_m.means["Re_2015_GIN"], r_j3_m.sds["Re_2015_GIN"], r_j3_n.means["Re_2015_GIN"], r_j3_n.sds["Re_2015_GIN"],
        r_j3_b.means["Re_2015_LBR"], r_j3_b.sds["Re_2015_LBR"], r_j3_m.means["Re_2015_LBR"], r_j3_m.sds["Re_2015_LBR"], r_j3_n.means["Re_2015_LBR"], r_j3_n.sds["Re_2015_LBR"],
        r_j3_b.means["Re_2015_SLE"], r_j3_b.sds["Re_2015_SLE"], r_j3_m.means["Re_2015_SLE"], r_j3_m.sds["Re_2015_SLE"], r_j3_n.means["Re_2015_SLE"], r_j3_n.sds["Re_2015_SLE"]))

    # Save CSV
    open(RESULTS_CSV, "w") do io
        println(io, "benchmark,engine,wall_s,n_states,states_per_s,min_ess,min_ess_per_s,med_ess,med_ess_per_s,tlik_ess_per_s,tlen_ess_per_s,topo_exploration")
        for r in all_rows
            @printf(io, "\"%s\",\"%s\",%.3f,%d,%.1f,%.2f,%.3f,%.2f,%.3f,%.3f,%.3f,\"%s\"\n",
                    r.bench, r.engine, r.elapsed, r.n_states, r.states_per_s,
                    r.min_ess, r.min_ess_s, r.med_ess, r.med_ess_s, r.tlik_ess_s, r.tlen_ess_s, r.topo_note)
        end
    end

    # Save Markdown
    open(RESULTS_MD, "w") do io
        println(io, "# Head-to-Head Joint Topology + Phylodynamics Benchmarks: `PhyloInference.jl` + `Phylodynamics.jl` vs. BEAST 2.7.7 (`Mascot 3.0.7` & `BDMM-Prime 2.7.3`)\n")
        println(io, "Single-threaded (`JULIA_NUM_THREADS=1`, BEAST 2.7.7 + BEAGLE CPU, `parallelize=\"false\"`) full tree-space MCMC exploring topology, internal node heights, clock rate, HKY85 `kappa`, and multi-deme / Skyline phylodynamic rates simultaneously (25% burn-in discarded; bulk ESS via `MCMCDiagnosticTools.ess`).\n")
        println(io, "## Wall-Clock ESS/s Comparison\n")
        println(io, "| Benchmark | Engine | Wall (s) | States | States/s | Min ESS/s | Med ESS/s | `treeLik` ESS/s | `TreeLength` ESS/s | Topology Exploration |")
        println(io, "|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in all_rows
            @printf(io, "| %s | %s | %.2f | %d | %.0f | %.2f | %.2f | %.2f | %.2f | %s |\n",
                    r.bench, r.engine, r.elapsed, r.n_states, r.states_per_s,
                    r.min_ess_s, r.med_ess_s, r.tlik_ess_s, r.tlen_ess_s, r.topo_note)
        end
        println(io, "\n## Posterior Mean ± SD Parity Across Full Tree-Space Exploration\n")
        for tbl in post_tables
            println(io, tbl)
        end
    end
    println("\nSaved joint-topology results to:\n  $RESULTS_MD\n  $RESULTS_CSV")
end

main()
