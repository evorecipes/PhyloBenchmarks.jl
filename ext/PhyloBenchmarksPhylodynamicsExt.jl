module PhyloBenchmarksPhylodynamicsExt

using PhyloBenchmarks
using Phylodynamics

function PhyloBenchmarks.load_phylo_tree(id::AbstractString)
    return Phylodynamics.read_newick(Phylodynamics.PhyloTree, PhyloBenchmarks.load_newick(id; mgp = false))
end

function PhyloBenchmarks.load_dated_tree(id::AbstractString)
    ds = PhyloBenchmarks.load_dataset(id)
    get(ds.metadata, "tree_type", "dated") == "dated" ||
        throw(ArgumentError("Dataset \"$id\" has tree_type=\"$(ds.metadata["tree_type"])\". Date it first with `Phylodynamics.lsd_date` or `Phylodynamics.treedater_date`."))
    tr = Phylodynamics.read_newick(Phylodynamics.PhyloTree, ds.newick)
    tip_map = Dict(t.tip_id => t for t in ds.tips)
    demes = String.(ds.metadata["demes"])
    deme_idx = Dict(d => i for (i, d) in enumerate(demes))
    n = Phylodynamics.ntips(tr)
    m = length(demes)
    stimes = zeros(Float64, n)
    sstates = zeros(Float64, n, m)
    for (i, lbl) in enumerate(tr.tip_label)
        rec = tip_map[lbl]
        stimes[i] = rec.sample_time
        sstates[i, deme_idx[rec.deme]] = 1.0
    end
    return Phylodynamics.DatedTree(tr; sampleTimes = stimes, sampleStates = sstates, demes = demes)
end

function PhyloBenchmarks.load_mgp_tree(id::AbstractString)
    ds = PhyloBenchmarks.load_dataset(id)
    ds.mgp_newick === nothing &&
        throw(ArgumentError("Dataset \"$id\" does not bundle a tree_mgp.nwk file."))
    t0 = Float64(get(ds.metadata, "root_t", 0.0))
    return Phylodynamics.parse_mgp_newick(ds.mgp_newick; t0 = t0)
end

end # module PhyloBenchmarksPhylodynamicsExt
