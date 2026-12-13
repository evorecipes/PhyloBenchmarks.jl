"""
    PhyloBenchmarks

Standardized empirical phylodynamic benchmark datasets with full provenance,
SHA-256 integrity verification, and executable vignettes for the `evorecipes`
ecosystem (including `Phylodynamics.jl`).
"""
module PhyloBenchmarks

using Printf
using SHA
using TOML

export DatasetSummary, TipRecord, BenchmarkDataset
export datasets_dir, catalog_path, dataset_dir, dataset_path
export list_datasets, dataset_ids, dataset_info, provenance
export load_tips, load_newick, load_dataset
export verify_checksums, summarize_catalog
export load_phylo_tree, load_dated_tree, load_mgp_tree

"""
    DatasetSummary

Compact catalog entry for a standardized benchmark dataset.
"""
struct DatasetSummary
    id::String
    name::String
    pathogen::String
    category::String
    tree_type::String
    time_unit::String
    n_tips::Int
    n_demes::Int
    has_sequences::Bool
    source::String
end

function Base.show(io::IO, d::DatasetSummary)
    @printf(io, "DatasetSummary(%s | %s | %d tips, %d deme%s | %s)",
            d.id, d.category, d.n_tips, d.n_demes, d.n_demes == 1 ? "" : "s", d.tree_type)
end

"""
    TipRecord

Standardized tip metadata row parsed from `tips.csv`.
"""
struct TipRecord
    tip_id::String
    sample_time::Float64
    sample_year::Float64
    deme::String
    extra::Dict{String,String}
end

"""
    BenchmarkDataset

Loaded standardized phylodynamic benchmark dataset with Newick tree string,
parsed tip metadata, biological metadata (`dataset.toml`), and full provenance
(`provenance.toml`).
"""
struct BenchmarkDataset
    id::String
    dir::String
    newick::String
    mgp_newick::Union{Nothing,String}
    tips::Vector{TipRecord}
    metadata::Dict{String,Any}
    provenance::Dict{String,Any}
    sequences_path::Union{Nothing,String}
end

function Base.show(io::IO, ds::BenchmarkDataset)
    m = ds.metadata
    @printf(io, "BenchmarkDataset(%s: %s | %d tips, %d deme%s, tree_type=%s, time_unit=%s)",
            ds.id, get(m, "name", ds.id), length(ds.tips),
            get(m, "n_demes", 1), get(m, "n_demes", 1) == 1 ? "" : "s",
            get(m, "tree_type", "dated"), get(m, "time_unit", "years"))
end

"""
    datasets_dir() -> String

Return the absolute path to the `datasets/` directory bundled in `PhyloBenchmarks.jl`.
"""
datasets_dir()::String = normpath(joinpath(@__DIR__, "..", "datasets"))

"""
    catalog_path() -> String

Return the absolute path to `datasets/catalog.toml`.
"""
catalog_path()::String = joinpath(datasets_dir(), "catalog.toml")

"""
    dataset_dir(id::AbstractString) -> String

Return the absolute directory path for dataset `id`, throwing an `ArgumentError` if not found.
"""
function dataset_dir(id::AbstractString)::String
    d = joinpath(datasets_dir(), String(id))
    isdir(d) || throw(ArgumentError("Unknown benchmark dataset id: \"$id\". Call `dataset_ids()` to list available datasets."))
    return d
end

"""
    dataset_path(id::AbstractString, filename::AbstractString) -> String

Return the absolute path to `filename` inside dataset `id`.
"""
function dataset_path(id::AbstractString, filename::AbstractString)::String
    p = joinpath(dataset_dir(id), String(filename))
    isfile(p) || throw(ArgumentError("File \"$filename\" not found in dataset \"$id\"."))
    return p
end

"""
    list_datasets(; category=nothing, tree_type=nothing, min_demes=nothing,
                  has_sequences=nothing) -> Vector{DatasetSummary}

List standardized benchmark datasets from `datasets/catalog.toml`, with optional filters.
"""
function list_datasets(;
    category::Union{Nothing,AbstractString} = nothing,
    tree_type::Union{Nothing,AbstractString} = nothing,
    min_demes::Union{Nothing,Int} = nothing,
    has_sequences::Union{Nothing,Bool} = nothing,
)::Vector{DatasetSummary}
    raw = TOML.parsefile(catalog_path())
    out = DatasetSummary[]
    for row in get(raw, "datasets", Any[])
        ds = DatasetSummary(
            String(row["id"]),
            String(row["name"]),
            String(row["pathogen"]),
            String(row["category"]),
            String(row["tree_type"]),
            String(row["time_unit"]),
            Int(row["n_tips"]),
            Int(row["n_demes"]),
            Bool(row["has_sequences"]),
            String(row["source"]),
        )
        category !== nothing && ds.category != String(category) && continue
        tree_type !== nothing && ds.tree_type != String(tree_type) && continue
        min_demes !== nothing && ds.n_demes < min_demes && continue
        has_sequences !== nothing && ds.has_sequences != has_sequences && continue
        push!(out, ds)
    end
    return out
end

"""
    dataset_ids(; kwargs...) -> Vector{String}

Return the sorted list of dataset IDs matching optional `list_datasets` filters.
"""
dataset_ids(; kwargs...)::Vector{String} = [d.id for d in list_datasets(; kwargs...)]

"""
    dataset_info(id::AbstractString) -> Dict{String,Any}

Parse and return `dataset.toml` metadata for dataset `id`.
"""
dataset_info(id::AbstractString)::Dict{String,Any} = TOML.parsefile(dataset_path(id, "dataset.toml"))

"""
    provenance(id::AbstractString) -> Dict{String,Any}

Parse and return `provenance.toml` (source URLs, citations, DOIs, licenses, processing steps,
and caveats) for dataset `id`.
"""
provenance(id::AbstractString)::Dict{String,Any} = TOML.parsefile(dataset_path(id, "provenance.toml"))

function _parse_csv_line(line::AbstractString)::Vector{String}
    fields = String[]
    buf = IOBuffer()
    in_quotes = false
    i = firstindex(line)
    last_i = lastindex(line)
    while i <= last_i
        c = line[i]
        if c == '"'
            if in_quotes && i < last_i && line[nextind(line, i)] == '"'
                write(buf, '"')
                i = nextind(line, i)
            else
                in_quotes = !in_quotes
            end
        elseif c == ',' && !in_quotes
            push!(fields, String(take!(buf)))
        else
            write(buf, c)
        end
        i = nextind(line, i)
    end
    push!(fields, String(take!(buf)))
    return fields
end

"""
    load_tips(id::AbstractString) -> Vector{TipRecord}

Parse `tips.csv` for dataset `id` into a vector of [`TipRecord`](@ref).
"""
function load_tips(id::AbstractString)::Vector{TipRecord}
    lines = readlines(dataset_path(id, "tips.csv"))
    isempty(lines) && return TipRecord[]
    hdr = strip.(_parse_csv_line(lines[1]))
    idx_id = findfirst(==("tip_id"), hdr)
    idx_st = findfirst(==("sample_time"), hdr)
    idx_sy = findfirst(==("sample_year"), hdr)
    idx_dm = findfirst(==("deme"), hdr)
    (idx_id === nothing || idx_st === nothing || idx_sy === nothing || idx_dm === nothing) &&
        error("Malformed tips.csv header in dataset \"$id\": $hdr")

    core_cols = Set([idx_id, idx_st, idx_sy, idx_dm])
    recs = TipRecord[]
    for line in @view lines[2:end]
        s = strip(line)
        isempty(s) && continue
        cols = _parse_csv_line(s)
        ex = Dict{String,String}()
        for (j, colname) in enumerate(hdr)
            j in core_cols && continue
            ex[colname] = j <= length(cols) ? strip(cols[j]) : ""
        end
        st_val = tryparse(Float64, strip(cols[idx_st]))
        sy_val = tryparse(Float64, strip(cols[idx_sy]))
        push!(recs, TipRecord(
            strip(cols[idx_id]),
            st_val === nothing ? NaN : st_val,
            sy_val === nothing ? NaN : sy_val,
            strip(cols[idx_dm]),
            ex,
        ))
    end
    return recs
end

"""
    load_newick(id::AbstractString; mgp::Bool=false) -> String

Read the Newick string from `tree.nwk` (or `tree_mgp.nwk` when `mgp=true`) for dataset `id`.
"""
function load_newick(id::AbstractString; mgp::Bool = false)::String
    fname = mgp ? "tree_mgp.nwk" : "tree.nwk"
    return strip(read(dataset_path(id, fname), String))
end

"""
    load_dataset(id::AbstractString) -> BenchmarkDataset

Load all standardized components of benchmark dataset `id`.
"""
function load_dataset(id::AbstractString)::BenchmarkDataset
    d = dataset_dir(id)
    meta = dataset_info(id)
    prov = provenance(id)
    nwk = load_newick(id; mgp = false)
    mgp_file = joinpath(d, "tree_mgp.nwk")
    mgp_nwk = isfile(mgp_file) ? strip(read(mgp_file, String)) : nothing
    seq_file = joinpath(d, "sequences.fasta")
    seq_path = isfile(seq_file) ? seq_file : nothing
    tips = load_tips(id)
    return BenchmarkDataset(String(id), d, nwk, mgp_nwk, tips, meta, prov, seq_path)
end

"""
    verify_checksums(id::Union{Nothing,AbstractString}=nothing) -> NamedTuple

Verify SHA-256 checksums recorded in `CHECKSUMS.sha256` for a single dataset `id` or
for all datasets in the catalog when `id === nothing`.
"""
function verify_checksums(id::Union{Nothing,AbstractString} = nothing)
    ids = id === nothing ? dataset_ids() : [String(id)]
    n_checked = 0
    failures = Tuple{String,String,String}[]
    for did in ids
        d = dataset_dir(did)
        cpath = joinpath(d, "CHECKSUMS.sha256")
        if !isfile(cpath)
            push!(failures, (did, "CHECKSUMS.sha256", "missing checksum file"))
            continue
        end
        for line in eachline(cpath)
            s = strip(line)
            isempty(s) && continue
            parts = split(s; limit = 2)
            length(parts) == 2 || continue
            expected, fname = String(parts[1]), strip(String(parts[2]))
            fpath = joinpath(d, fname)
            if !isfile(fpath)
                push!(failures, (did, fname, "missing file"))
                continue
            end
            actual = open(fpath, "r") do io
                bytes2hex(sha256(io))
            end
            n_checked += 1
            if actual != expected
                push!(failures, (did, fname, "hash mismatch"))
            end
        end
    end
    return (ok = isempty(failures), n_datasets = length(ids), n_files = n_checked, failures = failures)
end

"""
    summarize_catalog(; io=stdout, kwargs...)

Print a formatted overview table of benchmark datasets matching `list_datasets` filters.
"""
function summarize_catalog(; io::IO = stdout, kwargs...)
    ds = list_datasets(; kwargs...)
    @printf(io, "%-34s | %-25s | %-12s | %5s | %5s | %s\n",
            "Dataset ID", "Category", "Tree Type", "Tips", "Demes", "Source")
    println(io, repeat("-", 112))
    for d in ds
        @printf(io, "%-34s | %-25s | %-12s | %5d | %5d | %s\n",
                d.id, d.category, d.tree_type, d.n_tips, d.n_demes, d.source)
    end
    return ds
end

# Extension hooks implemented in ext/PhyloBenchmarksPhylodynamicsExt.jl when `using Phylodynamics`
"""
    load_phylo_tree(id::AbstractString)

Load `tree.nwk` as a `Phylodynamics.PhyloTree`. Requires `using Phylodynamics`.
"""
function load_phylo_tree end

"""
    load_dated_tree(id::AbstractString)

Load a dated benchmark dataset directly as a `Phylodynamics.DatedTree` with tip sample times
and one-hot deme `sampleStates` populated from `tips.csv`. Requires `using Phylodynamics`.
"""
function load_dated_tree end

"""
    load_mgp_tree(id::AbstractString)

Load `tree_mgp.nwk` as a `Phylodynamics.MGPTree` for stochastic particle filtering / `mif2` /
SC-bridge inference. Requires `using Phylodynamics`.
"""
function load_mgp_tree end

end # module PhyloBenchmarks
