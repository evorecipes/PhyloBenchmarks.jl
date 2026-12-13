# Vignette 2: Acute Epidemic Benchmarks (Ebola, SARS-CoV-2, Mpox)
# Demonstrates rapid-growth tree features: short time spans, dense heterochronous
# sampling, and compatibility with Phylodynamics.jl deterministic & stochastic engines.

using PhyloBenchmarks
using Printf
using Statistics

acute_ids = dataset_ids(category = "acute_epidemic")
println("=== Acute Epidemic Benchmark Datasets (", length(acute_ids), ") ===")
for id in acute_ids
    ds = load_dataset(id)
    m = ds.metadata
    yrs = [t.sample_year for t in ds.tips]
    @printf("\n%-32s | %d tips | unit=%s | span=%.2f yr (%.2f - %.2f)\n",
            id, length(ds.tips), m["time_unit"], m["span_years"], minimum(yrs), maximum(yrs))
    println("  Pathogen:        ", m["pathogen"])
    println("  Suggested model: ", m["suggested_model"])
    println("  MGP tree ready:  ", ds.mgp_newick !== nothing)
    println("  Citation:        ", ds.provenance["citations"][1])
end

# Optional: if Phylodynamics.jl is available in the active environment, construct
# DatedTree and MGPTree objects directly via the PhyloBenchmarksPhylodynamicsExt extension.
# Example:
#   using Phylodynamics
#   bdt = load_dated_tree("ebola-sierra-leone-2014-dudas")
#   mgp = load_mgp_tree("ebola-sierra-leone-2014-dudas")
