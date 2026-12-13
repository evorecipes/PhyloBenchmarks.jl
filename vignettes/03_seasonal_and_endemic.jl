# Vignette 3: Seasonal, Endemic & Vector-Borne Pathogens
# Highlights multi-year phylogenetic depth, recurrent winter/monsoon bottlenecks,
# and temporal sampling structure across respiratory and arboviral benchmarks.

using PhyloBenchmarks
using Printf
using Statistics

println("=== Seasonal & Endemic Respiratory / Enteric Benchmarks ===")
for id in dataset_ids(category = "seasonal_endemic")
    ds = load_dataset(id)
    m = ds.metadata
    yrs = [t.sample_year for t in ds.tips]
    @printf("  %-28s | %3d tips | root=%.1f | tip span=%.1f yr | %s\n",
            id, length(ds.tips), m["root_year"], maximum(yrs) - minimum(yrs), m["suggested_model"])
end

println("\n=== Vector-Borne Arbovirus Benchmarks ===")
for id in dataset_ids(category = "vector_borne")
    ds = load_dataset(id)
    m = ds.metadata
    yrs = [t.sample_year for t in ds.tips]
    @printf("  %-28s | %3d tips | root=%.1f | tip span=%.1f yr | demes=%s\n",
            id, length(ds.tips), m["root_year"], maximum(yrs) - minimum(yrs), join(m["demes"], ","))
end
