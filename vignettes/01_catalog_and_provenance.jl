# Vignette 1: Catalog Discovery, Standardized Schema & Provenance Auditing
# Run with: julia --project=PhyloBenchmarks.jl vignettes/01_catalog_and_provenance.jl

using PhyloBenchmarks
using Printf

println("=== 1. Complete PhyloBenchmarks.jl Catalog ===")
all_ds = summarize_catalog()
println("\nTotal standardized datasets: ", length(all_ds))

println("\n=== 2. Category Breakdown ===")
cats = sort(unique(d.category for d in all_ds))
for c in cats
    sub = list_datasets(category = c)
    tot_tips = sum(d.n_tips for d in sub)
    @printf("  %-26s : %2d datasets (%4d total tips)\n", c, length(sub), tot_tips)
end

println("\n=== 3. Multi-Deme & Sequence-Backed Datasets ===")
println("Multi-deme (n_demes >= 2): ", dataset_ids(min_demes = 2))
println("With aligned sequences:    ", dataset_ids(has_sequences = true))
println("Substitution ML trees:     ", dataset_ids(tree_type = "substitution"))

println("\n=== 4. Provenance & Caveat Inspection ===")
for id in ("nextstrain-ebola", "hiv1-uganda-fc-gp-subtype-d", "mers-cov-camel-human-dudas2018")
    p = provenance(id)
    println("\n[$id]")
    println("  Source:   ", p["source_name"], " (", p["source_url"], ")")
    println("  Fetched:  ", p["fetch_date"])
    println("  DOIs:     ", join(p["dois"], ", "))
    println("  License:  ", p["license"])
    println("  Caveats:  ", p["caveats"])
end

println("\n=== 5. Bit-Level SHA-256 Verification ===")
chk = verify_checksums()
@printf("Checksum status: ok=%s (%d datasets, %d files verified, %d failures)\n",
        string(chk.ok), chk.n_datasets, chk.n_files, length(chk.failures))
