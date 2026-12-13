# 1. Catalog Discovery, Schema & Provenance

This vignette demonstrates how to discover, filter, inspect provenance, and verify bit-level SHA-256 checksums across all 31 datasets in `PhyloBenchmarks.jl`.

```@example catalog
using PhyloBenchmarks
using Printf

all_ds = list_datasets()
println("Total standardized datasets: ", length(all_ds))

for c in sort(unique(d.category for d in all_ds))
    sub = list_datasets(category = c)
    @printf("  %-26s : %2d datasets (%4d total tips)\n", c, length(sub), sum(d.n_tips for d in sub))
end
```

## Inspecting Provenance & Caveats

Every dataset records its exact upstream URL, citation, DOI, license, processing pipeline, and methodological caveats in `provenance.toml`:

```@example catalog
for id in ("nextstrain-ebola", "hiv1-uganda-fc-gp-subtype-d", "mers-cov-camel-human-dudas2018")
    p = provenance(id)
    println("[$id]")
    println("  Source:   ", p["source_name"], " — ", p["source_url"])
    println("  DOIs:     ", join(p["dois"], ", "))
    println("  License:  ", p["license"])
    println("  Caveats:  ", p["caveats"])
    println()
end
```

## Bit-Level Integrity Verification

```@example catalog
chk = verify_checksums()
println("All checksums valid: ", chk.ok, " (", chk.n_files, " files across ", chk.n_datasets, " datasets)")
```
