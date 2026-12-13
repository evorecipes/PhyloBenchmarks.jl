# 3. Seasonal, Endemic & Vector-Borne Pathogens

Endemic and seasonal pathogens span decades of phylogenetic depth with recurring winter or rainy-season epidemic bottlenecks, testing whether phylodynamic models separate long-term effective population size ($N_e$) from seasonal forcing amplitude ($\alpha$).

```@example seasonal
using PhyloBenchmarks
using Printf

println("--- Seasonal & Endemic ---")
for id in dataset_ids(category = "seasonal_endemic")
    ds = load_dataset(id)
    m = ds.metadata
    yrs = [t.sample_year for t in ds.tips]
    @printf("  %-26s | %3d tips | root=%.1f | span=%.1f yr | %s\n",
            id, length(ds.tips), m["root_year"], maximum(yrs) - minimum(yrs), m["suggested_model"])
end

println("\n--- Vector-Borne Arboviruses ---")
for id in dataset_ids(category = "vector_borne")
    ds = load_dataset(id)
    m = ds.metadata
    yrs = [t.sample_year for t in ds.tips]
    @printf("  %-26s | %3d tips | root=%.1f | span=%.1f yr | demes=%s\n",
            id, length(ds.tips), m["root_year"], maximum(yrs) - minimum(yrs), join(m["demes"], ","))
end
```

## Key Features

- **Seasonal forcing benchmarks:** `nextstrain-seasonal-flu` (A/H3N2), `nextstrain-rsv` (RSV-A), `nextstrain-seasonal-cov` (OC43), `nextstrain-hmpv`, and `nextstrain-enterovirus` (biennial EV-D68) are well-suited for sinusoidal-$\beta$ SIRS models and skyline coalescent comparisons.
- **Vector-borne benchmarks:** `nextstrain-dengue`, `nextstrain-zika`, `nextstrain-chikv`, `nextstrain-oropouche`, and `nextstrain-yellow-fever` span multi-decadal circulation and sylvatic–urban interfaces.
