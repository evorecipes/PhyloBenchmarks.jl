# 2. Acute Epidemic Benchmarks

Acute emerging outbreaks—such as the 2013–2016 West African Ebola epidemic, SARS-CoV-2, and Mpox lineage B.1—exhibit rapid exponential expansion, dense heterochronous sampling over short calendar windows (0.9–7 years), and pronounced time-varying transmission rates ($R_t$).

```@example acute
using PhyloBenchmarks
using Printf

for id in dataset_ids(category = "acute_epidemic")
    ds = load_dataset(id)
    m = ds.metadata
    yrs = [t.sample_year for t in ds.tips]
    @printf("%-32s | %3d tips | unit=%-5s | span=%.2f yr (%.2f–%.2f) | MGP=%s\n",
            id, length(ds.tips), m["time_unit"], m["span_years"],
            minimum(yrs), maximum(yrs), string(ds.mgp_newick !== nothing))
    println("  Suggested model: ", m["suggested_model"])
end
```

## Key Features & Phylodynamic Usage

- **`ebola-sierra-leone-2014-dudas`** (`n = 268`, days): Extracted from the 1,610-genome BEAST MCC phylogeny of Dudas et al. (2017). Captures the rise and intervention-driven decline of the Sierra Leone Makona wave; ideal for benchmarking piecewise-constant skyline SEIR models (`SkylineSchedule`) and comparing deterministic structured coalescent vs. stochastic particle filtering (`run_rb_pf`, `run_mif2`, `run_cpm_pmmh`) in `Phylodynamics.jl`.
- **`nextstrain-ebola`** (`n = 187`, days): Focal West Africa Makona clade from Nextstrain (`ebola/ebov-2013`), cross-checking TreeTime dating against the BEAST MCC tree.
- **`nextstrain-ncov`** (`n = 220`, days) and **`nextstrain-mpox`** (`n = 200`, days): Rapid global expansion with heavy-tailed contact heterogeneity and time-varying sampling intensity.
