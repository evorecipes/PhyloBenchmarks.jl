# 4. Zoonotic Spillover & Reservoir-Host Interfaces

Zoonotic spillover phylogenies combine asymmetric transmission (reservoir $\to$ human, with limited or absent reverse zoonosis) with severe clinical oversampling of human cases relative to wildlife or livestock reservoirs.

```@example zoonosis
using PhyloBenchmarks
using Printf

for id in dataset_ids(category = "zoonotic_spillover")
    ds = load_dataset(id)
    m = ds.metadata
    counts = join(["$k=$(m["deme_counts"][k])" for k in m["demes"]], ", ")
    @printf("  %-34s | %-12s | %3d tips | %s\n",
            id, m["tree_type"], length(ds.tips), counts)
end
```

## Classic Clock-Dating & Reservoir-Masking Benchmarks

Two datasets ship as unrooted IQ-TREE maximum-likelihood substitution phylogenies (`tree_type = "substitution"`) with exact tip dates and host labels in `tips.csv`, ready for molecular clock dating (`Phylodynamics.lsd_date` and `Phylodynamics.treedater_date`) followed by structured coalescent inference:

```@example zoonosis
for id in ("mers-cov-camel-human-dudas2018", "lassa-mastomys-human-andersen2015")
    ds = load_dataset(id)
    m = ds.metadata
    c = m["deme_counts"]
    res_key = first(k for k in keys(c) if k != "human")
    @printf("%s: %d human vs %d %s (%.2f:1 human:reservoir ratio; %d nt)\n",
            id, c["human"], c[res_key], res_key, c["human"] / c[res_key], m["sequence_length_nt"])
    println("  Citation: ", ds.provenance["citations"][1])
end
```
