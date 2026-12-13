# Vignette 4: Zoonotic Spillover & Reservoir-Host Benchmarks
# Covers both time-scaled multi-host Nextstrain trees (Avian H5N1, WNV, Lassa,
# Rabies, Nipah, Hantavirus) and unrooted IQ-TREE substitution phylogenies
# (MERS-CoV Dudas et al. 2018; Lassa Andersen et al. 2015) for molecular clock
# dating and reservoir-masking studies.

using PhyloBenchmarks
using Printf

println("=== Zoonotic Spillover Benchmark Datasets ===")
for id in dataset_ids(category = "zoonotic_spillover")
    ds = load_dataset(id)
    m = ds.metadata
    counts_str = join(["$k=$(m["deme_counts"][k])" for k in m["demes"]], ", ")
    @printf("  %-34s | %-12s | %3d tips | demes: %s\n",
            id, m["tree_type"], length(ds.tips), counts_str)
end

println("\n=== Host Sampling Asymmetry in Classic Spillover ML Trees ===")
for id in ("mers-cov-camel-human-dudas2018", "lassa-mastomys-human-andersen2015")
    ds = load_dataset(id)
    m = ds.metadata
    c = m["deme_counts"]
    res_key = first(k for k in keys(c) if k != "human")
    ratio = c["human"] / c[res_key]
    @printf("  %s: %d human vs %d %s (%.2f:1 human:reservoir sampling ratio; seq_len=%d nt)\n",
            id, c["human"], c[res_key], res_key, ratio, m["sequence_length_nt"])
    println("    Caveat: ", ds.provenance["caveats"])
end
