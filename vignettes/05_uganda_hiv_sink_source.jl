# Vignette 5: Structured Source-Sink Phylogeography — Ugandan HIV-1 (Bbosa et al. 2019)
# Inspects the verified Lake Victoria Fishing Communities (FC) vs. Rakai General
# Population (GP) Subtype A1 and D datasets (dated trees + aligned 1,257 bp pol FASTAs)
# and documents why population-size asymmetry (Ne_GP >> Ne_FC) separates Discrete Trait
# Analysis from the Volz (2012) structured coalescent.

using PhyloBenchmarks
using Printf

println("=== Ugandan HIV-1 Structured Phylogeography Benchmarks ===")
for id in dataset_ids(category = "structured_phylogeography")
    ds = load_dataset(id)
    m = ds.metadata
    counts_str = join(["$k=$(m["deme_counts"][k])" for k in m["demes"]], ", ")
    @printf("\n[%s]\n  %s\n  Tips: %d (%s) | Root: %.1f | FASTA: %s\n",
            id, m["name"], length(ds.tips), counts_str, m["root_year"],
            ds.sequences_path === nothing ? "none" : basename(ds.sequences_path))
    println("  Accessions: ", ds.provenance["accessions"])
    println("  Caveats:    ", ds.provenance["caveats"])
end

# To run a Volz (2012) structured coalescent fit directly with Phylodynamics.jl:
#   using Phylodynamics
#   tr = load_phylo_tree("hiv1-uganda-fc-gp-subtype-d")
#   fit = phylandml(tr; delimiter="_", design=[0 1; 2 0], likelihood=:SC,
#                   rate_mode=:forward, optimizer=:lbfgs,
#                   prior=(log_ne_mean=4.0, log_ne_sd=2.5, log_rate_mean=-3.5, log_rate_sd=2.0))
