# 5. Structured Source–Sink Phylogeography: Ugandan HIV-1

The Ugandan HIV-1 benchmarks pair Lake Victoria fishing communities (`FC`) with the mainland general population (`GP`), providing a canonical real-world test of **discrete trait analysis (DTA)** versus the **Volz (2012) structured coalescent (`:SC`)** when deme population sizes differ by an order of magnitude ($N_{e,\text{GP}} \gg N_{e,\text{FC}}$).

```@example hiv
using PhyloBenchmarks
using Printf

for id in dataset_ids(category = "structured_phylogeography")
    ds = load_dataset(id)
    m = ds.metadata
    counts = join(["$k=$(m["deme_counts"][k])" for k in m["demes"]], ", ")
    @printf("[%s]\n  %s\n  %d tips (%s) | root=%.1f | FASTA=%s\n",
            id, m["name"], length(ds.tips), counts, m["root_year"],
            ds.sequences_path === nothing ? "none" : basename(ds.sequences_path))
    println("  Accessions: ", ds.provenance["accessions"])
    println("  Caveats:    ", ds.provenance["caveats"])
    println()
end
```

## Key Scientific Feature

Under the structured coalescent, the backward-in-time lineage migration rate ratio is:

$$\frac{b_{\text{FC}\to\text{GP}}}{b_{\text{GP}\to\text{FC}}} = \frac{G_{\text{GP}\to\text{FC}}}{G_{\text{FC}\to\text{GP}}} \times \frac{N_{e,\text{GP}}}{N_{e,\text{FC}}}.$$

Because mainland Uganda has a much larger infected population than small fishing villages ($N_{e,\text{GP}}/N_{e,\text{FC}} \approx 10\text{--}50\times$), discrete trait analyses that ignore effective population sizes can infer strong unidirectional `GP → FC` ("fishing communities as a sink") even when forward epidemiological flow is symmetric or net `FC → GP`. Both `hiv1-uganda-fc-gp-subtype-a1` and `hiv1-uganda-fc-gp-subtype-d` bundle the dated tree, verified tip labels, and 1,257 bp in-frame *pol* alignment (`sequences.fasta`) for full end-to-end replication.
