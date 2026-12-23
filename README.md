# PhyloBenchmarks.jl

[![CI](https://github.com/evorecipes/PhyloBenchmarks.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/evorecipes/PhyloBenchmarks.jl/actions/workflows/CI.yml)
[![Docs](https://github.com/evorecipes/PhyloBenchmarks.jl/actions/workflows/docs.yml/badge.svg)](https://evorecipes.github.io/PhyloBenchmarks.jl/)

**Documentation & Vignettes:** [evorecipes.github.io/PhyloBenchmarks.jl](https://evorecipes.github.io/PhyloBenchmarks.jl/)

`PhyloBenchmarks.jl` is a curated, standardized collection of **32 real-world empirical phylogenetic and phylodynamic benchmark datasets** (including **11 with full aligned `sequences.fasta` nucleotide alignments** for end-to-end `PhyloInference.jl` + `Phylodynamics.jl` workflows) spanning acute epidemics, seasonal/endemic respiratory viruses, vector-borne arboviruses, zoonotic spillover interfaces, and structured source–sink phylogeography — complete with machine-readable metadata (`dataset.toml`), full provenance & licensing (`provenance.toml`), SHA-256 integrity checksums (`CHECKSUMS.sha256`), and executable vignettes.

Core loading and checksum verification use **only Julia standard libraries** (`TOML`, `SHA`, `Printf`, `Dates`), with a lightweight package extension that integrates directly with [`Phylodynamics.jl`](https://github.com/evorecipes/Phylodynamics.jl) when both packages are loaded.

## Quick Start

```julia
using Pkg
Pkg.Registry.add(url = "https://github.com/evorecipes/EvorecipesRegistry.git")
Pkg.add("PhyloBenchmarks")

using PhyloBenchmarks

# Browse the 32 standardized datasets (or filter to those with sequence alignments)
summarize_catalog()
list_datasets(has_sequences = true)
list_datasets(category = "zoonotic_spillover")
list_datasets(min_demes = 2)

# Inspect metadata and provenance
dataset_info("hiv1-uganda-fc-gp-subtype-d")
provenance("hiv1-uganda-fc-gp-subtype-d")

# Load standardized tree, tip table, metadata, and provenance
ds = load_dataset("nextstrain-ebola")

# Verify SHA-256 checksums across all 31 datasets
verify_checksums()
```

### Direct Integration with `Phylodynamics.jl`

When `Phylodynamics` is also loaded, `PhyloBenchmarks` automatically exposes typed tree constructors via a Julia package extension:

```julia
using PhyloBenchmarks, Phylodynamics

bdt = load_dated_tree("hiv1-uganda-fc-gp-subtype-d")   # Phylodynamics.DatedTree
mgp = load_mgp_tree("ebola-sierra-leone-2014-dudas")   # Phylodynamics.MGPTree
tr  = load_phylo_tree("mers-cov-camel-human-dudas2018") # Phylodynamics.PhyloTree (substitution)
```

## Standardized Dataset Layout

Every dataset under `datasets/<id>/` follows the [Schema Specification](datasets/SCHEMA.md):

```text
datasets/<id>/
├── dataset.toml       # Biological, temporal, deme & suggested-model metadata
├── provenance.toml    # Source URLs, accessions, citations, DOIs, licenses & caveats
├── tree.nwk           # Standardized Newick phylogeny (dated or substitution-length)
├── tips.csv           # Exact tip_id, sample_time, sample_year, deme (+ extra fields)
├── tree_mgp.nwk       # Optional: PhyloPOMP-annotated genealogy
├── sequences.fasta    # Optional: In-frame aligned nucleotide sequences
└── CHECKSUMS.sha256   # Bit-level SHA-256 integrity manifest
```

## Included Dataset Families (32 Datasets, 11 with Sequence Alignments)

- **Acute Epidemics (5):** Dudas et al. (2017) Ebola Makona 100-genome 3-country subsample (`GIN`/`LBR`/`SLE`, `18,996 bp` `sequences.fasta` + pruned MCC tree), Dudas et al. (2017) Ebola Sierra Leone BEAST MCC (`n=268`), Nextstrain Ebola (2013–2016), SARS-CoV-2 (open global focal clade), Mpox lineage B.1.
- **Seasonal & Endemic Viruses (6):** Seasonal Influenza A/H3N2, RSV-A, Seasonal Coronavirus OC43, Human Metapneumovirus A, Enterovirus D68, Norovirus GII.4.
- **Vector-Borne Pathogens (5):** Dengue virus serotype 2 (`10,506 bp` `sequences.fasta`), Zika virus (`10,744 bp` `sequences.fasta`), Chikungunya virus, Oropouche virus (M segment), Yellow fever virus.
- **Zoonotic Spillover Interfaces (8):** MERS-CoV camel–human ML tree + complete coding alignment (`274 × 29,364 bp` `sequences.fasta`, Dudas et al. 2018), Lassa virus *Mastomys*–human ML tree + L-segment alignment (`72 × 7,429 bp` `sequences.fasta`, Andersen et al. 2015), Nextstrain Avian Influenza A/H5N1 (US cattle/avian/human), West Nile virus (North America), Lassa S-segment, Rabies, Nipah, Andes Hantavirus.
- **Structured Source–Sink Phylogeography (4):** Ugandan HIV-1 Subtype A1 & D — verified Lake Victoria Fishing Communities (`JX4989*`) vs. Rakai General Population (`KX944*`), plus Bbosa et al. (2019) full Subtype A1 (`n=295`) and Subtype D (`n=208`) *pol* alignments (`sequences.fasta`) & dated trees.
- **Vaccine-Preventable & Chronic Endemic (4):** Measles (North America), Mumps (North America, `14,423 bp` `sequences.fasta`), Rubella (`9,761 bp` `sequences.fasta`, 70% GC), *Mycobacterium tuberculosis*.

## Vignettes

1. [Catalog, Schema & Provenance](vignettes/01_catalog_and_provenance.jl) — Programmatic discovery, filtering, provenance auditing, and SHA-256 verification.
2. [Acute Epidemics](vignettes/02_acute_epidemics.jl) — Tree span, lineages-through-time (LTT) signatures, and rapid-growth phylodynamic features across Ebola, SARS-CoV-2, and Mpox.
3. [Seasonal & Endemic Pathogens](vignettes/03_seasonal_and_endemic.jl) — Multi-year persistence, recurrent epidemic waves, and coalescent timescales across H3N2, RSV-A, OC43, EV-D68, and Dengue.
4. [Zoonotic Spillover Interfaces](vignettes/04_zoonotic_spillover.jl) — Clock dating (`lsd_date` / `treedater_date`), host-oversampling asymmetry, and multi-host structure in MERS, Lassa, H5N1, and WNV.
5. [Structured Source–Sink Phylogeography](vignettes/05_uganda_hiv_sink_source.jl) — Ugandan HIV-1 fishing communities vs. general population: contrasting discrete trait analysis (DTA) against Volz (2012) structured coalescent (`:SC`).

## Integrated Phylodynamics Benchmarks (`PhyloInference v0.5.0` + `Phylodynamics v0.4.2`)

Reproducible end-to-end empirical outbreak pipelines and algorithmic scaling benchmarks live under `benchmarks/`:

- [`benchmarks/real_outbreak_v05_analysis.jl`](benchmarks/real_outbreak_v05_analysis.jl) ([results](benchmarks/results_real_outbreak_v05.md)) — Full integrated workflow on **Lassa virus** (`lassa-mastomys-human-andersen2015`: `warmstart_phylodynamics`, 2-deme `MTBDPrior` $O(N)$ tree-HMC NUTS, `posterior_branch_jumps`, `structural_tree_ppc`) and **Ebola Makona** (`ebola-makona-100-dudas2017`: `InfectionAgeCoalescentPrior`, 3-country reverse-mode SC adjoint, `MGPPrior` + `SCBridgeGuide` + `HeightStratifiedLorentzSPROperator` + `AVMVNOperator`, and reference-normalized `multifidelity_marginal_likelihood`).
- [`benchmarks/phylodynamics_v05_benchmarks.jl`](benchmarks/phylodynamics_v05_benchmarks.jl) ([results](benchmarks/results_v05_benchmarks.md) · [CSV](benchmarks/results_v05_benchmarks.csv)) — Scaling benchmarks for reverse-mode structured-coalescent adjoints (`N = 20–200`), `MTBDPrior` $O(N)$ analytical height gradients & NUTS vs. MH, `HeightStratifiedLorentzSPROperator` PF prefix-checkpoint reuse, and `multifidelity_marginal_likelihood`.
- [`benchmarks/bench_vs_beast2_phylodynamics.jl`](benchmarks/bench_vs_beast2_phylodynamics.jl) ([results](benchmarks/results_vs_beast2_phylodynamics.md) · [CSV](benchmarks/results_vs_beast2_phylodynamics.csv)) — Head-to-head single-threaded empirical benchmarks against BEAST 2.7.7 (`Mascot 3.0.7` and `BDMM-Prime 2.7.3`) across Ugandan HIV-1 Subtype D (`N = 87`), Lassa virus (`N = 72`), and 3-country Ebola Makona (`N = 100`, constant SC & 2-epoch Skyline MTBD).

## Licensing & Attribution

Code, schemas, and vignettes are MIT-licensed ([LICENSE](LICENSE)). Individual empirical datasets retain their original upstream open-access licenses and primary citations documented in each dataset's `provenance.toml`.
