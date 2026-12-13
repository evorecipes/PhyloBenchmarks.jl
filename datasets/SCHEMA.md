# Standardized Benchmark Dataset Schema (`schema_version = "1.0.0"`)

Every dataset in `PhyloBenchmarks.jl/datasets/<id>/` adheres to a strict,
language-agnostic directory layout so datasets can be consumed natively from
Julia (`PhyloBenchmarks.jl` + `Phylodynamics.jl`), Python, or R with complete
provenance and bit-level reproducibility.

## Directory Layout

```text
datasets/
├── catalog.toml              # Master catalog index (schema_version, [[datasets]])
└── <dataset-id>/
    ├── dataset.toml          # Biological, temporal, deme, and suggested-model metadata
    ├── provenance.toml       # Source URLs, accessions, citations, DOIs, licenses, caveats
    ├── tree.nwk              # Standard binary (or unrooted ML) Newick phylogeny
    ├── tips.csv              # Per-tip metadata table matching tree.nwk leaf labels
    ├── tree_mgp.nwk          # Optional: PhyloPOMP-annotated dated Newick genealogy
    ├── sequences.fasta       # Optional: Aligned nucleotide sequences (when open & compact)
    └── CHECKSUMS.sha256      # SHA-256 hashes of all sibling files
```

## File Specifications

### 1. `dataset.toml`
Required fields:
- `id` (`String`): Unique kebab-case dataset identifier matching the directory name.
- `name` (`String`): Human-readable dataset title.
- `pathogen` (`String`): Pathogen taxon and genomic segment/locus if applicable.
- `category` (`String`): One of `acute_epidemic`, `seasonal_endemic`, `vector_borne`, `zoonotic_spillover`, `structured_phylogeography`, `vaccine_preventable`, `chronic_endemic`.
- `tree_type` (`String`): `"dated"` (time-scaled branch lengths) or `"substitution"` (substitutions/site ML tree for dating + spillover benchmarks).
- `time_unit` (`String`): `"days"`, `"years"`, or `"substitutions_per_site"`.
- `n_tips` (`Int`), `n_demes` (`Int`), `demes` (`Vector{String}`), `deme_counts` (`Dict{String,Int}`).
- `has_sequences` (`Bool`), `has_mgp_tree` (`Bool`).
- `suggested_model` (`String`): Recommended epidemiological / coalescent model family.
- `[files]`: Map of logical artifact names (`tree`, `tips`, optional `tree_mgp`, `sequences`) to filenames.

### 2. `provenance.toml`
Required fields:
- `source_name`, `source_title`, `source_url`: Upstream archive or repository.
- `fetch_date` (`YYYY-MM-DD`): Date the upstream record was retrieved.
- `citations` (`Vector{String}`) and `dois` (`Vector{String}`): Primary literature attributions.
- `license` (`String`): Upstream data license / terms of use.
- `processing_steps` (`Vector{String}`): Ordered, deterministic transformation log from raw upstream data to standardized files.
- `caveats` (`String`): Explicit disclosure of downsampling, clock-dating, or privacy/anonymization constraints (for example, stripped cohort labels on GenBank `MG434786–MG435347`).

### 3. `tips.csv`
RFC-4180 CSV with required header columns:
- `tip_id`: Exact leaf label in `tree.nwk`.
- `sample_time`: Tip time in the tree's native branch-length scale (`root_t + root_to_tip_distance`).
- `sample_year`: Decimal calendar sampling year (e.g., `2014.6277`).
- `deme`: Discrete deme/host/compartment label (matching `demes` in `dataset.toml`).
- Additional dataset-specific columns (e.g., `accession`, `cohort_source`, `host`) may follow.

### 4. `CHECKSUMS.sha256`
Standard `sha256sum` format (`<64-hex-digest>  <filename>`) covering every file in the dataset directory. Verified automatically in CI via `PhyloBenchmarks.verify_checksums()`.
