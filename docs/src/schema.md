# Standardized Dataset Schema

Every dataset under `datasets/<id>/` conforms to schema `v1.0.0`:

```text
datasets/<id>/
├── dataset.toml       # Biological, temporal, deme & suggested-model metadata
├── provenance.toml    # Source URLs, accessions, citations, DOIs, licenses & caveats
├── tree.nwk           # Standardized Newick phylogeny (dated or substitution-length)
├── tips.csv           # Exact tip_id, sample_time, sample_year, deme (+ extra columns)
├── tree_mgp.nwk       # Optional: PhyloPOMP-annotated dated genealogy
├── sequences.fasta    # Optional: In-frame aligned nucleotide sequences
└── CHECKSUMS.sha256   # SHA-256 hashes of every sibling file
```

See [`datasets/SCHEMA.md`](https://github.com/evorecipes/PhyloBenchmarks.jl/blob/main/datasets/SCHEMA.md) for full field-level documentation.
